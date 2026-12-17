"""Stream a directory or CSV ZIP. Only an explicit manifest assigns roles and labels."""

import csv
import hashlib
import io
import os
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.io import digest, read, save
from ..common.schema import FLOW, resolve


@contextmanager
def sources(path):
    if path.is_dir():
        files = {
            p.relative_to(path).as_posix(): p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() == ".csv"
        }
        yield sorted(files), lambda key: files[key].open("rb")
    else:
        with zipfile.ZipFile(path) as z:
            keys = [
                k
                for k in z.namelist()
                if k.lower().endswith(".csv") and not k.startswith("__MACOSX/")
            ]
            if len(keys) != len(set(keys)):
                raise ValueError("ZIP içinde yinelenen dosya adı")
            yield sorted(keys), z.open


def header(reader):
    cols = [v.strip() for v in next(reader, [])]
    if len(cols) != len(set(cols)):
        raise ValueError("Yinelenen CSV sütunu")
    return cols


def inspect_data(source, output, version=FLOW.version, scan_labels=False):
    schema = resolve(version)
    files = []
    with sources(source) as (keys, opener):
        for k in keys:
            with opener(k) as f:
                rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"), strict=True)
                cols = header(rows)
                missing = [n for n in (*schema.names, "label") if n not in cols]
                print(
                    k,
                    "eksik:",
                    missing,
                    "olası grup:",
                    [n for n in cols if "id" in n.lower() or "conn" in n.lower()],
                )
                observed = Counter()
                if scan_labels and "label" in cols:
                    j = cols.index("label")
                    for row in rows:
                        if len(row) == len(cols):
                            observed[row[j].strip()] += 1
                    print("   etiketler:", dict(observed))
                files.append(dict(path=k, role="review", session=k, trusted_normal=False))
    if not files:
        raise ValueError("CSV bulunamadı")
    save(
        output,
        dict(
            schema_version=version,
            normal_label="Benign",
            attack_labels=[],
            group_column=None,
            split_seed=42,
            files=files,
        ),
    )


def group_train(seed, value):
    if not value.strip():
        raise ValueError("Bağlantı kimliği boş")
    key = f"{seed}|{value.strip()}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100 < 80


def clean_block(block, schema):
    frame = pd.DataFrame(block, columns=schema.names)
    a = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(a).all(axis=1)
        & (a >= 0).all(axis=1)
        & (a[:, 1 if schema == FLOW else 0] > 0)
    )
    return a, valid


def prepare(source: Path, manifest: Path, out: Path):
    plan = read(manifest)
    schema = resolve(plan["schema_version"])
    normal = plan["normal_label"].strip()
    attacks = {a.strip() for a in plan["attack_labels"]}
    if not normal or normal in attacks or "" in attacks:
        raise ValueError("Etiket listesi geçersiz")
    plan["normal_label"] = normal
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if any(e["role"] == "split" for e in plan["files"]) and not plan.get("group_column"):
        raise ValueError("split için group_column belirleyin")
    sessions = {}
    fingerprints = set()
    stats = {}
    shards = []
    totals = Counter()
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        sources(source) as (keys, opener),
    ):
        root = Path(tmp)
        entries = plan["files"]
        if sorted(e["path"] for e in entries) != keys:
            raise ValueError("Manifest ile veri kaynağı aynı dosyaları içermeli")
        for entry in entries:
            name = entry["path"]
            role = entry["role"]
            if role == "ignore":
                continue
            if role not in ("train", "calibration", "split", "validation", "test"):
                raise ValueError(f"Rolü belirleyin: {name}")
            session = entry["session"].strip()
            if not session or sessions.setdefault(session, role) != role:
                raise ValueError(f"Oturum farklı kümelerde: {session}")
            trusted = role in ("train", "calibration", "split")
            if trusted and entry["trusted_normal"] is not True:
                raise ValueError(f"Normal kaynak onayı gerekli: {name}")
            counts = Counter()
            stats[name] = counts
            with opener(name) as raw:
                hasher = hashlib.sha256()

                def lines(raw=raw, hasher=hasher):
                    for i, b in enumerate(raw):
                        hasher.update(b)
                        yield b.decode("utf-8-sig" if i == 0 else "utf-8")

                rows = csv.reader(lines(), strict=True)
                cols = header(rows)
                idx = [cols.index(n) for n in schema.names]
                label_idx = cols.index("label")
                group_idx = cols.index(plan["group_column"]) if role == "split" else None
                block = []
                labels = []
                roles = []

                def flush(block=block, labels=labels, roles=roles, counts=counts, name=name):
                    if not block:
                        return
                    a, valid = clean_block(block, schema)
                    counts["invalid_values"] += int((~valid).sum())
                    split = np.asarray(roles)
                    for part in sorted(set(roles)):
                        mask = valid & (split == part)
                        n = int(mask.sum())
                        if n:
                            filename = f"part-{len(shards):06}.npz"
                            dest = root / filename
                            np.savez(dest, x=a[mask], labels=np.asarray(labels)[mask])
                            shards.append(
                                dict(
                                    file=filename,
                                    sha256=digest(dest),
                                    role=part,
                                    source=name,
                                    n=n,
                                )
                            )
                            counts[part] += n
                            totals[part] += n
                    block.clear()
                    labels.clear()
                    roles.clear()

                for row in rows:
                    counts["rows"] += 1
                    if len(row) != len(cols):
                        counts["malformed"] += 1
                        continue
                    label = row[label_idx].strip()
                    if label != normal and label not in attacks:
                        raise ValueError(
                            f"{name}, satır {rows.line_num}: tanımsız etiket {label!r}. Manifesti doğrulayın."
                        )
                    if trusted and label != normal:
                        counts["excluded_non_normal"] += 1
                        continue
                    part = role
                    if role == "split":
                        part = (
                            "train"
                            if group_train(plan["split_seed"], row[group_idx])
                            else "calibration"
                        )
                    block.append([row[j] for j in idx])
                    labels.append(label)
                    roles.append(part)
                    if len(block) >= 25000:
                        flush()
                flush()
                fingerprint = hasher.hexdigest()
                if fingerprint in fingerprints:
                    raise ValueError(f"Yinelenen kayıt dosyası: {name}")
                fingerprints.add(fingerprint)
                counts["sha256"] = fingerprint
                if not sum(counts[p] for p in ("train", "calibration", "validation", "test")):
                    raise ValueError(f"Kullanılabilir satır yok: {name}")
        if totals["train"] < 2 or totals["calibration"] < 2:
            raise ValueError("Ayrı eğitim ve kalibrasyon verisi gerekli")
        save(
            root / "index.json",
            dict(plan=plan, stats=stats, totals=totals, shards=shards),
        )
        # Rename only after all checks pass. The parent is deliberately kept stable.
        os.rename(root, out)
    return dict(totals)


class Dataset:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.index = read(self.folder / "index.json")
        self.id = digest(self.folder / "index.json")
        self.normal = self.index["plan"]["normal_label"]
        self.schema = resolve(self.index["plan"]["schema_version"])

    def batches(self, role):
        for sh in self.index["shards"]:
            if sh["role"] != role:
                continue
            path = self.folder / sh["file"]
            if digest(path) != sh["sha256"]:
                raise ValueError("Veri dosyası değişmiş")
            with np.load(path, allow_pickle=False) as data:
                x, labels = data["x"], data["labels"]
            if role in ("train", "calibration") and (labels != self.normal).any():
                raise ValueError("Normal kümede farklı etiket")
            yield x, labels, sh["source"]
