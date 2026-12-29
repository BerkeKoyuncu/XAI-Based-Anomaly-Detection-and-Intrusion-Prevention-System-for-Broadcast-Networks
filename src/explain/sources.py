"""Doğrulama için eğitim ve doğrulama kayıtlarını getirir.

İki kaynak vardır: hazır bccc-v2 klasörü veya orijinal BCCC CSV klasörü. CSV yolu, depodaki
prepare_v2.py betiğindeki dosya planını, satır sayılarını ve temizleme kurallarını kullanır.
Test oturumları (ARP_Spoof/Aug11 ve DHCP_spoof/Aug7) hiçbir yolda okunmaz.
"""

import csv
import importlib.util
import io
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..anomaly.model import transform
from ..common.io import read
from ..common.schema import FLOW
from ..data.dataset import Dataset, clean_block

EXTRA = ("CAM_Table_flood", "CDP_attack", "STP_attack", "Switch_Spoof", "VLAN_attack", "Impersonation_attack")
PREPARE = Path(__file__).resolve().parents[2] / "experiments" / "bccc" / "prepare_v2.py"


@dataclass
class Records:
    x: np.ndarray
    labels: np.ndarray
    source: np.ndarray  # files içindeki sıra
    files: list


@dataclass
class Material:
    train: np.ndarray
    validation: Records
    normal: str
    origin: str
    synthetic: bool = False
    extra: dict = field(default_factory=dict)  # klasör -> Records, eşik veya model seçiminde kullanılmaz


def _join(parts, d):
    files = []
    for _, _, s in parts:
        if s not in files:
            files.append(s)
    if not parts:
        return Records(np.empty((0, d)), np.empty(0, dtype=str), np.empty(0, dtype=int), files)
    return Records(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([np.asarray(p[1], dtype=str) for p in parts]),
        np.concatenate([np.full(len(p[0]), files.index(p[2]), dtype=np.int32) for p in parts]),
        files,
    )


def from_dataset(folder, bundle):
    ds = Dataset(folder)
    if ds.id != bundle.dataset_id or ds.schema != bundle.schema:
        raise ValueError("Veri sürümü model ile eşleşmiyor")
    train = np.concatenate([x for x, _, _ in ds.batches("train")])
    val = _join([(x, y, str(s)) for x, y, s in ds.batches("validation")], train.shape[1])
    return Material(train, val, ds.normal, "dataset", bool(ds.index["plan"].get("synthetic", False)))


class Folder:
    """prepare_v2.project ZIP bekler; açılmış CSV klasörünü aynı arayüzle sunar."""

    def __init__(self, root):
        self.files = {
            "CSVs/" + p.relative_to(root).as_posix(): p
            for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
        }

    def namelist(self):
        return sorted(self.files)

    def open(self, name):
        return self.files[name].open("rb")


def _prepare_module():
    spec = importlib.util.spec_from_file_location("bccc_prepare_v2", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean(chunk, rules, median):
    cols = list(FLOW.names)
    chunk[cols] = chunk[cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    labels = chunk["label"].astype(str).str.strip().to_numpy(dtype=str)
    a, valid = clean_block(rules.clean(chunk, median)[cols], FLOW)
    return a[valid], labels[valid]


def _extra_rows(archive, name, limit):
    """Plan dışındaki dosya: okunabilen satırlar, ilk sözdizimi hatasına kadar."""
    with archive.open(name) as raw:
        rows = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="surrogateescape", newline=""), strict=True)
        header = [c.strip() for c in next(rows, [])]
        if any(header.count(c) != 1 for c in (*FLOW.names, "label")):
            return None
        idx = [header.index(c) for c in (*FLOW.names, "label")]
        out = []
        try:
            for row in rows:
                if len(row) == len(header):
                    out.append([row[j] for j in idx])
                if len(out) >= limit:
                    break
        except csv.Error:
            pass
    return pd.DataFrame(out, columns=[*FLOW.names, "label"]) if out else None


def from_csv(root, extra=(), extra_limit=400_000, log=print):
    rules = _prepare_module()
    archive = Folder(root)
    if not any(n.startswith("CSVs/Benign/") for n in archive.namelist()):
        raise ValueError(f"{root} içinde Benign klasörü yok. Benign, ARP_Spoof gibi klasörleri içeren dizini verin")
    train = median = None
    validation, more = [], {}
    with TemporaryDirectory() as tmp:
        for session, role, label, count in rules.PLAN:
            if role not in ("train", "validation"):
                continue
            log(f"Okunuyor: {session} ({count} satır)")
            path = rules.project(archive, session, label, count, Path(tmp))
            if role == "train":
                median = rules.training_median(path)
            for chunk in pd.read_csv(path, chunksize=100_000):
                a, y = _clean(chunk, rules, median)
                (train := [*(train or []), a]) if role == "train" else validation.append((a, y, session))
            path.unlink()
        for folder in extra:
            parts = []
            for name in archive.namelist():
                if not name.startswith(f"CSVs/{folder}/"):
                    continue
                log(f"Ek tür okunuyor: {name[5:]}")
                frame = _extra_rows(archive, name, extra_limit)
                if frame is not None:
                    a, y = _clean(frame, rules, median)
                    parts.append((a, y, name[5:]))
            if parts:
                more[folder] = _join(parts, len(FLOW.names))
    return Material(np.concatenate(train), _join(validation, len(FLOW.names)), "Benign", "csv", False, more)


def check_scaler(bundle, train):
    """Eğitim kayıtları gerçekten bu modelin eğitim kayıtları mı?"""
    t = transform(train, bundle.log1p)
    scale = t.std(axis=0)
    scale[scale < 1e-10] = 1.0
    if not (np.allclose(t.mean(axis=0), bundle.mean, rtol=1e-6, atol=1e-9)
            and np.allclose(scale, bundle.scale, rtol=1e-6, atol=1e-9)):
        raise ValueError("Eğitim kayıtlarının ortalaması modelin ölçekleyicisiyle uyuşmuyor. CSV sürümünü kontrol edin")


def check_report(path, threshold, labels, scores, normal):
    """Paketteki doğrulama sayıları yeniden üretilmeli. Sınırdaki birkaç kayıt kütüphane sürümüyle değişebilir."""
    file = Path(path) / "validation.json"
    if not file.exists():
        return dict(status="rapor_yok")
    old = read(file)["summary"]
    y, pred = labels != normal, scores > threshold
    new = dict(n=len(y), tp=int((y & pred).sum()), fp=int((~y & pred).sum()),
               tn=int((~y & ~pred).sum()), fn=int((y & ~pred).sum()))
    gap = max(abs(new[k] - old[k]) for k in new)
    if gap > 1e-4 * old["n"]:
        raise ValueError(f"Sonuçlar model raporuyla uyuşmuyor. Rapor { {k: old[k] for k in new} }, hesaplanan {new}")
    return dict(status="birebir" if gap == 0 else "yakın", largest_difference=gap, **new)
