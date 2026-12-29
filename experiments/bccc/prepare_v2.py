"""Recreate the recorded BCCC CSV prefixes and cleaning steps for experiments 001–006."""
import csv
import io
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from src.common.io import digest, save
from src.common.schema import FLOW
from src.data.dataset import prepare

RAW = Path("data/raw")
ARCHIVE = RAW / "BCCC_CSVs.zip"
CLEAN = RAW / "bccc-v2-clean"
OUTPUT = Path("data/processed/bccc-v2")
MANIFEST = RAW / "bccc-v1-prefix-manifest.json"
EXPECTED_ID = "80a1c52e0d040266c94a51398dff293510a1343186b0d20d5e615fff2da83bc5"
# Fixed readable prefix lengths from the original run. Do not infer splits from labels.
PLAN = (
    ("Benign/Jul9", "train", "Benign", 449854),
    ("Benign/Jul10", "calibration", "Benign", 455152),
    ("ARP_Spoof/Jul28", "validation", "ARP Spoof", 330733),
    ("ARP_poisoning/Jul29", "validation", "ARP poisoning", 298151),
    ("DHCP_starv/Aug4", "validation", "DHCP starv", 397360),
    ("ARP_Spoof/Aug11", "test", "ARP Spoof", 274880),
    ("DHCP_spoof/Aug7", "test", "DHCP spoof", 813917),
)
RATE = "sum_frame_len_div_time"


def project(archive, session, label, count, folder):
    matches = [n for n in archive.namelist() if n.startswith("CSVs/" + session) and n.endswith(".csv")]
    if len(matches) != 1:
        raise ValueError(f"Beklenen CSV bulunamadı veya birden fazla eşleşme var: {session}")
    path = folder / Path(matches[0]).name
    fields = [*FLOW.names, "label"]
    seen = set()
    with archive.open(matches[0]) as raw, path.open("x", encoding="utf-8", newline="") as dst:
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="surrogateescape", newline="")
        reader = csv.reader(stream, strict=True)
        header = [s.strip() for s in next(reader, [])]
        if any(header.count(c) != 1 for c in fields):
            raise ValueError(f"Eksik veya tekrarlanan sütun: {session}")
        idx = [header.index(c) for c in fields]
        writer = csv.writer(dst)
        writer.writerow(fields)
        for i in range(count):
            row = next(reader, None)
            if not row or len(row) != len(header):
                raise ValueError(f"{session} kayıt {i+1} okunamadı")
            values = [row[j] for j in idx]
            values[-1] = values[-1].strip()
            seen.add(values[-1])
            writer.writerow(values)
    if seen != {"Benign", label}:
        raise ValueError(f"Beklenmeyen etiket: {session}")
    return path


def training_median(path):
    df = pd.read_csv(path, usecols=["time_delta", RATE])
    valid = (df.time_delta > 0) & np.isfinite(df[RATE]) & (df[RATE] >= 0)
    median = float(df.loc[valid, RATE].median())
    if not np.isfinite(median):
        raise ValueError("Eğitim medyanı hesaplanamadı")
    return median


def clean(chunk, median):
    for name in ("arp_request_count", "arp_reply_count", "arp_gratuitous_count"):
        chunk.loc[(chunk.num_arp_frame == 0) & (chunk[name] == -100), name] = 0
    chunk.loc[(chunk.num_frame == 1) & (chunk.std_frame_len == -100), "std_frame_len"] = 0
    chunk.loc[(chunk.time_delta == 0) & (chunk[RATE] == -100), RATE] = median
    # Keep negative durations here. The standard prepare() counts and rejects them.
    return chunk


def main():
    for path in (CLEAN, OUTPUT, MANIFEST):
        if path.exists():
            raise FileExistsError(f"{path} zaten var. Mevcut deney verisi korunuyor.")
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    with TemporaryDirectory(dir=RAW) as tmp, zipfile.ZipFile(ARCHIVE) as archive:
        folder = Path(tmp)
        cleaned = folder / "clean"
        cleaned.mkdir()
        files, attacks, stats = [], [], {}
        for session, role, label, count in PLAN:
            print(role, session, count, flush=True)
            projected = project(archive, session, label, count, folder)
            if role == "train":
                median = training_median(projected)
            if label != "Benign" and label not in attacks:
                attacks.append(label)
            files.append(dict(path=projected.name, session=session, role=role,
                              trusted_normal=role in ("train", "calibration")))
            negative = 0
            with (cleaned / projected.name).open("x", encoding="utf-8", newline="") as out:
                for i, chunk in enumerate(pd.read_csv(projected, chunksize=25000)):
                    cols = list(FLOW.names)
                    chunk[cols] = chunk[cols].apply(pd.to_numeric, errors="coerce")
                    negative += int((chunk.time_delta < 0).sum())
                    clean(chunk, median).to_csv(out, index=False, header=i == 0, lineterminator="\r\n")
            stats[projected.name] = dict(rows=count, negative_duration=negative)
        manifest = folder / "manifest.json"
        save(manifest, dict(schema_version=FLOW.version, normal_label="Benign", attack_labels=attacks,
                            group_column=None, split_seed=42, files=files))
        save(cleaned / "preprocessing.json", dict(rate_imputation_median=median, files=stats))
        prepared = folder / "processed"
        totals = prepare(cleaned, manifest, prepared)
        # Original index was serialized on Windows. Preserve CRLF for its byte-level identifier.
        index = prepared / "index.json"
        index.write_bytes(index.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
        if digest(index) != EXPECTED_ID:
            raise ValueError(f"bccc-v2 kimliği uyuşmadı ({digest(index)}). Arşivi ve sürümleri kontrol edin.")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        cleaned.rename(CLEAN)
        manifest.rename(MANIFEST)
        prepared.rename(OUTPUT)
        print(totals)


if __name__ == "__main__":
    main()
