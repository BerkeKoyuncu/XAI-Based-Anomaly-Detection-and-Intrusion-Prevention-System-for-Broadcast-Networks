"""BCCC-005: Deep Autoencoder dar katman deneyi. Proje kökünde durum / egit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

DATA = Path("data/processed/bccc-v2")
BASE = Path("runs/bccc-002")
ROOT = Path("runs/bccc-005-study")
REPORT = ROOT / "comparison.json"
DATA_ID = "80a1c52e0d040266c94a51398dff293510a1343186b0d20d5e615fff2da83bc5"
WIDTHS = (4, 2, 8)
BASE_CFG = dict(schema_version="bccc-flow-18.v1", seed=42, hidden=[32, 16, 4],
                epochs=50, batch_size=512, learning_rate=0.001, log1p=True,
                threshold_quantile=0.99)
COUNTS = {"Benign": 958079, "ARP Spoof": 6439, "ARP poisoning": 23805, "DHCP starv": 35419}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder(width):
    return BASE if width == 4 else ROOT / f"bccc-005-z{width}"


def config(width):
    return dict(BASE_CFG, hidden=[32, 16, width])


def verify(ds, path, width):
    from src.anomaly.model import load_bundle
    cfg = read(path / "config.json")
    require(cfg.pop("protocol_weight_power", 0) == 0 and cfg == config(width),
            f"{path} ayarları deneye uymuyor.")
    meta = read(path / "bundle.json")
    require(meta["model"] == "DeepAutoencoder" and not meta.get("synthetic")
            and meta["dataset_id"] == ds.id and meta["version"] == path.name,
            f"{path} paket bilgileri farklı.")
    model = load_bundle(path)
    require(model.schema == ds.schema and model.log1p, "Girdi şeması farklı.")
    require(not read(path / "profile.json").get("protocol_weighting"),
            "Protokol ağırlıklandırması açık.")
    val = read(path / "validation.json")
    require(val["split"] == "validation" and val["version"] == path.name
            and val["dataset_id"] == ds.id and val["threshold"] == model.threshold
            and val["bundle_sha256"] == digest(path / "bundle.json")
            and {k:v["n"] for k,v in val["per_label"].items()} == COUNTS,
            f"{path} doğrulama raporu eşleşmedi.")
    return model, val


def experiment(ds, width):
    from src.anomaly.lifecycle import train, evaluate
    path = folder(width)
    if not path.exists():
        require(width != 4, "Referans model bulunamadı.")
        print(f"{path.name} | 50 epoch başlıyor. Eğitim sırasında çıktı gelmeyebilir.", flush=True)
        # Sadece tamamlanan deney klasörünü kalıcı konumuna taşı.
        with TemporaryDirectory(dir=ROOT) as tmp:
            work = Path(tmp)
            cfg = work / "input.json"
            write(cfg, config(width))
            train(ds, cfg, work, path.name)
            print(f"{path.name} | Doğrulama başladı.", flush=True)
            evaluate(ds, work / path.name, "validation")
            verify(ds, work / path.name, width)
            require(not path.exists(), "Aynı sürüm başka işlemde oluşturuldu.")
            (work / path.name).rename(path)
    return verify(ds, path, width)


def budget_threshold(scores, normal):
    values = np.sort(scores[normal])
    require(len(values) > 0, "Normal doğrulama örneği bulunamadı.")
    # Karar kuralı score > threshold. Eşit puanlarda bütçe aşılmaz.
    return values[-1 - len(values) // 100]


def measure(ds, width, model, val):
    from src.anomaly.metrics import metrics, by_label
    ys, ss = [], []
    for x, labels, _ in ds.batches("validation"):
        ys.append(labels)
        ss.append(model.score(x))
    labels, scores = np.concatenate(ys), np.concatenate(ss)
    require(scores.shape == labels.shape and np.isfinite(scores).all(), "Puanlar geçersiz.")
    normal = labels == ds.normal
    require({str(k):int(n) for k,n in zip(*np.unique(labels, return_counts=True))} == COUNTS,
            "Doğrulama etiketleri değişmiş.")
    original = metrics(~normal, scores, model.threshold)
    require(all(original[k] == val["summary"][k] for k in ("tp", "fp", "tn", "fn")),
            "Q99 sonuçları kayıtlı raporu yeniden üretmedi. Sürüm ve ortamı kontrol et.")
    t = budget_threshold(scores, normal)
    at_one = metrics(~normal, scores, t)
    require(at_one["fp"] <= int(normal.sum()) // 100, "Yanlış alarm bütçesi aşıldı.")
    return dict(hidden=config(width)["hidden"], bundle_sha256=val["bundle_sha256"],
                calibration_q99=dict(threshold=float(model.threshold), summary=original,
                                     per_label=by_label(labels, scores > model.threshold, ds.normal)),
                validation_fpr_1pct=dict(threshold=float(t), summary=at_one,
                                         per_label=by_label(labels, scores > t, ds.normal)))


def show(results):
    def pct(x):
        return "n/a" if x is None else f"{x:.3%}"
    for key, title in [("calibration_q99", "Normal kalibrasyon Q99"),
                       ("validation_fpr_1pct", "Keşif | doğrulama FPR en fazla %1")]:
        print("\n" + title)
        for name, row in results.items():
            point = row[key]
            m = point["summary"]
            print(name, f"TP={m['tp']} FP={m['fp']}",
                  " ".join(f"{k}={pct(m[k])}" for k in
                           ("precision", "recall", "fpr", "f1", "average_precision")))
            print("  Recall |", " | ".join(f"{k} {pct(v['recall'])}"
                  for k,v in point["per_label"].items() if "recall" in v))
    print("\nRapor", REPORT)
    print("Test kümesi değerlendirilmedi. Aktif model değiştirilmedi.")


def main(mode):
    require(Path("main.py").is_file() and (DATA / "index.json").is_file(),
            "bccc-v2 verisinin bulunduğu proje kökünde çalıştır.")
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from src.data.dataset import Dataset
    from src.anomaly.model import Config
    torch.set_num_threads(1)
    ds = Dataset(DATA)
    require(ds.id == DATA_ID and ds.normal == "Benign" and len(ds.schema.names) == 18,
            "bccc-v2 kimliği veya şema farklı.")
    for sh in ds.index["shards"]:
        if sh["role"] in ("train", "calibration", "validation"):
            require((DATA / sh["file"]).is_file(), "Eksik veri parçası " + sh["file"])
    print("bccc-v2", ds.id[:12], "| PyTorch", torch.__version__)
    for w in WIDTHS:
        require(getattr(Config(**config(w)), "protocol_weight_power", 0) == 0,
                "Protokol ağırlıklandırması açık.")
        path = folder(w)
        if w == 4 or path.exists():
            verify(ds, path, w)
            print(path.name, config(w)["hidden"], "hazır")
        else:
            print(path.name, config(w)["hidden"], "eğitilecek")
    if REPORT.exists():
        report = read(REPORT)
        require(report["dataset_id"] == ds.id and report["base_config"] == BASE_CFG,
                "Farklı deney raporu bulundu.")
        for w in WIDTHS:
            path = folder(w)
            require(report["models"][path.name]["bundle_sha256"] == digest(path / "bundle.json"),
                    "Kayıtlı rapordaki model değişmiş.")
        show(report["models"])
        return
    if mode == "durum":
        print("Kontrol tamam. Sonraki adım egit.")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    results = {}
    for w in WIDTHS:
        model, val = experiment(ds, w)
        name = folder(w).name
        print(name, "| Q99 ve %1 FPR karşılaştırılıyor.", flush=True)
        results[name] = measure(ds, w, model, val)
    with TemporaryDirectory(dir=ROOT) as tmp:
        pending = Path(tmp) / REPORT.name
        write(pending, dict(dataset_id=ds.id, base_config=BASE_CFG,
                            split="validation", models=results))
        require(not REPORT.exists(), "Rapor zaten oluşturuldu.")
        pending.rename(REPORT)
    show(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["durum", "egit"])
    try:
        main(parser.parse_args().mode)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        sys.exit(f"DUR | {exc}")
