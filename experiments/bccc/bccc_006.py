"""BCCC-006: 4 ve 8 boyutlu Deep Autoencoder için tekrarlı deney. Proje kökünde durum / egit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

DATA = Path("data/processed/bccc-v2")
BASE = Path("runs/bccc-002")
PREVIOUS = Path("runs/bccc-005-study/bccc-005-z8")
ROOT = Path("runs/bccc-006-study")
REPORT = ROOT / "comparison.json"
DATA_ID = "80a1c52e0d040266c94a51398dff293510a1343186b0d20d5e615fff2da83bc5"
WIDTHS = (4, 8)
SEEDS = (42, 43, 44)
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


def folder(width, seed):
    if seed == 42:
        return BASE if width == 4 else PREVIOUS
    return ROOT / f"bccc-006-s{seed}-z{width}"


def config(width, seed):
    return dict(BASE_CFG, seed=seed, hidden=[32, 16, width])


def verify(ds, path, width, seed):
    from src.anomaly.model import load_bundle
    cfg = read(path / "config.json")
    require(cfg.pop("protocol_weight_power", 0) == 0 and cfg == config(width, seed),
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


def experiment(ds, width, seed):
    from src.anomaly.lifecycle import train, evaluate
    path = folder(width, seed)
    if not path.exists():
        require(seed != 42, "Referans model bulunamadı.")
        print(f"{path.name} | 50 epoch başlıyor. Eğitim sırasında çıktı gelmeyebilir.", flush=True)
        # Sadece tamamlanan deney klasörünü kalıcı konumuna taşı.
        with TemporaryDirectory(dir=ROOT) as tmp:
            work = Path(tmp)
            cfg = work / "input.json"
            write(cfg, config(width, seed))
            train(ds, cfg, work, path.name)
            print(f"{path.name} | Doğrulama başladı.", flush=True)
            evaluate(ds, work / path.name, "validation")
            verify(ds, work / path.name, width, seed)
            require(not path.exists(), "Aynı sürüm başka işlemde oluşturuldu.")
            (work / path.name).rename(path)
    return verify(ds, path, width, seed)


def budget_threshold(scores, normal):
    values = np.sort(scores[normal])
    require(len(values) > 0, "Normal doğrulama örneği bulunamadı.")
    # Karar kuralı score > threshold. Eşit puanlarda bütçe aşılmaz.
    return values[-1 - len(values) // 100]


def measure(ds, width, seed, model, val):
    from src.anomaly.metrics import metrics, by_label
    ys, ss, sources = [], [], {}
    for x, labels, source in ds.batches("validation"):
        sources.setdefault(str(source), []).append(len(ys))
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
    by_source = {}
    for source, indices in sources.items():
        y = np.concatenate([ys[k] for k in indices])
        score = np.concatenate([ss[k] for k in indices])
        by_source[source] = by_label(y, score > t, ds.normal)
    return dict(seed=seed, hidden=config(width, seed)["hidden"], bundle_sha256=val["bundle_sha256"],
                calibration_q99=dict(threshold=float(model.threshold), summary=original,
                                     per_label=by_label(labels, scores > model.threshold, ds.normal)),
                validation_fpr_1pct=dict(threshold=float(t), summary=at_one, per_source=by_source,
                                         per_label=by_label(labels, scores > t, ds.normal)))


POINT = "validation_fpr_1pct"
Q99 = "calibration_q99"


def compare(results):
    """Aynı başlangıç numarasındaki farklar. 42 ilk keşif, 43 ve 44 ek tekrarlar."""
    rows = []
    for seed in SEEDS:
        pair = {}
        for w in WIDTHS:
            r = results[folder(w, seed).name]
            a, q = r[POINT], r[Q99]["summary"]
            m = a["summary"]
            arp_files = [v for v in a["per_source"].values() if "ARP Spoof" in v]
            require(len(arp_files) == 1 and "Benign" in arp_files[0],
                    "ARP Spoof oturumu doğrulanamadı.")
            pair[str(w)] = dict(recall=m["recall"], f1=m["f1"], fpr=m["fpr"],
                                ap=m["average_precision"], q99_fpr=q["fpr"],
                                q99_recall=q["recall"], q99_f1=q["f1"],
                                arp_spoof=a["per_label"]["ARP Spoof"]["recall"],
                                arp_session_fpr=arp_files[0]["Benign"]["fpr"])
        delta = {k: pair["8"][k] - pair["4"][k] for k in pair["4"]}
        rows.append(dict(seed=seed, metrics=pair, delta_z8_minus_z4=delta))

    def summary(items):
        out = {}
        for k in rows[0]["delta_z8_minus_z4"]:
            d = [r["delta_z8_minus_z4"][k] for r in items]
            out[k] = dict(mean_delta=sum(d)/len(d), positive=sum(x > 0 for x in d),
                          n=len(d), minimum=min(d), maximum=max(d))
        return out
    return dict(pairs=rows, new_seeds=summary(rows[1:]), all_seeds=summary(rows))


def show(report):
    print("\nDoğrulama | İlk dört metrik için FPR sınırı %1. AP tüm eşikleri kapsar.")
    print("seed   z    recall     F1       FPR    ARP Spoof     AP     Q99-recall  Q99-FPR")
    for row in report["comparison"]["pairs"]:
        for w, m in row["metrics"].items():
            print(f"{row['seed']:4}   {w}  {m['recall']:8.3%} {m['f1']:8.3%} "
                  f"{m['fpr']:8.4%} {m['arp_spoof']:9.3%} {m['ap']:9.3%} "
                  f"{m['q99_recall']:10.3%} {m['q99_fpr']:9.3%}")
        print("  ARP Spoof oturumunda normal trafik FPR |", " | ".join(
            f"z{w} {m['arp_session_fpr']:.3%}" for w,m in row["metrics"].items()))
    print("\nSadece ek tekrarlar (43, 44) | z8 eksi z4, yüzde puan")
    for k in ("recall", "arp_spoof", "f1", "ap", "q99_recall", "q99_fpr"):
        x = report["comparison"]["new_seeds"][k]
        print(f"{k:12} ort. {100*x['mean_delta']:+.3f} | "
              f"aralık [{100*x['minimum']:+.3f}, {100*x['maximum']:+.3f}]")
    print("Rapor", REPORT)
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
    jobs = [(w, s) for s in SEEDS for w in WIDTHS]
    for w, s in jobs:
        require(getattr(Config(**config(w, s)), "protocol_weight_power", 0) == 0,
                "Protokol ağırlıklandırması açık.")
        path = folder(w, s)
        if path.exists():
            verify(ds, path, w, s)
            print(path.name, "hazır")
        else:
            require(s != 42, f"Önceki deney bulunamadı | {path}")
            print(path.name, "eğitilecek")
    if REPORT.exists():
        report = read(REPORT)
        require(report["dataset_id"] == ds.id and report["base_config"] == BASE_CFG,
                "Farklı deney raporu bulundu.")
        for w, s in jobs:
            path = folder(w, s)
            require(report["models"][path.name]["bundle_sha256"] == digest(path / "bundle.json"),
                    "Kayıtlı rapordaki model değişmiş.")
        require(compare(report["models"]) == report["comparison"], "Tutarsız rapor.")
        show(report)
        return
    if mode == "durum":
        print("Kontrol tamam. Sonraki adım egit.")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    results = {}
    for w, s in jobs:
        model, val = experiment(ds, w, s)
        name = folder(w, s).name
        print(name, "| Q99 ve %1 FPR hesaplanıyor.", flush=True)
        results[name] = measure(ds, w, s, model, val)
    report = dict(dataset_id=ds.id, base_config=BASE_CFG, split="validation",
                  seeds=SEEDS, models=results, comparison=compare(results))
    with TemporaryDirectory(dir=ROOT) as tmp:
        pending = Path(tmp) / REPORT.name
        write(pending, report)
        require(not REPORT.exists(), "Rapor zaten oluşturuldu.")
        pending.rename(REPORT)
    show(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["durum", "egit"])
    try:
        main(parser.parse_args().mode)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        sys.exit(f"DUR | {exc}")
