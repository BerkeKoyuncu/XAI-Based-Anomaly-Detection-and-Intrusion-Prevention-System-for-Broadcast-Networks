"""BCCC-004 ön incelemesi. Proje kökünden .venv Python'u ile çalıştırın.
Yerel dosyalara yazmaz. Sadece bccc-002 ve bccc-v2'nin validation satırlarını
kullanır. İsteğe bağlı ZIP incelemesi train/calibration/validation başlıklarıyla sınırlı.
"""
import sys
sys.dont_write_bytecode = True
import csv
import io
import zipfile
from pathlib import Path, PurePosixPath
from collections import defaultdict
import numpy as np

def row_keys(x):
    """Tam eşitlik için satırları bit biçiminde karşılaştır. +0 ve -0 eşittir."""
    a = np.array(x, order="C", copy=True)
    if a.ndim != 2 or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("Geçersiz özellik matrisi")
    a[a == 0] = 0.0
    return a.view(np.dtype((np.void, a.shape[1] * a.itemsize))).reshape(-1)

def overlap(x, attack):
    keys = row_keys(x)
    unique, codes = np.unique(keys, return_inverse=True)
    codes = codes.reshape(-1)
    a = np.bincount(codes[attack], minlength=len(unique))
    b = np.bincount(codes[~attack], minlength=len(unique))
    shared = (a > 0) & (b > 0)
    return (b[codes] > 0) & attack, int(b[shared].sum()), int(np.minimum(a,b).sum())

def ratio(n,d):
    return f"{int(n):,}/{int(d):,} ({n/d:.2%})" if d else "N/A"

def headers(ds):
    archive = Path("data/raw/BCCC_CSVs.zip")
    if not archive.is_file():
        print("ZIP bulunamadı. Ek sütun kontrolü atlandı.")
        return
    wanted = [PurePosixPath(e["path"]).name for e in ds.index["plan"]["files"]
              if e["role"] in ("train","calibration","validation")]
    if not wanted:
        print("Kaynak dosya listesi yok. Başlık kontrolü atlandı.")
        return
    common = None
    with zipfile.ZipFile(archive) as z:
        for base in wanted:
            found = [n for n in z.namelist() if PurePosixPath(n).name == base
                     and not n.startswith("__MACOSX/")]
            if len(found) != 1:
                print("Kaynak adı tekil eşleşmedi:", base)
                return
            with z.open(found[0]) as raw:
                line = raw.readline(2**20)
                reader = csv.reader(io.StringIO(line.decode("utf-8-sig")), strict=True)
                columns = {c.strip() for c in next(reader)}
            common = columns if common is None else common & columns
    candidates = sorted(k for k in common - set(ds.schema.names)
                        if any(t in k.lower() for t in ("arp","dhcp","arrival","concentration",
                        "imbalance","entropy","delta","broadcast","interval","burst","diversity"))
                        and not any(t in k.lower() for t in ("mac","transaction_id","addr","label")))
    print("\nOrtak aday sütunlar (yalnızca başlık kontrolü):", ", ".join(candidates) or "yok")
    print("Zaman sütunları (sıralama için):", sorted(k for k in common
          if "timestamp" in k.lower() or "start_time" in k.lower() or "end_time" in k.lower()))

def audit(ds, model):
    if ds.id != model.dataset_id or ds.schema != model.schema or len(ds.schema.names) != 18:
        raise ValueError("Model ve veri kimliği veya şema uyuşmuyor")
    data = defaultdict(list)
    benign_scores = []
    for x, labels, source in ds.batches("validation"):
        scores = model.score(x)
        benign_scores.append(scores[labels == ds.normal])
        data[source].append((x,labels,scores))
    normal = np.concatenate(benign_scores)
    if not len(normal):
        raise ValueError("Normal doğrulama kaydı yok")
    k = len(normal) - len(normal)//100 - 1
    tau = np.partition(normal,k)[k]
    print("Model:", model.version, " | Veri:", ds.id[:12])
    print("Keşif eşiği (validation) =", float(tau), " | Genel FPR =", ratio((normal > tau).sum(),len(normal)))
    for src, chunks in sorted(data.items()):
        x, labels, scores = [np.concatenate(col) for col in zip(*chunks)]
        y = labels != ds.normal
        if y.sum() == 0 or (~y).sum() == 0:
            print(src, "tek etiket grubu. Karşılaştırma atlandı.")
            continue
        print("\n",src,flush=True)
        flagged = scores > tau
        raw_hits, _, _ = overlap(x,y)
        hits, shared_normal, errors = overlap(model.normalize(x),y)
        print("Aynı oturumdaki normal kayıtla birebir eşleşen saldırı kayıtları")
        print("  Temiz 18 özellik:",ratio(raw_hits.sum(),y.sum()))
        print("  Modele giren 18 özellik:",ratio(hits.sum(),y.sum()))
        print("  Ortak vektörlerde normal kayıt sayısı:", shared_normal)
        print("  Bu girdilerle en az toplam hata (FP+FN):",errors)
        print("  Oturum FPR:",ratio((flagged & ~y).sum(),(~y).sum()))
        for label in sorted(set(labels[y])):
            mask = labels == label
            print(label, "Recall:",ratio((mask & flagged).sum(),mask.sum()))
            missed = mask & ~flagged
            print("  Kaçırılanlardan normalle eşleşen:", ratio((missed & hits).sum(),missed.sum()))
            for prefix,col in [("ARP","num_arp_frame"),("DHCP","num_dhcp_frame")]:
                if not label.upper().startswith(prefix):
                    continue
                present = x[:,ds.schema.names.index(col)] > 0
                for name, condition in (("var", present), ("yok", ~present)):
                    pos = mask & condition
                    neg = ~y & condition
                    print(" ",prefix,name,"| Recall",ratio((flagged & pos).sum(),pos.sum()),
                          "| FPR",ratio((flagged & neg).sum(),neg.sum()),
                          "| normalle eşleşen saldırı",ratio((hits & pos).sum(),pos.sum()))
    try:
        headers(ds)
    except (OSError,UnicodeError,zipfile.BadZipFile,csv.Error,StopIteration,KeyError) as e:
        print("Başlık kontrolü tamamlanamadı:",e)
    print("\nİnceleme bitti. Test kümesi değerlendirilmedi.")

def main():
    if not Path("src/anomaly/model.py").is_file():
        raise SystemExit("Önce proje kök dizinine geç.")
    sys.path.insert(0,str(Path.cwd()))
    from src.data.dataset import Dataset
    from src.anomaly.model import load_bundle
    audit(Dataset(Path("data/processed/bccc-v2")),load_bundle(Path("runs/bccc-002")))

if __name__ == "__main__":
    main()
