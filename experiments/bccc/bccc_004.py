"""bccc-004 | Yerel, çevrim dışı özellik deneyi. Proje kökünden çalıştırın.
incele: 002 ile aynı satırları doğrular, eğitimde değişen sütunları seçer.
egit: incele sonrasında ayrı bir araştırma modeli eğitir, sonuçları özetler.
Test, kaynak kodu, Git ve model kayıt defteri üzerinde işlem yapmaz.
"""
from pathlib import Path, PurePosixPath
from collections import defaultdict
import argparse, csv, hashlib, io, json, sys, tempfile, zipfile
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

DATA = Path("data/processed/bccc-v2")
ZIP = Path("data/raw/BCCC_CSVs.zip")
BASE = Path("runs/bccc-002")
ROOT = Path("runs/bccc-004-study")
CACHE = ROOT / "aligned"
OUT = ROOT / "model"
ROLES = ("train", "calibration", "validation")
EXTRA = ["median_frame_len", "reverse_byte_share", "inter_arrival_cv", "burst_ratio",
         "arp_mean_opcode", "dhcp_mean_options_count"]
DIRECTION = ["sum_frames_src_dst", "sum_frames_dst_src"]
BLOCK = 25000

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p, obj):
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def collect(ds, split):
    require(split in ROLES, "Beklenmeyen veri rolü")
    groups = defaultdict(list)
    for x, y, key in ds.batches(split):
        groups[key].append((x,y))
    for key in list(groups):
        pieces = groups.pop(key)
        yield key, np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])

def extras(d):
    arr = np.full((len(d),len(EXTRA)), np.nan)
    for i, col in enumerate(EXTRA):
        if col in d:
            v = d[col].to_numpy(float)
            arr[:,i] = np.where(np.isfinite(v) & (v>=0), v, np.nan)
    if all(k in d for k in DIRECTION):
        a,b = [d[k].to_numpy(float) for k in DIRECTION]
        total = d["sum_frame_len"].to_numpy(float)
        # Only take an absent direction as zero if the byte totals agree.
        a,b = np.where(a==-100,0,a),np.where(b==-100,0,b)
        ok = (a>=0)&(b>=0)&(total>0)&(a+b==total)
        np.divide(b,total,out=arr[:,1],where=ok)
    arr[arr[:,3]>1,3] = np.nan
    for i,c in [(4,"num_arp_frame"),(5,"num_dhcp_frame")]:
        arr[d[c].to_numpy()==0,i] = 0.
    return arr

def extract(z, key, names, raw_n, x, labels, median_rate):
    matches=[p for p in z.namelist() if not p.startswith("__MACOSX/") and
             PurePosixPath(p).name==PurePosixPath(key).name]
    require(len(matches)==1, f"ZIP üyesi belirsiz: {key}")
    result = []
    at = seen = 0
    with z.open(matches[0]) as f:
        rows = csv.reader(io.TextIOWrapper(f,encoding="utf-8-sig",errors="surrogateescape",newline=""),strict=True)
        cols=[s.strip() for s in next(rows)]
        require(len(cols)==len(set(cols)), "Yinelenen sütun")
        requested = list(names)+[c for c in EXTRA+DIRECTION if c in cols and c!="reverse_byte_share"]
        idx = [cols.index(c) for c in requested]
        li=cols.index("label")
        # Stop at exactly the previously projected prefix, never read past it for new samples.
        while seen < raw_n:
            block=[]; labs=[]
            for j in range(min(BLOCK,raw_n-seen)):
                row = next(rows,None)
                require(row is not None and len(row)==len(cols), f"Satır yapısı farklı: {key}, {seen+j+1}")
                block.append([row[k] for k in idx])
                labs.append(row[li].strip())
            seen += len(block)
            d=pd.DataFrame(block,columns=requested).apply(pd.to_numeric,errors="coerce").astype(float)
            for col in ("arp_request_count","arp_reply_count","arp_gratuitous_count"):
                d.loc[(d.num_arp_frame==0)&(d[col]==-100),col]=0
            d.loc[(d.num_frame==1)&(d.std_frame_len==-100),"std_frame_len"]=0
            d.loc[(d.time_delta==0)&(d.sum_frame_len_div_time==-100),"sum_frame_len_div_time"]=median_rate
            ok = d.time_delta.to_numpy()>=0
            a=d[list(names)].to_numpy()[ok]
            end=at+len(a)
            require(end<=len(x) and np.array_equal(labels[at:end],np.asarray(labs)[ok]),
                    f"Etiket veya sıra uyuşmuyor: {key} / {seen}")
            # v2 did one extra CSV float round trip.
            require(np.allclose(a,x[at:end],rtol=1e-10,atol=1e-12),
                    f"18 özellik aynı sırada doğrulanamadı: {key} / {seen}")
            result.append(extras(d)[ok])
            at=end
            if seen%100000==0: print(" ",seen,"/",raw_n,flush=True)
    require(at==len(x), f"Satır sayısı uyuşmuyor: {key}")
    return np.concatenate(result)

def fit(data):
    selected=[]; info={}
    for i,col in enumerate(EXTRA):
        v=data[:,i]
        good=v[np.isfinite(v)]
        med=float(np.median(good)) if len(good) else None
        n=int(np.sum(good!=med)) if len(good) else 0
        # Exploratory training-only support criteria. Structural zeros are known.
        use=bool(len(good)>=0.95*len(v) and n>=100 and np.log1p(good).std()>1e-10)
        info[col]=dict(valid=int(len(good)),missing=int(len(v)-len(good)),
                       different_from_median=n,median=med,selected=use)
        if use: selected.append(i)
    return selected,info

def fill(extra,plan):
    ids=plan["indices"]
    a=extra[:,ids]
    meds=np.array([plan["features"][EXTRA[i]]["median"] for i in ids])
    return np.where(np.isfinite(a),a,meds)

def collisions(a,y):
    a=np.array(a,order="C",copy=True)
    a[a==0]=0.
    keys=a.view(np.dtype((np.void,a.itemsize*a.shape[1]))).reshape(-1)
    vals, ids=np.unique(keys,return_inverse=True)
    ids=ids.reshape(-1)
    pos=np.bincount(ids[y],minlength=len(vals))
    neg=np.bincount(ids[~y],minlength=len(vals))
    return dict(shared_attack=int(pos[neg>0].sum()),total_attack=int(y.sum()),
                min_fp_fn=int(np.minimum(pos,neg).sum()))

def display(plan):
    print("Seçim için eğitimdeki geçerli değerler ve medyandan farklı kayıtlar")
    for c,r in plan["features"].items():
        print(c, r["valid"], r["different_from_median"], "EKLE" if r["selected"] else "ELE")
    print("Girdi boyutu:",18+len(plan["indices"]))
    for e in plan["files"]:
        if e["role"]=="validation":
            print(e["name"],"eski / yeni =",e["before"],"/",e["after"])
    print("Rapor:",CACHE / "audit.json")

def previous(ds):
    p=load(CACHE/"audit.json")
    require(p["dataset_id"]==ds.id and p["script"]==digest(Path(__file__)) and
            p["reference"]==digest(BASE/"bundle.json"), "Deney kimliği değişti. Eski çıktılar korundu.")
    return p

def inspect(ds,b):
    if CACHE.exists():
        display(previous(ds))
        return
    rate=load(Path("data/raw/bccc-v2-clean/preprocessing.json"))["rate_imputation_median"]
    require(np.isfinite(rate) and rate>0,"Medyan geçersiz")
    plan=dict(dataset_id=ds.id,script=digest(Path(__file__)),reference=digest(BASE/"bundle.json"),
              rate=rate,files=[],names=list(ds.schema.names))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, zipfile.ZipFile(ZIP) as z:
        work=Path(tmp)
        for role in ROLES:
            for key,x,labels in collect(ds,role):
                print(role,key,"n =",len(x),flush=True)
                raw_n=ds.index["stats"][key]["rows"]
                a=extract(z,key,ds.schema.names,raw_n,x,labels,rate)
                record=dict(role=role,name=key,n=len(x),raw_n=raw_n,
                            missing={c:int(np.sum(~np.isfinite(a[:,i]))) for i,c in enumerate(EXTRA)})
                if role=="train":
                    require("indices" not in plan,"Bu deney bir eğitim oturumu bekliyor")
                    plan["indices"],plan["features"]=fit(a)
                    plan["names"] += [EXTRA[i] for i in plan["indices"]]
                v=fill(a,plan)
                if role=="validation":
                    y=labels!=ds.normal
                    old=b.normalize(x)
                    record["before"]=collisions(old,y)
                    # The first 18 dimensions are kept exactly equal to 002 here.
                    extra_z=((np.log1p(v)-center)/scale).astype(np.float32)
                    require(np.isfinite(extra_z).all(),"Ek özellikler sonlu değil")
                    record["after"]=collisions(np.column_stack((old,extra_z)),y)
                if role=="train":
                    center,scale=np.log1p(v).mean(0),np.log1p(v).std(0)
                    scale[scale<1e-10]=1
                fname=f"extra-{len(plan['files'])}.npy"
                np.save(work/fname,v,allow_pickle=False)
                record.update(file=fname,sha256=digest(work/fname))
                plan["files"].append(record)
        save(work/"audit.json",plan)
        work.rename(CACHE)
    display(plan)

def joined(ds,plan,role):
    for key,x,labels in collect(ds,role):
        record=next(r for r in plan["files"] if r["name"]==key and r["role"]==role)
        p=CACHE/record["file"]
        require(digest(p)==record["sha256"],"Ek veri değişmiş")
        yield np.column_stack((x,np.load(p,allow_pickle=False))),labels,key

def report(labels,normal,scores,cal_tau):
    from src.anomaly.metrics import metrics,by_label
    y=labels!=normal
    require(np.isfinite(scores).all(),"Sonlu olmayan puan")
    ns=np.sort(scores[~y])
    def at(t):
        return dict(threshold=float(t),summary=metrics(y,scores,t),labels=by_label(labels,scores>t,normal))
    return dict(calibration_q99=at(cal_tau),validation_fpr_1pct=at(ns[-(len(ns)//100)-1]))

def summary(r):
    for version,results in r["models"].items():
        for name,values in results.items():
            print(version,name,json.dumps({k:values["summary"][k] for k in
                ["tp","fp","precision","recall","fpr","f1","average_precision"]}))
            print("  Recall:",{k:round(v["recall"],5) for k,v in values["labels"].items() if "recall" in v})
    print("Rapor:",OUT/"validation.json")

def train(ds,b):
    import torch
    from src.anomaly.model import DAEDetector
    plan=previous(ds)
    require(plan["indices"],"Değişken ve yeterli kapsama sahip aday yok. Eğitim yapılmadı.")
    if OUT.exists():
        r=load(OUT/"validation.json")
        require(r["audit_sha256"]==digest(CACHE/"audit.json"),"Başka deney sürümü")
        summary(r)
        return
    cfg=load(BASE/"config.json")
    require(cfg["log1p"] and cfg.get("protocol_weight_power",0)==0 and cfg["threshold_quantile"]==0.99,
            "002 ayarları farklı")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=DAEDetector(len(plan["names"]),tuple(cfg["hidden"]))
    opt=torch.optim.Adam(net.parameters(),lr=cfg["learning_rate"])
    x=np.log1p(next(joined(ds,plan,"train"))[0])
    mean=x.mean(0); scale=x.std(0)
    scale[scale<1e-10]=1
    require(np.allclose(mean[:18],b.mean) and np.allclose(scale[:18],b.scale),
            "Ölçekleyici ilk 18 sütunda 002 ile uyuşmuyor")
    mean[:18]=b.mean; scale[:18]=b.scale
    t=torch.from_numpy(((x-mean)/scale).astype(np.float32))
    del x
    history=[]
    for epoch in range(cfg["epochs"]):
        total=0.
        for ix in torch.randperm(len(t)).split(cfg["batch_size"]):
            batch=t[ix]
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(net(batch),batch)
            require(torch.isfinite(loss).item(),"Geçersiz kayıp")
            loss.backward()
            opt.step()
            total+=loss.item()*len(ix)
        history.append(total/len(t))
        print(f"Epoch {epoch+1}/{cfg['epochs']} MSE {history[-1]:.7f}",flush=True)
    del t
    net.eval()
    def score(a):
        return np.concatenate([net.score(((np.log1p(part)-mean)/scale).astype(np.float32))
                               for part in np.array_split(a,max(1,(len(a)+BLOCK-1)//BLOCK))])
    cal=np.concatenate([score(a) for a,_,_ in joined(ds,plan,"calibration")])
    require(np.isfinite(cal).all(),"Kalibrasyon puanları geçersiz")
    tau=float(np.quantile(cal,cfg["threshold_quantile"]))
    ys=[]; old=[]; new=[]
    for a,y,_ in joined(ds,plan,"validation"):
        ys.append(y); new.append(score(a))
        old.append(np.concatenate([b.score(a[i:i+BLOCK,:18]) for i in range(0,len(y),BLOCK)]))
    labels=np.concatenate(ys)
    r=dict(audit_sha256=digest(CACHE/"audit.json"),dataset_id=ds.id,split="validation",models={
        "bccc-002":report(labels,ds.normal,np.concatenate(old),b.threshold),
        "bccc-004-study":report(labels,ds.normal,np.concatenate(new),tau)})
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work=Path(tmp)
        save(work/"validation.json",r)
        save(work/"experiment.json",dict(schema="bccc-004-study.v1",names=plan["names"],
             reference_config=cfg,mean=mean.tolist(),scale=scale.tolist(),threshold=tau,
             train_mse=history,torch=str(torch.__version__),numpy=np.__version__,
             model_code=digest(Path("src/anomaly/model.py")),script=plan["script"]))
        np.savez(work/"weights.npz",**{k:v.detach().numpy() for k,v in net.state_dict().items()})
        work.rename(OUT)
    summary(r)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=["incele","egit"],nargs="?",default="incele")
    args=parser.parse_args()
    require(Path("src/anomaly/model.py").is_file(),"Proje kökünden çalıştır.")
    sys.path.insert(0,str(Path.cwd()))
    from src.data.dataset import Dataset
    from src.anomaly.model import load_bundle
    ds=Dataset(DATA)
    b=load_bundle(BASE)
    require(b.dataset_id==ds.id=="80a1c52e0d040266c94a51398dff293510a1343186b0d20d5e615fff2da83bc5"
            and b.schema==ds.schema and b.log1p,"bccc-002 ve bccc-v2 kontrolü başarısız")
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.step=="incele":
        inspect(ds,b)
    else:
        require((CACHE/"audit.json").is_file(),"Önce incele adımını çalıştır.")
        train(ds,b)

if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,RuntimeError,zipfile.BadZipFile,csv.Error) as e:
        raise SystemExit(f"DUR | {e}")
