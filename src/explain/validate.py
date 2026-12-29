"""Açıklamaların doğrulanması (SDD 3.4.4). Model ve eşik seçimi yapmaz, test kümesini açmaz.

python -m src.explain.validate MODEL_KLASORU --csv BCCC_CSV_KLASORU
python -m src.explain.validate MODEL_KLASORU --data data/processed/bccc-v2
"""

import argparse
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from ..anomaly.model import load_bundle
from ..anomaly.service import DetectionService
from ..common.contracts import FeatureWindow, utcnow
from ..common.io import save
from .labels import label as tr
from .methods import DEEP, GRADIENT, INTEGRATED, RESIDUAL, Attributor
from .reference import from_training
from .service import ExplanationService
from .sources import EXTRA, check_report, check_scaler, from_csv, from_dataset
from .text import summary

SELECTORS = ("shap", "reconstruction_error", "deviation")


def interval(values, rng, rounds=2000):
    """Kayıt düzeyinde yeniden örneklemeyle ortalamanın %95 güven aralığı."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    means = values[rng.integers(0, len(values), (rounds, len(values)))].mean(axis=1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def score_all(bundle, x, chunk=50_000):
    return np.concatenate([bundle.score(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def shares(phi):
    """Önce her kaydın kendi içindeki pay, sonra kayıtların ortalaması.

    Ham katkıların ortalaması alınırsa puanı çok büyük birkaç kayıt bütün payı belirler.
    """
    a = np.abs(phi)
    return (a / np.maximum(a.sum(axis=1, keepdims=True), 1e-30)).mean(axis=0)


def importance(phi, names):
    share, a = shares(phi), np.abs(phi)
    first = np.bincount(a.argmax(axis=1), minlength=len(names)) / len(phi)
    weighted = a.mean(axis=0) / a.mean(axis=0).sum()
    return [
        dict(feature=names[j], share=float(share[j]), first=float(first[j]),
             magnitude_weighted_share=float(weighted[j]), mean_phi=float(phi[:, j].mean()))
        for j in np.argsort(-share)
    ]


GROUPS = {
    "süre ve trafik hacmi": ("time_delta", "num_frame", "sum_frame_len", "sum_frame_len_div_time"),
    "çerçeve uzunluğu": ("mean_frame_len", "max_frame_len", "min_frame_len", "std_frame_len"),
    "ARP": ("num_arp_frame", "arp_request_count", "arp_reply_count", "arp_gratuitous_count"),
    "diğer protokoller": ("num_dhcp_frame", "num_stp_frame", "num_cdp_frame", "num_llc_frame",
                          "num_loop_frame", "l2_protocol_diversity"),
}


def group_test(attributor, replacer, z, phi, tau, names, rng):
    """Birbiriyle ilişkili öznitelikleri birlikte değiştir. SHAP payı ilişkili sayaçlara bölünebilir."""
    if not all(n in names for g in GROUPS.values() for n in g):
        return None
    cols = [np.array([names.index(n) for n in g]) for g in GROUPS.values()]
    center = np.median(attributor.background.numpy(), axis=0)
    by_shap = np.stack([phi[:, c].sum(axis=1) for c in cols], axis=1).argmax(axis=1)
    by_dev = np.stack([np.abs(z[:, c] - center[c]).max(axis=1) for c in cols], axis=1).argmax(axis=1)
    ok = np.stack([
        [replacer.scores(x, c[None], "nearest")[0] <= tau for c in cols] for x in z
    ]).astype(float)
    i = np.arange(len(z))
    shap, dev, rand = ok[i, by_shap], ok[i, by_dev], ok.mean(axis=1)
    return dict(
        shap=float(shap.mean()), deviation=float(dev.mean()), random=float(rand.mean()),
        shap_minus_random_ci95=interval(shap - rand, rng), shap_minus_deviation_ci95=interval(shap - dev, rng),
        chosen={g: float((by_shap == j).mean()) for j, g in enumerate(GROUPS)},
    )


class Replacer:
    """Seçilen öznitelikleri normal değerle değiştirir.

    nearest: kalan öznitelikleri en çok benzeyen normal eğitim kaydından alınır. Seçilen
             öznitelikler birlikte aynı gerçek kayıttan geldiği için ilişkileri korunur.
    median : her öznitelik arka planın medyanına çekilir (ilk dönemdeki yöntem).
    """

    def __init__(self, attributor, pool):
        self.a, self.pool = attributor, pool
        self.median = np.median(attributor.background.numpy(), axis=0)

    def scores(self, x, choices, mode):
        """x: (d,), choices: (m, k). m seçimin her biri için yeni puan."""
        m = len(choices)
        z = np.repeat(x[None], m, axis=0)
        rows = np.arange(m)[:, None]
        if mode == "median":
            z[rows, choices] = self.median[choices]
        else:
            d2 = np.square(self.pool - x)  # (P, d)
            total = d2.sum(axis=1)
            for i, c in enumerate(choices):
                z[i, c] = self.pool[np.argmin(total - d2[:, c].sum(axis=1)), c]
        return self.a.score(z)


def faithfulness(attributor, replacer, z, phi, residual, tau, ks, draws, rng):
    d = z.shape[1]
    before = attributor.score(z)
    center = np.median(attributor.background.numpy(), axis=0)
    ranking = {
        "shap": np.argsort(-phi, axis=1, kind="stable"),
        "reconstruction_error": np.argsort(-residual, axis=1, kind="stable"),
        "deviation": np.argsort(-np.abs(z - center), axis=1, kind="stable"),
    }
    out = {}
    for mode in ("nearest", "median"):
        for k in ks:
            flips = {s: np.zeros(len(z)) for s in (*SELECTORS, "random")}
            drops = {s: np.zeros(len(z)) for s in (*SELECTORS, "random")}
            for i in range(len(z)):
                chosen = np.stack([ranking[s][i, :k] for s in SELECTORS])
                rand = np.argsort(rng.random((draws, d)), axis=1)[:, :k]
                after = replacer.scores(z[i], np.concatenate([chosen, rand]), mode)
                drop = (before[i] - after) / before[i]
                for j, s in enumerate(SELECTORS):
                    flips[s][i], drops[s][i] = after[j] <= tau, drop[j]
                flips["random"][i] = (after[len(SELECTORS):] <= tau).mean()
                drops["random"][i] = np.median(drop[len(SELECTORS):])
            row = {}
            for s in flips:
                row[s] = dict(
                    below_threshold=float(flips[s].mean()),
                    below_threshold_ci95=interval(flips[s], rng),
                    median_relative_drop=float(np.median(drops[s])),
                )
                if s != "shap":
                    diff = flips["shap"] - flips[s]
                    row[s].update(shap_minus_this=float(diff.mean()), shap_minus_this_ci95=interval(diff, rng))
            out[f"{mode}_k{k}"] = row
    return out


def stability(bundle, raw_train, z, base_phi, repeats, size, k, seed):
    """Başka arka plan örnekleriyle en etkili k öznitelik ne ölçüde aynı kalıyor?"""
    top = [set(r) for r in np.argsort(-np.abs(base_phi), axis=1, kind="stable")[:, :k]]
    overlap, first = [], []
    for r in range(repeats):
        rng = np.random.default_rng(seed + 1000 + r)
        bg = bundle.normalize(raw_train[rng.choice(len(raw_train), min(size, len(raw_train)), replace=False)])
        phi = Attributor(bundle, bg).run(DEEP, z).phi
        order = np.argsort(-np.abs(phi), axis=1, kind="stable")
        overlap.append([len(top[i] & set(order[i, :k])) / k for i in range(len(z))])
        first.append(order[:, 0] == np.argmax(np.abs(base_phi), axis=1))
    return dict(
        repeats=repeats, records=len(z), k=k,
        mean_top_k_overlap=float(np.mean(overlap)),
        lowest_repeat_overlap=float(np.mean(overlap, axis=1).min()),
        same_first_feature=float(np.mean(first)),
    )


def as_window(names, schema_version, raw, source):
    t0 = utcnow()
    return FeatureWindow(
        window_id=uuid4(), session_id=uuid4(), source_id=source, start=t0,
        end=t0 + timedelta(seconds=1), schema_version=schema_version, names=names,
        values=tuple(float(v) for v in raw), quality="valid",
    )


def timing(service, detector, rows, sources):
    """Gerçek alarm kayıtlarında uçtan uca açıklama süresi. İlk çağrı ayrı bildirilir."""
    ms, status = [], {}
    for raw, source in zip(rows, sources, strict=True):
        w = as_window(service.bundle.schema.names, service.bundle.schema.version, raw, source)
        e = service.explain(w, detector.evaluate(w))
        ms.append(e.compute_ms)
        key = e.method or e.error
        status[key] = status.get(key, 0) + 1
    rest = np.asarray(ms[1:] or ms)
    return dict(
        n=len(ms), first_ms=ms[0], mean_ms=float(rest.mean()),
        median_ms=float(np.median(rest)), p95_ms=float(np.quantile(rest, 0.95)),
        max_ms=float(rest.max()), over_budget=int((np.asarray(ms) > service.budget_s * 1000).sum()),
        methods=status,
    )


def analyse(lab, x, scores, source, files, ctx, *, max_records, draws, ks, repeats, seed):
    """Tek etiketin alarmları: katkı payları, değiştirme deneyi, kararlılık ve tipik örnek."""
    bundle, attributor, rng = ctx["bundle"], ctx["service"].attributor, ctx["rng"]
    names = bundle.schema.names
    hit = np.flatnonzero(scores > bundle.threshold)
    entry = dict(n=len(x), flagged=len(hit), flagged_rate=len(hit) / len(x))
    # Alarm verilsin verilmesin rastgele kayıtlar (ilk dönem çizelgesindeki kapsam).
    some = rng.choice(len(x), min(1000, len(x)), replace=False)
    entry["importance_all_records"] = importance(attributor.run(DEEP, bundle.normalize(x[some])).phi, names)
    if not len(hit):
        return entry, None
    z_all = bundle.normalize(x[hit])
    # Aynı girdinin kopyaları örneklemi olduğundan büyük gösterir, bir kez sayılır.
    unique = np.unique(z_all, axis=0, return_index=True)[1]
    pick = np.sort(rng.permutation(unique)[:max_records])
    z = z_all[pick].astype(np.float64)
    a = attributor.run(DEEP, z)
    entry.update(
        unique_flagged=len(unique), explained=len(pick),
        additivity=dict(ok=float(a.ok.mean()), max_gap=float(a.gap.max())),
        importance=importance(a.phi, names),
    )
    if len(pick) >= 10:
        entry["faithfulness"] = faithfulness(
            attributor, ctx["replacer"], z, a.phi, attributor.run(RESIDUAL, z).phi, bundle.threshold, ks, draws, rng)
        entry["groups"] = group_test(attributor, ctx["replacer"], z, a.phi, bundle.threshold, names, rng)
        entry["stability"] = stability(bundle, ctx["train"], z[:100], a.phi[:100], repeats, 100, 3, seed)
    else:
        entry["note"] = "Farklı alarm girdisi 10'dan az, doğrulama deneyi yapılmadı."
    s = scores[hit][pick]
    i = hit[pick[int(np.argmin(np.abs(s - np.median(s))))]]
    w = as_window(names, bundle.schema.version, x[i], files[source[i]])
    e = ctx["service"].explain(w, DetectionService(bundle).evaluate(w))
    return entry, dict(source=files[source[i]], label=lab, summary=summary(e), explanation=e.model_dump(mode="json"))


def validate(model_path, material, out, *, max_records=300, draws=100, ks=(1, 3, 5), pool_size=5000,
             repeats=10, seed=42, log=print):
    if out.exists():
        raise FileExistsError(f"{out} zaten var. Önceki sonuçlar korunuyor. --out ile başka klasör verin")
    rng = np.random.default_rng(seed)
    bundle = load_bundle(model_path)
    if callable(material):
        material = material(bundle)
    train, val = material.train, material.validation
    check_scaler(bundle, train)
    log(f"Model {bundle.version} | eşik {bundle.threshold:.4f} | {len(train)} normal eğitim kaydı modelle uyumlu")
    if not len(val.x):
        raise ValueError("Doğrulama verisi yok")
    scores = score_all(bundle, val.x)
    parity = check_report(model_path, bundle.threshold, val.labels, scores, material.normal)
    log(f"{len(val.x)} doğrulama kaydı | model raporuyla karşılaştırma: {parity['status']}")
    ref = from_training(bundle, train, seed=seed)
    service = ExplanationService(bundle, ref, seed=seed)
    candidates = train[rng.choice(len(train), min(pool_size, len(train)), replace=False)]
    # Eşiği aşan normal kayıtlar "normal değer" kaynağı olamaz.
    candidates = candidates[bundle.score(candidates) <= bundle.threshold]
    pool = np.unique(bundle.normalize(candidates), axis=0).astype(np.float64)
    ctx = dict(bundle=bundle, service=service, train=train, rng=rng, replacer=Replacer(service.attributor, pool))
    names = bundle.schema.names
    report = dict(
        model_version=bundle.version, dataset_id=bundle.dataset_id, created=utcnow().isoformat(),
        synthetic=material.synthetic, origin=material.origin, split="validation",
        threshold=bundle.threshold, parity=parity, seed=seed, draws=draws,
        background=len(ref.background_raw), quantiles=list(ref.quantiles),
        constant_in_training=[n for n, c in zip(names, ref.constant, strict=True) if c],
        one_unit_effect={
            n: float(np.log(2) / s) if bundle.log1p else float(1 / s)
            for n, s, u, c in zip(names, bundle.scale, bundle.schema.units, ref.constant, strict=True)
            if u == "count" and not c
        },
        base_score=service.attributor.base,
        background_above_threshold=int((bundle.score(ref.background_raw) > bundle.threshold).sum()),
        labels={}, extra_labels={},
    )
    examples = {}
    options = dict(max_records=max_records, draws=draws, ks=ks, repeats=repeats, seed=seed)

    def run(target, lab, rec, s, mask):
        log(f"{lab}: {int(mask.sum())} kayıt, {int((s[mask] > bundle.threshold).sum())} alarm")
        entry, example = analyse(lab, rec.x[mask], s[mask], rec.source[mask], rec.files, ctx, **options)
        report[target][lab] = entry
        if example:
            examples[lab] = example

    for lab in [material.normal, *sorted(set(val.labels) - {material.normal})]:
        run("labels", str(lab), val, scores, val.labels == lab)
    for rec in material.extra.values():
        s = score_all(bundle, rec.x)
        for lab in sorted(set(rec.labels) - {material.normal}):
            run("extra_labels", str(lab), rec, s, rec.labels == lab)
    hits = np.flatnonzero(scores > bundle.threshold)
    if len(hits):
        pick = rng.permutation(hits)[:500]
        fresh = ExplanationService(bundle, ref, seed=seed)
        report["timing"] = timing(fresh, DetectionService(bundle), val.x[pick], [val.files[j] for j in val.source[pick]])
        z = bundle.normalize(val.x[pick[:50]]).astype(np.float64)
        base = service.attributor.run(DEEP, z).phi
        report["methods"] = {}
        for m in (GRADIENT, INTEGRATED, RESIDUAL):
            r = service.attributor.run(m, z)
            same = np.mean([
                len(set(np.argsort(-np.abs(p))[:3]) & set(np.argsort(-np.abs(q))[:3])) / 3
                for p, q in zip(base, r.phi, strict=True)
            ])
            report["methods"][m] = dict(additivity_ok=float(r.ok.mean()), top3_overlap_with_deep=float(same))
    out.mkdir(parents=True)
    ref.save(out / "reference.npz")
    save(out / "xai.json", report)
    save(out / "examples.json", examples)
    (out / "rapor.md").write_text(markdown(report, examples), encoding="utf-8")
    log(f"Rapor: {out / 'rapor.md'}")
    return report


def pct(v):
    return "–" if v is None else f"%{100 * v:.1f}".replace(".", ",")


def ci(v):
    return "–" if v is None else f"{100 * v[0]:.0f} ile {100 * v[1]:.0f}"


def rows_of(report):
    yield from report["labels"].items()
    for lab, e in report["extra_labels"].items():
        yield f"{lab} (ek)", e


def top3(items):
    return ", ".join(f"{tr(t['feature'])[0]} ({pct(t['share'])}; {pct(t['first'])})" for t in items[:3]) or "–"


def markdown(r, examples):
    p = r["parity"]
    o = [f"# Açıklanabilirlik doğrulaması: {r['model_version']}", ""]
    if r["synthetic"]:
        o += ["**Yapay veri. Bu sayılar BCCC sonucu değildir, raporda kullanılmaz.**", ""]
    o += [f"Doğrulama kümesi, eşik {r['threshold']:.4f}, arka plan {r['background']} normal kayıt. "
          f"Model raporuyla karşılaştırma: {p['status']}"
          + (f" (TP {p['tp']}, FP {p['fp']}, TN {p['tn']}, FN {p['fn']})." if "tp" in p else "."), ""]
    o += [f"Arka planın ortalama puanı {r['base_score']:.4f}; eşiği aşan arka plan kaydı {r['background_above_threshold']}.", ""]
    if r["extra_labels"]:
        o += ["\"(ek)\" türler modelin doğrulama kümesinde yoktur ve yalnızca keşif amacıyla incelenmiştir.", ""]
    o += ["## Alarmlar ve öne çıkan öznitelikler", "",
          "Parantez içinde önce kayıt başına ortalama katkı payı, sonra özniteliğin ilk sırada olduğu kayıtların oranı.", "",
          "| Etiket | Kayıt | Alarm | Oran | Farklı girdi | Alarmlarda en etkili üç öznitelik |",
          "| --- | ---: | ---: | ---: | ---: | --- |"]
    for lab, e in rows_of(r):
        o.append(f"| {lab} | {e['n']} | {e['flagged']} | {pct(e['flagged_rate'])} | {e.get('unique_flagged', 0)} | {top3(e.get('importance', []))} |")
    o += ["", "Alarm verilsin verilmesin rastgele kayıtlarda:", "",
          "| Etiket | En etkili üç öznitelik |", "| --- | --- |"]
    o += [f"| {lab} | {top3(e['importance_all_records'])} |" for lab, e in rows_of(r)]
    o += ["", "## Seçilen üç öznitelik normal değere çekilince eşiğin altına inen kayıtlar", ""]
    for mode, title in (("nearest", "En yakın normal kayıttan değer alma (ana ölçüm)"),
                        ("median", "Medyana çekme (ilk dönemdeki yöntem)")):
        o += [f"### {title}", "",
              "| Etiket | n | SHAP | Hata payı en büyük 3 | Normalden en çok sapan 3 | Rastgele 3 | SHAP − rastgele, %95 GA (puan) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for lab, e in rows_of(r):
            if f := e.get("faithfulness", {}).get(f"{mode}_k3"):
                o.append(f"| {lab} | {e['explained']} | " + " | ".join(
                    pct(f[s]["below_threshold"]) for s in (*SELECTORS, "random"))
                    + f" | {ci(f['random']['shap_minus_this_ci95'])} |")
        o.append("")
    o += [f"Rastgele seçim her kayıt için {r['draws']} kez yapılır. Güven aralığı kayıtları bağımsız sayar; "
          "aynı oturumdaki kayıtlar benzer olduğundan gerçek belirsizlik daha büyük olabilir.", "",
          "### Seçilen öznitelik sayısının etkisi (en yakın normal kayıt)", "",
          "| Etiket | SHAP 1 / 3 / 5 | En çok sapan 1 / 3 / 5 | Rastgele 1 / 3 / 5 |", "| --- | ---: | ---: | ---: |"]
    for lab, e in rows_of(r):
        if f := e.get("faithfulness"):
            cells = [" / ".join(pct(f[f"nearest_k{k}"][m]["below_threshold"]) for k in (1, 3, 5) if f"nearest_k{k}" in f)
                     for m in ("shap", "deviation", "random")]
            o.append(f"| {lab} | " + " | ".join(cells) + " |")
    o += ["", "## Öznitelik grubunu birlikte değiştirme", "",
          "En etkili grup, en yakın normal kayıttaki değerlerle birlikte değiştirilir. Keşif amaçlıdır.", "",
          "| Etiket | SHAP grubu | En çok sapan grup | Rastgele grup | SHAP − rastgele, %95 GA | SHAP − sapma, %95 GA | SHAP'in en sık seçtiği grup |",
          "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for lab, e in rows_of(r):
        if g := e.get("groups"):
            best = max(g["chosen"], key=g["chosen"].get)
            o.append(f"| {lab} | {pct(g['shap'])} | {pct(g['deviation'])} | {pct(g['random'])} | {ci(g['shap_minus_random_ci95'])} "
                     f"| {ci(g['shap_minus_deviation_ci95'])} | {best} ({pct(g['chosen'][best])}) |")
    o += ["", "## Kararlılık", "",
          "| Etiket | n | İlk 3 özniteliğin ortalama örtüşmesi | En düşük tekrar | İlk sıradaki öznitelik aynı |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for lab, e in rows_of(r):
        if s := e.get("stability"):
            o.append(f"| {lab} | {s['records']} | {pct(s['mean_top_k_overlap'])} | {pct(s['lowest_repeat_overlap'])} | {pct(s['same_first_feature'])} |")
    if t := r.get("timing"):
        o += ["", "## Süre", "",
              f"{t['n']} alarm kaydı: ortalama {t['mean_ms']:.1f} ms, 95. yüzdelik {t['p95_ms']:.1f} ms, "
              f"en uzun {t['max_ms']:.1f} ms. İlk çağrı {t['first_ms']:.1f} ms (ortalamaya dâhil değil). "
              f"2 saniyeyi aşan: {t['over_budget']}. Kullanılan yöntemler: {t['methods']}."]
        o += ["", "## Yedek yöntemler (en çok 50 alarm)", "", "| Yöntem | Toplam denetimini geçen | İlk 3 örtüşmesi |", "| --- | ---: | ---: |"]
        o += [f"| {m} | {pct(v['additivity_ok'])} | {pct(v['top3_overlap_with_deep'])} |" for m, v in r["methods"].items()]
    o += ["", "## Ölçeklemenin etkisi", "",
          "Bir sayacın 0'dan 1'e çıkması, ölçeklenmiş girdiyi aşağıdaki kadar standart sapma kaydırır. "
          "Değer büyükse tek bir çerçeve bile puanı ve SHAP payını belirleyebilir.", "",
          "| Öznitelik | Kayma (standart sapma) |", "| --- | ---: |"]
    o += [f"| {tr(k)[0]} | {v:.1f} |".replace(".", ",") for k, v in sorted(r["one_unit_effect"].items(), key=lambda t: -t[1])]
    o += ["", "Eğitimde hiç değişmeyen: " + (", ".join(tr(n)[0] for n in r["constant_in_training"]) or "yok") + ".",
          "", "## Etiket başına tipik alarm", ""]
    o += [f"- **{lab}:** {e['summary']}" for lab, e in examples.items()]
    return "\n".join(o) + "\n"


def main():
    p = argparse.ArgumentParser(description="Açıklamaları doğrula")
    p.add_argument("model", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", type=Path, help="Benign, ARP_Spoof gibi klasörleri içeren dizin")
    g.add_argument("--data", type=Path, help="Hazır bccc-v2 klasörü")
    p.add_argument("--extra", action="store_true", help="CAM, CDP, STP, Switch, VLAN, Impersonation da incelensin")
    p.add_argument("--out", type=Path)
    p.add_argument("--max-records", type=int, default=300)
    p.add_argument("--draws", type=int, default=100)
    a = p.parse_args()
    if a.extra and not a.csv:
        p.error("--extra yalnızca --csv ile kullanılır")

    def material(bundle):
        return from_csv(a.csv, EXTRA if a.extra else ()) if a.csv else from_dataset(a.data, bundle)

    try:
        validate(a.model, material, a.out or Path("runs/xai") / a.model.name, max_records=a.max_records, draws=a.draws)
    except (ValueError, KeyError, OSError) as e:
        raise SystemExit(f"Hata: {e}") from e


if __name__ == "__main__":
    main()
