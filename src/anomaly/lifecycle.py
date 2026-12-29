import csv
import platform
import re
import time
from pathlib import Path

import numpy as np
import torch

from .. import __version__
from ..common.contracts import utcnow
from ..common.io import digest, read, save
from ..data.dataset import Dataset
from .metrics import by_label, metrics, ratio
from .model import Config, DAEDetector, load_bundle, transform


def version_path(root: Path, version: str):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", version) or version.endswith("."):
        raise ValueError("Geçersiz sürüm")
    return root / version


def protocol_training_weights(raw, names, power):
    if power == 0:
        return None, {}
    if "num_arp_frame" not in names or "num_dhcp_frame" not in names:
        raise ValueError("Protocol weighting requires ARP and DHCP features")
    arp = (raw[:, names.index("num_arp_frame")] > 0).astype(np.int64)
    dhcp = (raw[:, names.index("num_dhcp_frame")] > 0).astype(np.int64)
    groups = arp + 2 * dhcp
    counts = np.bincount(groups, minlength=4)
    weights = counts[groups].astype(np.float64) ** (-power)
    weights /= weights.mean()
    metadata = {
        name: {"count": int(counts[i]), "weight": float(weights[groups == i][0])}
        for i, name in enumerate(("Neither", "ARP", "DHCP", "Both"))
        if counts[i] > 0
    }
    return torch.from_numpy(weights.astype(np.float32)), metadata


def train(data: Dataset, config: Path, root: Path, version: str):
    path = version_path(root, version)
    if path.exists():
        raise FileExistsError(f"Sürüm zaten var: {version}")
    cfg = Config(**read(config))
    if cfg.schema_version != data.schema.version:
        raise ValueError("Yapılandırma ve veri şemaları farklı")
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = DAEDetector(len(data.schema.names), cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    rng = np.random.default_rng(cfg.seed)
    # Only verified training rows enter either the scaler or the background.
    raw = np.concatenate([x for x, _, _ in data.batches("train")])
    x = transform(raw, cfg.log1p)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    profile = dict(
        schema_version=data.schema.version,
        mean=mean.tolist(),
        scale=scale.tolist(),
        raw_quantiles_05_50_95=np.quantile(raw, [0.05, 0.5, 0.95], axis=0).tolist(),
        background_raw=raw[rng.choice(len(raw), min(len(raw), 64), replace=False)].tolist(),
        n=len(x),
        dataset_id=data.id,
    )

    def normalize(values):
        z = ((values - mean) / scale).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("Ölçekleme başarısız")
        return z

    sample_weights, weighting_metadata = protocol_training_weights(
        raw, data.schema.names, cfg.protocol_weight_power
    )
    if weighting_metadata:
        profile["protocol_weighting"] = weighting_metadata
    tensor = torch.from_numpy(normalize(x))
    del raw, x
    history = []
    for epoch in range(cfg.epochs):
        total = 0.0
        for idx in torch.randperm(len(tensor)).split(cfg.batch_size):
            batch = tensor[idx]
            opt.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            if sample_weights is None:
                loss = nn_loss(reconstructed, batch)
                reported_mse = loss
            else:
                row_mse = (reconstructed - batch).square().mean(dim=1)
                loss = (row_mse * sample_weights[idx]).mean()
                reported_mse = row_mse.mean()
            if not torch.isfinite(loss):
                raise ValueError("Eğitim kaybı sonlu değil")
            loss.backward()
            opt.step()
            total += reported_mse.item() * len(idx)
        history.append((epoch + 1, total / len(tensor)))
    model.eval()
    scores = np.concatenate(
        [
            model.score(normalize(transform(a, cfg.log1p)))
            for a, _, _ in data.batches("calibration")
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Kalibrasyon puanı geçersiz")
    tau = float(np.quantile(scores, cfg.threshold_quantile))
    calibration = dict(
        threshold=tau,
        quantile=cfg.threshold_quantile,
        n=len(scores),
        mean_mse=float(scores.mean()),
        fpr=float((scores > tau).mean()),
        quantiles={
            str(q): float(np.quantile(scores, q)) for q in (0.95, 0.975, 0.99, 0.995, 0.999)
        },
    )
    path.mkdir(parents=True)
    save(path / "config.json", cfg.model_dump())
    save(path / "profile.json", profile)
    save(path / "calibration.json", calibration)
    save(path / "dataset.json", {k: v for k, v in data.index.items() if k != "shards"})
    with (path / "loss.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse"])
        writer.writerows(history)
    np.savez(path / "weights.npz", **{k: v.numpy() for k, v in model.state_dict().items()})
    sources = Path(__file__).resolve().parents[1]
    save(
        path / "bundle.json",
        dict(
            version=version,
            created=utcnow().isoformat(),
            model="DeepAutoencoder",
            names=data.schema.names,
            dataset_id=data.id,
            synthetic=data.index["plan"].get("synthetic", False),
            software=dict(
                project=__version__,
                torch=str(torch.__version__),
                numpy=np.__version__,
                python=platform.python_version(),
            ),
            code_sha256={
                p.relative_to(sources).as_posix(): digest(p)
                for p in sorted(sources.rglob("*.py"))
            },
            checksums={p.name: digest(p) for p in path.iterdir()},
        ),
    )
    return load_bundle(path)


nn_loss = torch.nn.MSELoss()


def evaluate(data: Dataset, path: Path, part: str):
    if part not in ("validation", "test"):
        raise ValueError("Değerlendirme kümesi seçin")
    b = load_bundle(path)
    if data.id != b.dataset_id or data.schema != b.schema:
        raise ValueError("Veri sürümü model ile eşleşmiyor")
    output = path / f"{part}.json"
    if output.exists():
        raise FileExistsError(output)
    all_scores = []
    all_labels = []
    by_source = {}
    duration = 0
    for x, labels, source in data.batches(part):
        start = time.perf_counter()
        scores = b.score(x)
        duration += time.perf_counter() - start
        all_scores.append(scores)
        all_labels.append(labels)
        by_source.setdefault(source, []).append(len(all_scores) - 1)
    if not all_scores:
        raise ValueError(f"{part} verisi yok")
    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    per_file = {}
    for source, ids in by_source.items():
        y = np.concatenate([all_labels[i] for i in ids]) != data.normal
        per_file[source] = metrics(y, np.concatenate([all_scores[i] for i in ids]), b.threshold)
    report = dict(
        version=b.version,
        dataset_id=data.id,
        split=part,
        threshold=b.threshold,
        synthetic=data.index["plan"].get("synthetic", False),
        created=utcnow().isoformat(),
        summary=metrics(labels != data.normal, scores, b.threshold),
        per_label=by_label(labels, scores > b.threshold, data.normal),
        per_file=per_file,
        mean_batch_inference_us_per_row=1e6 * duration / len(labels),
        end_to_end_delay_ms=None,
        bundle_sha256=digest(path / "bundle.json"),
    )
    if part == "validation":
        choices = read(path / "calibration.json")["quantiles"]
        y = labels != data.normal
        report["threshold_sweep"] = {}
        for q, tau in choices.items():
            pred = scores > tau
            tp = int((y & pred).sum())
            fp = int((~y & pred).sum())
            report["threshold_sweep"][q] = dict(
                threshold=tau,
                recall=ratio(tp, int(y.sum())),
                fpr=ratio(fp, int((~y).sum())),
                precision=ratio(tp, tp + fp),
                f1=ratio(2 * tp, int(y.sum()) + tp + fp),
            )
    save(output, report)
    return report


def compare(paths):
    reports = [read(p / "validation.json") for p in paths]
    for path, report in zip(paths, reports, strict=True):
        if (
            report["bundle_sha256"] != digest(path / "bundle.json")
            or report["version"] != path.name
            or report["split"] != "validation"
        ):
            raise ValueError("Doğrulama raporu paket ile uyumsuz")
    if len({r["dataset_id"] for r in reports}) != 1:
        raise ValueError("Karşılaştırma için aynı veri ayrımı gerekli")
    return {r["version"]: r["summary"] for r in reports}
