"""Arka plan kümesi ve normal referans aralıkları. Model sürümüne bağlıdır.

Paylaşılan model paketi gizlilik için bu kayıtları içermez. Referans, eğitim kayıtlarından bir kez
üretilip runs/ altında yerel olarak saklanır ve Git'e eklenmez.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.io import digest, read


@dataclass(frozen=True)
class Reference:
    model_version: str
    profile_id: str
    background_raw: np.ndarray
    low: np.ndarray
    median: np.ndarray
    high: np.ndarray
    quantiles: tuple[float, float]
    source: str
    seed: int
    constant: np.ndarray  # eğitimde hiç değişmeyen öznitelikler

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez(f, **{k: np.asarray(v) for k, v in vars(self).items()})


def load(path: Path, bundle):
    with np.load(path, allow_pickle=False) as f:
        r = Reference(
            str(f["model_version"]), str(f["profile_id"]), f["background_raw"], f["low"], f["median"],
            f["high"], tuple(float(q) for q in f["quantiles"]), str(f["source"]), int(f["seed"]), f["constant"],
        )
    if (r.model_version, r.profile_id) != (bundle.version, bundle.profile_id):
        raise ValueError("Referans başka bir modele ait")
    return r


def from_package(bundle, path: Path):
    """Tam eğitim paketindeki en çok 64 kayıt ve %5-%95 aralığı."""
    if digest(path / "profile.json") != bundle.profile_id:
        raise ValueError("Referans profili modele ait değil")
    p = read(path / "profile.json")
    if "background_raw" not in p:
        raise ValueError("Paylaşılan pakette arka plan kaydı yok. Referansı eğitim verisinden üretin")
    low, median, high = np.asarray(p["raw_quantiles_05_50_95"])
    return Reference(
        bundle.version, bundle.profile_id, np.asarray(p["background_raw"]), low, median, high,
        (0.05, 0.95), "model_package", -1, bundle.scale == 1.0,
    )


def from_training(bundle, raw, size=100, seed=42, quantiles=(0.01, 0.99)):
    """SDD 3.4.2-3.4.3: 100 normal eğitim kaydı ve %1-%99 aralığı."""
    pick = np.random.default_rng(seed).choice(len(raw), min(size, len(raw)), replace=False)
    low, median, high = np.quantile(raw, [quantiles[0], 0.5, quantiles[1]], axis=0)
    return Reference(
        bundle.version, bundle.profile_id, raw[pick], low, median, high, quantiles, "training_set", seed,
        raw.min(axis=0) == raw.max(axis=0),
    )
