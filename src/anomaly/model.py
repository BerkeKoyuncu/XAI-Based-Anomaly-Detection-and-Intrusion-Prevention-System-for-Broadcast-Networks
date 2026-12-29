import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from torch import nn

from ..common.contracts import Contract, IAnomalyDetector
from ..common.io import digest, read
from ..common.schema import Schema, resolve


class Config(Contract):
    schema_version: str
    seed: int = Field(ge=0)
    hidden: tuple[int, ...]
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    log1p: bool
    threshold_quantile: float = Field(gt=0, lt=1)
    protocol_weight_power: float = Field(default=0.0, ge=0.0, le=1.0)


def transform(x, log1p):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("invalid_features")
    return np.log1p(x) if log1p else x


class DAEDetector(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        if not hidden or min(hidden) < 1 or hidden[-1] >= dim:
            raise ValueError("Geçersiz gizli katmanlar")
        widths = [dim, *hidden, *reversed(hidden[:-1]), dim]
        layers = []
        for i, (left, right) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            layers.append(nn.Linear(left, right))
            if i < len(widths) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    @torch.inference_mode()
    def reconstruct(self, x):
        return self(torch.as_tensor(x, dtype=torch.float32)).numpy()

    def score(self, x):
        errors = np.square(x - self.reconstruct(x))
        return errors.mean(axis=-1)


@dataclass(frozen=True)
class ModelBundle:
    version: str
    schema: Schema
    detector: IAnomalyDetector
    mean: np.ndarray
    scale: np.ndarray
    threshold: float
    log1p: bool
    dataset_id: str
    profile_id: str

    def normalize(self, x):
        z = ((transform(x, self.log1p) - self.mean) / self.scale).astype("float32")
        if z.shape[-1] != len(self.schema.names) or not np.isfinite(z).all():
            raise ValueError("invalid_model_input")
        return z

    def score(self, x):
        scores = self.detector.score(self.normalize(x))
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("invalid_score")
        return scores


def load_bundle(path: Path):
    info = read(path / "bundle.json")
    if info["version"] != path.name:
        raise ValueError("Sürüm adı uyuşmuyor")
    for name in ("weights.npz", "profile.json", "calibration.json", "config.json"):
        if digest(path / name) != info["checksums"][name]:
            raise ValueError(f"Paket değişmiş: {name}")
    cfg = Config(**read(path / "config.json"))
    schema = resolve(cfg.schema_version)
    d = len(schema.names)
    profile = read(path / "profile.json")
    if tuple(info["names"]) != schema.names or profile["schema_version"] != schema.version:
        raise ValueError("Şema uyuşmuyor")
    model = DAEDetector(d, cfg.hidden)
    with np.load(path / "weights.npz", allow_pickle=False) as archive:
        state = {key: torch.from_numpy(archive[key]) for key in archive.files}
        if not all(torch.isfinite(x).all() for x in state.values()):
            raise ValueError("Geçersiz ağırlık")
        model.load_state_dict(state, strict=True)
    threshold = read(path / "calibration.json")["threshold"]
    mean, scale = np.asarray(profile["mean"]), np.asarray(profile["scale"])
    if (
        not math.isfinite(threshold)
        or threshold < 0
        or mean.shape != (d,)
        or scale.shape != (d,)
        or not np.isfinite([mean, scale]).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Geçersiz model parametreleri")
    return ModelBundle(
        info["version"],
        schema,
        model.eval(),
        mean,
        scale,
        threshold,
        cfg.log1p,
        info["dataset_id"],
        info["checksums"]["profile.json"],
    )
