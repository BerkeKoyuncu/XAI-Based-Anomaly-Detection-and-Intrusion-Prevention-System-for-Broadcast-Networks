"""Anomali puanı s(x) için katkı yöntemleri ve yedekleme sırası (SDD Çizelge 3.3).

Bütün yöntemler ölçeklenmiş girdideki ortalama karesel yeniden oluşturma hatasını açıklar.
Hesap çift duyarlıkla yapılır. Karar yine ModelBundle.score sonucuna aittir.
"""

import copy
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

DEEP, GRADIENT, INTEGRATED, RESIDUAL = (
    "shap_deep",
    "shap_gradient",
    "integrated_gradients",
    "reconstruction_error",
)
# İzin verilen göreli toplamsallık sapması. GradientExplainer örneklemeye dayandığı için
# sınırı daha geniştir; diğerleri sayısal hassasiyet düzeyinde tutar.
TOLERANCE = {DEEP: 1e-3, GRADIENT: 5e-2, INTEGRATED: 1e-2, RESIDUAL: 1e-6}


class XaiSquare(nn.Module):
    """Ayrı katman olmalı: SHAP, katman dışındaki x*x işlemini görmez ve toplam tutmaz."""

    def forward(self, x):
        return x * x


class ScoreModule(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = copy.deepcopy(network).double().eval()
        self.square = XaiSquare()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        x = x.double()  # GradientExplainer örnekleri tek duyarlıklı üretir
        return self.square(self.network(x) - x).mean(dim=1, keepdim=True)


@dataclass(frozen=True)
class Attribution:
    method: str
    phi: np.ndarray  # (n, d)
    base: float  # katkıların ölçüldüğü taban puan
    gap: np.ndarray  # (n,) |toplam(phi) - (s(x) - taban)|
    ok: np.ndarray  # (n,) sapma sınır içinde mi


class Attributor:
    def __init__(self, bundle, background, seed=42, gradient_samples=2000, steps=300):
        """background: (B, d) ölçeklenmiş, doğrulanmış normal kayıtlar."""
        self.module = ScoreModule(bundle.detector.network)
        self.background = self._tensor(background)
        self.seed, self.gradient_samples, self.steps = seed, gradient_samples, steps
        self.base = float(self.score(background).mean())
        self._cache = {}

    @staticmethod
    def _tensor(z):
        return torch.as_tensor(np.atleast_2d(np.asarray(z, dtype=np.float64)))

    def score(self, z):
        with torch.no_grad():
            return self.module(self._tensor(z)).numpy().ravel()

    def _shap(self, kind):
        import shap
        from shap.explainers._deep import deep_pytorch

        deep_pytorch.op_handler["XaiSquare"] = deep_pytorch.nonlinear_1d
        if kind not in self._cache:
            self._cache[kind] = getattr(shap, kind)(self.module, self.background)
        return self._cache[kind]

    def _raw(self, method, x):
        if method == DEEP:
            return self._shap("DeepExplainer").shap_values(x, check_additivity=False), self.base
        if method == GRADIENT:
            values = self._shap("GradientExplainer").shap_values(
                x, nsamples=self.gradient_samples, rseed=self.seed
            )
            return values, self.base
        if method == INTEGRATED:
            from captum.attr import IntegratedGradients

            ref = self.background.quantile(0.5, dim=0, keepdim=True)
            values = IntegratedGradients(self.module).attribute(
                x, baselines=ref.expand_as(x), n_steps=self.steps, internal_batch_size=4096
            )
            return values.detach().numpy(), float(self.score(ref)[0])
        if method == RESIDUAL:
            with torch.no_grad():
                e = (self.module.network(x) - x).square()
                e0 = (self.module.network(self.background) - self.background).square().mean(0)
            return ((e - e0) / x.shape[1]).numpy(), self.base
        raise ValueError(f"Bilinmeyen yöntem: {method}")

    def run(self, method, z):
        x = self._tensor(z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values, base = self._raw(method, x)
        phi = np.asarray(values, dtype=np.float64).reshape(x.shape)
        target = self.score(z) - base
        gap = np.abs(phi.sum(axis=1) - target)
        ok = np.isfinite(phi).all(axis=1) & (
            gap <= TOLERANCE[method] * np.maximum(1.0, np.abs(target))
        )
        return Attribution(method, phi, base, gap, ok)
