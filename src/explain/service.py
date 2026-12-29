"""Tek kayıt açıklaması ve alarmı bekletmeyen açıklama kuyruğu (SDD 3.4.3-3.4.4)."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from importlib.metadata import version as package_version
from time import perf_counter
from typing import Literal
from uuid import UUID

import numpy as np
from pydantic import AwareDatetime, Field

from ..common.contracts import Contract, DetectionResult, FeatureWindow, utcnow, uuid7
from .methods import DEEP, GRADIENT, INTEGRATED, RESIDUAL, Attributor

ORDER = (DEEP, GRADIENT, INTEGRATED, RESIDUAL)


class FeatureContribution(Contract):
    name: str
    value: float
    phi: float
    low: float
    median: float
    high: float
    position: Literal["above", "below", "within"]
    deviation: float  # eğitim ortalamasından uzaklık, standart sapma cinsinden
    imputed: bool = False  # ölçülmemiş, hazırlıkta tamamlanmış değer
    constant_in_training: bool = False


class Explanation(Contract):
    explanation_id: UUID = Field(default_factory=uuid7)
    created_at: AwareDatetime = Field(default_factory=utcnow)
    analysis_id: UUID
    window_id: UUID
    model_version: str | None
    schema_version: str
    status: Literal["produced", "failed", "timed_out"]
    error: str | None = None
    method: str | None = None
    library: str | None = None
    score: float | None = None
    threshold: float | None = None
    base: float | None = None
    additivity_gap: float | None = None
    features: tuple[FeatureContribution, ...] = ()
    rest: float | None = None  # listede olmayan özniteliklerin toplam katkısı
    reference: str | None = None
    background_size: int | None = None
    background_seed: int | None = None
    attempts: tuple[str, ...] = ()
    queue_ms: float = 0.0
    compute_ms: float = 0.0


def imputed_mask(names, values):
    """Hazırlık kuralı: süresi sıfır olan akışta hız ölçülemez, eğitim medyanı yazılır."""
    mask = np.zeros(len(names), dtype=bool)
    if "time_delta" in names and "sum_frame_len_div_time" in names:
        if values[names.index("time_delta")] == 0:
            mask[names.index("sum_frame_len_div_time")] = True
    return mask


class ExplanationService:
    def __init__(self, bundle, reference, k=10, budget_s=2.0, order=ORDER, seed=42):
        if (reference.model_version, reference.profile_id) != (bundle.version, bundle.profile_id):
            raise ValueError("Referans başka bir model sürümüne ait")
        self.bundle, self.reference = bundle, reference
        self.k, self.budget_s, self.order = k, budget_s, order
        self.attributor = Attributor(bundle, bundle.normalize(reference.background_raw), seed)
        # Kütüphane yüklemesi ve ilk hesap saniyeler sürebilir; ilk alarmın süresinden düşmemeli.
        self._attempt(bundle.normalize(reference.background_raw[:1]))
        self._pool = ThreadPoolExecutor(1)

    def _attempt(self, z):
        tried = []
        for method in self.order:
            try:
                a = self.attributor.run(method, z)
            except Exception as e:  # yedek yönteme geç
                tried.append(f"{method}:{type(e).__name__}")
                continue
            if a.ok[0]:
                tried.append(f"{method}:ok")
                return a, tried
            tried.append(f"{method}:additivity")
        return None, tried

    def explain(self, window: FeatureWindow, result: DetectionResult, queue_ms=0.0):
        start = perf_counter()
        b, ref = self.bundle, self.reference

        def record(status, **fields):
            return Explanation(
                analysis_id=result.analysis_id, window_id=window.window_id,
                model_version=result.model_version, schema_version=window.schema_version,
                status=status, score=result.anomaly_score, threshold=result.threshold,
                queue_ms=queue_ms, compute_ms=(perf_counter() - start) * 1000, **fields,
            )

        if result.status != "anomalous":
            return record("failed", error="not_anomalous")
        if result.window_id != window.window_id:
            return record("failed", error="window_mismatch")
        if result.model_version != b.version:
            return record("failed", error="model_version_mismatch")
        try:
            window.check(b.schema)
            raw = np.asarray(window.values, dtype=np.float64)
            z = b.normalize(raw[None])
        except ValueError as e:
            return record("failed", error=str(e))
        future = self._pool.submit(self._attempt, z)
        try:
            a, tried = future.result(timeout=self.budget_s)
        except FutureTimeout:
            # Python iş parçacığı zorla durdurulamaz. Sonucu bekleme, sonraki istek için yenisini aç.
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = ThreadPoolExecutor(1)
            return record("timed_out", error="time_budget_exceeded")
        if a is None:
            return record("failed", error="no_valid_method", attempts=tuple(tried))
        phi = a.phi[0]
        missing = imputed_mask(b.schema.names, raw)
        top = np.argsort(-np.abs(phi), kind="stable")[: self.k]
        features = tuple(
            FeatureContribution(
                name=b.schema.names[j], value=float(raw[j]), phi=float(phi[j]),
                low=float(ref.low[j]), median=float(ref.median[j]), high=float(ref.high[j]),
                deviation=float(z[0, j]),
                position="above" if raw[j] > ref.high[j] else "below" if raw[j] < ref.low[j] else "within",
                imputed=bool(missing[j]), constant_in_training=bool(ref.constant[j]),
            )
            for j in top
        )
        package = "captum" if a.method == INTEGRATED else "torch" if a.method == RESIDUAL else "shap"
        return record(
            "produced", method=a.method, library=f"{package} {package_version(package)}",
            base=a.base, additivity_gap=float(a.gap[0]), features=features,
            rest=float(phi.sum() - phi[top].sum()),
            reference=ref.source, background_size=len(ref.background_raw),
            background_seed=ref.seed, attempts=tuple(tried),
        )


class ExplanationQueue:
    """Sınırlı kuyruk. Doluysa istek reddedilir, alarm yolu beklemez."""

    def __init__(self, service, on_result, maxsize=64):
        self.service, self.on_result = service, on_result
        self._q = queue.Queue(maxsize)
        self.rejected = 0
        self.failed_deliveries = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, window, result):
        try:
            self._q.put_nowait((window, result, perf_counter()))
            return True
        except queue.Full:
            self.rejected += 1
            return False

    def _run(self):
        while (item := self._q.get()) is not None:
            window, result, t0 = item
            try:
                self.on_result(self.service.explain(window, result, (perf_counter() - t0) * 1000))
            except Exception:  # kayıt hatası sonraki açıklamaları durdurmamalı
                self.failed_deliveries += 1

    def close(self):
        self._q.put(None)
        self._thread.join()
