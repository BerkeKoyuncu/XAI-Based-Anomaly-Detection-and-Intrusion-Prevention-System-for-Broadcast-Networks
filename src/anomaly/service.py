from time import perf_counter

import numpy as np

from ..common.contracts import DetectionResult, FeatureWindow, IAttackClassifier
from .model import ModelBundle


class DetectionService:
    def __init__(self, bundle: ModelBundle | None, classifier: IAttackClassifier | None = None):
        self.bundle = bundle
        self.classifier = classifier

    def evaluate(self, window: FeatureWindow) -> DetectionResult:
        start = perf_counter()
        b = self.bundle

        def result(**fields):
            return DetectionResult(
                window_id=window.window_id,
                session_id=window.session_id,
                source_id=window.source_id,
                schema_version=window.schema_version,
                model_version=b.version if b else None,
                inference_ms=(perf_counter() - start) * 1000,
                **fields,
            )

        if b is None:
            return result(status="unevaluated", error="model_unavailable")
        try:
            window.check(b.schema)
        except ValueError as e:
            return result(status="unevaluated", error=str(e))
        try:
            score = float(b.score(np.array([window.values]))[0])
        except (ValueError, RuntimeError, ArithmeticError, TypeError, IndexError):
            return result(status="unevaluated", error="scoring_failed")
        if score <= b.threshold:
            return result(status="normal", anomaly_score=score, threshold=b.threshold)
        fields = dict(
            status="anomalous",
            anomaly_score=score,
            threshold=b.threshold,
            classification="unavailable",
            attack_category="unknown_anomaly",
        )
        if self.classifier:
            try:
                prediction = self.classifier.classify(window)
                if (
                    prediction.accepted
                    and prediction.category
                    and prediction.category != "unknown_anomaly"
                ):
                    fields.update(
                        classification="accepted",
                        attack_category=prediction.category,
                        confidence=prediction.confidence,
                    )
                else:
                    fields.update(classification="rejected")
            except Exception:
                # Optional classifiers must never veto the anomaly decision.
                fields.update(classification="failed", error="classification_failed")
        return result(**fields)
