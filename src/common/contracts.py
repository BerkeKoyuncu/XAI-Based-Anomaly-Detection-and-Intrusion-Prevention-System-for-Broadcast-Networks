import math
import secrets
import time
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    model_validator,
)

from .schema import Schema


def uuid7() -> UUID:
    ms = time.time_ns() // 1_000_000
    return UUID(
        int=(ms << 80)
        | (7 << 76)
        | (secrets.randbits(12) << 64)
        | (2 << 62)
        | secrets.randbits(62)
    )


def utcnow() -> datetime:
    return datetime.now(UTC)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class FeatureWindow(Contract):
    window_id: UUID
    session_id: UUID
    source_id: str = Field(min_length=1)
    start: AwareDatetime
    end: AwareDatetime
    schema_version: str
    names: tuple[str, ...]
    values: tuple[StrictFloat | None, ...]
    quality: Literal["valid", "invalid", "insufficient"]
    raw_ref: str | None = None

    def check(self, schema: Schema):
        if self.quality != "valid" or self.start >= self.end:
            raise ValueError("invalid_quality_or_time")
        if self.schema_version != schema.version or self.names != schema.names:
            raise ValueError("schema_mismatch")
        if schema.version.startswith("broadcast.") and (
            self.end - self.start
        ).total_seconds() != int(schema.version.split(".")[2][:-1]):
            raise ValueError("duration_mismatch")
        if len(self.values) != len(self.names) or any(
            x is None or x < 0 or not math.isfinite(x) for x in self.values
        ):
            raise ValueError("invalid_features")
        if self.values[1 if schema.version.startswith("bccc") else 0] == 0:
            raise ValueError("empty_window")


class DetectionResult(Contract):
    analysis_id: UUID = Field(default_factory=uuid7)
    decided_at: AwareDatetime = Field(default_factory=utcnow)
    window_id: UUID
    session_id: UUID
    source_id: str
    schema_version: str
    model_version: str | None
    status: Literal["normal", "anomalous", "unevaluated"]
    anomaly_score: float | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=0)
    attack_category: str | None = None
    classification: Literal[
        "not_requested", "unavailable", "accepted", "rejected", "failed"
    ] = "not_requested"
    confidence: float | None = Field(default=None, ge=0, le=1)
    error: str | None = None
    inference_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_decision(self):
        if self.status == "unevaluated":
            if not self.error or self.anomaly_score is not None or self.threshold is not None:
                raise ValueError("Geçersiz hata kaydı")
        else:
            if not self.model_version or self.anomaly_score is None or self.threshold is None:
                raise ValueError("Eksik model, puan veya eşik")
            if (self.anomaly_score > self.threshold) != (self.status == "anomalous"):
                raise ValueError("Puan ve karar tutarsız")
        if self.status == "anomalous":
            if not self.attack_category or self.classification == "not_requested":
                raise ValueError("Kategori eksik")
            if (self.classification == "accepted") == (
                self.attack_category == "unknown_anomaly"
            ):
                raise ValueError("Kategori ve sınıflandırma tutarsız")
        elif (
            self.attack_category is not None
            or self.classification != "not_requested"
            or self.confidence is not None
        ):
            raise ValueError("Yalnızca anomaliler sınıflandırılır")
        return self


class Prediction(Contract):
    category: str | None
    accepted: bool
    confidence: float | None = Field(default=None, ge=0, le=1)


class IAttackClassifier(Protocol):
    def classify(self, window: FeatureWindow) -> Prediction: ...


class IAnomalyDetector(Protocol):
    def score(self, values): ...


class AnalysisRecord(Contract):
    window: FeatureWindow
    result: DetectionResult

    @model_validator(mode="after")
    def linked(self):
        if any(
            getattr(self.window, k) != getattr(self.result, k)
            for k in ("window_id", "session_id", "source_id", "schema_version")
        ):
            raise ValueError("Pencere ve analiz bağlantısı geçersiz")
        return self


class AnalysisSink(Protocol):
    def append(self, record: AnalysisRecord) -> None: ...
