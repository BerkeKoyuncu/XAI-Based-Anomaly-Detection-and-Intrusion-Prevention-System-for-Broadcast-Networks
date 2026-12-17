"""Local development API. A worker pins one version for its whole lifetime."""

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .anomaly.registry import ModelManager
from .anomaly.service import DetectionService
from .common.contracts import AnalysisRecord, DetectionResult, FeatureWindow
from .common.io import JsonlSink


def create_app():
    root = Path(os.getenv("RUNS_DIR", "runs"))
    manager = ModelManager(root)
    version = os.getenv("MODEL_VERSION")
    try:
        bundle = manager.get_by_version(version) if version else manager.get_active()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError):
        logging.getLogger(__name__).exception("Model kullanılamıyor")
        bundle = None
    service = DetectionService(bundle)
    sink = JsonlSink(root / "analysis.jsonl")
    app = FastAPI(title="Yerel analiz", version="0.3.0")

    @app.get("/health")
    def health():
        return {
            "ready": bool(bundle),
            "version": bundle.version if bundle else None,
            "schema": bundle.schema.version if bundle else None,
            "explicit_version": bool(version),
        }

    @app.post("/v1/detect", response_model=DetectionResult)
    def detect(window: FeatureWindow):
        decision = service.evaluate(window)
        try:
            sink.append(AnalysisRecord(window=window, result=decision))
        except OSError as exc:
            raise HTTPException(503, "Analiz kaydı yazılamadı") from exc
        return decision

    return app
