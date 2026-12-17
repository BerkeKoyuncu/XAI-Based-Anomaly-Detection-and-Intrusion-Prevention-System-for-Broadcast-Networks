"""Single-operator local registry. Explicit activation, never implicit on train."""

import os
from pathlib import Path

from ..common.contracts import utcnow, uuid7
from ..common.io import digest, read, save
from .lifecycle import version_path
from .model import load_bundle


class ModelManager:
    def __init__(self, root: Path):
        self.root = root
        self.file = root / "active.json"

    def get_by_version(self, version):
        return load_bundle(version_path(self.root, version))

    def history(self):
        return read(self.file) if self.file.exists() else []

    def get_active(self):
        events = self.history()
        if not events:
            raise ValueError("Etkin model yok")
        event = events[-1]
        path = version_path(self.root, event["version"])
        if event["sha256"] != digest(path / "bundle.json"):
            raise ValueError("Etkin sürüm değişmiş")
        return load_bundle(path)

    def activate_validated(self, version, max_fpr, min_recall, reason):
        if not 0 <= max_fpr <= 1 or not 0 <= min_recall <= 1 or not reason.strip():
            raise ValueError("Kabul ölçütlerini ve gerekçeyi girin")
        b = self.get_by_version(version)
        path = version_path(self.root, version)
        report = read(path / "validation.json")
        measures = report["summary"]
        if (
            read(path / "bundle.json")["synthetic"]
            or report["synthetic"]
            or report["split"] != "validation"
            or report["dataset_id"] != b.dataset_id
            or report["version"] != version
            or report["bundle_sha256"] != digest(path / "bundle.json")
        ):
            raise ValueError("Gerçek ve bağımsız doğrulama gerekiyor")
        if (
            measures["fpr"] is None
            or measures["recall"] is None
            or measures["fpr"] > max_fpr
            or measures["recall"] < min_recall
        ):
            raise ValueError("Kabul ölçütleri sağlanmadı")
        self._record(version, reason, {"max_fpr": max_fpr, "min_recall": min_recall})

    def _record(self, version, reason, criteria):
        events = self.history()
        if events and events[-1]["version"] == version:
            raise ValueError("Sürüm zaten etkin")
        events.append(
            dict(
                version=version,
                at=utcnow().isoformat(),
                reason=reason,
                criteria=criteria,
                sha256=digest(version_path(self.root, version) / "bundle.json"),
            )
        )
        temp = self.root / f"{uuid7()}.tmp"
        save(temp, events)
        os.replace(temp, self.file)

    def rollback(self):
        events = self.history()
        if len(events) < 2:
            raise ValueError("Önceki sürüm yok")
        old = events[-2]
        self.get_by_version(old["version"])
        if old["sha256"] != digest(version_path(self.root, old["version"]) / "bundle.json"):
            raise ValueError("Eski paket değişmiş")
        self._record(old["version"], "rollback", old["criteria"])
