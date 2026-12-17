import csv
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import dpkt
import numpy as np
from fastapi.testclient import TestClient

from src.anomaly.lifecycle import compare, evaluate, train
from src.anomaly.metrics import metrics
from src.anomaly.model import ModelBundle, load_bundle
from src.anomaly.registry import ModelManager
from src.anomaly.service import DetectionService
from src.api import create_app
from src.common.contracts import (
    AnalysisRecord,
    DetectionResult,
    FeatureWindow,
    Prediction,
)
from src.common.io import read, save
from src.common.schema import FLOW
from src.data.dataset import Dataset, group_train, inspect_data, prepare
from src.data.demo import create_demo
from src.data.windows import decode, extract


class Constant:
    def __init__(self, score):
        self.value = score

    def score(self, x):
        return np.array([self.value])


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.window = FeatureWindow(**read(Path("examples/window.json")))
        self.bundle = ModelBundle(
            "test",
            FLOW,
            Constant(1),
            np.zeros(18),
            np.ones(18),
            1,
            False,
            "test",
            "profile",
        )

    def test_threshold_equality_and_ids(self):
        s = DetectionService(self.bundle)
        a, b = s.evaluate(self.window), s.evaluate(self.window)
        self.assertEqual(a.status, "normal")
        self.assertEqual(a.analysis_id.version, 7)
        self.assertNotEqual(a.analysis_id, b.analysis_id)
        self.assertEqual(a.window_id, b.window_id)

    def test_invalid_windows(self):
        for fields in [
            dict(quality="invalid"),
            dict(names=FLOW.names[::-1]),
            dict(values=(None,) * 18),
            dict(schema_version="other"),
            dict(values=(1,)),
            dict(end=self.window.start),
        ]:
            result = DetectionService(self.bundle).evaluate(
                self.window.model_copy(update=fields)
            )
            self.assertEqual(result.status, "unevaluated")
            self.assertIsNone(result.anomaly_score)

    def test_model_errors(self):
        for bundle in (None, replace(self.bundle, detector=Constant(float("nan")))):
            r = DetectionService(bundle).evaluate(self.window)
            self.assertEqual(r.status, "unevaluated")
            self.assertIsNone(r.anomaly_score)

    def test_classifier_failure(self):
        class Broken:
            def classify(self, w):
                raise RuntimeError()

        class Reject:
            def classify(self, w):
                return Prediction(category="demo", accepted=False, confidence=0.6)

        for classifier, status in [
            (None, "unavailable"),
            (Broken(), "failed"),
            (Reject(), "rejected"),
        ]:
            r = DetectionService(replace(self.bundle, threshold=0.5), classifier).evaluate(
                self.window
            )
            self.assertEqual(
                (r.status, r.attack_category, r.classification),
                ("anomalous", "unknown_anomaly", status),
            )

    def test_contradictory_result(self):
        result = DetectionService(self.bundle).evaluate(self.window)
        with self.assertRaises(ValueError):
            DetectionResult(**(result.model_dump() | dict(status="unevaluated")))
        with self.assertRaises(ValueError):
            AnalysisRecord(
                window=self.window.model_copy(update=dict(window_id=uuid4())),
                result=result,
            )

    def test_metrics(self):
        m = metrics(np.array([True, True, False, False]), np.array([2, 1, 3, 1]), 1)
        for key in ("precision", "recall", "accuracy", "f1", "fpr"):
            self.assertEqual(m[key], 0.5)
        self.assertIsNone(metrics(np.array([False]), np.array([1]), 1)["recall"])

    def test_schema_export(self):
        self.assertEqual(
            AnalysisRecord.model_json_schema(), read(Path("docs/analysis.schema.json"))
        )


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.file = self.raw / "flows.csv"
        with self.file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "id", *reversed(FLOW.names)])
            for i in range(100):
                for _ in range(2):
                    writer.writerow(["Benign", str(i), *([i + 1] * 18)])
            writer.writerow(["Attack", "x", *([99] * 18)])
            writer.writerow(["Benign", "z", *(["inf"] * 18)])
            writer.writerow(["Benign"])
        self.plan = dict(
            normal_label="Benign",
            attack_labels=["Attack"],
            schema_version=FLOW.version,
            split_seed=42,
            group_column="id",
            files=[dict(path="flows.csv", session="A", role="split", trusted_normal=True)],
        )

    def build(self, source=None):
        save(self.root / "manifest.json", self.plan)
        return prepare(source or self.raw, self.root / "manifest.json", self.root / "out")

    def test_zip_and_groups(self):
        with zipfile.ZipFile(self.root / "raw.zip", "w") as z:
            z.write(self.file, "flows.csv")
        inspect_data(self.root / "raw.zip", self.root / "draft.json")
        self.assertEqual(read(self.root / "draft.json")["files"][0]["role"], "review")
        counts = self.build(self.root / "raw.zip")
        self.assertEqual(sum(counts.values()), 200)
        d = Dataset(self.root / "out")
        x = next(d.batches("train"))[0]
        v = next(d.batches("calibration"))[0]
        self.assertFalse(set(x[:, 0]) & set(v[:, 0]))
        self.assertTrue(all(group_train(42, str(int(n) - 1)) for n in x[:, 0]))
        stats = d.index["stats"]["flows.csv"]
        self.assertEqual(
            [stats[k] for k in ["malformed", "invalid_values", "excluded_non_normal"]],
            [1, 1, 1],
        )

    def test_untrusted(self):
        self.plan["files"][0]["trusted_normal"] = False
        with self.assertRaises(ValueError):
            self.build()

    def test_session_leak(self):
        (self.raw / "test.csv").write_bytes(self.file.read_bytes() + b"\n")
        self.plan["files"].append(dict(path="test.csv", session="A", role="test"))
        with self.assertRaisesRegex(ValueError, "Oturum"):
            self.build()

    def test_duplicate_capture(self):
        (self.raw / "duplicate.csv").write_bytes(self.file.read_bytes())
        self.plan["files"].append(dict(path="duplicate.csv", session="B", role="test"))
        with self.assertRaisesRegex(ValueError, "Yinelenen"):
            self.build()

    def test_unknown_label(self):
        self.plan["attack_labels"] = []
        with self.assertRaisesRegex(ValueError, "tanımsız"):
            self.build()

    def test_ethernet_windows(self):
        packet = bytes(
            dpkt.ethernet.Ethernet(
                src=b"A" * 6, dst=b"\xff" * 6, type=2054, data=dpkt.arp.ARP(op=1)
            )
        )
        self.assertEqual(decode(packet)[1:3], ("broadcast", 1))
        for module in (dpkt.pcap, dpkt.pcapng):
            key = module.__name__
            capture = self.root / key
            with capture.open("wb") as f:
                writer = module.Writer(f)
                for ts, pkt in [
                    (100.0, packet),
                    (101.0, packet),
                    (102.0, packet),
                    (104.0, b"bad"),
                    (106.0, packet),
                ]:
                    writer.writepkt(pkt, ts=ts)
            out = self.root / (key + "_out")
            self.assertEqual(
                extract(capture, out), {"valid": 2, "invalid": 1, "insufficient": 1}
            )
            windows = [
                FeatureWindow.model_validate_json(line)
                for line in (out / "windows.jsonl").read_text().splitlines()
            ]
            self.assertEqual(windows[0].values[2:6], (2, 1, 2, 1))
            self.assertEqual(windows[1].values[9], 0)


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        create_demo(cls.root / "demo")
        cls.ds = Dataset(cls.root / "demo/dataset")
        cfg = read(Path("configs/baseline.json")) | {"epochs": 2}
        cls.config = cls.root / "config.json"
        save(cls.config, cfg)
        for version in ("one", "two"):
            train(cls.ds, cls.config, cls.root, version)
            evaluate(cls.ds, cls.root / version, "validation")

    def test_scaler_threshold_reproducibility(self):
        m = load_bundle(self.root / "one")
        x = np.concatenate([x for x, _, _ in self.ds.batches("train")])
        np.testing.assert_allclose(x.mean(axis=0), m.mean)
        cal = np.concatenate([x for x, _, _ in self.ds.batches("calibration")])
        self.assertAlmostEqual(m.threshold, float(np.quantile(m.score(cal), 0.99)))
        self.assertEqual(m.threshold, load_bundle(self.root / "two").threshold)
        a = compare([self.root / "one", self.root / "two"])
        self.assertEqual(a["one"], a["two"])
        self.assertFalse((self.root / "one/test.json").exists())

    def test_holdout(self):
        report = evaluate(self.ds, self.root / "two", "test")
        self.assertEqual(report["summary"]["n"], 1200)
        self.assertIn("synthetic_arp", report["per_label"])
        self.assertNotIn("threshold_sweep", report)
        validation = read(self.root / "two/validation.json")
        self.assertEqual(
            validation["threshold_sweep"]["0.99"]["f1"], validation["summary"]["f1"]
        )
        with self.assertRaises(FileExistsError):
            evaluate(self.ds, self.root / "two", "test")

    def test_immutable_and_synthetic_guard(self):
        with self.assertRaises(FileExistsError):
            train(self.ds, self.config, self.root, "one")
        with self.assertRaises(ValueError):
            ModelManager(self.root).activate_validated("one", 1, 0, "deneme")

    def test_corrupt_model(self):
        train(self.ds, self.config, self.root, "broken")
        (self.root / "broken/profile.json").write_text("{}")
        with self.assertRaises(ValueError):
            load_bundle(self.root / "broken")

    def test_api(self):
        with patch.dict(os.environ, RUNS_DIR=str(self.root), MODEL_VERSION="one"):
            with TestClient(create_app()) as client:
                self.assertTrue(client.get("/health").json()["ready"])
                payload = read(Path("examples/window.json"))
                for name in ("bccc-flow-18.v1", "bad"):
                    response = client.post(
                        "/v1/detect", json=payload | {"schema_version": name}
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["status"] == "unevaluated", name == "bad")
                self.assertEqual(client.post("/v1/detect", json={}).status_code, 422)
        self.assertEqual(len((self.root / "analysis.jsonl").read_text().splitlines()), 2)
