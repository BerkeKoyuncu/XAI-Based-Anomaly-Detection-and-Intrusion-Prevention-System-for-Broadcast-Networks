import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.anomaly.lifecycle import evaluate, train
from src.anomaly.model import load_bundle
from src.anomaly.service import DetectionService
from src.common.schema import FLOW
from src.data.dataset import Dataset
from src.data.demo import create_demo
from src.explain.methods import DEEP, GRADIENT, INTEGRATED, RESIDUAL, Attributor
from src.explain.reference import from_package, from_training, load
from src.explain.service import ExplanationQueue, ExplanationService, imputed_mask
from src.explain.sources import check_report, check_scaler, from_csv, from_dataset
from src.explain.text import summary
from src.explain.validate import Replacer, as_window, importance, validate


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        create_demo(cls.root / "demo")
        cls.data = Dataset(cls.root / "demo" / "dataset")
        cls.bundle = train(cls.data, Path("configs/log1p.json"), cls.root, "m1")
        evaluate(cls.data, cls.root / "m1", "validation")
        cls.material = from_dataset(cls.data.folder, cls.bundle)
        cls.raw = cls.material.train
        cls.ref = from_training(cls.bundle, cls.raw)
        cls.names = cls.bundle.schema.names

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.service = ExplanationService(self.bundle, self.ref)
        self.detector = DetectionService(self.bundle)

    def window(self, **change):
        raw = self.raw[0].copy()
        for k, v in change.items():
            raw[self.names.index(k)] = v
        w = as_window(self.names, self.bundle.schema.version, raw, "t")
        return w, self.detector.evaluate(w)

    def attack(self):
        return self.window(num_arp_frame=400.0, arp_reply_count=390.0)

    def test_score_matches_detector(self):
        z = self.bundle.normalize(self.raw[:200])
        np.testing.assert_allclose(
            self.service.attributor.score(z), self.bundle.score(self.raw[:200]), rtol=1e-4)

    def test_every_method_is_additive(self):
        z = self.bundle.normalize(self.raw[:20] * 3)
        for m in (DEEP, GRADIENT, INTEGRATED, RESIDUAL):
            with self.subTest(m):
                self.assertTrue(self.service.attributor.run(m, z).ok.all())

    def test_attack_feature_is_found(self):
        w, r = self.attack()
        e = self.service.explain(w, r)
        self.assertEqual((e.status, e.method, len(e.features)), ("produced", DEEP, 10))
        self.assertIn(e.features[0].name, ("num_arp_frame", "arp_reply_count"))
        self.assertEqual(e.features[0].position, "above")
        self.assertAlmostEqual(sum(f.phi for f in e.features) + e.rest, e.score - e.base, places=2)
        self.assertEqual(e.analysis_id, r.analysis_id)
        self.assertIn("ARP", summary(e))

    def test_normal_and_wrong_version_are_not_explained(self):
        w, r = self.window()
        self.assertEqual(r.status, "normal")
        self.assertEqual(self.service.explain(w, r).error, "not_anomalous")
        w, r = self.attack()
        other = r.model_copy(update={"model_version": "baska"})
        self.assertEqual(self.service.explain(w, other).error, "model_version_mismatch")

    def test_fallback_and_total_failure(self):
        w, r = self.attack()
        a = self.service.attributor
        real = a._raw

        def broken(method, x):
            if method == DEEP:
                raise RuntimeError
            return real(method, x)

        with mock.patch.object(a, "_raw", broken):
            self.assertEqual(self.service.explain(w, r).method, GRADIENT)
        with mock.patch.object(a, "_raw", side_effect=RuntimeError):
            e = self.service.explain(w, r)
        self.assertEqual((e.status, e.error, e.features), ("failed", "no_valid_method", ()))
        self.assertIn("etkilenmez", summary(e))

    def test_timeout_and_recovery(self):
        w, r = self.attack()
        s = ExplanationService(self.bundle, self.ref, budget_s=0.2)
        with mock.patch.object(s, "_attempt", lambda z: time.sleep(1)):
            t = time.perf_counter()
            self.assertEqual(s.explain(w, r).status, "timed_out")
            self.assertLess(time.perf_counter() - t, 0.6)
        s.budget_s = 30
        self.assertEqual(s.explain(w, r).status, "produced")

    def test_queue_never_blocks(self):
        w, r = self.attack()
        gate, got = threading.Event(), []
        slow = mock.Mock()
        slow.explain.side_effect = lambda *a: gate.wait(5)
        q = ExplanationQueue(slow, got.append, maxsize=2)
        accepted = [q.submit(w, r) for _ in range(10)]
        self.assertGreaterEqual(q.rejected, 7)
        self.assertEqual(accepted.count(False), q.rejected)
        gate.set()
        q.close()
        self.assertEqual(len(got), accepted.count(True))

    def test_zero_duration_rate_is_marked_as_imputed(self):
        values = np.ones(18)
        values[self.names.index("time_delta")] = 0
        mask = imputed_mask(self.names, values)
        self.assertEqual([n for n, m in zip(self.names, mask, strict=True) if m], ["sum_frame_len_div_time"])

    def test_replacement_keeps_other_features(self):
        a = self.service.attributor
        pool = self.bundle.normalize(self.raw[1:500]).astype(float)
        x = pool[3].copy()
        x[8] += 30
        seen = {}
        r = Replacer(a, pool)
        with mock.patch.object(r.a, "score", lambda z: seen.setdefault("z", z)):
            r.scores(x, np.array([[8, 9, 10]]), "nearest")
        # x yalnızca 8. sütunda bozuldu; en yakın normal kayıt kendisidir ve geri gelir.
        np.testing.assert_allclose(seen["z"][0], pool[3])

    def test_package_reference(self):
        ref = from_package(self.bundle, self.root / "m1")
        self.assertEqual(ref.background_raw.shape, (64, 18))
        self.assertEqual(ExplanationService(self.bundle, ref).explain(*self.attack()).status, "produced")

    def test_validation_report(self):
        out = self.root / "xai"
        r = validate(self.root / "m1", self.material, out, max_records=15, draws=10,
                     ks=(3,), repeats=2, log=lambda *_: None)
        self.assertEqual(r["parity"]["status"], "birebir")
        self.assertTrue(r["synthetic"])
        self.assertIn("Yapay veri", (out / "rapor.md").read_text(encoding="utf-8"))
        ref = load(out / "reference.npz", self.bundle)
        np.testing.assert_array_equal(ref.background_raw, self.ref.background_raw)
        with self.assertRaises(FileExistsError):
            validate(self.root / "m1", self.material, out, log=lambda *_: None)

    def test_one_huge_record_does_not_decide_the_shares(self):
        phi = np.tile([[1.0, 3.0, 0.0]], (99, 1))
        phi = np.vstack([phi, [[0.0, 0.0, 1e6]]])
        top = importance(phi, ["a", "b", "c"])
        self.assertEqual((top[0]["feature"], round(top[0]["first"], 2)), ("b", 0.99))
        self.assertGreater(next(v for v in top if v["feature"] == "c")["magnitude_weighted_share"], 0.99)

    def test_wrong_data_is_rejected(self):
        with self.assertRaises(ValueError):
            check_scaler(self.bundle, self.raw[:100])
        v = self.material.validation
        with self.assertRaises(ValueError):
            check_report(self.root / "m1", 0.0, v.labels, np.ones(len(v.labels)), "Benign")


class SharedModelTests(unittest.TestCase):
    """Depodaki gerçek BCCC modeli; girdiler yapaydır, başarım ölçülmez."""

    path = Path("models/pretrained/bccc-006-s44-z8")

    def setUp(self):
        self.bundle = load_bundle(self.path)
        rng = np.random.default_rng(0)
        z = rng.normal(0, 0.5, (400, 18))
        self.raw = np.maximum(np.expm1(z * self.bundle.scale + self.bundle.mean), 0)
        self.raw[:, 8:] = 0
        self.raw[:, 1] = np.ceil(self.raw[:, 1]) + 1

    def test_package_without_background_is_refused(self):
        with self.assertRaisesRegex(ValueError, "arka plan"):
            from_package(self.bundle, self.path)

    def test_methods_stay_additive_for_extreme_scores(self):
        a = Attributor(self.bundle, self.bundle.normalize(self.raw[:100]))
        x = self.raw[100:110].copy()
        x[:, 8:12] = [[500, 100, 400, 3]]
        for m in (DEEP, GRADIENT, INTEGRATED, RESIDUAL):
            with self.subTest(m):
                self.assertTrue(a.run(m, self.bundle.normalize(x)).ok.all())


class CsvTests(unittest.TestCase):
    def test_csv_folder_follows_the_preparation_rules(self):
        names = FLOW.names
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = (("Benign/Jul9", "train", "Benign", 4), ("Benign/Jul10", "calibration", "Benign", 2),
                    ("ARP_Spoof/Jul28", "validation", "ARP Spoof", 3), ("ARP_Spoof/Aug11", "test", "ARP Spoof", 3))

            def write(session, rows):
                p = root / (session + "_x.csv")
                p.parent.mkdir(exist_ok=True)
                with p.open("w", newline="") as f:
                    f.write("baska," + ",".join(names) + ",label\n")
                    for change, lab in rows:
                        v = dict.fromkeys(names, 1.0) | change
                        f.write("q," + ",".join(str(v[n]) for n in names) + f",{lab}\n")

            no_arp = dict(num_arp_frame=0, arp_request_count=-100, arp_reply_count=-100, arp_gratuitous_count=-100)
            zero = dict(time_delta=0, sum_frame_len_div_time=-100)
            write("Benign/Jul9", [(no_arp | dict(sum_frame_len_div_time=5), "Benign"), (zero, "Benign"),
                                  (dict(time_delta=-1), "Benign"), (dict(num_frame=1, std_frame_len=-100, sum_frame_len_div_time=7), "Benign"),
                                  (dict(sum_frame_len_div_time=999), "Benign")])
            write("ARP_Spoof/Jul28", [({}, "Benign"), (zero, "ARP Spoof"), ({}, "ARP Spoof")])
            write("CDP_attack/Jul31", [({}, "Benign"), ({}, "CDP attack")])
            import src.explain.sources as module

            rules = module._prepare_module()
            rules.PLAN = (("Benign/Jul9", "train", "Benign", 4), *plan[2:])
            real = rules.project
            # Bu küçük örnekte eğitim dosyasında yalnızca Benign vardır; test oturumu açılmamalıdır.
            opened = []
            rules.project = lambda a, s, *r: (opened.append(s), real(a, s, *r))[1]
            with mock.patch.object(module, "_prepare_module", lambda: rules):
                m = from_csv(root, ("CDP_attack",), log=lambda *_: None)
            self.assertEqual(opened, ["Benign/Jul9", "ARP_Spoof/Jul28"])
            i = names.index
            self.assertEqual(m.train.shape, (3, 18))  # negatif süre elendi, 5. satır plan dışı
            self.assertEqual(list(m.train[0, 8:12]), [0, 0, 0, 0])
            self.assertEqual(m.train[1, i("sum_frame_len_div_time")], 6.0)  # 5 ve 7'nin medyanı
            self.assertEqual(m.train[2, i("std_frame_len")], 0)
            self.assertEqual(m.validation.x[1, i("sum_frame_len_div_time")], 6.0)
            self.assertEqual(list(m.extra["CDP_attack"].labels), ["Benign", "CDP attack"])


if __name__ == "__main__":
    unittest.main()
