import unittest

import numpy as np
import pandas as pd

from experiments.bccc import bccc_004_audit, bccc_005, bccc_006, prepare_v2


class StudyTests(unittest.TestCase):
    def test_clean_only_documented_sentinels(self):
        df = pd.DataFrame(dict(
            num_arp_frame=[0, 1, 0], num_frame=[1, 2, 2], time_delta=[0, 2, -1],
            arp_request_count=[-100, -100, 0], arp_reply_count=[-100, 1, 0],
            arp_gratuitous_count=[-100, 0, 0], std_frame_len=[-100, -100, 0],
            sum_frame_len_div_time=[-100., 3., -100.]))
        out = prepare_v2.clean(df, 12.5)
        self.assertEqual(out.arp_request_count.tolist(), [0, -100, 0])
        self.assertEqual(out.std_frame_len.tolist(), [0, -100, 0])
        self.assertEqual(out.sum_frame_len_div_time.tolist(), [12.5, 3., -100.])
        self.assertEqual(out.time_delta.tolist(), [0, 2, -1])

    def test_tied_scores_respect_budget(self):
        normal = np.array([True] * 100 + [False])
        scores = np.array([0.] * 98 + [9., 9., 10.])
        for study in (bccc_005, bccc_006):
            self.assertEqual(study.budget_threshold(scores, normal), 9.)

    def test_overlap_counts_rows_and_minimum_error(self):
        mask, n, lower = bccc_004_audit.overlap(
            np.array([[0.], [-0.], [0.], [2.]]), np.array([False, True, True, True]))
        self.assertEqual(mask.tolist(), [False, True, True, False])
        self.assertEqual((n, lower), (1, 1))

    def test_protocol_weights(self):
        from src.anomaly.lifecycle import protocol_training_weights
        x = np.array([[0, 0]] * 8 + [[1, 0]] * 2 + [[0, 1]])
        names = ("num_arp_frame", "num_dhcp_frame")
        self.assertEqual(protocol_training_weights(x, names, 0), (None, {}))
        weights, meta = protocol_training_weights(x, names, 0.5)
        self.assertAlmostEqual(weights.mean().item(), 1., places=6)
        np.testing.assert_allclose(weights.numpy() / weights[0].item(),
                                   [1] * 8 + [2] * 2 + [8**0.5], rtol=1e-6)
        self.assertNotIn("Both", meta)
