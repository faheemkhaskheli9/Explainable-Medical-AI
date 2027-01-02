from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import expit

from medical_xai.experiment import run
from medical_xai.explainers import fixed_reference_shapley, local_attribution_fragility


class LocalFragilityTests(unittest.TestCase):
    def test_linear_predictor_has_low_fragility_and_bounded_pred_delta(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(16, 4))
        ref = np.zeros(4)
        weights = np.array([2.5, 0.4, 0.1, 0.0])

        def predict(arr):
            return expit(arr @ weights)

        base = fixed_reference_shapley(predict, x, ref)
        res = local_attribution_fragility(
            predict,
            lambda arr: fixed_reference_shapley(predict, arr, ref),
            x,
            base,
            feature_scale=np.ones(4),
            radius=0.1,
            max_prob_delta=0.05,
            n_neighbors=6,
            seed=11,
        )
        self.assertGreater(res["matched_neighbors"], 0)
        self.assertLessEqual(res["mean_abs_pred_delta"], 0.05)
        self.assertGreater(res["mean_rank_corr"], 0.8)

    def test_synthetic_experiment_records_fragility_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = run(Path(tmp) / "syn-frag", {"explain_n": 16, "conditional_samples": 4})
            shap_rows = [r for r in rows if r["method"] == "fixed_reference_shapley"]
            self.assertTrue(shap_rows)
            for r in shap_rows:
                self.assertIn("fragility_matched_neighbors", r)
                self.assertIn("fragility_top1_flip_rate", r)
                self.assertIn("fragility_mean_rank_corr", r)
                self.assertIn("fragility_mean_abs_pred_delta", r)
                if r["fragility_matched_neighbors"]:
                    self.assertLessEqual(r["fragility_mean_abs_pred_delta"], 0.05)
            rand_rows = [r for r in rows if r["method"] == "random_ranking_control"]
            self.assertTrue(all(r["fragility_top1_flip_rate"] is None for r in rand_rows))


if __name__ == "__main__":
    unittest.main()
