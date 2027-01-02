import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_xai.cli import main
from medical_xai.data import generate
from medical_xai.explainers import conditional_shapley, fixed_reference_shapley, ranking_agreement
from medical_xai.models import informative_oracle


class ConditionalAndRepeatTests(unittest.TestCase):
    def test_conditional_shapley_attributes_correlated_proxy_unlike_fixed_reference(self):
        train = generate(400, 11, "train", proxy_corr=0.92)
        test = generate(24, 12, "test", proxy_corr=0.92)
        ref = train.x.mean(axis=0)
        fixed = fixed_reference_shapley(informative_oracle, test.x, ref)
        cond = conditional_shapley(informative_oracle, test.x, train.x, n_samples=16, seed=19)

        # Informative oracle never uses proxy_a (idx 2): fixed-reference gives exact 0
        np.testing.assert_allclose(fixed[:, 2], 0.0, atol=1e-12)
        # Conditional on-manifold Shapley assigns non-trivial credit to proxy_a via correlation with signal_a
        self.assertGreater(float(np.abs(cond[:, 2]).mean()), 0.03)
        # Distractor (idx 3) stays small under both
        self.assertLess(float(np.abs(cond[:, 3]).mean()), float(np.abs(cond[:, 2]).mean()))

        agree = ranking_agreement(cond, fixed)
        self.assertGreaterEqual(agree["top1_agreement"], 0.0)
        self.assertLessEqual(agree["top1_agreement"], 1.0)
        self.assertIsNotNone(agree["mean_rank_corr"])

    def test_repeat_cli_for_synthetic_and_counterfactuals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_syn = root / "syn.json"
            cfg_syn.write_text(json.dumps({
                "train_n": 100, "validation_n": 30, "test_n": 30, "explain_n": 6, "conditional_samples": 4
            }))
            out_syn = root / "rep-syn"
            main(["run", "repeat", "--target", "synthetic", "--config", str(cfg_syn),
                  "--seeds", "41", "42", "--output", str(out_syn)])
            meta_syn = json.loads((out_syn / "repeat.json").read_text())
            self.assertEqual(meta_syn["training_seeds"], [41, 42])
            self.assertTrue((out_syn / "summary.csv").exists())

            cfg_cf = root / "cf.json"
            cfg_cf.write_text(json.dumps({
                "train_n": 100, "validation_n": 30, "test_n": 30, "explain_n": 4, "budget": 40
            }))
            out_cf = root / "rep-cf"
            main(["run", "repeat", "--target", "counterfactuals", "--config", str(cfg_cf),
                  "--seeds", "41", "42", "--output", str(out_cf)])
            meta_cf = json.loads((out_cf / "repeat.json").read_text())
            self.assertEqual(meta_cf["training_seeds"], [41, 42])
            self.assertTrue((out_cf / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
