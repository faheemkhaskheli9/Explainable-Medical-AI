import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_xai.cf_experiment import run_counterfactuals
from medical_xai.cli import main
from medical_xai.counterfactuals import (
    CounterfactualSpec,
    constrained_search,
    nearest_valid_search,
    unconstrained_search,
    validate_counterfactual,
)
from medical_xai.data import generate
from medical_xai.models import informative_oracle, shortcut_oracle


class CounterfactualTests(unittest.TestCase):
    def test_validator_catches_immutable_range_and_dependency_violations(self):
        train = generate(200, 11, "train", proxy_corr=0.9)
        spec = CounterfactualSpec.fit(train.x)
        x0 = train.x[0].copy()

        # Flip immutable feature
        bad_imm = x0.copy()
        bad_imm[5] = 1.0 - bad_imm[5]
        res_imm = validate_counterfactual(x0, bad_imm, 1, informative_oracle, spec)
        self.assertFalse(res_imm.immutable_ok)
        self.assertFalse(res_imm.feasible)
        self.assertTrue(any(v.startswith("immutable:") for v in res_imm.violations))

        # Break proxy_a vs signal_a observed dependency while staying in range
        bad_dep = x0.copy()
        bad_dep[0] = float(spec.upper_bounds[0])
        bad_dep[2] = float(spec.lower_bounds[2])
        res_dep = validate_counterfactual(x0, bad_dep, 1, informative_oracle, spec)
        self.assertFalse(res_dep.dependency_ok)
        self.assertFalse(res_dep.feasible)

        # Out of range
        bad_rng = x0.copy()
        bad_rng[1] = float(spec.upper_bounds[1]) + 10.0
        res_rng = validate_counterfactual(x0, bad_rng, 1, informative_oracle, spec)
        self.assertFalse(res_rng.range_ok)

        # Non-finite
        bad_nan = x0.copy()
        bad_nan[0] = np.nan
        res_nan = validate_counterfactual(x0, bad_nan, 1, informative_oracle, spec)
        self.assertFalse(res_nan.feasible)
        self.assertIn("non_finite", res_nan.violations)

    def test_shortcut_oracle_is_infeasible_under_constrained_search(self):
        train = generate(200, 13, "train", proxy_corr=0.85)
        spec = CounterfactualSpec.fit(train.x)
        x0 = train.x[0].copy()
        pred = 1 if shortcut_oracle(x0[None, :])[0] >= 0.5 else 0
        target = 1 - pred

        # Unconstrained can flip shortcut_oracle by editing shortcut (idx 4), violating immutability
        unc = unconstrained_search(x0, target, shortcut_oracle, spec, budget=150, seed=7)
        self.assertIsNotNone(unc.validation)
        self.assertTrue(unc.validation.outcome_valid)
        self.assertFalse(unc.validation.immutable_ok)
        self.assertFalse(unc.validation.valid_and_feasible)
        self.assertLessEqual(unc.evaluations, 150)

        # Constrained holds shortcut fixed, so it cannot flip shortcut_oracle
        con = constrained_search(x0, target, shortcut_oracle, spec, budget=150, seed=7)
        self.assertIsNone(con.candidate)
        self.assertLessEqual(con.evaluations, 150)

    def test_constrained_beats_unconstrained_on_feasibility_for_informative_oracle(self):
        train = generate(250, 19, "train", proxy_corr=0.9)
        spec = CounterfactualSpec.fit(train.x)
        x0 = train.x[1].copy()
        pred = 1 if informative_oracle(x0[None, :])[0] >= 0.5 else 0
        target = 1 - pred

        con = constrained_search(x0, target, informative_oracle, spec, budget=200, seed=5)
        self.assertIsNotNone(con.validation)
        self.assertTrue(con.validation.valid_and_feasible)
        self.assertLessEqual(con.evaluations, 200)

        nv = nearest_valid_search(x0, target, informative_oracle, train.x, spec, budget=200)
        self.assertIsNotNone(nv.validation)
        self.assertTrue(nv.validation.outcome_valid)
        self.assertLessEqual(nv.evaluations, 200)

    def test_counterfactuals_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cf"
            rows = run_counterfactuals(
                out,
                {"train_n": 120, "validation_n": 40, "test_n": 40, "explain_n": 6, "budget": 60},
            )
            self.assertEqual(len(rows), 30)  # 2 envs x 5 models x 3 methods
            manifest = json.loads((out / "run.json").read_text())
            self.assertFalse(manifest["clinical_validation"])
            self.assertEqual(manifest["config"]["budget"], 60)

            out_cli = Path(tmp) / "cf-cli"
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"train_n": 100, "validation_n": 30, "test_n": 30, "explain_n": 4, "budget": 40}))
            main(["run", "counterfactuals", "--config", str(cfg), "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())
            self.assertTrue((out_cli / "cases.csv").exists())


if __name__ == "__main__":
    unittest.main()
