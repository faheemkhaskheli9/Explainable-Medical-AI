import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_xai.cli import main
from medical_xai.concepts import directional_sensitivity, fit_cav, quadrant_activations, run_concept_audit
from medical_xai.image_model import TinyCNN


class ConceptAuditTests(unittest.TestCase):
    def test_quadrant_activations_and_cav_unit_norm(self):
        model = TinyCNN.initialize(41, filters=6)
        rng = np.random.default_rng(7)
        imgs = rng.uniform(0.0, 1.0, size=(12, 28, 28)).astype(np.float32)
        act, grads = quadrant_activations(model, imgs)
        self.assertEqual(act.shape, (12, 24))
        self.assertEqual(grads.shape, (12, 24))
        y = np.array([0, 1] * 6)
        vec, acc, auroc = fit_cav(act, y, act, y, seed=41)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        self.assertTrue(0.0 <= acc <= 1.0)
        self.assertTrue(0.0 <= auroc <= 1.0)
        dots, cos = directional_sensitivity(grads, vec)
        self.assertEqual(dots.shape, (12,))
        self.assertTrue(np.all(np.abs(cos) <= 1.0 + 1e-6))

    def test_run_concept_audit_separates_shortcut_and_random_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "concepts"
            rows = run_concept_audit(out, seed=41, n_concept_train=80, n_concept_val=40, n_random_cavs=6)
            # 2 models x 2 environments x 3 concepts (signal_shape, shortcut_corner, random_concept_control)
            self.assertEqual(len(rows), 12)
            by_key = {(r["model"], r["environment"], r["concept"]): r for r in rows}

            # Shortcut-trained CNN should have valid CAVs for signal_shape & shortcut_corner
            sc_clean = by_key[("shortcut_trained_cnn", "clean", "shortcut_corner")]
            sig_clean = by_key[("shortcut_trained_cnn", "clean", "signal_shape")]
            rand_clean = by_key[("shortcut_trained_cnn", "clean", "random_concept_control")]
            self.assertTrue(sc_clean["cav_valid"])
            self.assertTrue(sig_clean["cav_valid"])
            self.assertFalse(rand_clean["cav_valid"])
            self.assertLess(rand_clean["cav_val_auroc"], 0.70)

            # Shortcut-trained model should have higher shortcut_corner cosine alignment than neutral-trained model
            neu_sc = by_key[("neutral_trained_cnn", "clean", "shortcut_corner")]
            self.assertGreater(sc_clean["mean_cosine_alignment"], neu_sc["mean_cosine_alignment"])

            # Provenance contract
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])
            self.assertEqual(meta["config"]["benchmark"], "concept_cav_audit")
            self.assertTrue((out / "metrics.csv").exists())
            self.assertTrue((out / "cases.csv").exists())

    def test_cli_concepts_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "concepts-cli"
            main(["run", "concepts", "--output", str(out)])
            self.assertTrue((out / "run.json").exists())
            self.assertTrue((out / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
