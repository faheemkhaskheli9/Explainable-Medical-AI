import json
from pathlib import Path
import tempfile
import unittest

from medical_xai.cli import main
from medical_xai.paired_audit import run_paired_audit


class PairedAuditTests(unittest.TestCase):
    def test_paired_audit_clean_self_stability_and_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "paired"
            rows = run_paired_audit(out, explain_n=8, ig_steps=8)
            by_cond = {r["condition"]: r for r in rows}
            self.assertEqual(set(by_cond.keys()), {"clean", "noise_2", "blur_2", "contrast_2"})
            # Clean vs clean must have exact Spearman == 1.0 and 0.0 probability delta
            self.assertAlmostEqual(by_cond["clean"]["mean_ig_spearman_vs_clean"], 1.0, places=6)
            self.assertAlmostEqual(by_cond["clean"]["mean_abs_prob_delta_vs_clean"], 0.0, places=6)
            # Noise perturbations degrade IG map correlation relative to clean
            self.assertLess(by_cond["noise_2"]["mean_ig_spearman_vs_clean"], 1.0)
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])
            self.assertEqual(meta["config"]["model_contract"], "tiny-cnn-v1")

            out_cli = Path(tmp) / "paired-cli"
            main(["run", "paired", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
