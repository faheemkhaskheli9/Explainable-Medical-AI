import json
from pathlib import Path
import tempfile
import unittest

from medical_xai.cli import main
from medical_xai.sanity import run_sanity_checks


class SanityCheckTests(unittest.TestCase):
    def test_edge_control_fails_sanity_and_cli_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sanity"
            rows = run_sanity_checks(out, explain_n=8, ig_steps=8)
            by_key = {(r["condition"], r["method"]): r for r in rows}
            # edge_control depends only on input image -> exact Spearman == 1.0 -> must FAIL both checks
            for chk in ("param_randomization", "label_randomization"):
                edge = by_key[(chk, "edge_control")]
                self.assertAlmostEqual(edge["mean_abs_spearman_vs_trained"], 1.0, places=6)
                self.assertFalse(edge["passes_sanity_sensitivity"])
                self.assertEqual(edge["status"], "fail")
                # Learned attribution methods should drop well below edge_control
                ig = by_key[(chk, "integrated_gradients")]
                self.assertLess(ig["mean_abs_spearman_vs_trained"], 0.9)
            meta = json.loads((out / "run.json").read_text())
            self.assertFalse(meta["clinical_validation"])

            out_cli = Path(tmp) / "sanity-cli"
            main(["run", "sanity", "--output", str(out_cli)])
            self.assertTrue((out_cli / "metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
