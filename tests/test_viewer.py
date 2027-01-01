from pathlib import Path
import tempfile
import unittest

from medical_xai.cf_experiment import run_counterfactuals
from medical_xai.cli import main
from medical_xai.experiment import run
from medical_xai.viewer import load_run_bundle, render_viewer


class ViewerTests(unittest.TestCase):
    def test_viewer_combines_attribution_and_counterfactual_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attr_dir = root / "attr"
            cf_dir = root / "cf"
            run(attr_dir, {
                "experiment": "x01_x02_synthetic", "profile": "pilot", "seed": 42,
                "train_n": 100, "validation_n": 40, "test_n": 40, "explain_n": 8,
                "proxy_corr": 0.85, "shifted_proxy_corr": 0.2, "shifted_shortcut_sign": -1.0,
            })
            run_counterfactuals(
                cf_dir,
                {"train_n": 100, "validation_n": 30, "test_n": 30, "explain_n": 4, "budget": 40},
            )
            out_html = root / "viewer.html"
            main(["view", "--runs", str(attr_dir), str(cf_dir), "--output", str(out_html)])
            self.assertTrue(out_html.exists())
            content = out_html.read_text(encoding="utf-8")
            self.assertIn("not clinical decision support", content.lower())
            self.assertIn("x01_x02_synthetic", content)
            self.assertIn("x05_x07_counterfactuals", content)
            self.assertNotIn("<script src=", content)
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)

            # Refuses overwrite
            with self.assertRaises(FileExistsError):
                render_viewer([attr_dir], out_html)

    def test_viewer_rejects_incomplete_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_run_bundle(Path(tmp))


if __name__ == "__main__":
    unittest.main()
