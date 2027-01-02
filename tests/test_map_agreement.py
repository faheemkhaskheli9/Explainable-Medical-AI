import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from medical_xai.cli import main
from medical_xai.repeated import compute_map_rank_agreement


class MapAgreementTests(unittest.TestCase):
    def test_compute_map_rank_agreement_identical_and_prediction_matched(self):
        rng = np.random.default_rng(7)
        base_maps = rng.normal(size=(4, 8, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "seed-1"
            d2 = Path(tmp) / "seed-2"
            d1.mkdir()
            d2.mkdir()
            # Seed 1 and Seed 2 share identical maps on cases 0,1,2 (same target) and reversed on case 3 (different target)
            m2 = base_maps.copy()
            m2[3] = -np.abs(base_maps[3])
            np.savez_compressed(
                d1 / "attributions.npz",
                targets__env=np.array([1, 0, 1, 1], dtype=np.int32),
                cases__env=np.array(["c0", "c1", "c2", "c3"]),
                map__env__zero__gradcam=base_maps,
            )
            np.savez_compressed(
                d2 / "attributions.npz",
                targets__env=np.array([1, 0, 1, 0], dtype=np.int32),
                cases__env=np.array(["c0", "c1", "c2", "c3"]),
                map__env__zero__gradcam=m2,
            )
            rows = compute_map_rank_agreement({1: d1, 2: d2})
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["n_case_pairs"], 4)
            self.assertEqual(row["n_same_pred_pairs"], 3)
            self.assertAlmostEqual(row["prediction_agreement_rate"], 0.75, places=6)
            self.assertAlmostEqual(row["mean_abs_spearman_same_pred"], 1.0, places=6)
            self.assertAlmostEqual(row["mean_top20_jaccard_same_pred"], 1.0, places=6)

    def test_image_repeat_cli_writes_map_agreement_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rep-img"
            main(["run", "repeat", "--target", "image", "--seeds", "41", "42", "--output", str(out)])
            csv_path = out / "map_agreement.csv"
            self.assertTrue(csv_path.exists())
            manifest = json.loads((out / "repeat.json").read_text())
            self.assertGreater(manifest["map_agreement_rows"], 0)
            with csv_path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            # edge_control depends only on the fixed input image, so cross-seed Spearman must be 1.0.
            edge_rows = [r for r in rows if r["method"] == "edge_control"]
            self.assertTrue(edge_rows)
            for r in edge_rows:
                self.assertAlmostEqual(float(r["mean_abs_spearman_all"]), 1.0, places=5)
                self.assertAlmostEqual(float(r["mean_top20_jaccard_all"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
