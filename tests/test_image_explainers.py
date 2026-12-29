import unittest

import numpy as np

from medical_xai.image_explainers import integrated_gradients, occlusion_map, perturbation_metrics
from medical_xai.image_model import TinyCNN


class ImageExplanationTests(unittest.TestCase):
    def test_ig_completeness_known_positive_linear_region(self):
        model = TinyCNN(np.ones((1, 3, 3)), np.ones(1), np.ones(1), np.zeros(1))
        image, base = np.ones((8, 8)), np.zeros((8, 8))
        attr, error = integrated_gradients(model, image, base, 1., steps=12)
        self.assertAlmostEqual(error, 0, places=10)
        self.assertAlmostEqual(attr.sum(), 9.)
        neg, _ = integrated_gradients(model, image, base, -1., steps=12)
        np.testing.assert_allclose(neg, -attr)
        self.assertEqual(model.gradcam(image[None]).shape, (1, 8, 8))

    def test_matched_budget(self):
        model = TinyCNN(np.ones((1, 3, 3)), np.ones(1), np.ones(1), np.zeros(1))
        image, base = np.ones((8, 8)), np.zeros((8, 8))
        attr = occlusion_map(model, image, base, 1.)
        p = perturbation_metrics(model, image, base, attr, 1., fraction=.25)
        self.assertEqual(p["n_pixels"], 16)
        self.assertGreater(p["deletion_target_logit_drop"], 0)
