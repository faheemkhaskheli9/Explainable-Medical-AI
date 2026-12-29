import unittest

import numpy as np

from medical_xai.data import generate, verify_disjoint
from medical_xai.explainers import fixed_reference_shapley, grouped_perturbation, occlusion
from medical_xai.models import informative_oracle, shortcut_oracle


class ExplainabilityTests(unittest.TestCase):
    def test_generator_deterministic_and_split_integrity(self):
        a = generate(50, 1, "train")
        b = generate(50, 1, "train")
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.y, b.y)
        with self.assertRaises(ValueError):
            verify_disjoint(a, b)
        verify_disjoint(a, generate(50, 2, "test"))

    def test_known_additive_shapley(self):
        x = np.array([[2., 3., 5.], [1., -2., 7.]])
        ref = np.array([1., 0., 2.])
        def fn(a):
            return a[:, 0] + 2 * a[:, 1]
        expected = (x - ref) * [1, 2, 0]
        np.testing.assert_allclose(fixed_reference_shapley(fn, x, ref), expected)
        np.testing.assert_allclose(occlusion(fn, x, ref), expected)

    def test_oracle_separation(self):
        x = generate(20, 9, "test").x
        ref = np.zeros(x.shape[1])
        a = fixed_reference_shapley(informative_oracle, x, ref)
        b = fixed_reference_shapley(shortcut_oracle, x, ref)
        np.testing.assert_allclose(a[:, 2:], 0, atol=1e-12)
        np.testing.assert_allclose(b[:, [0, 1, 2, 3, 5]], 0, atol=1e-12)
        np.testing.assert_allclose(a.sum(axis=1), informative_oracle(x) - .5)

    def test_grouped_replacement(self):
        x = np.array([[1., 2., 3.]])
        values = grouped_perturbation(lambda a: a.sum(axis=1), x, np.zeros(3), [(0, 1)])
        np.testing.assert_allclose(values[(0, 1)], [3.])
