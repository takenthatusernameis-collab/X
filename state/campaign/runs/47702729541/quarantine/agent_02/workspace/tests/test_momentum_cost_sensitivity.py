"""Unit tests for the a-priori cost-robustness classification helper.

Deterministic and runnable with `python -m unittest`. These tests pin the
classification contract used by
``research/checks/momentum_cost_sensitivity.py`` so the cost-robustness
verdict cannot silently change meaning.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.checks.momentum_cost_sensitivity import (
    LOOKBACKS,
    classify_cost_robustness,
    is_edge,
    n_edges,
)


def _edge():
    return {"verdict": "REGIME_STABLE", "medians": [0.05, 0.04, 0.06]}


def _loss():
    return {"verdict": "REGIME_STABLE_LOSS", "medians": [-0.05, -0.04, -0.06]}


def _noise():
    return {"verdict": "CONSISTENT_WITH_NOISE", "medians": [0.01, 0.00, 0.02]}


def _profile(n_zero, n_real, n_cons):
    """Build a profile with the given number of edge lookbacks per cost level.

    Edge lookbacks are assigned first (in LOOKBACKS order), the rest are noise.
    """
    prof = {}
    for lvl, k in (("zero", n_zero), ("realistic", n_real), ("conservative", n_cons)):
        prof[lvl] = {}
        for j, lb in enumerate(LOOKBACKS):
            prof[lvl][str(lb)] = _edge() if j < k else _noise()
    return prof


class TestIsEdge(unittest.TestCase):
    def test_positive_regime_stable_is_edge(self):
        self.assertTrue(is_edge(_edge()))

    def test_loss_is_not_edge(self):
        self.assertFalse(is_edge(_loss()))

    def test_noise_is_not_edge(self):
        self.assertFalse(is_edge(_noise()))

    def test_regime_stable_with_negative_median_is_not_edge(self):
        sr = {"verdict": "REGIME_STABLE", "medians": [0.05, -0.01, 0.06]}
        self.assertFalse(is_edge(sr))

    def test_regime_stable_with_zero_median_is_not_edge(self):
        sr = {"verdict": "REGIME_STABLE", "medians": [0.05, 0.0, 0.06]}
        self.assertFalse(is_edge(sr))


class TestNEdges(unittest.TestCase):
    def test_counts_edges_at_cost_level(self):
        prof = _profile(0, 0, 2)
        self.assertEqual(n_edges(prof, "zero"), 0)
        self.assertEqual(n_edges(prof, "realistic"), 0)
        self.assertEqual(n_edges(prof, "conservative"), 2)


class TestClassify(unittest.TestCase):
    def test_cost_robust(self):
        cls, counts = classify_cost_robustness(_profile(3, 3, 2))
        self.assertEqual(cls, "COST_ROBUST")
        self.assertEqual(counts["n_conservative"], 2)

    def test_cost_robust_boundary_two(self):
        cls, _ = classify_cost_robustness(_profile(3, 3, 2))
        self.assertEqual(cls, "COST_ROBUST")

    def test_cost_degraded(self):
        # survives realistic (2) but not conservative (<2)
        cls, counts = classify_cost_robustness(_profile(3, 2, 1))
        self.assertEqual(cls, "COST_DEGRADED")
        self.assertEqual(counts["n_realistic"], 2)

    def test_cost_erased(self):
        # edge only at zero cost
        cls, counts = classify_cost_robustness(_profile(2, 1, 0))
        self.assertEqual(cls, "COST_ERASED")
        self.assertEqual(counts["n_zero"], 2)

    def test_no_edge(self):
        cls, counts = classify_cost_robustness(_profile(1, 0, 0))
        self.assertEqual(cls, "NO_EDGE")
        self.assertEqual(counts["n_zero"], 1)

    def test_conservative_dominates_realistic(self):
        # conservative has 2 edges even if realistic has fewer -> COST_ROBUST
        cls, _ = classify_cost_robustness(_profile(3, 1, 2))
        self.assertEqual(cls, "COST_ROBUST")

    def test_all_zero_is_no_edge(self):
        cls, _ = classify_cost_robustness(_profile(0, 0, 0))
        self.assertEqual(cls, "NO_EDGE")


if __name__ == "__main__":
    unittest.main()