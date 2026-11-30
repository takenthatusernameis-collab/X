"""Unit tests for the momentum cost-sensitivity classification rule.

These lock in the predeclared decision logic used by
``research/checks/momentum_cost_sensitivity.py`` (the cost grid and the
per-asset cost-robustness classification) independently of any real-data run.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_CHECK_PATH = REPO_ROOT / "research" / "checks" / "momentum_cost_sensitivity.py"
_spec = importlib.util.spec_from_file_location("momentum_cost_sensitivity", _CHECK_PATH)
mcs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcs)


class TestCostGrid(unittest.TestCase):
    def test_grid_has_three_ordered_levels(self):
        self.assertEqual(mcs.COST_ORDER, ["zero", "realistic", "conservative"])
        self.assertEqual(set(mcs.COST_GRID), set(mcs.COST_ORDER))

    def test_zero_cost_is_empty(self):
        self.assertEqual(mcs.COST_GRID["zero"], {})

    def test_conservative_is_twice_realistic(self):
        real = mcs.COST_GRID["realistic"]
        cons = mcs.COST_GRID["conservative"]
        for key in real:
            self.assertAlmostEqual(cons[key], 2.0 * real[key], places=9)

    def test_realistic_matches_repository_model(self):
        real = mcs.COST_GRID["realistic"]
        self.assertEqual(real["commission_per_trade"], 2.0)
        self.assertEqual(real["commission_per_share"], 0.003)
        self.assertEqual(real["slippage_cents"], 2.0)
        self.assertEqual(real["slippage_proportional"], 0.0005)


class TestLookbackVerdict(unittest.TestCase):
    def test_regime_stable_positive_is_edge(self):
        sr = {"verdict": "REGIME_STABLE", "medians": [0.05, 0.06]}
        self.assertEqual(mcs.lookback_verdict(sr), "EDGE")

    def test_regime_stable_with_negative_is_not_edge(self):
        sr = {"verdict": "REGIME_STABLE", "medians": [0.05, -0.01]}
        self.assertEqual(mcs.lookback_verdict(sr), "NO_EDGE")

    def test_regime_stable_loss_is_loss(self):
        sr = {"verdict": "REGIME_STABLE_LOSS", "medians": [-0.05, -0.06]}
        self.assertEqual(mcs.lookback_verdict(sr), "LOSS")

    def test_consistent_with_noise_is_no_edge(self):
        sr = {"verdict": "CONSISTENT_WITH_NOISE", "medians": [0.01, 0.0]}
        self.assertEqual(mcs.lookback_verdict(sr), "NO_EDGE")


class TestRobustnessVerdict(unittest.TestCase):
    def _profile(self, verdicts):
        return {str(lb): {"verdict": v, "medians": [0.1]} for lb, v in zip((3, 5, 10), verdicts)}

    def test_two_edges_is_robust(self):
        rob, counts = mcs.robustness_verdict(
            self._profile(["REGIME_STABLE", "REGIME_STABLE", "CONSISTENT_WITH_NOISE"]))
        self.assertEqual(rob, "ROBUST")
        self.assertEqual(counts["EDGE"], 2)

    def test_one_edge_is_sensitive(self):
        rob, counts = mcs.robustness_verdict(
            self._profile(["REGIME_STABLE", "CONSISTENT_WITH_NOISE", "CONSISTENT_WITH_NOISE"]))
        self.assertEqual(rob, "SENSITIVE")
        self.assertEqual(counts["EDGE"], 1)

    def test_no_edge(self):
        rob, counts = mcs.robustness_verdict(
            self._profile(["CONSISTENT_WITH_NOISE", "REGIME_DEPENDENT", "CONSISTENT_WITH_NOISE"]))
        self.assertEqual(rob, "NO_EDGE")
        self.assertEqual(counts["EDGE"], 0)


class TestCostRobustness(unittest.TestCase):
    def test_all_robust_is_cost_robust(self):
        rb = {"zero": "ROBUST", "realistic": "ROBUST", "conservative": "ROBUST"}
        self.assertEqual(mcs.cost_robustness(rb), "COST_ROBUST")
        self.assertIsNone(mcs.first_cost_lost(rb))

    def test_degrades_when_conservative_lost(self):
        rb = {"zero": "ROBUST", "realistic": "ROBUST", "conservative": "SENSITIVE"}
        self.assertEqual(mcs.cost_robustness(rb), "COST_DEGRADES")
        self.assertEqual(mcs.first_cost_lost(rb), "conservative")

    def test_degrades_when_realistic_lost(self):
        rb = {"zero": "ROBUST", "realistic": "NO_EDGE", "conservative": "NO_EDGE"}
        self.assertEqual(mcs.cost_robustness(rb), "COST_DEGRADES")
        self.assertEqual(mcs.first_cost_lost(rb), "realistic")

    def test_no_robust_edge_when_zero_not_robust(self):
        rb = {"zero": "SENSITIVE", "realistic": "ROBUST", "conservative": "ROBUST"}
        self.assertEqual(mcs.cost_robustness(rb), "NO_ROBUST_EDGE")
        self.assertEqual(mcs.first_cost_lost(rb), "zero")


if __name__ == "__main__":
    unittest.main()