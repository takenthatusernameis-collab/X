"""Unit tests for the momentum cost-sensitivity classification logic.

Deterministic and runnable with `python -m unittest` / pytest. These pin the
a-priori classification rule used by
`research/checks/momentum_cost_sensitivity.py` so it cannot drift silently.
"""
import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.checks.momentum_cost_sensitivity import (
    COST_NAMES,
    cost_robustness,
    edge_at,
    signal_persists_high,
)


def _sr(verdict, medians):
    return {"verdict": verdict, "medians": medians, "null_medians": [0.0] * len(medians)}


class TestEdgeAt(unittest.TestCase):
    def test_regime_stable_all_positive_is_edge(self):
        self.assertEqual(edge_at(_sr("REGIME_STABLE", [0.1, 0.2, 0.3])), "EDGE")

    def test_regime_stable_with_negative_is_no_edge(self):
        self.assertEqual(edge_at(_sr("REGIME_STABLE", [0.1, -0.0, 0.3])), "NO_EDGE")

    def test_regime_stable_loss_is_loss(self):
        self.assertEqual(edge_at(_sr("REGIME_STABLE_LOSS", [-0.1, -0.2])), "LOSS")

    def test_consistent_with_noise_is_no_edge(self):
        self.assertEqual(edge_at(_sr("CONSISTENT_WITH_NOISE", [0.01, 0.0])), "NO_EDGE")


class TestCostRobustness(unittest.TestCase):
    def test_all_levels_edge_is_cost_robust(self):
        lr = {n: _sr("REGIME_STABLE", [0.1, 0.2]) for n in COST_NAMES}
        self.assertEqual(cost_robustness(lr), "COST_ROBUST")

    def test_edge_only_at_zero_is_cost_fragile(self):
        lr = {n: _sr("CONSISTENT_WITH_NOISE", [0.0, 0.0]) for n in COST_NAMES}
        lr["zero"] = _sr("REGIME_STABLE", [0.1, 0.2])
        self.assertEqual(cost_robustness(lr), "COST_FRAGILE")

    def test_edge_through_mid_is_cost_moderate(self):
        lr = {n: _sr("CONSISTENT_WITH_NOISE", [0.0, 0.0]) for n in COST_NAMES}
        for n in ("zero", "low_5bps", "mid_10bps"):
            lr[n] = _sr("REGIME_STABLE", [0.1, 0.2])
        self.assertEqual(cost_robustness(lr), "COST_MODERATE")

    def test_edge_through_low_is_cost_sensitive(self):
        lr = {n: _sr("CONSISTENT_WITH_NOISE", [0.0, 0.0]) for n in COST_NAMES}
        for n in ("zero", "low_5bps"):
            lr[n] = _sr("REGIME_STABLE", [0.1, 0.2])
        self.assertEqual(cost_robustness(lr), "COST_SENSITIVE")

    def test_no_edge_anywhere(self):
        lr = {n: _sr("CONSISTENT_WITH_NOISE", [0.0, 0.0]) for n in COST_NAMES}
        self.assertEqual(cost_robustness(lr), "NO_EDGE")

    def test_non_monotone_verdict_uses_highest_edge_level(self):
        # MSFT-like: zero EDGE, low NO_EDGE, mid/high EDGE -> COST_ROBUST.
        lr = {
            "zero": _sr("REGIME_STABLE", [0.1, 0.2]),
            "low_5bps": _sr("CONSISTENT_WITH_NOISE", [0.0, 0.0]),
            "mid_10bps": _sr("REGIME_STABLE", [0.1, 0.2]),
            "high_20bps": _sr("REGIME_STABLE", [0.1, 0.2]),
        }
        self.assertEqual(cost_robustness(lr), "COST_ROBUST")


class TestSignalPersistsHigh(unittest.TestCase):
    def test_majority_positive_gap_persists(self):
        lr = {"high_20bps": {"medians": [0.2, 0.1, 0.3],
                             "null_medians": [0.0, 0.05, -0.1]}}
        persists, gap = signal_persists_high(lr)
        self.assertTrue(persists)
        self.assertAlmostEqual(gap, 0.2)

    def test_majority_negative_gap_does_not_persist(self):
        lr = {"high_20bps": {"medians": [0.0, 0.0, 0.0],
                             "null_medians": [0.1, 0.1, -0.1]}}
        persists, _ = signal_persists_high(lr)
        self.assertFalse(persists)


if __name__ == "__main__":
    unittest.main()