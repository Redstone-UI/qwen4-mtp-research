"""Cross-check the oracle by simulating every short valid decoding schedule."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import unittest

from analysis import chat, GOAL
from oracle import frontier, patch_table
from policy import Planner, calibration, fit

ROOT = Path(__file__).resolve().parent


def enumerate_runs(history, remaining, costs):
    # No memoization, Hamming formula, dominance pruning or precomputed prices.
    if not remaining:
        yield 0, 0
        return
    for width, ms in costs.items():
        for take in range(1, min(width, len(remaining)) + 1):
            for lag in range(1, len(history) + 1):
                current = list(history)
                patched = 0
                for wanted in remaining[:take - 1]:
                    current.append(current[-lag])
                    if current[-1] != wanted:
                        current[-1] = wanted
                        patched += 1
                current.append(remaining[take - 1])
                for more, time in enumerate_runs(current, remaining[take:], costs):
                    yield patched + more, ms + time


class ResearchTests(unittest.TestCase):
    def test_chat_repeats(self):
        runs, eight, ten = chat()
        self.assertEqual(eight["repeat_matches"], 40)
        self.assertEqual(ten["repeat_matches"], 40)
        self.assertEqual(len(eight["matched_ids"]), 33)
        self.assertEqual(eight["changed_grades"], ["39"])
        self.assertAlmostEqual(eight["pooled"]["tps"], 2642 / 130.7080846)
        self.assertLess(eight["pooled"]["e2e"], GOAL)
        self.assertGreater(runs["policy-k10"]["tps"], GOAL)
        self.assertLess(runs["policy-k10-repeat"]["tps"], GOAL)
        self.assertIsNone(runs["policy-k10"]["identical"])
        self.assertNotIn("speedup_over_serial", ten)

    def test_all_binary_suffixes(self):
        # Non-monotone and missing widths force the solver to consider truncation.
        costs = {1: 7, 2: 12, 4: 10}
        for length in range(4):
            for suffix in product(range(2), repeat=length):
                for eos in (False, True):
                    rest = list(suffix) + ([-1] if eos else [])
                    solutions = set(enumerate_runs([0, 1], rest, costs))
                    trace = patch_table([0], [1, *suffix], eos)
                    curve = frontier([trace], costs)
                    for budget in range(len(rest) + 1):
                        expected = min(t for e, t in solutions if e <= budget)
                        got = min(t for e, t in curve.items() if e <= budget)
                        self.assertEqual(got, expected, (suffix, eos, budget))

    def test_repaired_symbol_can_be_reused(self):
        # One patch followed by two overlapping reads of the repaired symbol.
        traces = [patch_table([0], [0, 1, 1, 1], True)] * 2
        self.assertEqual(frontier(traces, {1: 4, 4: 7}), {0: 22, 1: 18, 2: 14})

    def test_frozen_policy_and_paid_prefix(self):
        blob = (ROOT / "policy.json").read_bytes()
        model = json.loads(blob)
        self.assertEqual(fit(calibration(ROOT / "data/native")), model)
        planner = Planner(model)
        for path in (ROOT / "data/test").glob("*-policy.json"):
            run = json.loads(path.read_bytes())
            self.assertEqual(run["policy_sha256"], sha256(blob).hexdigest())
            left = 63
            for r in run["rounds"]:
                prefix = []
                for p in r["p"]:
                    self.assertTrue(planner(None, prefix))
                    prefix.append(p)
                if len(prefix) < left - 1 and not r["eos"]:
                    self.assertFalse(planner(None, prefix))
                left -= r["delivered"]
            self.assertEqual(left, 0)


if __name__ == "__main__":
    unittest.main()
