"""Fit or load a causal, cost-aware MTP lookahead rule. Standard library only."""
import argparse
import json
from bisect import bisect_right
from math import fsum
from pathlib import Path
from statistics import mean, median


def fit(records, goal=None, shrink=8.0, cuts=(0.50, 0.85, 0.97)):
    """Fit using fixed-width calibration requests only, never evaluation data."""
    cap = max(x["width"] for x in records)
    if goal is None:
        groups = [[x for x in records if x["width"] == w]
                  for w in sorted({x["width"] for x in records})]
        goal = max(sum(max(0, len(x["tokens"]) - 1) for x in g)
                   / fsum(x["seconds"] for x in g) for g in groups)
    full = [r for x in records if x["width"] == cap for r in x["rounds"]
            if r["width"] == cap and not r["eos"]]
    if not full or cap < 2:
        raise ValueError("Need uncensored, full-width calibration traces")
    fixed = [r for x in records if x["width"] for r in x["rounds"]
             if r["width"] == x["width"] and not r["eos"]]
    if any(len(r["draft_ms"]) != r["width"] for r in fixed):
        raise ValueError("Use fixed widths without a confidence gate")
    d = median(ms for r in fixed for ms in r["draft_ms"])
    overhead = {}
    for width in sorted({r["width"] for r in fixed}):
        overhead[width] = median(r["ms"] - fsum(r["draft_ms"])
                                 for r in fixed if r["width"] == width)
    if 1 not in overhead:
        raise ValueError("Include width one in calibration")
    for k in range(1, cap+1):
        if k not in overhead:
            a = max(w for w in overhead if w < k)
            b = min(w for w in overhead if w > k)
            overhead[k] = overhead[a] + (overhead[b] - overhead[a]) * (k-a) / (b-a)

    def survive(sample, j):
        return mean(r["accepted"] >= j for r in sample)

    prior = [survive(full, j) for j in range(1, cap+1)]
    decision = []
    for i in range(1, cap):
        bins = []
        for bucket in range(len(cuts) + 1):
            rows = [r for r in full if bisect_right(cuts, min(r["p"][:i])) == bucket]
            s = [(sum(r["accepted"] >= j+1 for r in rows) + shrink * prior[j]) /
                 (len(rows) + shrink) for j in range(cap)]
            # Already-drafted prefix, including its draft cost, is sunk.
            utility = [fsum(s[i:k]) - goal / 1000 *
                       (overhead[k] - overhead[i] + (k-i) * d)
                       for k in range(i, cap+1)]
            best = max(range(len(utility)), key=utility.__getitem__)
            bins.append(dict(n=len(rows), width=i+best, gains=utility, survival=s))
        decision.append(bins)
    return dict(cap=cap, goal=goal, shrink=shrink, cuts=list(cuts), step_ms=d,
                other_ms=[overhead[k] for k in range(1,cap+1)], prior=prior,
                full_rounds=len(full), decision=decision)


class Planner:
    def __init__(self, config):
        self.config = config
        self.cap = config["cap"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    def __call__(self, rounds, probs):
        """Called before each new draft step; no future tokens or scores."""
        i = len(probs)
        if i == 0:
            return True
        if i >= self.cap:
            return False
        b = bisect_right(self.config["cuts"], min(probs))
        return self.config["decision"][i-1][b]["width"] > i


def calibration(folder):
    return [json.loads((folder / f"{name}-w{w}.json").read_bytes())
            for name in ("museum", "optics", "code") for w in (1, 3, 5)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    p.add_argument("--calibration", type=Path, default=base / "data/native")
    p.add_argument("--out", type=Path, default=base / "policy.json")
    p.add_argument("--goal", type=float, help="override the best fixed calibration TPS")
    a = p.parse_args()
    config = fit(calibration(a.calibration), a.goal)
    # The benchmark recorded the SHA-256 of the original Windows file.
    a.out.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\r\n")
    print("Uncensored rounds:", config["full_rounds"])
    print("Prefix survival:", [round(s, 3) for s in config["prior"]])
    print("Draft and other costs (ms):", round(config["step_ms"], 2),
          [round(x,2) for x in config["other_ms"]])
    print("Selected horizons by prefix depth and confidence bin:")
    for i, row in enumerate(config["decision"],1):
        print(i, [cell["width"] for cell in row])
