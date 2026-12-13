"""Finite-trace copy/patch oracle. No model needed. Durations in milliseconds."""
from math import inf


def patch_table(prompt, response, eos, width=16, source="span"):
    """Row i, column j: min patches to advance j+1 positions from i.

    The first output comes from prefill. The extra last position in each
    advance is a free target prediction (possibly EOS). A pointer may overlap:
    for offset d>0, copying symbol t-d at t always reads an earlier symbol.
    A patched symbol may be read back by the same pointer later in the round.
    """
    assert prompt and response and source in {"span", "vocab", "none"}
    z = list(prompt) + list(response) + ([-1] if eos else [])
    rows = []
    for i in range(len(prompt) + 1, len(z)):
        limit = min(width, len(z) - i)
        row = [0]
        if source == "span":
            edits = [0] * i
            for j in range(limit - 1):
                for p in range(i):
                    edits[p] += z[p + j] != z[i + j]
                row.append(min(edits))
        else:
            for j in range(limit - 1):
                novel = source == "none" or z[i+j] not in z[:i+j]
                row.append(row[-1] + novel)
        rows.append(row)
    return rows


def prices(costs, fill=False):
    """For advance r, allow free truncation of any measured block b >= r.

    Optional optimistic sensitivity: give unmeasured intermediate blocks the
    cost of the preceding measured size (assume nondecreasing costs).
    """
    table = dict(costs)
    if fill:
        for b in range(1, max(costs) + 1):
            table.setdefault(b, table.get(b - 1))
    return [inf] + [min(v for b, v in table.items() if b >= r)
                    for r in range(1, max(table) + 1)]


def efficient(candidates):
    """Discard states dominated in both patches and verification time."""
    best = inf
    kept = {}
    for patches, ms in sorted(candidates.items()):
        if ms < best:
            best = ms
            kept[patches] = ms
    return kept


def task_frontier(rows, price):
    """Shortest path in a DAG with patch count as a resource."""
    dp = [{} for _ in range(len(rows) + 1)]
    dp[0] = {0: 0.0}
    for i, row in enumerate(rows):
        for patches, ms in efficient(dp[i]).items():
            for r, edits in enumerate(row[:len(price)-1], 1):
                dest = dp[i + r]
                e = patches + edits
                dest[e] = min(dest.get(e, inf), ms + price[r])
    return efficient(dp[-1])


def frontier(tables, costs, fill=False):
    """Aggregate independent traces by min-plus convolution."""
    p = prices(costs, fill)
    total = {0: 0.0}
    for table in tables:
        local = task_frontier(table, p)
        joint = {}
        for a, x in total.items():
            for b, y in local.items():
                joint[a+b] = min(joint.get(a+b, inf), x + y)
        total = efficient(joint)
    return total


def first_crossing(curve, n, target):
    """Minimum number of corrected draft positions reaching the throughput goal."""
    budget = 1000 * n / target
    lower = None
    for edits, ms in sorted(curve.items()):
        if ms <= budget:
            return dict(patches=edits, ms=ms, previous_ms=lower)
        lower = ms
    return None
