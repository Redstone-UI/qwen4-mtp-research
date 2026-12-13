"""Recompute all reported rates and resource-constrained copy frontiers."""
import csv
import hashlib
import json
import statistics as st
from pathlib import Path
from collections import Counter
from itertools import zip_longest

from oracle import patch_table, frontier, first_crossing
from policy import calibration, fit, Planner


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
GOAL = 19.23
PROBES = ("museum", "optics", "code")
TEST = ("garden", "bridge", "chunks")


def read(path):
    return json.loads(path.read_bytes())


def compare(rows, base, server):
    delivered = sum(max(0,len(x["tokens"])-1) for x in rows)
    total = sum(len(x["tokens"]) for x in rows)
    if server:
        sec = sum(x["timings"]["predicted_ms"] for x in rows) / 1000
        wall = sum(x["wall_s"] for x in rows)
        proposed = sum(x["timings"].get("draft_n",0) for x in rows)
        accepted = sum(x["timings"].get("draft_n_accepted",0) for x in rows)
        extra = dict(peak_gib=max(x["peak_bytes"] for x in rows) / 2**30)
    else:
        r = [r for x in rows for r in x["rounds"]]
        assert sum(t["delivered"] for t in r) == delivered
        sec = sum(x["seconds"] for x in rows)
        wall = sec + sum(x["prefill_ms"] for x in rows) / 1000
        proposed = sum(t["width"] for t in r)
        accepted = sum(t["accepted"] for t in r)
        extra = dict(rounds=len(r), histogram=dict(sorted(Counter(t["width"] for t in r).items())),
                     draft_s=sum(sum(t["draft_ms"]) for t in r)/1000,
                     verify_s=sum(t["verify_ms"] for t in r)/1000,
                     repair_s=sum(t["repair_ms"] for t in r)/1000,
                     rollback_s=sum(t["rollback_ms"] for t in r)/1000)
    mismatch = {}
    rates = {}
    for row, ref in zip(rows, base, strict=True):
        name = row["name"]
        assert name == ref["name"]
        pairs = zip_longest(row["tokens"], ref["tokens"])
        mismatch[name] = next((i for i, (a,b) in enumerate(pairs,1) if a != b), None)
        rate_sec = row["timings"]["predicted_ms"]/1000 if server else row["seconds"]
        rates[name] = max(0,len(row["tokens"])-1)/rate_sec
    return dict(delivered=delivered, seconds=sec, tps=delivered/sec, e2e=total/wall,
                proposed=proposed, accepted=accepted, identical=list(mismatch.values()).count(None),
                first_mismatch=mismatch, per_prompt=rates, **extra)


def stock():
    runs = {}
    for w in range(9):
        doc = read(DATA/f"sweep/w{w}-tb8-p0.json")
        rows = doc["requests"]
        assert doc["width"] == w and tuple(x["name"] for x in rows) == PROBES
        if w == 0:
            base = rows
        runs[w] = compare(rows, base, True)
    return runs


def native(test):
    runs = {}
    cases = TEST if test else PROBES
    methods = ("w0", "w1", "w3", "policy") if test else ("w0", "w1", "w3", "w5")
    folder = DATA / ("test" if test else "native")
    for method in methods:
        rows = [read(folder/f"{name}-{method}.json") for name in cases]
        if method == "w0":
            base = rows
        if method == "policy":
            planner = Planner.load(ROOT/"policy.json")
            for x in rows:
                for r in x["rounds"]:
                    assert all(planner([],r["p"][:i]) for i in range(len(r["p"])))
        runs[method] = compare(rows, base, False)
    return runs


def chat():
    runs = {}
    digest = hashlib.sha256((ROOT/"policy.json").read_bytes()).hexdigest()
    folder = DATA/"chat"
    all_runs = {path.stem: [json.loads(x) for x in path.read_bytes().splitlines()]
                for path in sorted(folder.glob("*.jsonl"))}
    for method, rows in all_runs.items():
        assert len(rows) == 40 and len({r["id"] for r in rows}) == 40
        experts = rows[0]["experts"]
        assert all(x["experts"] == experts for x in rows)
        baseline = "w0" if experts == 14 else f"w0-k{experts}"
        base = all_runs.get(baseline, rows)
        if method.startswith("policy") or method == "splice":
            assert all(r["policy_sha256"] == digest for r in rows)
        assert all(x["manifest"] == ref["manifest"] for x,ref in zip(rows,base))
        metrics = compare(rows,base,False)
        metrics.update(experts=experts, baseline=baseline, raw=sum(r["raw_success"] for r in rows),
                       at_goal=sum(rate >= GOAL for rate in metrics["per_prompt"].values()),
                       plain=sum(r["success"] for r in rows),
                       peak_gib=max(r["memory"]["peak_ws"] for r in rows)/2**30,
                       eos=sum(r["eos"] for r in rows), prefill_s=sum(r["prefill_ms"] for r in rows)/1000,
                       goal_s=metrics["delivered"]/GOAL)
        if baseline not in all_runs:
            metrics.update(identical=None, first_mismatch=None, baseline=None)
        ref = "policy" if experts == 14 else f"policy-k{experts}"
        if ref in all_runs:
            metrics["same_as_policy"] = sum(r["tokens"] == p["tokens"]
                                            for r, p in zip(rows,all_runs[ref],strict=True))
        runs[method] = metrics
    return runs, repeat_audit(all_runs, 8), repeat_audit(all_runs, 10)


def repeat_audit(all_runs, experts):
    method = f"policy-k{experts}"
    first, repeat, original = [all_runs[key] for key in (method, method+"-repeat", "policy")]
    serial = all_runs.get(f"w0-k{experts}")
    for group in zip(first, repeat, original, strict=True):
        assert len({(x["id"], x["manifest"]) for x in group}) == 1

    def aggregate(rows):
        n = sum(len(x["tokens"]) - 1 for x in rows)
        s = sum(x["seconds"] for x in rows)
        prefill = sum(x["prefill_ms"] for x in rows)/1000
        return dict(delivered=n, seconds=s, tps=n/s, prefill_s=prefill,
                    e2e=(n+len(rows))/(s+prefill))

    pooled = first + repeat
    total = aggregate(pooled)
    audit = dict(pooled=total,
                 repeat_matches=sum(a["tokens"] == b["tokens"] for a,b in zip(first,repeat)),
                 same_as_k14=sum(a["tokens"] == b["tokens"] for a,b in zip(first,original)))
    if serial is None:
        return audit
    assert all(a["id"] == b["id"] for a,b in zip(first,serial,strict=True))
    matches = [a["id"] for a,b,c in zip(first, repeat, serial)
               if a["tokens"] == b["tokens"] == c["tokens"]]
    pairs = {k:aggregate([r for r in runs if r["id"] in matches])
             for k,runs in (("serial",serial),("pooled",pooled))}
    omit_one = {}
    for label, rows in (("first",first),("repeat",repeat),("pooled",pooled)):
        rates = [aggregate([x for x in rows if x["id"] != r["id"]])["tps"] for r in first]
        omit_one[label] = [min(rates),max(rates)]
    return dict(**audit, speedup_over_serial=total["tps"]/aggregate(serial)["tps"],
                matched_ids=matches, matched_rates=pairs, omit_one_tps=omit_one,
                changed_grades=[r["id"] for r,s in zip(first,serial) if r["success"] != s["success"]])


def resources():
    samples = {int(b):[v for run in runs for v in run[2:]]
               for b,runs in read(DATA/"blocks.json").items()}
    med = {b:st.median(xs) for b,xs in samples.items()}
    rows = [json.loads(line) for line in (DATA/"tasks.jsonl").read_text().splitlines()]
    n = sum(len(x["response"])-1 for x in rows)
    seconds = sum(x["seconds"] for x in rows)
    wall = seconds + sum(x["prefill_seconds"] for x in rows)
    assert all(x["decodes"] == len(x["response"]) - 1 + x["eos"] for x in rows)
    details = dict(tasks=len(rows), delivered=n, seconds=seconds, tps=n/seconds,
                   eos=sum(x["eos"] for x in rows),
                   end_to_end=sum(len(x["response"]) for x in rows)/wall,
                   peak_gib=max(x["peak_bytes"] for x in rows)/2**30,
                   budget_ms=1000*n/GOAL, med_ms=med,
                   proposed=sum(x["proposed"] for x in rows),
                   accepted=sum(x["accepted"] for x in rows))
    settings = [("span", med, False, "median"), ("vocab",med,False,"tokenwise"),
                ("none", med,False,"no_pointer"), ("span",med,True,"filled"),
                ("span",{b:min(xs) for b,xs in samples.items()},False,"min"),
                ("span",{b:st.mean(xs) for b,xs in samples.items()},False,"mean")]
    frontiers = {}
    tables = {}
    for source, costs, fill, label in settings:
        if source not in tables:
            tables[source] = [patch_table(x["prompt"],x["response"],x["eos"],source=source)
                              for x in rows]
        curve = frontier(tables[source], costs, fill)
        frontiers[label] = curve
        details[label] = dict(no_patch_ms=curve[0], no_patch_tps=1000*n/curve[0],
                              unlimited_tps=1000*n/min(curve.values()),
                              crossing=first_crossing(curve,n,GOAL))
    return details,frontiers


def main():
    out = ROOT/"output"
    out.mkdir(exist_ok=True)
    assert fit(calibration(DATA/"native")) == read(ROOT/"policy.json")
    metrics, curves = resources()
    chats, audit, ten = chat()
    result = dict(server=stock(), native=native(False), test=native(True), chat=chats,
                  k8_audit=audit, k10_audit=ten, oracle=metrics)
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    with (out/"frontier.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["scenario","patches","milliseconds","modeled_tps"])
        for label, curve in curves.items():
            for e,ms in sorted(curve.items()):
                writer.writerow([label,e,f"{ms:.6f}",f"{1000*metrics['delivered']/ms:.6f}"])
    for title in ("server", "native", "test", "chat"):
        print(title, "method: delivered/sec, e2e/sec, accepted/proposed, identical")
        for key,x in result[title].items():
            same = "n/a" if x["identical"] is None else f"{x['identical']}/{len(x['per_prompt'])}"
            print(f"{key}: {x['tps']:.3f} {x['e2e']:.3f} "
                  f"{x['accepted']}/{x['proposed']} {same}")
    print("k8 pooled delivery", audit["pooled"])
    print("k10 pooled delivery", ten["pooled"])
    for label in curves:
        x = metrics[label]
        print(label, f"zero-patch {x['no_patch_tps']:.3f}, min edits at {GOAL}:", x["crossing"])


if __name__ == "__main__":
    main()
