"""Single-stream chat audit with the frozen 40-task prompts and grader."""
import argparse
import ctypes as C
import hashlib
import json
import msvcrt
from pathlib import Path
import re

from mtp_native import Runner, ROOT, DEST, generate
from mtp_test import Planner, REPO
(ROOT/"results").mkdir(exist_ok=True)
from tasks_v1 import CASES, LIMIT, freeze, grade


def chat(e, text):
    start, end = e.encode("<|im_start|>", True), e.encode("<|im_end|>", True)
    assert len(start) == len(end) == 1 and e.vocab_is_eog(e.vocab, end[0])
    return (start + e.encode("system\nReasoning effort is set to off.") + end +
            e.encode("\n") + start + e.encode("user\n" + text) + end +
            e.encode("\n") + start + e.encode("assistant\n<think></think>", True))


def plain(text):
    fence = re.fullmatch(r"```(?:json|sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.S|re.I)
    return fence.group(1) if fence else text


def memory():
    data = (C.c_uint64 * 8)()
    data[0] = C.sizeof(data)
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(data)):
        raise C.WinError()
    info = (C.c_uint64 * 9)()
    info[0] = C.sizeof(info)
    if not C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(-1), C.byref(info), C.sizeof(info)):
        raise C.WinError()
    return dict(peak_ws=info[1], available=data[2], physical=data[1])


def aggregate(rows):
    gen = sum(len(r["tokens"]) for r in rows)
    delivered = sum(max(0, len(r["tokens"])-1) for r in rows)
    sec = sum(r["seconds"] for r in rows)
    prefill = sum(r["prefill_ms"] for r in rows)/1000
    rounds = [t for r in rows for t in r["rounds"]]
    assert sum(t["delivered"] for t in rounds) == delivered
    return dict(n=len(rows), hits=sum(r["success"] for r in rows),
                raw_hits=sum(r["raw_success"] for r in rows),
                delivered=delivered, generated=gen, seconds=sec, prefill_s=prefill,
                emitted_tps=delivered/sec, end_to_end_tps=gen/(sec+prefill),
                tps=(delivered+sum(t["eos"] for t in rounds))/sec,
                accepted=sum(t["accepted"] for t in rounds), proposed=sum(t["width"] for t in rounds),
                rounds=len(rounds), peak_ws=max(r["memory"]["peak_ws"] for r in rows),
                min_available=min(r["memory"]["available"] for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dll", type=Path, default=ROOT.parent/"llama")
    p.add_argument("--out", type=Path, default=DEST/"tasks")
    p.add_argument("--modes", nargs="+", choices=["policy", "splice", "w0", "w1"], default=["policy"])
    p.add_argument("--experts", type=int, choices=[8,10,12,14], default=14)
    args = p.parse_args()
    manifest = freeze()
    cfg = REPO/"policy.json"
    planner = Planner.load(cfg)
    policy_hash = hashlib.sha256(cfg.read_bytes()).hexdigest()
    with (ROOT/"inference.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        e = Runner(args.dll, args.model, planner.cap, experts=args.experts)
        try:
            generate(e, chat(e, "What is the capital of France?"), 12, planner.cap, policy=planner)
            for mode in args.modes:
                path = args.out/(mode if args.experts==14 else f"{mode}-k{args.experts}")
                path.mkdir(exist_ok=False, parents=True)
                policy = planner if mode in ("policy","splice") else None
                width = planner.cap if policy else int(mode[1:])
                rows = []
                for case in CASES:
                    key = case["id"]
                    prompt = chat(e, case["prompt"])
                    r = generate(e, prompt, LIMIT, width, policy=policy, splice=mode=="splice")
                    text = b"".join(e.piece(t) for t in r["tokens"]).decode(errors="replace")
                    r.update(id=key, mode=mode, experts=args.experts, group=case["group"], manifest=manifest,
                             prompt_tokens=len(prompt), output=text, memory=memory(),
                             success=grade(case,plain(text)), raw_success=grade(case,text),
                             policy_sha256=policy_hash if policy else None)
                    (path/f"{key}.json").write_text(json.dumps(r,indent=2))
                    rows.append(r)
                    stats = aggregate(rows)
                    print(mode, key, stats["hits"], round(stats["emitted_tps"],3), flush=True)
                (path/"summary.json").write_text(json.dumps(stats,indent=2))
                print(mode, stats, flush=True)
        finally:
            e.close()


if __name__=="__main__":
    main()
