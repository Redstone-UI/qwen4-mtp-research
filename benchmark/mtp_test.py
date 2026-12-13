"""Disjoint native MTP comparison, frozen policy, one sequence at a time."""
import argparse
import hashlib
import json
import msvcrt
from pathlib import Path
import sys
from mtp_native import Runner, ROOT, DEST, generate

REPO=ROOT.parent
sys.path.insert(0,str(REPO))
from policy import Planner

TEST=dict(
    garden="A small city garden needs a plan for growing herbs in containers. Describe three practical steps, with reasons.\n1.",
    bridge="请向初中生解释桥梁为什么要安装伸缩缝，并举一个日常生活中类似的例子。\n答：",
    chunks="Write a Python generator that splits an iterable into chunks of at most n items.\n```python\ndef chunks(items, n):\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--dll",type=Path,default=ROOT.parent/"llama")
    p.add_argument("--out",type=Path,default=DEST/"test")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    config=REPO/"policy.json"
    planner=Planner.load(config)
    digest=hashlib.sha256(config.read_bytes()).hexdigest()
    with (ROOT/"inference.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        e=Runner(args.dll,args.model,5)
        try:
            generate(e,e.encode("Here is a list of the days of the week:\n"),32,3)
            modes=["w0","w1","w3","policy"]
            for i,(key,prompt) in enumerate(TEST.items()):
                tokens=e.encode(prompt)
                for order,name in enumerate(modes[i:]+modes[:i]):
                    policy=planner if name=="policy" else None
                    width=planner.cap if policy else int(name[1:])
                    r=generate(e,tokens,64,width,policy=policy)
                    r.update(name=key,prompt=prompt,mode=name,order=order,tb=8,snapshots=5,
                             policy_sha256=digest if policy else None)
                    (args.out/f"{key}-{name}.json").write_text(json.dumps(r,indent=2))
                    print(key,name,round(r["emitted_tps"],3),len(r["rounds"]),flush=True)
        finally:
            e.close()


if __name__=="__main__":
    main()
