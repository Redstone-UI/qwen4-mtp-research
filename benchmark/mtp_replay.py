"""Teacher-force a common prefix with no MTP calls; inspect batching effects."""
import argparse
import json
import msvcrt
from pathlib import Path
from mtp_native import Runner, ROOT, DEST, PROMPTS, top2


def replay(e,seq,hist,n,mode,rounds):
    e.reset()
    e.prefill(seq,False)
    offset=0
    ri=0
    while offset<n:
        if mode=="accepted":
            size=len(rounds[ri]["target"])
        elif mode=="rollback":
            size=len(rounds[ri]["target"])
        else:
            size=int(mode)
        size=min(size,n-offset)
        block=hist[offset:offset+size]
        if mode=="rollback":
            # Keep the exact actual prefix and add the unaccepted suffix.
            block=block+rounds[ri]["draft"][size-1:]
        scores,_=e.step(block,len(block))
        offset+=size
        ri+=1
        if size<len(block):
            e.trim(0,len(seq)+offset)
    row=scores[size-1]
    return top2(row)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--dll",type=Path,default=ROOT.parent/"llama")
    p.add_argument("--data",type=Path,default=DEST/"native")
    args=p.parse_args()
    result={}
    with (ROOT/"inference.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        e=Runner(args.dll,args.model,5)
        try:
            for key in ("optics","museum","code"):
                seq=e.encode(PROMPTS[key])
                base=json.loads((args.data/f"{key}-w0.json").read_bytes())
                sample=json.loads((args.data/f"{key}-w1.json").read_bytes())
                n=next((j for j,(a,b) in enumerate(zip(base["tokens"],sample["tokens"])) if a!=b),20)
                hist=base["tokens"][:n]
                if hist!=sample["tokens"][:n]:
                    raise ValueError("prefixes differ")
                record=result[key]=dict(token_index=n+1)
                for mode in ("1","2","4","accepted","rollback"):
                    record[mode]=replay(e,seq,hist,n,mode,sample["rounds"])
                    print(key,mode,record[mode],flush=True)
                (args.data/"replay.json").write_text(json.dumps(result,indent=2))
        finally:
            e.close()


if __name__=="__main__":
    main()
