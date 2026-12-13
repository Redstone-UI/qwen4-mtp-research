"""Loopback-only, single-slot comparison of llama-server draft-mtp and serial."""
import argparse
import ctypes as C
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results/mtp"
PROMPT = "Plan a weekend trip to a local museum. List five things to bring and give a reason for each.\n1."
PROMPTS = dict(museum=PROMPT, optics="用通俗的中文说明雨后为什么能看到彩虹。请给出两个具体的观察条件。\n答：",
               code="Write a Python function to remove duplicates while preserving order.\n```python\ndef unique(items):\n")

def peak(proc):
    class Counters(C.Structure):
        _fields_ = [('cb',C.c_uint32),('faults',C.c_uint32),('peak',C.c_size_t),('other',C.c_size_t*7)]
    info = Counters()
    info.cb = C.sizeof(info)
    if not C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(int(proc._handle)),C.byref(info),info.cb):
        raise C.WinError()
    return info.peak

def run(width,args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    cmd = [str(args.server),"-m",str(args.model),"-ngl","0","-np","1","-c","4096",
           "-b","512","-ub","256","-t","8","-tb",str(args.tb),"--host","127.0.0.1","--port",str(port),
           "--no-repack","--no-op-offload","--fit","off","--lazy-mode","on","--load-mode","mmap",
           "--override-kv","qwen4exp.expert_used_count=int:14","--offline"]
    if width:
        cmd += ["--spec-type","draft-mtp","--spec-draft-n-max",str(width),"--spec-draft-ngl","0",
                "--spec-draft-sampling","greedy","--spec-draft-p-min",str(args.pmin)]
    prefix = args.out/f"w{width}-tb{args.tb}-p{args.pmin:g}"
    log = Path(str(prefix)+".log")
    url = f"http://127.0.0.1:{port}/"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            until = time.monotonic()+100
            while time.monotonic()<until and proc.poll() is None:
                try:
                    with client.open(url+"health",timeout=2) as r:
                        if r.status==200:
                            break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError(f"server unavailable: {log}")
            def request(text,n):
                payload = dict(prompt=text,n_predict=n,temperature=0,cache_prompt=False,
                               return_tokens=True,seed=42)
                req = urllib.request.Request(url+"completion",data=json.dumps(payload).encode(),
                                             headers={"Content-Type":"application/json"})
                with client.open(req,timeout=90) as resp:
                    return json.load(resp)
            request("Here is a list of the days of the week:\n",32)
            result = dict(width=width,tb=args.tb,pmin=args.pmin,requests=[])
            for key,text in PROMPTS.items():
                ts = time.perf_counter()
                r = request(text,args.tokens)
                elapsed = time.perf_counter()-ts
                row = dict(name=key,prompt=text,tokens=r["tokens"],content=r["content"],stop=r["stop_type"],
                           timings=r["timings"],wall_s=elapsed,peak_bytes=peak(proc))
                result["requests"].append(row)
                print(width,key,row["timings"],flush=True)
                Path(str(prefix)+".json").write_text(json.dumps(result,indent=2))
            return result
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--widths",nargs="+",type=int,default=[0,1,2,3,5,7])
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--server",type=Path,default=ROOT.parent/"llama/llama-server.exe")
    p.add_argument("--out",type=Path,default=DEST/"sweep")
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--pmin",type=float,default=0.)
    p.add_argument("--tb",type=int,default=8)
    args = p.parse_args()
    import msvcrt
    args.out.mkdir(exist_ok=True,parents=True)
    if not (0<=args.pmin<=1 and args.tokens>0 and min(args.widths)>=0):
        p.error("Invalid pmin, tokens or width")
    with (ROOT/"inference.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for w in args.widths:
            run(w,args)
