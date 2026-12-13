"""Recover just the original Qwen4 NextN tensors from a pinned, public GGUF."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time
import urllib.request

from ggheader import GGUF

ROOT = Path(__file__).resolve().parent
EXPECTED = json.loads((ROOT/"build-manifest.json").read_bytes())
SOURCE_BYTES = 20516282464
URL = EXPECTED["source_url"]
TRUNK = ROOT/"weights/Qwen4-35B-A3B-last8-calibrated-00001-of-00002.gguf"
PLE = TRUNK.with_name(TRUNK.name.replace("00001-","00002-"))
OUT = ROOT/"weights"
MODEL = OUT/"Qwen4-35B-A3B-last8-mtp-00001-of-00002.gguf"
TABLE = MODEL.with_name(MODEL.name.replace("00001-", "00002-"))
REPORT = OUT/"build-manifest.json"
HEAD = OUT/"mtp-iq4.header"
PARTS = OUT/"mtp-ranges"
HEADER_BYTES = 11006560
CHUNK = 4*1024**2


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(offset, size):
    span = f"{offset}-{offset+size-1}"
    req = urllib.request.Request(URL, headers={"Range":"bytes="+span,"Accept-Encoding":"identity"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=35) as r:
                if r.status != 206 or r.headers.get("Content-Range") != f"bytes {span}/{SOURCE_BYTES}":
                    raise ValueError("wrong GGUF source or byte range")
                body = r.read(size+1)
                if len(body) != size:
                    raise IOError("incorrect payload size")
                return body
        except (OSError, ValueError) as exc:
            if attempt == 5:
                raise
            print("retry", span, type(exc).__name__, flush=True)
            time.sleep(1+attempt)


def inventory():
    if not HEAD.exists():
        HEAD.write_bytes(fetch(0, HEADER_BYTES))
    if digest(HEAD) != EXPECTED["source_header_sha256"]:
        raise ValueError("incorrect donor header")
    src = GGUF(HEAD, SOURCE_BYTES)
    if src.data != HEADER_BYTES or src.meta["general.architecture"] != "qwen4exp":
        raise ValueError("unexpected donor")
    entries = {name:dict(padded_bytes=src.tensors[name].size,sha256_with_padding=sha)
               for name,sha in EXPECTED["mtp_sha256"].items()}
    if len(entries) != 30 or set(entries) != {n for n in src.tensors if n.startswith("blk.40.")}:
        raise ValueError("invalid MTP inventory")
    offsets = []
    for name, rec in entries.items():
        t = src.tensors[name]
        offsets.append((src.data+t.offset, name))
    pos = start = min(offsets)[0]
    for offset, name in sorted(offsets):
        if offset != pos:
            raise ValueError("non-contiguous NextN tensors")
        pos += entries[name]["padded_bytes"]
    if (start,pos-start) != (EXPECTED["range_start"],EXPECTED["range_bytes"]):
        raise ValueError("unexpected NextN byte range")
    return src, entries, start, pos-start


def download(start, length):
    PARTS.mkdir(exist_ok=True)
    def part(i):
        n = min(CHUNK, length-i)
        fn = PARTS/f"{start+i}.bin"
        if not fn.exists() or fn.stat().st_size != n:
            tmp = fn.with_suffix(".tmp")
            tmp.write_bytes(fetch(start+i,n))
            tmp.replace(fn)
        return fn
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(part, i) for i in range(0, length, CHUNK)]
        for i, done in enumerate(concurrent.futures.as_completed(jobs),1):
            done.result()
            if i%20 == 0 or i==len(jobs):
                print("download",i,"/",len(jobs),flush=True)
        return [f.result() for f in jobs]


def verify(parts, src, entries):
    wanted = sorted(entries, key=lambda name:src.tensors[name].offset)
    index = 0
    left = entries[wanted[0]]["padded_bytes"]
    h = hashlib.sha256()
    for path in parts:
        if index >= len(wanted):
            raise ValueError("extra range")
        data = memoryview(path.read_bytes())
        while len(data):
            n = min(left, len(data))
            h.update(data[:n])
            data = data[n:]
            left -= n
            if left == 0:
                name = wanted[index]
                if h.hexdigest() != entries[name]["sha256_with_padding"]:
                    t = src.tensors[name]
                    raise ValueError(f"wrong digest: {name}, range {src.data+t.offset}:{t.size}")
                index += 1
                h = hashlib.sha256()
                if index<len(wanted):
                    left = entries[wanted[index]]["padded_bytes"]
                elif len(data):
                    raise ValueError("extra bytes in download")
    if index != len(wanted):
        raise ValueError("incomplete download")
    print("all 30 original MTP tensor hashes verified",flush=True)


def build(src, entries, start, length, parts):
    OUT.mkdir(exist_ok=True)
    partial = MODEL.with_suffix(".building")
    if any(p.exists() for p in (MODEL, TABLE, REPORT, partial)):
        raise FileExistsError("Existing candidate: inspect it first")
    if shutil.disk_usage(OUT).free < TRUNK.stat().st_size + length + 4*1024**3:
        raise OSError("Insufficient free space")
    if digest(PLE) != EXPECTED["table_sha256"]:
        raise ValueError("incorrect PLE file")
    base = GGUF(TRUNK)
    if (len(base.tensors)!=881 or base.align!=src.align or
        set(src.tensors)-set(base.tensors)!=set(entries) or base.meta["split.count"]!=2):
        raise ValueError("unexpected inventory")
    with TRUNK.open("rb") as f:
        old = f.read(base.data)
    header = bytearray(old[:base.header_end])
    struct.pack_into("<Q",header,8,len(src.tensors))
    key = b"split.tensors.count"
    marker = struct.pack("<Q",len(key))+key+struct.pack("<Ii",5,len(base.tensors)+1)
    if header.count(marker)!=1:
        raise ValueError("unexpected GGUF split metadata")
    struct.pack_into("<i",header,header.index(marker)+len(marker)-4,len(src.tensors)+1)
    body = TRUNK.stat().st_size-base.data
    for name in sorted(entries, key=lambda n:src.tensors[n].offset):
        t = src.tensors[name]
        key = name.encode()
        header += struct.pack("<Q",len(key))+key+struct.pack("<I",len(t.dims))
        header += struct.pack("<"+"Q"*len(t.dims),*t.dims)
        header += struct.pack("<IQ",t.kind,body+src.data+t.offset-start)
    header += bytes(-len(header)%base.align)
    original = hashlib.sha256(old)
    combined = hashlib.sha256(header)
    with TRUNK.open("rb") as f, partial.open("xb") as out:
        f.seek(base.data)
        out.write(header)
        while block:=f.read(8*1024**2):
            original.update(block)
            combined.update(block)
            out.write(block)
        if original.hexdigest()!=EXPECTED["target_sha256"]:
            raise ValueError("incorrect calibrated trunk")
        print("verified calibrated trunk",original.hexdigest(),flush=True)
        for path in parts:
            block = path.read_bytes()
            combined.update(block)
            out.write(block)
        out.flush()
        os.fsync(out.fileno())
    new = GGUF(partial)
    if (new.data!=len(header) or partial.stat().st_size!=len(header)+body+length
        or new.meta!={**base.meta,"split.tensors.count":912} or new.tensors.keys()!=src.tensors.keys()):
        raise ValueError("unexpected output structure")
    for name,t in new.tensors.items():
        t0 = src.tensors[name] if name in entries else base.tensors[name]
        offset = body+src.data+t0.offset-start if name in entries else t0.offset
        if (t.dims,t.kind,t.offset,t.size)!=(t0.dims,t0.kind,offset,t0.size):
            raise ValueError(name)
    if digest(partial)!=combined.hexdigest() or combined.hexdigest()!=EXPECTED["sha256"]:
        raise ValueError("read-back failed")
    os.link(PLE,TABLE)
    if not PLE.samefile(TABLE):
        raise ValueError("table hardlink failed")
    partial.replace(MODEL)
    report = dict(status="verified",source_url=URL,range_start=start,range_bytes=length,
                  source_header_sha256=digest(HEAD),target_sha256=original.hexdigest(),
                  table_sha256=EXPECTED["table_sha256"],sha256=combined.hexdigest(),
                  model_bytes=MODEL.stat().st_size,retained=len(base.tensors),
                  mtp_sha256={n:r["sha256_with_padding"] for n,r in entries.items()})
    REPORT.write_text(json.dumps(report,indent=2))
    print("verified rebuilt MTP model",report["sha256"],flush=True)
    for part in parts:
        part.unlink()
    PARTS.rmdir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-only",action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.fetch_only and not (TRUNK.is_file() and PLE.is_file()):
        ap.error("place both calibrated shards in benchmark/weights first")
    if not args.fetch_only and REPORT.is_file():
        info = json.loads(REPORT.read_bytes())
        if (info!=EXPECTED or not PLE.samefile(TABLE) or digest(MODEL)!=info["sha256"]
            or digest(TABLE)!=info["table_sha256"]):
            raise ValueError("invalid cached model")
        print("verified existing MTP model",info["sha256"])
        return
    src,entries,start,length = inventory()
    parts = download(start,length)
    verify(parts,src,entries)
    if not args.fetch_only:
        build(src,entries,start,length,parts)


if __name__ == "__main__":
    main()
