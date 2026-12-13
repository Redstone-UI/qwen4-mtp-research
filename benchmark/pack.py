"""Pack one complete chat run into a portable JSONL file."""
import argparse
import json
from pathlib import Path


def pack(folder, out):
    rows = []
    for i in range(1, 41):
        r = json.loads((folder/f"{i:02}.json").read_bytes())
        if r["id"] != f"{i:02}" or "reference" in r:
            raise ValueError("Unexpected case")
        r["name"] = r["id"]
        r.setdefault("experts", 14)
        rows.append(json.dumps(r, separators=(",", ":")))
    out.write_bytes(("\n".join(rows)+"\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pack(a.folder, a.out)
