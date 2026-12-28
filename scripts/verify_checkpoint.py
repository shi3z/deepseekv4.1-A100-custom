#!/usr/bin/env python3
"""Detect a damaged safetensors checkpoint before the server loads it.

  verify_checkpoint.py zeros    <ckpt>                      fast: flag tensors that are entirely zero
  verify_checkpoint.py manifest <ckpt> [--out FILE]         write SHA-256 + size of every *.safetensors
  verify_checkpoint.py check    <ckpt> [--manifest FILE]    recompute and compare against the manifest

Why: one original shard (layer 8, 104 of 384 experts) once arrived with the right size but zeroed contents.
A size check cannot see that, a hash can, and `zeros` finds it without a manifest by reading only the first
64 KiB of each non-zero tensor.  Exit status is 1 when anything is wrong.  Run with `python -I`."""
import argparse, hashlib, json, mmap, os, struct, sys
import concurrent.futures as cf

CHUNK = 1 << 20
HEAD = 1 << 16

def shards(ck):
    return sorted(f for f in os.listdir(ck) if f.endswith(".safetensors"))

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n

def zero_tensors(path):
    """Names of tensors in `path` whose bytes are all zero (empty tensors are ignored)."""
    hdr, base = header(path)
    bad = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for name, m in hdr.items():
                if name == "__metadata__" or ".bias" in name:
                    continue                           # router biases (mtp.*.ffn.gate.bias[_vl]) are zero in the original
                a, b = m["data_offsets"]
                if b <= a:
                    continue
                a += base; b += base
                z = bytes(min(HEAD, b - a))
                if mm[a:a + len(z)] != z:
                    continue                       # first 64 KiB already has data: not an all-zero tensor
                pos, allzero = a, True
                while pos < b and allzero:
                    n = min(CHUNK, b - pos)
                    allzero = mm[pos:pos + n] == bytes(n)
                    pos += n
                if allzero:
                    bad.append(name)
        finally:
            mm.close()
    return bad

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK * 8)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def cmd_zeros(a):
    fs = shards(a.ckpt); bad = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f, r in zip(fs, ex.map(lambda x: zero_tensors(os.path.join(a.ckpt, x)), fs)):
            if r:
                bad[f] = r
    for f, r in bad.items():
        print(f"ZERO {f}: {len(r)} tensors, e.g. {r[0]}")
    n = sum(map(len, bad.values()))
    print(f"zero-filled tensors: {n} in {len(bad)}/{len(fs)} shards")
    return 1 if n else 0

def cmd_manifest(a):
    fs = shards(a.ckpt)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        hs = list(ex.map(lambda x: sha256(os.path.join(a.ckpt, x)), fs))
    man = {f: {"sha256": h, "size": os.path.getsize(os.path.join(a.ckpt, f))} for f, h in zip(fs, hs)}
    out = a.out or os.path.join(a.ckpt, "SHA256SUMS.json")
    json.dump(man, open(out, "w"), indent=1)
    print(f"wrote {out} ({len(man)} shards)")
    return 0

def cmd_check(a):
    mp = a.manifest or os.path.join(a.ckpt, "SHA256SUMS.json")
    man = json.load(open(mp)); fs = shards(a.ckpt); rc = 0
    for f in sorted(set(man) - set(fs)):
        print(f"MISSING {f}"); rc = 1
    for f in sorted(set(fs) - set(man)):
        print(f"UNLISTED {f}"); rc = 1
    todo = [f for f in fs if f in man]
    for f in todo:
        if os.path.getsize(os.path.join(a.ckpt, f)) != man[f]["size"]:
            print(f"SIZE {f}"); rc = 1
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f, h in zip(todo, ex.map(lambda x: sha256(os.path.join(a.ckpt, x)), todo)):
            if h != man[f]["sha256"]:
                print(f"HASH {f}"); rc = 1
    print("OK" if rc == 0 else "FAILED", f"({len(todo)} shards checked)")
    return rc

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n, fn in (("zeros", cmd_zeros), ("manifest", cmd_manifest), ("check", cmd_check)):
        p = sp.add_parser(n); p.add_argument("ckpt"); p.add_argument("--jobs", type=int, default=8); p.set_defaults(fn=fn)
        if n == "manifest": p.add_argument("--out", default="")
        if n == "check": p.add_argument("--manifest", default="")
    a = ap.parse_args(); sys.exit(a.fn(a))

if __name__ == "__main__":
    main()
