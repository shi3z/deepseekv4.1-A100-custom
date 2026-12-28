#!/usr/bin/env python3
"""Detect a damaged safetensors checkpoint before the server loads it.

  verify_checkpoint.py zeros    <ckpt>                      fast: flag tensors that are entirely zero
  verify_checkpoint.py structure <ckpt>                     header/index consistency: missing, truncated, size/shape mismatch
  verify_checkpoint.py nan      <ckpt> [--sample]           NaN/Inf (bf16/f16/f32), FP8-e4m3 NaN (0x7f/0xff), E8M0 scale 0xff
  verify_checkpoint.py hf       <ckpt> <repo> [--rev SHA]   right after a download: compare every file with the SHA-256 Hugging Face publishes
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

DT = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
      "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F4": 0.5, "F8_E8M0FNU": 1}

def cmd_structure(a):
    fs = shards(a.ckpt); rc = 0; seen = {}
    for f in fs:
        path = os.path.join(a.ckpt, f); size = os.path.getsize(path)
        try:
            hdr, base = header(path)
        except Exception as e:
            print(f"HEADER {f}: {e}"); rc = 1; continue
        spans = []
        for name, m in hdr.items():
            if name == "__metadata__":
                continue
            seen[name] = f
            x, y = m["data_offsets"]; n = 1
            for d in m["shape"]: n *= d
            es = DT.get(m["dtype"])
            if es is not None and int(n * es) != y - x:
                print(f"SHAPE {f}:{name} {m['dtype']}{m['shape']} != {y - x} bytes"); rc = 1
            if base + y > size:
                print(f"TRUNC {f}:{name} ends at {base + y} > file {size}"); rc = 1
            spans.append((x, y, name))
        spans.sort(); end = 0
        for x, y, name in spans:
            if x < end:
                print(f"OVERLAP {f}:{name}"); rc = 1
            end = max(end, y)
        if spans and base + end != size:
            print(f"TAIL {f}: data ends at {base + end}, file is {size}"); rc = 1
    ip = os.path.join(a.ckpt, "model.safetensors.index.json")
    if os.path.exists(ip):
        wm = json.load(open(ip))["weight_map"]
        for k, f in wm.items():
            if k not in seen:
                print(f"MISSING-TENSOR {k} (index says {f})"); rc = 1
            elif seen[k] != f:
                print(f"WRONG-SHARD {k}: index {f}, found {seen[k]}"); rc = 1
        for k in seen:
            if k not in wm:
                print(f"UNINDEXED {k}"); rc = 1
    else:
        print("no model.safetensors.index.json"); rc = 1
    print("OK" if rc == 0 else "FAILED", f"({len(fs)} shards, {len(seen)} tensors)")
    return rc

def _wide_nan(data, width, hi_mask_byte_idx, lo_idx, lo_bit):
    """Candidate scan for IEEE types: the top byte of every element is 0x7f/0xff only for exponent-all-ones
    patterns (plus a few finite ones); confirm candidates with the next byte.  Stdlib only."""
    top = data[width - 1::width]
    if not (top.count(0x7f) or top.count(0xff)):
        return False
    nxt = data[lo_idx::width]
    for i, t in enumerate(top):
        if t in (0x7f, 0xff) and (nxt[i] & lo_bit) == lo_bit:
            return True
    return False

def nan_tensors(path, sample):
    hdr, base = header(path); bad = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for name, m in hdr.items():
                if name == "__metadata__":
                    continue
                a, b = m["data_offsets"]; dt = m["dtype"]
                if b <= a:
                    continue
                if sample:
                    b = min(b, a + HEAD * 16)
                d = mm[base + a: base + b]
                if dt == "F8_E4M3":
                    hit = bool(d.count(0x7f) or d.count(0xff))
                elif dt in ("F8_E8M0", "F8_E8M0FNU"):
                    hit = bool(d.count(0xff))
                elif dt == "BF16":
                    hit = _bf16_hit(d)
                elif dt == "F16":
                    hit = _f16_hit(d)
                elif dt == "F32":
                    hit = _wide_nan(d, 4, 3, 2, 0x80)
                else:
                    continue
                if hit:
                    bad.append(name)
        finally:
            mm.close()
    return bad

def _bf16_hit(d):
    # bf16 = high 16 bits of f32: exponent = bits 14..7 -> top byte & 0x7f == 0x7f and low byte bit7 set
    top, lo = d[1::2], d[0::2]
    if not (top.count(0x7f) or top.count(0xff)):
        return False
    return any(t in (0x7f, 0xff) and (lo[i] & 0x80) for i, t in enumerate(top))

def _f16_hit(d):
    # f16 exponent = bits 14..10 -> top byte & 0x7c == 0x7c
    top = d[1::2]
    return any(top.count(v) for v in (0x7c, 0x7d, 0x7e, 0x7f, 0xfc, 0xfd, 0xfe, 0xff))

def cmd_nan(a):
    fs = shards(a.ckpt); bad = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f, r in zip(fs, ex.map(lambda x: nan_tensors(os.path.join(a.ckpt, x), a.sample), fs)):
            if r:
                bad[f] = r
    for f, r in bad.items():
        print(f"NAN {f}: {len(r)} tensors, e.g. {r[0]}")
    n = sum(map(len, bad.values()))
    print(f"tensors with NaN/Inf: {n} in {len(bad)}/{len(fs)} shards", "(sampled)" if a.sample else "")
    return 1 if n else 0

def cmd_hf(a):
    import subprocess                                      # curl -4: this box has no working IPv6, urllib hangs
    rev = a.rev or "main"
    url = f"https://huggingface.co/api/models/{a.repo}/tree/{rev}?recursive=1"
    items = json.loads(subprocess.run(["curl", "-4", "-sf", "--max-time", "60", url], capture_output=True, check=True).stdout)
    want = {os.path.basename(i["path"]) if "/" not in i["path"] else i["path"]: i for i in items if i.get("type") == "file"}
    rc = 0; todo = []
    for name, i in sorted(want.items()):
        path = os.path.join(a.ckpt, name)
        if not os.path.exists(path):
            print(f"MISSING {name}"); rc = 1; continue
        if os.path.getsize(path) != i["size"]:
            print(f"SIZE {name}: {os.path.getsize(path)} != {i['size']}"); rc = 1; continue
        if (i.get("lfs") or {}).get("oid"):
            todo.append((name, i["lfs"]["oid"]))          # git-only files (json) have no sha256 here; size check only
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for (name, oid), h in zip(todo, ex.map(lambda t: sha256(os.path.join(a.ckpt, t[0])), todo)):
            if h != oid:
                print(f"HASH {name}"); rc = 1
    print("OK" if rc == 0 else "FAILED", f"({len(want)} files in {a.repo}@{rev}, {len(todo)} hashed)")
    return rc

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
    for n, fn in (("zeros", cmd_zeros), ("hf", cmd_hf), ("structure", cmd_structure), ("nan", cmd_nan), ("manifest", cmd_manifest), ("check", cmd_check)):
        p = sp.add_parser(n); p.add_argument("ckpt"); p.add_argument("--jobs", type=int, default=8); p.set_defaults(fn=fn)
        if n == "hf": p.add_argument("repo"); p.add_argument("--rev", default="")
        if n == "nan": p.add_argument("--sample", action="store_true")
        if n == "manifest": p.add_argument("--out", default="")
        if n == "check": p.add_argument("--manifest", default="")
    a = ap.parse_args(); sys.exit(a.fn(a))

if __name__ == "__main__":
    main()
