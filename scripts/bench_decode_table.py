#!/usr/bin/env python3
"""Decode speed table with fixed conditions, repeated, split by whether anyone else was using the server.
usage: bench_decode_table.py --log SERVER_LOG [--port 8000] [--repeats 5] [--max-tokens 400] [--out table.md]
Fixed: temperature 0, chat mode, same prompts, batch 1 and batch 4 (identical prompts + a variant tag).
A repeat counts as 'clean' when the server log shows exactly the requests this script sent in that window
(count of '[chat] START'); otherwise it is 'contended' and reported separately.  DSpark width (--mtp) is a
server start-up flag, so the table records only what the caller passes in --mtp-label."""
import argparse, json, statistics, time, urllib.request, concurrent.futures as cf

PROMPTS = {
    "code": "Write a complete Python implementation of an LRU cache with TTL support, type hints, docstrings and unit tests.",
    "prose": "Write an essay about how rivers shaped the growth of early cities.",
    "count": "Count from 1 to 200, comma separated.",
}

def one(port, model, prompt, n):
    b = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"thinking_mode": "chat"}}).encode()
    first = last = None; toks = 0
    for l in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b,
                                    {"Content-Type": "application/json"}), timeout=900):
        if not l.startswith(b"data: ") or b"[DONE]" in l:
            continue
        d = json.loads(l[6:])
        if d.get("usage"):
            toks = d["usage"]["completion_tokens"]
        c = d.get("choices") or []
        if c and c[0].get("delta", {}).get("content"):
            last = time.time(); first = first or last
    return toks, (last - first) if first else 0.0

def starts(log):
    n = 0
    with open(log, "rb") as f:
        for l in f:
            if b"[chat] START" in l:
                n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="deepseek-v4.1-flash-abliterated"); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=400); ap.add_argument("--mtp-label", default="mtp3")
    ap.add_argument("--out", default="")
    a = ap.parse_args(); res = {}
    for batch in (1, 4):
        for name, p in PROMPTS.items():
            for r in range(a.repeats):
                s0 = starts(a.log); t0 = time.time()
                with cf.ThreadPoolExecutor(batch) as ex:
                    out = list(ex.map(lambda i: one(a.port, a.model, p + (f" Variant {i}." if batch > 1 else ""), a.max_tokens), range(batch)))
                time.sleep(1.0)
                clean = (starts(a.log) - s0) == batch
                tot = sum(t for t, _ in out); dt = max(d for _, d in out) or 1e-9
                res.setdefault((batch, name, clean), []).append(tot / dt)   # aggregate tok/s over the slowest stream
    lines = [f"| batch | prompt | {a.mtp_label} clean: median tok/s (n) | contended: median tok/s (n) |", "|---|---|---|---|"]
    for batch in (1, 4):
        for name in PROMPTS:
            cell = []
            for clean in (True, False):
                v = res.get((batch, name, clean), [])
                cell.append(f"{statistics.median(v):.1f} ({len(v)})" if v else "-")
            lines.append(f"| {batch} | {name} | {cell[0]} | {cell[1]} |")
    txt = "\n".join(lines); print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")

if __name__ == "__main__":
    main()
