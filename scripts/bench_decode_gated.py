#!/usr/bin/env python3
"""Decode speed with a hard 'nobody else' check taken from the server's own /metrics (not from the log).
Before each repeat: wait until engine_phase=idle and active_decode_slots=0 for --quiet seconds.
During each repeat: poll /metrics every 0.25 s; the repeat is contended when
  - active_decode_slots ever exceeds the batch size, or
  - engine_phase is 'prefill' after our own first token (someone else is prefilling), or
  - a streamed request shows a gap > --gap s between tokens (stall, e.g. a foreign prefill).
Every repeat is appended to --audit as one JSON line with timestamps, polled maxima and GPU utilisation.
usage: bench_decode_gated.py --audit a.jsonl [--repeats 6] [--batches 1,4] [--max-tokens 400] [--out table.md]"""
import argparse, json, os, statistics as st, threading, time, urllib.request, concurrent.futures as cf

PROMPTS = {
    "code": "Write a complete Python implementation of an LRU cache with TTL support, type hints, docstrings and unit tests.",
    "prose": "Write an essay about how rivers shaped the growth of early cities.",
    "count": "Count from 1 to 200, comma separated.",
}

def metrics(port):
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5))
    except Exception:
        return None

def idle(m):
    return bool(m) and m.get("engine_phase") == "idle" and m.get("active_decode_slots", 1) == 0

def wait_idle(port, quiet, limit):
    end = time.time() + limit; since = None
    while time.time() < end:
        if idle(metrics(port)):
            since = since or time.time()
            if time.time() - since >= quiet:
                return True
        else:
            since = None
        time.sleep(0.25)
    return False

def gpu_sample():
    import subprocess
    try:
        o = subprocess.run(["nvidia-smi", "-i", "0,1,2,3", "--query-gpu=clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return [[x.strip() for x in l.split(",")] for l in o]
    except Exception:
        return []

def one(port, model, prompt, n, firsts):
    t_req = time.time(); times = []
    b = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"thinking_mode": "chat"}}).encode()
    first = last = None; toks = 0; gap = 0.0; gaps = []
    for l in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b,
                                    {"Content-Type": "application/json"}), timeout=900):
        if not l.startswith(b"data: ") or b"[DONE]" in l:
            continue
        d = json.loads(l[6:])
        if d.get("usage"):
            toks = d["usage"]["completion_tokens"]
        c = d.get("choices") or []
        if c and c[0].get("delta", {}).get("content"):
            now = time.time(); times.append(now)
            if first is None:
                first = now; firsts.append(now)
            else:
                gap = max(gap, now - last)
                if now - last > 0.5:
                    gaps.append((round(last - first, 2), round(now - last, 2)))     # (seconds after first token, gap length)
            last = now
    steady = 0.0
    if len(times) > 16 and toks:
        k = 8; steady = toks * (1 - k / len(times)) / (times[-1] - times[k])     # skip the first 8 chunks
    return toks, (last - first) if first else 0.0, gap, (first - t_req) if first else 0.0, steady, gaps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--model", default="deepseek-v4.1-flash-abliterated")
    ap.add_argument("--repeats", type=int, default=6); ap.add_argument("--batches", default="1,4")
    ap.add_argument("--max-tokens", type=int, default=400); ap.add_argument("--quiet", type=float, default=5)
    ap.add_argument("--gap", type=float, default=1.0); ap.add_argument("--wait-idle", type=int, default=3600)
    ap.add_argument("--prompts", default="code,prose,count"); ap.add_argument("--audit", required=True); ap.add_argument("--out", default="")
    a = ap.parse_args(); res = {}
    for batch in map(int, a.batches.split(",")):
        for name, p in [(k, PROMPTS[k]) for k in a.prompts.split(',')]:
            for r in range(a.repeats):
                ok = True if a.wait_idle == 0 else wait_idle(a.port, a.quiet, a.wait_idle)     # --wait-idle 0: measure as-is and only record the load
                if not ok:
                    print("never idle, giving up this repeat", flush=True); continue
                firsts = []; samples = []; stop = threading.Event()
                def poll():
                    while not stop.is_set():
                        m = metrics(a.port)
                        if m:
                            samples.append((time.time(), m.get("engine_phase"), m.get("active_decode_slots", 0),
                                            m.get("gpus", {}).get("utilization_percent", {})))
                        time.sleep(0.25)
                snap0 = metrics(a.port) or {}
                gs = []; gstop = threading.Event()
                def gpoll():
                    while not gstop.is_set():
                        gs.extend(gpu_sample()); gstop.wait(1.0)
                gth = threading.Thread(target=gpoll); gth.start()
                th = threading.Thread(target=poll); th.start(); t0 = time.time()
                with cf.ThreadPoolExecutor(batch) as ex:
                    out = list(ex.map(lambda i: one(a.port, a.model, p + (f" Variant {i}." if batch > 1 else ""), a.max_tokens, firsts), range(batch)))
                stop.set(); th.join(); gstop.set(); gth.join()
                snap1 = metrics(a.port) or {}
                def sn(m): return dict(phase=m.get("engine_phase"), active=m.get("active_decode_slots"), total_requests=m.get("total_requests"),
                                       active_clients=m.get("active_clients"), ram_pct=(m.get("system") or {}).get("ram_percent"), cpu_pct=(m.get("system") or {}).get("cpu_percent"))
                foreign = (snap1.get("total_requests", 0) - snap0.get("total_requests", 0)) - batch
                t_all = max(firsts) if len(firsts) == batch else 1e18
                max_act = max([s[2] for s in samples] or [0])
                foreign_prefill = sum(1 for s in samples if s[1] == "prefill" and s[0] > t_all)
                gap = max(o[2] for o in out)
                tot = sum(o[0] for o in out); dt = max(o[1] for o in out) or 1e-9
                gpu_max = max([max(s[3].values(), default=0) for s in samples] or [0])
                why = [x for x, c in (("slots>batch", max_act > batch), ("prefill-after-start", foreign_prefill > 0),
                                      ("token-gap", gap > a.gap)) if c]
                def f(i, fn, default=0.0):
                    v = []
                    for row in gs:
                        try: v.append(float(row[i]))
                        except Exception: pass
                    return round(fn(v), 1) if v else default
                thr = sorted({row[3] for row in gs if len(row) > 3})
                gap_events = [dict(at_s=g[0], gap_s=g[1], active_slots_then=[x[2] for x in samples if abs((x[0] - min(firsts)) - g[0]) <= 0.5][:3],
                                   phase_then=sorted({x[1] for x in samples if abs((x[0] - min(firsts)) - g[0]) <= 0.5}))
                              for o in out for g in o[5]] if firsts else []
                rec = dict(gap_events=gap_events, snap_before=sn(snap0), snap_after=sn(snap1), wall_s=round(time.time() - t0, 2), foreign_requests=foreign, ttft_s=round(max(o[3] for o in out), 2), steady_tok_s=round(sum(o[4] for o in out), 1),
                           sm_clock_min=f(0, min), temp_max=f(1, max), power_max=f(2, max), throttle=thr, gpu_samples=len(gs),t0=round(t0, 1), clock=time.strftime("%H:%M:%S"), batch=batch, prompt=name, rep=r,
                           tokens=tot, tok_s=round(tot / dt, 1), max_active_slots=max_act, foreign_prefill_samples=foreign_prefill,
                           max_token_gap_s=round(gap, 2), gpu_util_max=gpu_max, loadavg=os.getloadavg(), cpu_run_threads=int(open('/proc/loadavg').read().split()[3].split('/')[0]), polls=len(samples), contended_by=why, clean=not why)
                print(json.dumps(rec), flush=True); open(a.audit, "a").write(json.dumps(rec) + "\n")
                res.setdefault((batch, name), []).append(rec)
    L = ["| batch | prompt | n | clean | contended | clean median tok/s [Q1–Q3] | contended median |", "|---|---|---|---|---|---|---|"]
    for (b, n), rs in res.items():
        c = sorted(x["tok_s"] for x in rs if x["clean"]); d = [x["tok_s"] for x in rs if not x["clean"]]
        q = st.quantiles(c, n=4) if len(c) >= 2 else [c[0]] * 3 if c else None
        L.append(f"| {b} | {n} | {len(rs)} | {len(c)} | {len(d)} | " + (f"{st.median(c):.0f} [{q[0]:.0f}–{q[2]:.0f}]" if c else "-") +
                 f" | {st.median(d):.0f} |" if d else (f"{st.median(c):.0f} [{q[0]:.0f}–{q[2]:.0f}] | - |" if c else "- | - |"))
    t = "\n".join(L); print(t)
    if a.out:
        open(a.out, "w").write(t + "\n")

if __name__ == "__main__":
    main()
