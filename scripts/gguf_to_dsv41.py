#!/usr/bin/env python3
"""Rebuild an abliterated dsv41 safetensors checkpoint from orcarouter's Mix-256G GGUF.

Why not a plain dequantize-everything conversion: the GGUF stores most experts as IQ2_S/IQ3_XXS and
dense matrices as Q5_K/Q6_K, so dequantizing and re-encoding to FP4/FP8 would stack a second codec
on top of a coarse first one.  Comparing the GGUF to the original DeepSeek-V4.1-Flash-1214 shows the
abliteration only touched the matrices that write the residual stream (attn wo_b, shared-expert w2,
routed-expert w2, token embedding).  Everything else (norms, router, hc_*, w1/w3, q/kv/wo_a ...) is
bit-identical to the original wherever the GGUF is lossless, so those tensors are taken from the
original shards untouched (hard-linked into the output dir).

For the edited matrices the edit is low rank, so we keep the original weight and add only the
low-rank part of (gguf - original), which removes most of the GGUF codec noise:
    W' = W + U_k U_k^T (W_gguf - W)
Routed-expert w2 in layers whose GGUF experts are MXFP4 are lossless and used exactly.

--full skips that reconstruction: every quantized tensor, the Engram tables included, is dequantized from
the GGUF and re-encoded (e4m3 / MXFP4 / BF16), a second lossy codec on top of the GGUF's.

The token embedding gets the same treatment (rank 1); aligner.w2 and the image markers come from the
GGUF's BF16 mmproj, which is lossless.

One run produces a complete checkpoint: the per-layer model-edit-LL.safetensors, model-edit-extra,
hard links to the original shards (same filesystem required), the other files of the original dir and a
rewritten index.  --assemble-only redoes everything after the per-layer conversion.

Usage: gguf_to_dsv41.py --gguf-dir D --orig-dir D --out-dir D [--gpus 4,5,6,7] [--layers 0-39]
Run with an isolated interpreter; this script inserts the site-packages / gguf-py paths itself.
"""
import argparse, glob, json, os, shutil, struct, sys, time, traceback
sys.path.insert(0, "/home/shi3z/.local/lib/python3.10/site-packages")
sys.path.insert(0, "/mnt/ssdraid/git/deepseekv4.1")
sys.path.insert(0, "/mnt/ssd/src/llama.cpp-b13263/gguf-py")
import numpy as np
import torch
import torch.multiprocessing as mp

LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
MAGS = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
THR = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])
K_DENSE, K_EXP = 4, 12


def open_gguf(d):
    import gguf
    G = {}
    for f in sorted(glob.glob(os.path.join(d, "Mix-256G", "*.gguf"))):
        for t in gguf.GGUFReader(f).tensors:
            G[t.name] = t
    return gguf, G


def gdq(gguf, t, sl=None):
    data = t.data if sl is None else t.data[sl]
    return torch.from_numpy(np.asarray(gguf.quants.dequantize(data, t.tensor_type))).float()


def fp8_dequant(w, s):
    sf = torch.exp2(s.float() - 127)
    return w.float() * sf.repeat_interleave(w.shape[0] // sf.shape[0], 0).repeat_interleave(w.shape[1] // sf.shape[1], 1)


def fp8_requant_with_scale(x, s):
    sf = torch.exp2(s.float() - 127)
    sf = sf.repeat_interleave(x.shape[0] // sf.shape[0], 0).repeat_interleave(x.shape[1] // sf.shape[1], 1)
    return (x / sf).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def fp4_dequant(p, s):
    p = p.view(torch.uint8)
    v = torch.stack([LUT[(p & 15).long()], LUT[(p >> 4).long()]], -1).reshape(p.shape[0], -1)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, 1)


def fp4_quant(x, sbyte):
    """x [R,C] fp32, sbyte [R,C/32] e8m0 bytes -> packed int8 [R,C/2]"""
    sf = torch.exp2(sbyte.float() - 127).repeat_interleave(32, 1)
    y = x / sf
    idx = torch.bucketize(y.abs().contiguous(), THR.to(y.device))
    code = (idx + 8 * (y < 0).long()).to(torch.uint8)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).view(torch.int8)


def fp4_quant_derived(x):
    g = x.reshape(x.shape[0], -1, 32)
    amax = g.abs().amax(-1)
    e = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 6.0)).clamp(-127, 127)
    sbyte = torch.where(amax > 0, e + 127, torch.full_like(e, 127)).to(torch.uint8)
    return fp4_quant(x, sbyte), sbyte


def fp8_quant_derived(x):
    """x [R,C] fp32 -> (e4m3 bytes, e8m0 bytes per 32x32 block)"""
    g = x.reshape(x.shape[0] // 32, 32, x.shape[1] // 32, 32)
    amax = g.abs().amax((1, 3))
    e = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448.0)).clamp(-127, 127)
    sbyte = torch.where(amax > 0, e + 127, torch.full_like(e, 127)).to(torch.uint8)
    return fp8_requant_with_scale(x, sbyte), sbyte


def check_close(name, new, orig):
    """A wrong name or layout mapping shows up as an unrelated tensor; codec noise plus the edit does not."""
    rel = float((new - orig).norm() / orig.norm().clamp_min(1e-30))
    if not rel < 0.6:
        raise RuntimeError(f"{name}: relative difference {rel:.3f} from the original -- wrong mapping or corrupt data")
    return rel


FULL_FP8 = [("attn_q_a", "attn.wq_a"), ("attn_q_b", "attn.wq_b"), ("attn_kv", "attn.wkv"), ("attn_output_a", "attn.wo_a"),
            ("attn_output_b", "attn.wo_b"), ("ffn_gate_shexp", "ffn.shared_experts.w1"),
            ("ffn_up_shexp", "ffn.shared_experts.w3"), ("ffn_down_shexp", "ffn.shared_experts.w2"),
            ("indexer.attn_q_b", "attn.indexer.wq_b"), ("engram_kv", "engram.wkv")]
FULL_BF16 = [("attn_compressor_kv", "attn.compressor.wkv"), ("attn_compressor_gate", "attn.compressor.wgate")]


def convert_layer_full(L, ck, gguf, G, out_dir, dev, log):
    """Every quantized tensor of the layer from the GGUF alone (the lossless ones equal the original already)."""
    T, rels, t0 = {}, {}, time.time()
    for gn, hn in FULL_FP8:
        g = G.get(f"blk.{L}.{gn}.weight")
        if g is None:
            continue
        name = f"layers.{L}.{hn}"
        orig = fp8_dequant(ck.get(name + ".weight"), ck.get(name + ".scale")).to(dev)
        x = gdq(gguf, g).reshape(orig.shape).to(dev)
        rels[hn] = round(check_close(name, x, orig), 4)
        q, sb = fp8_quant_derived(x)
        T[name + ".weight"] = ("F8_E4M3", orig.shape, u8(q))
        T[name + ".scale"] = ("F8_E8M0", sb.shape, u8(sb))
    for gn, hn in FULL_BF16:
        g = G.get(f"blk.{L}.{gn}.weight")
        if g is None:
            continue
        name = f"layers.{L}.{hn}.weight"
        orig = ck.get(name).float().to(dev)
        x = gdq(gguf, g).reshape(orig.shape).to(dev)
        rels[hn] = round(check_close(name, x, orig), 4)
        T[name] = ("BF16", orig.shape, u8(x.to(torch.bfloat16)))
    for gn, wn in [("ffn_gate_exps", "w1"), ("ffn_up_exps", "w3"), ("ffn_down_exps", "w2")]:
        gt = G[f"blk.{L}.{gn}.weight"]
        for e in range(384):
            name = f"layers.{L}.ffn.experts.{e}.{wn}"
            ws, ss = ck.get(name + ".weight"), ck.get(name + ".scale")
            x = gdq(gguf, gt, e).reshape(ws.shape[0], -1).to(dev)
            if not torch.isfinite(x).all():
                raise RuntimeError(f"{name}: non-finite values in the GGUF")
            if e % 96 == 0:
                rels[f"{wn}.{e}"] = round(check_close(name, x, fp4_dequant(ws, ss).to(dev)), 4)
            q, sb = fp4_quant_derived(x)
            T[name + ".weight"] = ("I8", ws.shape, u8(q))
            T[name + ".scale"] = ("F8_E8M0", ss.shape, u8(sb))
    path = os.path.join(out_dir, f"model-edit-{L:02d}.safetensors")
    write_safetensors(path, T)
    st = {"secs": round(time.time() - t0), "max_rel": max(rels.values()), "tensors": len(T)}
    log[L] = {"file": os.path.basename(path), "names": list(T.keys()), "rel": rels, **st}
    return st


ENGRAM_LAYERS = (1, 14)   # per_layer_token_embd holds their tables back to back
_ENG = {}


def _engram_chunk(job):
    path, r0, r1, g0, woff, soff = job
    gguf, G = _ENG["gguf"]
    t = G["per_layer_token_embd.weight"]
    x = torch.from_numpy(np.array(gguf.quants.dequantize(t.data[g0:g0 + r1 - r0], t.tensor_type), dtype=np.float32))
    g = x.reshape(x.shape[0], -1, 32)
    amax = g.abs().amax(-1)
    e = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448.0)).clamp(-127, 127)
    sb = torch.where(amax > 0, e + 127, torch.full_like(e, 127))
    q = (x / torch.exp2(sb - 127).repeat_interleave(32, 1)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    fd = os.open(path, os.O_WRONLY)
    try:
        for data, off in ((q.numpy(), woff + r0 * 256), (sb.to(torch.uint8).numpy(), soff + r0 * 8)):
            view = memoryview(data).cast("B")
            while view:
                n = os.pwrite(fd, view, off)
                view, off = view[n:], off + n
    finally:
        os.close(fd)
    return r1 - r0


def convert_engram(a, workers=24, chunk=1_000_000):
    """The n-gram tables (~190 GiB of e4m3): preallocate each file, then fill it in row chunks."""
    from dsv41.stio import Checkpoint
    ck = Checkpoint(a.orig_dir)
    _ENG["gguf"] = open_gguf(a.gguf_dir)
    gguf, G = _ENG["gguf"]
    rows = [ck.meta(f"layers.{L}.engram.embed.weight")[1][0] for L in ENGRAM_LAYERS]
    if sum(rows) != G["per_layer_token_embd.weight"].data.shape[0]:
        sys.exit("per_layer_token_embd does not match the Engram tables of the original")
    base, patches = 0, []
    for L, n in zip(ENGRAM_LAYERS, rows):
        wn, sn = f"layers.{L}.engram.embed.weight", f"layers.{L}.engram.embed.scale"
        t = G["per_layer_token_embd.weight"]
        probe = torch.from_numpy(np.array(gguf.quants.dequantize(t.data[base:base + 1000], t.tensor_type), dtype=np.float32))
        ref = ck.get(wn, rows=slice(0, 1000)).float() * torch.exp2(ck.get(sn, rows=slice(0, 1000)).float() - 127).repeat_interleave(32, 1)
        check_close(wn, probe, ref)
        hdr = {wn: {"dtype": "F8_E4M3", "shape": [n, 256], "data_offsets": [0, n * 256]},
               sn: {"dtype": "F8_E8M0", "shape": [n, 8], "data_offsets": [n * 256, n * 264]}}
        h = json.dumps(hdr, separators=(",", ":")).encode()
        h += b" " * ((8 - len(h) % 8) % 8)
        fn = f"model-engram-{L:02d}.safetensors"
        path = os.path.join(a.out_dir, fn)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h))); f.write(h)
            f.truncate(8 + len(h) + n * 264)
        start = 8 + len(h)
        jobs = [(path, r, min(r + chunk, n), base + r, start, start + n * 256) for r in range(0, n, chunk)]
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            done = sum(pool.imap_unordered(_engram_chunk, jobs))
        if done != n:
            sys.exit(f"engram layer {L}: wrote {done} of {n} rows")
        print(f"engram layer {L}: {n} rows in {time.time() - t0:.0f}s", flush=True)
        patches.append((fn, [wn, sn]))
        base += n
    with open(os.path.join(a.out_dir, ".engram.json"), "w") as f:
        json.dump(patches, f)


def lowrank_proj(D, k, side="left"):
    if side == "left":
        U = torch.linalg.svd(D, full_matrices=False)[0][:, :k]
        return U, None
    V = torch.linalg.svd(D, full_matrices=False)[2][:k].T
    return None, V


def write_safetensors(path, tensors):
    """tensors: dict name -> (dtype_str, shape, bytes-like uint8 tensor)"""
    hdr, off = {}, 0
    for n, (dt, sh, buf) in tensors.items():
        nb = buf.numel()
        hdr[n] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for n, (dt, sh, buf) in tensors.items():
            f.write(buf.contiguous().cpu().numpy().tobytes())
    os.replace(tmp, path)


def u8(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def convert_layer(L, ck, gguf, G, out_dir, dev, log):
    T, st = {}, {}
    t0 = time.time()
    # ---- dense residual writers: attn wo_b, shared-expert w2
    for hn, gn in [("attn.wo_b", "attn_output_b"), ("ffn.shared_experts.w2", "ffn_down_shexp")]:
        w, s = ck.get(f"layers.{L}.{hn}.weight"), ck.get(f"layers.{L}.{hn}.scale")
        a = fp8_dequant(w, s).to(dev)
        b = gdq(gguf, G[f"blk.{L}.{gn}.weight"]).reshape(a.shape).to(dev)
        D = b - a
        U, _ = lowrank_proj(D, K_DENSE)
        a2 = a + U @ (U.T @ D)
        T[f"layers.{L}.{hn}.weight"] = ("F8_E4M3", w.shape, u8(fp8_requant_with_scale(a2, s.to(dev))))
        T[f"layers.{L}.{hn}.scale"] = ("F8_E8M0", s.shape, u8(s))
        sv = torch.linalg.svdvals(D)[:4].tolist()
        st[hn] = {"sv": [round(x, 3) for x in sv], "delta_rel": float((a2 - a).norm() / a.norm())}
    # ---- routed experts w2
    gt = G[f"blk.{L}.ffn_down_exps.weight"]
    exact = gt.tensor_type.name == "MXFP4"
    n_exp = 384
    nan_fb = 0
    if not exact:
        C = torch.zeros(5120, 5120, device=dev)
        cache = {}
        for e in range(n_exp):
            a = fp4_dequant(ck.get(f"layers.{L}.ffn.experts.{e}.w2.weight"), ck.get(f"layers.{L}.ffn.experts.{e}.w2.scale")).to(dev)
            b = gdq(gguf, gt, e).reshape(a.shape).to(dev)
            if not torch.isfinite(b).all():
                cache[e] = None; nan_fb += 1; continue
            D = b - a
            C += D @ D.T
            cache[e] = b.half().cpu()
        ev, evec = torch.linalg.eigh(C)
        U = evec[:, -K_EXP:]
        st["exp_eig_top"] = [round(x, 2) for x in ev[-5:].tolist()]
    for e in range(n_exp):
        ws = ck.get(f"layers.{L}.ffn.experts.{e}.w2.weight"); ss = ck.get(f"layers.{L}.ffn.experts.{e}.w2.scale")
        if exact:
            b = gdq(gguf, gt, e).reshape(ws.shape[0], -1)
            if not torch.isfinite(b).all():
                T[f"layers.{L}.ffn.experts.{e}.w2.weight"] = ("I8", ws.shape, u8(ws)); T[f"layers.{L}.ffn.experts.{e}.w2.scale"] = ("F8_E8M0", ss.shape, u8(ss)); nan_fb += 1; continue
            q, sb = fp4_quant_derived(b.to(dev))
        else:
            if cache[e] is None:
                T[f"layers.{L}.ffn.experts.{e}.w2.weight"] = ("I8", ws.shape, u8(ws)); T[f"layers.{L}.ffn.experts.{e}.w2.scale"] = ("F8_E8M0", ss.shape, u8(ss)); continue
            a = fp4_dequant(ws, ss).to(dev); b = cache[e].to(dev).float()
            a2 = a + U @ (U.T @ (b - a))
            q, sb = fp4_quant(a2, ss.to(dev)), ss
        T[f"layers.{L}.ffn.experts.{e}.w2.weight"] = ("I8", ws.shape, u8(q))
        T[f"layers.{L}.ffn.experts.{e}.w2.scale"] = ("F8_E8M0", ss.shape, u8(sb))
    st["exact_mxfp4"] = exact; st["nan_fallback"] = nan_fb
    path = os.path.join(out_dir, f"model-edit-{L:02d}.safetensors")
    write_safetensors(path, T)
    st["secs"] = round(time.time() - t0)
    log[L] = {"file": os.path.basename(path), "names": list(T.keys()), **st}
    return st


def worker(rank, gpu, layers, a):
    try:
        from dsv41.stio import Checkpoint
        dev = f"cuda:{gpu}"
        torch.cuda.set_device(gpu)
        ck = Checkpoint(a.orig_dir)
        gguf, G = open_gguf(a.gguf_dir)
        for L in layers[rank::len(a.gpu_list)]:
            lg = {}
            st = (convert_layer_full if a.full else convert_layer)(L, ck, gguf, G, a.out_dir, dev, lg)
            json.dump(lg[L], open(os.path.join(a.out_dir, f".layer{L:02d}.json"), "w"))
            print(f"[gpu{gpu}] layer {L:2d} done {st}", flush=True)
    except Exception:
        traceback.print_exc(); sys.exit(1)


def link_original(orig_dir, out_dir):
    """Everything of the original checkpoint but its index: shards hard-linked, the rest (encoding/ ...) copied."""
    for name in os.listdir(orig_dir):
        src, dst = os.path.join(orig_dir, name), os.path.join(out_dir, name)
        if name == "model.safetensors.index.json" or os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        elif name.endswith(".safetensors"):
            os.link(src, dst)
        else:
            shutil.copy(src, dst)


def convert_extra(a, out_dir, dev):
    """Token embedding (residual rows: keep the original, add the top right-singular part of the difference),
    plus the vision-side tensors the abliteration edited, taken from the mmproj."""
    from dsv41.stio import Checkpoint
    ck = Checkpoint(a.orig_dir)
    gguf, G = open_gguf(a.gguf_dir)
    T = {}
    w = ck.get("embed.weight").float().to(dev)
    x = gdq(gguf, G["token_embd.weight"]).reshape(w.shape).to(dev)
    if a.full:
        check_close("embed.weight", x, w)
        T["embed.weight"] = ("BF16", w.shape, u8(x.to(torch.bfloat16)))
        h = ck.get("head.weight").float().to(dev)
        y = gdq(gguf, G["output.weight"]).reshape(h.shape).to(dev)
        check_close("head.weight", y, h)
        T["head.weight"] = ("BF16", h.shape, u8(y.to(torch.bfloat16)))
    else:
        D = x - w
        V = torch.linalg.svd(D, full_matrices=False)[2][:1].T
        T["embed.weight"] = ("BF16", w.shape, u8((w + (D @ V) @ V.T).to(torch.bfloat16)))
    mm = glob.glob(os.path.join(a.gguf_dir, "mmproj-*-BF16.gguf"))
    if len(mm) != 1:
        sys.exit(f"expected exactly one BF16 mmproj in {a.gguf_dir}, found {mm}")
    M = {t.name: t for t in gguf.GGUFReader(mm[0]).tensors}
    for gn, hn in [("mm.2.weight", "aligner.w2.weight"), ("v.token_embd.img_start", "image_start"),
                   ("v.token_embd.img_end", "image_end"), ("v.image_newline", "image_newline")]:
        y = ck.get(hn).float()
        x = gdq(gguf, M[gn]).reshape(y.shape)
        if float((x - y).norm() / y.norm()) > 1e-4:
            T[hn] = ("BF16", y.shape, u8(x.to(torch.bfloat16)))
    write_safetensors(os.path.join(out_dir, "model-edit-extra.safetensors"), T)
    return list(T)


def assemble(a):
    missing = [L for L in range(40) if not os.path.exists(os.path.join(a.out_dir, f".layer{L:02d}.json"))]
    if missing:
        print(f"not assembling: layers {missing} are not converted yet", flush=True)
        return
    link_original(a.orig_dir, a.out_dir)
    with open(os.path.join(a.orig_dir, "model.safetensors.index.json")) as f:
        idx = json.load(f)
    patches = []
    for L in range(40):
        with open(os.path.join(a.out_dir, f".layer{L:02d}.json")) as f:
            j = json.load(f)
        patches.append((j["file"], j["names"]))
    if a.full:
        with open(os.path.join(a.out_dir, ".engram.json")) as f:
            patches += [tuple(p) for p in json.load(f)]
    patches.append(("model-edit-extra.safetensors", convert_extra(a, a.out_dir, f"cuda:{a.gpu_list[0]}")))
    for fn, names in patches:
        for n in names:
            if n not in idx["weight_map"]:
                sys.exit(f"{n} is not in the original index")
            idx["weight_map"][n] = fn
    path = os.path.join(a.out_dir, "model.safetensors.index.json")
    with open(path + ".tmp", "w") as f:
        json.dump(idx, f)
    os.replace(path + ".tmp", path)
    print(f"checkpoint complete: {a.out_dir} ({sum(len(n) for _, n in patches)} tensors replaced)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf-dir", required=True); p.add_argument("--orig-dir", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--gpus", default="4,5,6,7"); p.add_argument("--layers", default="0-39")
    p.add_argument("--full", action="store_true",
                   help="dequantize every quantized tensor from the GGUF instead of the low-rank reconstruction")
    p.add_argument("--assemble-only", action="store_true", help="skip the per-layer conversion")
    a = p.parse_args()
    a.gpu_list = [int(x) for x in a.gpus.split(",")]
    lo, _, hi = a.layers.partition("-")
    layers = list(range(int(lo), int(hi or lo) + 1))
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.realpath(a.out_dir) == os.path.realpath(a.orig_dir):
        sys.exit("--out-dir must not be the original checkpoint")
    if a.assemble_only:
        assemble(a)
        return
    for L in layers:   # a marker from an earlier run must not hide a worker that dies in this one
        marker = os.path.join(a.out_dir, f".layer{L:02d}.json")
        if os.path.exists(marker):
            os.remove(marker)
    mp.set_start_method("spawn")
    ps = [mp.Process(target=worker, args=(i, g, layers, a)) for i, g in enumerate(a.gpu_list)]
    [x.start() for x in ps]; [x.join() for x in ps]
    lost = [L for L in layers if not os.path.exists(os.path.join(a.out_dir, f".layer{L:02d}.json"))]
    if lost or any(x.exitcode for x in ps):
        sys.exit(f"worker failed (exit codes {[x.exitcode for x in ps]}), layers not converted: {lost}")
    if a.full:
        convert_engram(a)
    assemble(a)


if __name__ == "__main__":
    main()
