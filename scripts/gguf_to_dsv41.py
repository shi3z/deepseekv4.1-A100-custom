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
            st = convert_layer(L, ck, gguf, G, a.out_dir, dev, lg)
            json.dump(lg[L], open(os.path.join(a.out_dir, f".layer{L:02d}.json"), "w"))
            print(f"[gpu{gpu}] layer {L:2d} done {st['secs']}s exact={st['exact_mxfp4']} nan_fb={st['nan_fallback']} {st}", flush=True)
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
    D = gdq(gguf, G["token_embd.weight"]).reshape(w.shape).to(dev) - w
    V = torch.linalg.svd(D, full_matrices=False)[2][:1].T
    T["embed.weight"] = ("BF16", w.shape, u8((w + (D @ V) @ V.T).to(torch.bfloat16)))
    del D, V, w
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
    assemble(a)


if __name__ == "__main__":
    main()
