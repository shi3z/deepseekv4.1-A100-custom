#!/usr/bin/env python3
"""Build a tiny Qwen3.5 dense text checkpoint with random weights, for end-to-end pipeline tests.

The shapes keep every relation the architecture (and the GGUF converter) depends on -- the linear
attention's key/value head split, the gated attention's doubled q projection, the partial rope sections
-- so a run through `nariq.export` + `convert_hf_to_gguf.py` + `llama-cli` exercises the same code
paths as the 27B model in a few seconds.  The tokenizer is copied from a real checkpoint, so the vocab
stays 248320 and the embedding is the largest tensor.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

SRC = "/mnt/ssd/models/Qwen3.8-27B"


def config(hidden=512, inter=1024, layers=8, interval=4, hk=4, hv=16, hdim=32, heads=4, kv=2,
           head_dim=32, vocab=248320) -> dict:
    kinds = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]
    rope_dim = int(head_dim * 0.25)
    section = [rope_dim // 2 - 2, 1, 1]
    return {
        "architectures": ["Qwen3_5TextModel"], "model_type": "qwen3_5_text", "dtype": "bfloat16",
        "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": layers,
        "layer_types": kinds, "full_attention_interval": interval,
        "linear_num_key_heads": hk, "linear_num_value_heads": hv,
        "linear_key_head_dim": hdim, "linear_value_head_dim": hdim, "linear_conv_kernel_dim": 4,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": head_dim,
        "attn_output_gate": True, "output_gate_type": "swish", "attention_bias": False,
        "hidden_act": "silu", "rms_norm_eps": 1e-06, "vocab_size": vocab,
        "max_position_embeddings": 4096, "tie_word_embeddings": False, "use_cache": True,
        "bos_token_id": 248044, "eos_token_id": 248044, "partial_rotary_factor": 0.25,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                            "mrope_interleaved": True, "mrope_section": section,
                            "partial_rotary_factor": 0.25},
        "mamba_ssm_dtype": "float32", "initializer_range": 0.02,
    }


def weights(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h, inter, hk, hv, hd = (cfg["hidden_size"], cfg["intermediate_size"], cfg["linear_num_key_heads"],
                            cfg["linear_num_value_heads"], cfg["linear_key_head_dim"])
    heads, kv, head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    qkv = 2 * hd * hk + hd * hv

    def r(*shape, std=0.02):
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def one(*shape):
        return torch.ones(*shape, dtype=torch.bfloat16)

    t = {"model.language_model.embed_tokens.weight": r(cfg["vocab_size"], h),
         "lm_head.weight": r(cfg["vocab_size"], h),
         "model.language_model.norm.weight": one(h)}
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.language_model.layers.{i}."
        t[p + "input_layernorm.weight"] = one(h)
        t[p + "post_attention_layernorm.weight"] = one(h)
        t[p + "mlp.gate_proj.weight"] = r(inter, h)
        t[p + "mlp.up_proj.weight"] = r(inter, h)
        t[p + "mlp.down_proj.weight"] = r(h, inter)
        if kind == "linear_attention":
            t[p + "linear_attn.in_proj_qkv.weight"] = r(qkv, h)
            t[p + "linear_attn.in_proj_z.weight"] = r(hd * hv, h)
            t[p + "linear_attn.in_proj_a.weight"] = r(hv, h)
            t[p + "linear_attn.in_proj_b.weight"] = r(hv, h)
            t[p + "linear_attn.out_proj.weight"] = r(h, hd * hv)
            t[p + "linear_attn.conv1d.weight"] = r(qkv, 1, cfg["linear_conv_kernel_dim"])
            t[p + "linear_attn.A_log"] = r(hv)
            t[p + "linear_attn.dt_bias"] = r(hv)
            t[p + "linear_attn.norm.weight"] = one(hd)
        else:
            t[p + "self_attn.q_proj.weight"] = r(2 * heads * head_dim, h)
            t[p + "self_attn.k_proj.weight"] = r(kv * head_dim, h)
            t[p + "self_attn.v_proj.weight"] = r(kv * head_dim, h)
            t[p + "self_attn.o_proj.weight"] = r(h, heads * head_dim)
            t[p + "self_attn.q_norm.weight"] = one(head_dim)
            t[p + "self_attn.k_norm.weight"] = one(head_dim)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--src", default=SRC, help="checkpoint to copy the tokenizer from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    cfg = config()
    t = weights(cfg, args.seed)
    (args.dst / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(t, str(args.dst / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    (args.dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in t.values())},
         "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}}, indent=1))
    for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                  "special_tokens_map.json", "chat_template.jinja"):
        src = Path(args.src) / extra
        if src.exists():
            shutil.copy2(src, args.dst / extra)
    print(f"{args.dst}: {len(t)} tensors, "
          f"{sum(v.numel() for v in t.values()) / 1e6:.1f}M parameters, {cfg['num_hidden_layers']} layers")


if __name__ == "__main__":
    main()
