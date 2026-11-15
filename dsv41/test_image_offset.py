# SPDX-License-Identifier: Apache-2.0
"""merge_image_embeddings must give the same embeddings whether a prompt is merged in one call or in
segments.  That equality is what lets _forward_prefill_segments drop its special "one giant forward from
0 to past the last image token" branch for image prompts (dsv41/engine.py) and segment them like any
other prompt.  Runs on the CPU with a fake ViT: no checkpoint, no GPU, no image file."""
import sys, torch
sys.path.insert(0, "/mnt/ssdraid/git/deepseekv4.1")
from dsv41.vision import VisionConfig, VisionTower, ImageInput, image_token_types, IMAGE, IMAGE_START, IMAGE_END

CFG = {"vision_n_layers": 2, "vision_dim": 64, "vision_n_heads": 4, "vision_inter_dim": 128,
       "vision_patch_size": 14, "vision_downsample_ratio": 3, "vision_max_n_token": 1024,
       "vision_min_pixels": 295936, "vision_rope_theta": 10000.0, "image_token_id": 129264, "dim": 32}

def build(n_images: int, starts, dim: int):
    tower = VisionTower(VisionConfig.from_cfg(CFG), device=torch.device("cpu"))
    tower.image_start.data = torch.full((dim,), 1.0)
    tower.image_end.data = torch.full((dim,), 3.0)
    tower.image_newline.data = torch.full((dim,), 2.0)
    imgs = []
    for k, st in enumerate(starts):
        types = image_token_types(3, 4)                      # 3x4 llm grid -> a span with newlines
        n_img = int((types == IMAGE).sum())
        img = ImageInput(start=st, patches=None, n_vit_h=0, n_vit_w=0, types=types)
        # stand in for the ViT: a distinct value per image token, so a misplaced token is visible
        img._embeds = torch.arange(1, n_img + 1, dtype=torch.float32).unsqueeze(1).repeat(1, dim) + 100 * k
        imgs.append(img)
    return tower, imgs

def run(seg: int):
    dim = CFG["dim"]
    types = image_token_types(3, 4)
    n = types.numel()
    starts = [7, 40 + n]                                     # one image early, one deep in the prompt
    S = starts[-1] + n + 11
    tower, imgs = build(2, starts, dim)
    h = torch.zeros((1, S, dim), dtype=torch.float32)
    if seg <= 0:
        tower.merge_image_embeddings(imgs, h)                # one call, offset 0
    else:
        for a in range(0, S, seg):                           # segments, absolute offset
            b = min(a + seg, S)
            tower.merge_image_embeddings(imgs, h[:, a:b], offset=a)
    return h, types, starts

def main():
    ref, types, starts = run(0)
    n = types.numel()
    assert (ref[0, starts[0]] == 1.0).all(), "image_start not written"
    assert (ref[0, starts[0] + n - 1] == 3.0).all(), "image_end not written"
    nz = int((ref[0].abs().sum(-1) > 0).sum())
    assert nz == 2 * n, f"wrote {nz} positions, expected {2 * n}"
    for seg in (1, 3, 8, 16, 17, 64, 1000):
        got, _, _ = run(seg)
        assert torch.equal(got, ref), f"segment size {seg} differs from the one-call merge"
        print(f"  segments of {seg:>4}: identical to the single call")
    # a segment with no image token must write nothing
    tower, imgs = build(2, starts, CFG["dim"])
    tail = torch.zeros((1, 5, CFG["dim"]), dtype=torch.float32)
    tower.merge_image_embeddings(imgs, tail, offset=starts[-1] + n + 3)
    assert torch.equal(tail, torch.zeros_like(tail)), "a text-only segment was written to"
    print("  a segment past every image: untouched")
    print("OK: merging in segments equals merging in one call")

if __name__ == "__main__":
    main()
