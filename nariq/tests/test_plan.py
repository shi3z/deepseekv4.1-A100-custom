"""Phases 5, 7 and 10: the export plan, the calibration weighting and the bit allocation.

These are the parts with no bitstream to check against, so they are checked against their own
definitions: an allocation must meet its budget and order modules the way the objective says, and a
weighting must be the one the algebra calls for.
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nariq import export as X        # noqa: E402
from nariq import imatrix as IM      # noqa: E402
from nariq.tools import bit_plan     # noqa: E402

CONFIG = {"num_hidden_layers": 4, "hidden_size": 512, "intermediate_size": 1024,
          "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]}


class TestPlan(unittest.TestCase):
    def test_module_list_follows_the_layer_types(self):
        plan = X.plan_for(CONFIG, bits=3)
        linear = [k for k in plan.modules if k.startswith("layers.0.")]
        full = [k for k in plan.modules if k.startswith("layers.3.")]
        self.assertEqual(sorted(k.split(".", 2)[2] for k in linear),
                         sorted(["linear_attn.in_proj_a", "linear_attn.in_proj_b",
                                 "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                 "linear_attn.out_proj", "mlp.gate_proj", "mlp.up_proj",
                                 "mlp.down_proj"]))
        self.assertEqual(sorted(k.split(".", 2)[2] for k in full),
                         sorted(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                 "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]))
        self.assertEqual(len(plan.modules), 3 * 8 + 7)

    def test_embedding_and_head_are_optional(self):
        self.assertNotIn(X.EMBED_KEY, X.plan_for(CONFIG).modules)
        plan = X.plan_for(CONFIG, embed_bits=2, head_bits=3)
        self.assertEqual(plan.modules[X.EMBED_KEY], {"bits": 2, "rows_block": 0, "block_rule": "default"})
        self.assertEqual(plan.modules[X.HEAD_KEY]["bits"], 3)

    def test_record_key_strips_the_model_prefix(self):
        plan = X.plan_for(CONFIG, embed_bits=2)
        for name in ("model.language_model.layers.0.mlp.gate_proj.trellis",
                     "language_model.layers.0.mlp.gate_proj.su",
                     "model.layers.0.mlp.gate_proj.sv"):
            self.assertEqual(plan.record_key(name), "layers.0.mlp.gate_proj", name)
        self.assertIsNone(plan.record_key("model.language_model.layers.0.input_layernorm.weight"))
        self.assertEqual(plan.record_key("model.language_model.embed_tokens.trellis"), "embed_tokens")

    def test_block_rule(self):
        plan = X.plan_for(CONFIG, blocks="release")
        rec = plan.modules["layers.0.mlp.gate_proj"]
        self.assertEqual(X.module_blocks(rec, 17408, 5120), (1024, 128))     # the published choice
        rec = X.plan_for(CONFIG, blocks="default").modules["layers.0.mlp.gate_proj"]
        self.assertEqual(X.module_blocks(rec, 17408, 5120), (1024, 1024))
        self.assertEqual(X.module_blocks({"rows_block": 0}, 17408, 5120), (0, 1024))


class TestBands(unittest.TestCase):
    def test_reproduces_the_published_split(self):
        """16 bands over 248,320 tokens: twelve of 15,488 and four of 15,616, every fourth band."""
        sizes = X.band_sizes(248320, 16)
        self.assertEqual(sum(sizes), 248320)
        self.assertEqual(sizes.count(15488), 12)
        self.assertEqual(sizes.count(15616), 4)
        self.assertEqual([i for i, n in enumerate(sizes) if n == 15616], [3, 7, 11, 15])

    def test_always_sums_and_stays_a_multiple_of_the_unit(self):
        for vocab, bands, unit in ((2048, 3, 16), (1024, 4, 16), (248320, 8, 128), (248320, 1, 128),
                                   (4096, 5, 16), (65536, 7, 256)):
            sizes = X.band_sizes(vocab, bands, unit)
            self.assertEqual(sum(sizes), vocab, (vocab, bands, unit))
            self.assertEqual(len(sizes), bands)
            self.assertTrue(all(n % unit == 0 and n > 0 for n in sizes))
            self.assertLessEqual(max(sizes) - min(sizes), unit)

    def test_band_bits_repeat_the_last(self):
        self.assertEqual(X.band_bits("6,4,3,2", 16), [6, 4, 3, 2] + [2] * 12)
        self.assertEqual(X.band_bits("3", 4), [3, 3, 3, 3])
        self.assertEqual(X.band_bits("6,4,3,2", 2), [6, 4])
        with self.assertRaises(ValueError):
            X.band_bits("", 4)


class TestImportance(unittest.TestCase):
    def test_scale_is_the_weighting_the_algebra_asks_for(self):
        rng = np.random.default_rng(0)
        h = np.exp(rng.normal(0, 2, size=1024)).astype(np.float32)
        s = IM.importance_scale(h, alpha=1.0, clamp=1e9)
        # h_j * pre_j^2 is constant: that is the whole point
        prod = h * s ** 2
        self.assertLess(prod.std() / prod.mean(), 1e-5)
        self.assertAlmostEqual(float(np.exp(np.log(s).mean())), 1.0, places=5)

    def test_alpha_and_clamp(self):
        h = np.array([1e-6, 1.0, 1e6], dtype=np.float32)
        half = IM.importance_scale(h, alpha=0.5, clamp=1e9)
        full = IM.importance_scale(h, alpha=1.0, clamp=1e9)
        self.assertAlmostEqual(float(np.log(half[0] / half[2])), float(np.log(full[0] / full[2])) / 2, places=4)
        self.assertLessEqual(IM.importance_scale(h, clamp=4.0).max(), 4.0 + 1e-6)
        self.assertGreaterEqual(IM.importance_scale(h, clamp=4.0).min(), 0.25 - 1e-6)

    def test_module_lookup_falls_back_to_a_shared_input(self):
        stats = {"blk.3.ffn_gate.weight": np.ones(512, dtype=np.float32),
                 "blk.3.attn_qkv_gate.weight": np.full(512, 2.0, dtype=np.float32)}
        self.assertIsNotNone(IM.for_module(stats, "layers.3.mlp.up_proj", 512))     # via ffn_gate
        got = IM.for_module(stats, "layers.3.linear_attn.in_proj_a", 512)           # via the merged qkv
        self.assertEqual(float(got[0]), 2.0)
        self.assertIsNone(IM.for_module(stats, "layers.3.mlp.down_proj", 1024))     # no entry
        self.assertIsNone(IM.for_module(stats, "embed_tokens", 512))                # a row lookup


class TestAllocation(unittest.TestCase):
    def info(self, n=6):
        rng = np.random.default_rng(1)
        return {f"m{i}": {"energy": float(np.exp(rng.normal(0, 3))), "k": 512, "n": 512}
                for i in range(n)}

    def test_meets_the_budget_and_the_bounds(self):
        info = self.info()
        errors = {k: 0.13 for k in info}
        for target in (2.0, 2.5, 3.0, 4.5):
            bits = bit_plan.allocate(info, errors, 3.0, target, bits_min=2, bits_max=6)
            size = sum(info[k]["k"] * info[k]["n"] for k in info)
            got = sum(info[k]["k"] * info[k]["n"] * bits[k] for k in info) / size
            self.assertLessEqual(got, target + 1e-9, target)
            self.assertGreaterEqual(got, target - 1.0, target)
            self.assertTrue(all(2 <= b <= 6 for b in bits.values()))

    def test_more_important_modules_get_more_bits(self):
        info = {"big": {"energy": 1e6, "k": 512, "n": 512},
                "small": {"energy": 1e-6, "k": 512, "n": 512}}
        bits = bit_plan.allocate(info, {"big": 0.13, "small": 0.13}, 3.0, 3.0)
        self.assertGreater(bits["big"], bits["small"])

    def test_fixed_modules_are_kept(self):
        info = self.info(4)
        info["embed_tokens"] = {"energy": 1.0, "k": 512, "n": 4096}
        bits = bit_plan.allocate(info, {k: 0.13 for k in info}, 3.0, 3.0,
                                 fixed={"embed_tokens": 2})
        self.assertEqual(bits["embed_tokens"], 2)
        self.assertEqual(len(bits), len(info))


if __name__ == "__main__":
    unittest.main(verbosity=2)
