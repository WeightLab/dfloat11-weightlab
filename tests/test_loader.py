"""CPU test of the loader on transformers 5 (REVIEW_2026-12-12.md C5, D19): a tiny Qwen3-MoE model with random
weights is compressed in the per-expert layout of transformers 4 (one DFloat11 unit per expert, as the official MoE
releases are), loaded into transformers 5's fused-experts model by `DFloat11Model.from_pretrained`, and its logits
compared bit for bit with the source model's. This covers the key renaming, the fused-expert plan and hook, the
split of attention units, and the 8 zero bytes the loader appends to `gaps`.

No GPU: `compress_model` runs without its GPU check, and `_decode_unit` is replaced by a CPU decode of each unit with
tests/reference.py (DFloat11's own decoding, window by window), so the kernels are not under test here.

Mutants (tests/MUTANTS.md, L1-L7): the `gaps` padding removed; the decoded expert not copied into the fused
parameter; the fused-expert plan never found; the base-model prefix not stripped (L4) or not added (L5); no `break`
after the first matching pattern (L6); a unit missing a field not reported (L7).

    python -m unittest tests.test_loader
"""
import copy
import json
import os
import tempfile
import unittest

import numpy as np

from . import _stubs

FIELDS = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps")


def cpu_decode(module, threads_per_block=None, bytes_per_thread=None):
    """The unit's BF16 weights, decoded on the CPU by tests/reference.py."""
    import torch

    from .reference import GROUP, decode_group

    t = {k: getattr(module, k).detach().cpu().numpy() for k in FIELDS}
    out = np.zeros(t["sign_mantissa"].size, np.uint16)
    n_groups = -(-((t["encoded_exponent"].size + 7) // 8) // GROUP)
    for g in range(n_groups):
        first, vals, _ = decode_group(t, g)
        out[first:first + vals.size] = vals
    return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)


class Loader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import transformers
        except ImportError:
            raise unittest.SkipTest("SKIP: transformers is not installed")
        if int(transformers.__version__.split(".")[0]) < 5:
            raise unittest.SkipTest(f"SKIP: needs transformers 5 (fused experts), found {transformers.__version__}")
        if _stubs.install() is None:
            raise unittest.SkipTest("SKIP: a real cupy is installed; this test needs the stand-in (run it without a GPU)")
        import torch
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        cls.D = _stubs.import_fresh("v2")
        cls.torch = torch
        torch.manual_seed(0)
        config = Qwen3MoeConfig(
            vocab_size=128, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2,
            decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=False,
        )
        # built as the loader builds its model (from_config in BF16): `.to(torch.bfloat16)` would also cast the rotary
        # embedding's inv_freq, which from_config keeps in float32, and the logits would differ by that alone
        cls.source = Qwen3MoeForCausalLM._from_config(config, dtype=torch.bfloat16).eval()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = cls.tmp.name
        cls._compress(cls.source, cls.dir)
        cls.saved = cls.D._decode_unit
        cls.D._decode_unit = cpu_decode
        cls.model = cls.D.DFloat11Model.from_pretrained(cls.dir, device="cpu")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "saved"):
            cls.D._decode_unit = cls.saved
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    @classmethod
    def _compress(cls, source, path, base=False, extra_patterns=()):
        """Compresses `source` (its base model if `base`, names without `model.`) in transformers 4's layout: each
        fused experts module split back into one module per expert (gate_up_proj[e] = cat(gate, up), down_proj[e] =
        down, as transformers 5's conversion builds them). `extra_patterns` are added to the config's pattern dict
        after the compression (patterns that match units already matched)."""
        torch, nn = cls.torch, cls.torch.nn
        model = copy.deepcopy(source.model if base else source)
        if base:
            model.config = source.config
        for layer in model.layers if base else model.model.layers:
            fused = layer.mlp.experts
            n, two_i, hidden = fused.gate_up_proj.shape
            experts = nn.ModuleList()
            for e in range(n):
                m = nn.Module()
                for name, w in (("gate_proj", fused.gate_up_proj[e, : two_i // 2]),
                                ("up_proj", fused.gate_up_proj[e, two_i // 2:]),
                                ("down_proj", fused.down_proj[e])):
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16)
                    lin.weight.data.copy_(w)
                    setattr(m, name, lin)
                experts.append(m)
            layer.mlp.experts = experts
        prefix = "" if base else r"model\."
        pattern_dict = {
            prefix + r"layers\.\d+\.self_attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
            prefix + r"layers\.\d+\.mlp\.experts\.\d+": ["gate_proj", "up_proj", "down_proj"],
        }
        cls.D.compress_model(model, pattern_dict, path, save_single_file=True, check_correctness=False)
        with open(os.path.join(path, "config.json")) as f:
            df11 = json.load(f)["dfloat11_config"]
        df11["pattern_dict"].update(dict(extra_patterns))
        config = source.config.to_dict()
        config["dfloat11_config"] = df11
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f)

    def test_units_found(self):
        """Every attention block and every expert became a DFloat11 unit: 10 (2 layers of 4 experts + attention)."""
        units = [n for n, m in self.model.named_modules() if hasattr(m, "encoded_exponent")]
        self.assertEqual(len(units), 2 + 2 * 4, units)

    def test_gaps_padded_by_8_zero_bytes(self):
        from safetensors.torch import load_file
        stored = {k: v for k, v in load_file(os.path.join(self.dir, "model.safetensors")).items()
                  if k.endswith(".gaps")}
        self.assertEqual(len(stored), 10)
        loaded = dict(self.model.named_buffers())
        for name, gaps in stored.items():  # experts move under their experts module's df11_experts
            renamed = name.replace(".mlp.experts.", ".mlp.experts.df11_experts.")
            g = loaded[renamed]
            self.assertEqual(g.numel(), gaps.numel() + 8, name)
            self.assertTrue(self.torch.equal(g[: gaps.numel()], gaps), name)
            self.assertEqual(int(g[gaps.numel():].abs().sum()), 0, name)

    def test_logits_equal_the_source_model(self):
        torch = self.torch
        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            want = self.source(ids).logits
            got = self.model(ids).logits
        self.assertTrue(torch.equal(want, got), f"largest difference {(want - got).abs().max().item()}")

    def test_into_the_base_model(self):
        """The same checkpoint loaded into the base model (`bfloat16_model=Qwen3MoeModel`, no `model.` prefix):
        transformers strips the prefix from the names, and the experts are found without it too (REVIEW C8). The
        hidden states equal the source model's."""
        from transformers import Qwen3MoeModel
        torch = self.torch
        base = Qwen3MoeModel._from_config(self.source.config, dtype=torch.bfloat16).eval()
        model = self.D.DFloat11Model.from_pretrained(self.dir, device="cpu", bfloat16_model=base)
        self.assertEqual(sum(1 for _, m in model.named_modules() if hasattr(m, "encoded_exponent")), 10)
        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            want = self.source.model(ids).last_hidden_state
            got = model(ids).last_hidden_state
        self.assertTrue(torch.equal(want, got), f"largest difference {(want - got).abs().max().item()}")

    def _logits_equal(self, model, source=None):
        torch = self.torch
        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            want, got = (source or self.source)(ids).logits, model(ids).logits
        self.assertTrue(torch.equal(want, got), f"largest difference {(want - got).abs().max().item()}")

    def test_base_model_checkpoint_into_the_full_model(self):
        """A checkpoint of the base model (names without `model.`, tied embeddings, so the full model's head is the
        embedding) loaded into the full model: the experts are found under the base-model prefix (REVIEW C8)."""
        from transformers import Qwen3MoeForCausalLM
        torch = self.torch
        config = copy.deepcopy(self.source.config)
        config.tie_word_embeddings = True
        torch.manual_seed(2)
        tied = Qwen3MoeForCausalLM._from_config(config, dtype=torch.bfloat16).eval()
        with tempfile.TemporaryDirectory() as d:
            self._compress(tied, d, base=True)
            model = self.D.DFloat11Model.from_pretrained(d, device="cpu")
        self._logits_equal(model, tied)

    def test_two_patterns_for_one_unit(self):
        """A pattern dict whose second pattern matches a unit the first already matched: the first sets the unit up
        (REVIEW C10; before, the second deleted its weights again and raised)."""
        with tempfile.TemporaryDirectory() as d:
            self._compress(self.source, d, extra_patterns={r"model\.layers\.0\.self_attn": ["q_proj", "k_proj",
                                                                                         "v_proj", "o_proj"]})
            model = self.D.DFloat11Model.from_pretrained(d, device="cpu")
        self._logits_equal(model)

    def test_unit_missing_a_field_is_an_error(self):
        """A unit whose `gaps` is not in the checkpoint (a missing shard) is an error at load, not at the first
        forward (recheck of 2026-12-12)."""
        import shutil

        from safetensors.torch import load_file, save_file
        with tempfile.TemporaryDirectory() as d:
            tensors = load_file(os.path.join(self.dir, "model.safetensors"))
            del tensors["model.layers.1.mlp.experts.2.gaps"]
            save_file(tensors, os.path.join(d, "model.safetensors"))
            shutil.copy(os.path.join(self.dir, "config.json"), d)
            with self.assertRaisesRegex(ValueError, r"experts.2 \(DFloat11 unit\): gaps not in the checkpoint"):
                self.D.DFloat11Model.from_pretrained(d, device="cpu")


if __name__ == "__main__":
    unittest.main()
