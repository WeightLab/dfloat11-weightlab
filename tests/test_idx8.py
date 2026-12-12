"""CPU tests of the idx8 path, with the stand-in for cupy: words_be turns the exponent bytes into the
kernel's big-endian u32 words plus two words of padding; an idx8 unit goes to decoder_idx8.decode_unit whatever the
decoder choice, and a DFloat11 unit does not; prepare_unit converts the offloaded CPU copy when the unit is offloaded
and rejects blocks other than 64. The decoding itself is checked on a GPU against the source weights.

Mutants (tests/MUTANTS.md): I1 words_be without the byte swap; I2 _decode_unit ignores idx8 units; I3 prepare_unit
converts the GPU buffer even when the unit is offloaded; I4 the converted copy not pinned again; L8, L9
the loader's field check on a real idx8 file, in place and offloaded (2026-12-12).

    python -m unittest tests.test_idx8
"""
import importlib
import types
import os
import unittest

import numpy as np

from . import _stubs


class Idx8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = _stubs.install()
        if cls.official is None:
            raise unittest.SkipTest("a real cupy is installed; this test needs the stand-in (run it without a GPU)")
        cls.D = _stubs.import_fresh("v2")
        cls.I = importlib.import_module("dfloat11.decoder_idx8")
        cls.v2 = importlib.import_module("dfloat11.decoder_v2")

    def test_words_be(self):
        import torch
        rng = np.random.default_rng(1)
        for n in (0, 1, 5, 8, 4099):
            raw = rng.integers(0, 256, n, dtype=np.uint8)
            got = self.I.words_be(torch.from_numpy(raw)).numpy()
            pad = (-n) % 4 + 8
            want = np.concatenate([raw, np.zeros(pad, np.uint8)]).view(">u4").astype("<u4").view(np.uint8)
            np.testing.assert_array_equal(got, want)

    def _unit(self, idx8, offloaded=False, block=64):
        import torch
        u = types.SimpleNamespace(
            luts=torch.zeros(4, 256, dtype=torch.uint8), sign_mantissa=torch.zeros(3000, dtype=torch.uint8),
            encoded_exponent=torch.arange(10, dtype=torch.uint8))
        u.register_buffer = lambda name, t: setattr(u, name, t)
        if idx8:
            u.idx8_lengths = torch.zeros(47, dtype=torch.uint8)
            u.idx8_superblocks = torch.zeros(2, dtype=torch.int32)
            u.idx8_meta = torch.tensor([block, 3, 100], dtype=torch.int64)
            u.idx8_escape_blocks = torch.zeros(0, dtype=torch.int32)
            u.idx8_escape_lengths = torch.zeros(0, dtype=torch.int32)
        else:
            u.output_positions, u.gaps, u.shared_mem_size = torch.zeros(2, dtype=torch.int32), torch.zeros(9), 777
        if offloaded:
            u.offloaded_tensors = {"encoded_exponent": torch.arange(10, dtype=torch.uint8)}
        return u

    def test_idx8_unit_routes_to_idx8_decoder(self):
        calls = []
        saved = (self.I.decode_unit, self.v2.decode_unit, self.D._check_on_gpu)
        self.D._check_on_gpu = lambda module, device: None   # CPU tensors here; tests/test_device.py tests the check
        self.I.decode_unit = lambda module, out_ptr, n_elements: calls.append(("idx8", n_elements))
        self.v2.decode_unit = lambda module, out_ptr, n_elements, bits=11: calls.append(("v2", n_elements))
        try:
            for name in ("v2", "official"):
                self.D.set_decoder(name)
                self.official.clear()
                self.D._decode_unit(self._unit(idx8=True), (512,), 8)
                self.assertEqual(self.official, [])
            self.D.set_decoder("v2")
            self.D._decode_unit(self._unit(idx8=False), (512,), 8)
        finally:
            self.I.decode_unit, self.v2.decode_unit, self.D._check_on_gpu = saved
        self.assertEqual(calls, [("idx8", 3000), ("idx8", 3000), ("v2", 3000)])

    def test_prepare_converts_the_offloaded_copy(self):
        u = self._unit(idx8=True, offloaded=True)
        self.I.prepare_unit(u)
        self.assertEqual(u.offloaded_tensors["encoded_exponent"].numel(), 20)   # 10 bytes + 2 + 8 of padding
        self.assertEqual(u.encoded_exponent.numel(), 10)                        # the GPU buffer is reloaded from it
        self.assertEqual(u._idx8_consts["n_blocks"], 47)
        self.assertEqual(u._idx8_consts["minlen"], 3)
        u = self._unit(idx8=True)
        self.I.prepare_unit(u)
        self.assertEqual(u.encoded_exponent.numel(), 20)

    def test_prepare_keeps_a_pinned_copy_pinned(self):
        """The converted offloaded copy is pinned again when the original was, and only then (REVIEW C7). Pinning
        needs CUDA, so is_pinned and pin_memory are stood in."""
        import unittest.mock

        import torch
        for was_pinned, want in ((True, [20]), (False, [])):
            u, pinned = self._unit(idx8=True, offloaded=True), []

            def pin(t):
                pinned.append(t.numel())
                return t
            with unittest.mock.patch.object(torch.Tensor, "is_pinned", lambda t: was_pinned), \
                    unittest.mock.patch.object(torch.Tensor, "pin_memory", pin):
                self.I.prepare_unit(u)
            self.assertEqual(pinned, want, f"original pinned: {was_pinned}")

    def _load_fixture(self, drop=None, **kw):
        """Loads tests/testdata/idx8 (a real df11pack idx8 file, one unit) into a module tree of its layout with the
        package's loader, without `drop` if given."""
        import json
        import shutil
        import tempfile

        import torch
        from safetensors.torch import load_file, save_file
        src = os.path.join(os.path.dirname(__file__), "testdata", "idx8")
        with open(os.path.join(src, "config.json")) as f:
            config = json.load(f)["df11pack_idx8_config"]
        mlp = torch.nn.Module()
        mlp.up_proj = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        mlp.down_proj = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.model.layers[0].mlp = mlp
        with tempfile.TemporaryDirectory() as d:
            for name in os.listdir(src):
                if name.endswith(".safetensors"):
                    t = load_file(os.path.join(src, name))
                    t.pop(drop, None)
                    save_file(t, os.path.join(d, name))
                else:
                    shutil.copy(os.path.join(src, name), d)
            self.D.load_and_replace_tensors(model, d, config, **kw)
        return mlp

    def test_real_idx8_file_loads(self):
        """A df11pack idx8 file (empty escape tables) passes the loader's field check, in place and offloaded."""
        self.assertTrue(self._load_fixture()._idx8_ready)
        self.assertTrue(self._load_fixture(cpu_offload=True, pin_memory=False)._idx8_ready)

    def test_idx8_unit_missing_a_field_is_an_error(self):
        """An idx8 unit missing one of its own fields is a load error, in place and offloaded (recheck of
        2026-12-12)."""
        for kw in ({}, {"cpu_offload": True, "pin_memory": False}):
            with self.assertRaisesRegex(ValueError, "idx8_superblocks not in the checkpoint"):
                self._load_fixture(drop="model.layers.0.mlp.idx8_superblocks", **kw)

    def test_prepare_rejects_other_blocks(self):
        with self.assertRaises(ValueError):
            self.I.prepare_unit(self._unit(idx8=True, block=128))


if __name__ == "__main__":
    unittest.main()
