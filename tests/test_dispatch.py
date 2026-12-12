"""CPU test of the decoder selection in dfloat11.py, with stand-ins for cupy (no GPU here) and dahuffman: 'v2' routes
one unit to decoder_v2.decode_unit with the unit, the output pointer and the element count; 'official' launches
decode.ptx with its nine arguments in decode.cu's order; set_decoder rejects other names; the environment variable sets
the default. The unit's stand-in tensors are on "cuda:0" (tests/test_device.py tests that check) and the output
buffer on the CPU. The decoding itself is checked on a GPU (README, "Tested on").

Mutants (tests/MUTANTS.md): D1 _decode_unit ignores _decoder (always official); D2 v2 branch passes n_bytes instead
of n_elements; D3 set_decoder does not validate; D4 the environment variable is not validated (2026-12-12).

    python -m unittest tests.test_dispatch
"""
import importlib
import os
import sys
import types
import unittest

from . import _stubs


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = _stubs.install()
        if cls.official is None:
            raise unittest.SkipTest("a real cupy is installed; this test needs the stand-in (run it without a GPU)")
        os.environ["DFLOAT11_DECODER"] = "official"
        for m in [k for k in sys.modules if k.startswith("dfloat11")]:
            del sys.modules[m]
        cls.D = importlib.import_module("dfloat11.dfloat11")
        cls.v2 = importlib.import_module("dfloat11.decoder_v2")

    def _unit(self):
        import torch

        class Buf:
            def __init__(self, n, ptr, shape=None):
                self._n, self._ptr, self.shape = n, ptr, shape or (n,)
                self.device = torch.device("cuda:0")   # passes the device check; nothing runs on it

            def numel(self):
                return self._n

            def data_ptr(self):
                return self._ptr

        u = types.SimpleNamespace(
            luts=Buf(1024, 0x100, (4, 256)), encoded_exponent=Buf(4000, 0x200), sign_mantissa=Buf(3000, 0x300),
            output_positions=Buf(2, 0x400), gaps=Buf(2508, 0x500), shared_mem_size=777,
        )
        return u

    def setUp(self):
        import torch
        self.saved = self.D.TensorManager.allocate_bfloat16
        self.D.TensorManager.allocate_bfloat16 = staticmethod(lambda device, n: torch.empty(n, dtype=torch.bfloat16))

    def tearDown(self):
        self.D.TensorManager.allocate_bfloat16 = staticmethod(self.saved)

    def _reimport(self, value):
        saved = os.environ.get("DFLOAT11_DECODER")
        os.environ["DFLOAT11_DECODER"] = value
        try:
            for m in [k for k in sys.modules if k.startswith("dfloat11")]:
                del sys.modules[m]
            return importlib.import_module("dfloat11.dfloat11")
        finally:
            if saved is None:
                del os.environ["DFLOAT11_DECODER"]
            else:
                os.environ["DFLOAT11_DECODER"] = saved

    def test_env_sets_default(self):  # a fresh import, so other tests' set_decoder calls do not matter
        self.assertEqual(self._reimport("official").get_decoder(), "official")
        self.assertEqual(self._reimport("v2").get_decoder(), "v2")

    def test_env_rejects_unknown_value(self):
        for bad in ("V2", "v2 ", "idx8"):
            with self.assertRaises(ValueError):
                self._reimport(bad)

    def test_set_decoder_validates(self):
        with self.assertRaises(ValueError):
            self.D.set_decoder("v3")
        self.D.set_decoder("v2")
        self.assertEqual(self.D.get_decoder(), "v2")

    def test_official_launch_arguments(self):
        self.D.set_decoder("official")
        u = self._unit()
        self.official.clear()
        out = self.D._decode_unit(u, (512,), 8)
        self.assertEqual(out.numel(), 3000)
        (grid, block, shared, args), = self.official
        self.assertEqual((grid, block, shared), ((1,), (512,), 777))  # ceil(4000 / 4096) blocks
        self.assertEqual(args[:5], [0x100, 0x200, 0x300, 0x400, 0x500])
        self.assertEqual(args[6:], [4, 4000, 3000])  # n_luts, n_bytes, n_elements
        self.assertEqual(args[5], out.data_ptr())

    def test_v2_routes_to_decoder_v2(self):
        calls = []
        saved = self.v2.decode_unit
        self.v2.decode_unit = lambda module, out_ptr, n_elements, bits=11: calls.append((module, out_ptr, n_elements))
        try:
            self.D.set_decoder("v2")
            u = self._unit()
            self.official.clear()
            out = self.D._decode_unit(u, (512,), 8)
        finally:
            self.v2.decode_unit = saved
        self.assertEqual(self.official, [])
        self.assertEqual(calls, [(u, out.data_ptr(), 3000)])


if __name__ == "__main__":
    unittest.main()
