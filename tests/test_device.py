"""CPU test of the device check in _decode_unit (added 2026-10-26, after an illegal memory access in ComfyUI with a
model kept on the CPU), with the stand-in for cupy and tensor stand-ins that only carry a device: a unit on the CPU,
or with one kernel tensor off its tables' GPU, raises RuntimeError before any launch, for the official, v2 and idx8
paths; a unit on one GPU, and one whose offloaded streams are loaded to that GPU first, is launched. No GPU is used:
the shared output buffer is allocated on the CPU here.

Mutants (tests/MUTANTS.md): G1 the check not called; G2 only the tables' device type checked; G3 the check before the
offloaded streams are loaded.

    python -m unittest tests.test_device
"""
import importlib
import os
import sys
import types
import unittest

from . import _stubs


class Buf:
    def __init__(self, n, device, shape=None):
        import torch
        self._n, self.shape, self.device = n, shape or (n,), torch.device(device)

    def numel(self):
        return self._n

    def data_ptr(self):
        return 0x1000

    def to(self, device, non_blocking=False):
        return Buf(self._n, device, self.shape)


class Device(unittest.TestCase):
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
        cls.I = importlib.import_module("dfloat11.decoder_idx8")

    def setUp(self):
        import torch
        self.calls = []
        self.saved = (self.D.TensorManager.allocate_bfloat16, self.v2.decode_unit, self.I.decode_unit)
        self.D.TensorManager.allocate_bfloat16 = staticmethod(lambda device, n: torch.empty(n, dtype=torch.bfloat16))
        self.v2.decode_unit = lambda module, out_ptr, n_elements, bits=11: self.calls.append("v2")
        self.I.decode_unit = lambda module, out_ptr, n_elements: self.calls.append("idx8")
        self.official.clear()

    def tearDown(self):
        self.D.TensorManager.allocate_bfloat16 = staticmethod(self.saved[0])
        self.v2.decode_unit, self.I.decode_unit = self.saved[1:]
        self.D.set_decoder("official")

    def _unit(self, device="cuda:0", idx8=False, **other):
        dev = {k: other.get(k, device) for k in self.D.kernel_tensor_names}
        u = types.SimpleNamespace(luts=Buf(1024, dev["luts"], (4, 256)), encoded_exponent=Buf(4000, dev["encoded_exponent"]),
                                  sign_mantissa=Buf(3000, dev["sign_mantissa"]), shared_mem_size=777)
        if idx8:
            for k in ("idx8_lengths", "idx8_superblocks", "idx8_escape_blocks", "idx8_escape_lengths"):
                setattr(u, k, Buf(4, dev[k]))
        else:
            u.output_positions, u.gaps = Buf(2, dev["output_positions"]), Buf(2508, dev["gaps"])
        u.register_buffer = lambda name, t: setattr(u, name, t)
        return u

    def _launched(self):
        return len(self.official) + len(self.calls)

    def test_cpu_unit_refused_on_every_path(self):
        for decoder, idx8 in (("official", False), ("v2", False), ("v2", True)):
            self.D.set_decoder(decoder)
            with self.assertRaises(RuntimeError) as e:
                self.D._decode_unit(self._unit("cpu", idx8=idx8), (512,), 8)
            self.assertIn("luts cpu", str(e.exception))
        self.assertEqual(self._launched(), 0)

    def test_one_tensor_off_the_tables_gpu_refused(self):
        for other in ({"sign_mantissa": "cpu"}, {"gaps": "cuda:1"}):
            with self.assertRaises(RuntimeError):
                self.D._decode_unit(self._unit(**other), (512,), 8)
        with self.assertRaises(RuntimeError):
            self.D._decode_unit(self._unit(idx8=True, idx8_superblocks="cpu"), (512,), 8)
        self.assertEqual(self._launched(), 0)

    def test_unit_on_one_gpu_launched(self):
        self.D._decode_unit(self._unit(), (512,), 8)
        self.D.set_decoder("v2")
        self.D._decode_unit(self._unit(idx8=True), (512,), 8)
        self.assertEqual((len(self.official), self.calls), (1, ["idx8"]))

    def test_offloaded_streams_loaded_before_the_check(self):
        u = self._unit(encoded_exponent="cpu", sign_mantissa="cpu")
        u.offloaded_tensors = {"encoded_exponent": u.encoded_exponent, "sign_mantissa": u.sign_mantissa}
        self.D._decode_unit(u, (512,), 8)
        self.assertEqual(len(self.official), 1)
        self.assertEqual(str(u.sign_mantissa.device), "cuda:0")


if __name__ == "__main__":
    unittest.main()
