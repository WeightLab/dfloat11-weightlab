"""CPU test that every decode launch runs on PyTorch's current CUDA stream (LeanModels/DFloat11 issue #44,
2026-12-09: dfloat11 0.5.0 launches on the default stream, so the decode is left out of a captured CUDA graph and is
not ordered with work on a non-default stream). PyTorch's current stream is stood in by a fixed handle; the official
path is launched through _decode_unit, the v2 and idx8 paths through their decode_unit with the launch arguments
already cached, and each launch records the stream the cupy stand-in was in. The effect on a real GPU (CUDA graph
replay equal to eager) is checked by df11-kernels' cuda/stream_check.py.

Mutants (tests/MUTANTS.md): S1 the official launch without torch_stream; S2 the v2 launch without it; S3 the idx8
launch without it; S4 torch_stream returns the default stream (0).

    python -m unittest tests.test_stream
"""
import importlib
import os
import sys
import types
import unittest

from . import _stubs

HANDLE = 0xABC0  # PyTorch's current stream, as the stand-in reports it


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


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = _stubs.install()
        if cls.official is None:
            raise unittest.SkipTest("a real cupy is installed; this test needs the stand-in (run it without a GPU)")
        os.environ["DFLOAT11_DECODER"] = "official"
        for m in [k for k in sys.modules if k.startswith("dfloat11")]:
            del sys.modules[m]
        cls.cp = sys.modules["cupy"]
        cls.D = importlib.import_module("dfloat11.dfloat11")
        cls.v2 = importlib.import_module("dfloat11.decoder_v2")
        cls.I = importlib.import_module("dfloat11.decoder_idx8")

    def setUp(self):
        import torch
        self.saved = (torch.cuda.current_stream, self.D.TensorManager.allocate_bfloat16, self.v2.kernel, self.I.kernel)
        torch.cuda.current_stream = lambda device=None: types.SimpleNamespace(cuda_stream=HANDLE)
        self.D.TensorManager.allocate_bfloat16 = staticmethod(lambda device, n: torch.empty(n, dtype=torch.bfloat16))
        self.seen = []
        record = lambda grid, block, args, shared_mem=0: self.seen.append(self.cp._current_stream())
        self.v2.kernel = self.I.kernel = lambda: record
        self.official.clear()
        self.cp._streams.clear()

    def tearDown(self):
        import torch
        torch.cuda.current_stream = self.saved[0]
        self.D.TensorManager.allocate_bfloat16 = staticmethod(self.saved[1])
        self.v2.kernel, self.I.kernel = self.saved[2:]
        self.D.set_decoder("official")

    def _unit(self):
        u = types.SimpleNamespace(luts=Buf(1024, "cuda:0", (4, 256)), encoded_exponent=Buf(4000, "cuda:0"),
                                  sign_mantissa=Buf(3000, "cuda:0"), output_positions=Buf(2, "cuda:0"),
                                  gaps=Buf(2508, "cuda:0"), shared_mem_size=777)
        u.register_buffer = lambda name, t: setattr(u, name, t)
        return u

    def test_official_launch_on_torch_stream(self):
        self.D._decode_unit(self._unit(), (512,), 8)
        self.assertEqual(self.cp._streams, [HANDLE])

    def test_v2_launch_on_torch_stream(self):
        u, n = self._unit(), 3000
        key = (0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x2000, n, self.v2.BITS)
        u._df11_v2_launch = (key, (1,), (), 1024)  # cached: no tables built
        self.v2.decode_unit(u, 0x2000, n)
        self.assertEqual(self.seen, [HANDLE])

    def test_idx8_launch_on_torch_stream(self):
        u, n = self._unit(), 3000
        u.idx8_lengths, u.idx8_superblocks = Buf(4, "cuda:0"), Buf(4, "cuda:0")
        pad = Buf(8, "cuda:0")
        u._idx8_consts = {"mlut": pad, "esc_pad": pad, "n_esc": 0}
        key = (0x1000,) * 8 + (0x2000, n, self.I.THREADS)
        u._idx8_launch = (key, (1,), (), 1024)
        self.I.decode_unit(u, 0x2000, n)
        self.assertEqual(self.seen, [HANDLE])


if __name__ == "__main__":
    unittest.main()
