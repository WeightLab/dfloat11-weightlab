"""CPU tests of load_and_replace_tensors' rule for what the checkpoint and the model do not share (2026-10-26; found
with Lumina-Image-2.0 in ComfyUI, whose checkpoint holds `norm_final.weight` that ComfyUI's model does not use): a
checkpoint tensor the model has no module for is reported and ignored when every model weight is loaded; it is an
error when a model weight is left unloaded too (as when a renaming is missing), and always for a DFloat11 unit's
tensor; a model parameter the checkpoint does not fill is an error even without such a tensor (2026-12-12), a buffer
is not; a tied weight counts as loaded through the tensor it shares.

Mutants (tests/MUTANTS.md): U1 every unexpected tensor is an error again; U2 unloaded weights never found; U3 DFloat11
tensors without a module only reported; U4 the shared-storage check dropped; U5 the check runs only with an unexpected
tensor (the code before 2026-12-12); U6 buffers count like parameters; U7 buffers not counted
even with an unexpected tensor.

    python -m unittest tests.test_unexpected
"""
import importlib
import os
import sys
import tempfile
import unittest

from . import _stubs


class Unexpected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _stubs.install() is None:
            raise unittest.SkipTest("a real cupy is installed; this test needs the stand-in (run it without a GPU)")
        for m in [k for k in sys.modules if k.startswith("dfloat11")]:
            del sys.modules[m]
        cls.D = importlib.import_module("dfloat11.dfloat11")

    def _model(self, tied=False):
        import torch.nn as nn

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 4, bias=False)
                self.b = nn.Linear(4, 4, bias=False)
                if tied:
                    self.b.weight = self.a.weight

        return M()

    def _load(self, model, tensors):
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.safetensors")
            save_file({k: v.contiguous() for k, v in tensors.items()}, p)
            cfg = {"threads_per_block": [512], "bytes_per_thread": 8, "pattern_dict": {}}
            with torch.no_grad():
                return self.D.load_and_replace_tensors(model, p, cfg, from_single_file=True)

    def test_extra_tensor_ignored_when_all_weights_load(self):
        import torch
        m = self._load(self._model(), {"a.weight": torch.ones(4, 4), "b.weight": torch.full((4, 4), 2.0),
                                       "norm_final.weight": torch.ones(4)})
        self.assertTrue(torch.equal(m.b.weight, torch.full((4, 4), 2.0)))

    def test_extra_tensor_with_an_unloaded_weight_is_an_error(self):
        import torch
        with self.assertRaises(ValueError) as e:
            self._load(self._model(), {"a.weight": torch.ones(4, 4), "old_b.weight": torch.ones(4, 4)})
        self.assertIn("b.weight: in the model, not loaded", str(e.exception))
        self.assertIn("old_b.weight: no module", str(e.exception))

    def test_df11_tensor_without_module_is_an_error(self):
        import torch
        with self.assertRaises(ValueError):
            self._load(self._model(), {"a.weight": torch.ones(4, 4), "b.weight": torch.ones(4, 4),
                                       "gone.luts": torch.zeros(1, 256, dtype=torch.uint8)})

    def test_missing_weight_without_extra_tensor_is_an_error(self):
        import torch
        with self.assertRaises(ValueError) as e:
            self._load(self._model(), {"a.weight": torch.ones(4, 4)})
        self.assertIn("b.weight: in the model, not loaded", str(e.exception))

    def test_missing_buffer_without_extra_tensor_is_not_an_error(self):
        import torch
        model = self._model()
        model.register_buffer("scale", torch.ones(4))  # set at construction, not in the checkpoint
        m = self._load(model, {"a.weight": torch.ones(4, 4), "b.weight": torch.ones(4, 4)})
        self.assertTrue(torch.equal(m.scale, torch.ones(4)))

    def test_extra_tensor_with_a_missing_buffer_is_an_error(self):
        """With a checkpoint tensor that found no module, a buffer left unloaded counts too: it may be the one that
        tensor was meant for."""
        import torch
        model = self._model()
        model.register_buffer("scale", torch.ones(4))
        with self.assertRaises(ValueError) as e:
            self._load(model, {"a.weight": torch.ones(4, 4), "b.weight": torch.ones(4, 4), "old.scale": torch.ones(4)})
        self.assertIn("scale: in the model, not loaded", str(e.exception))

    def test_tied_weight_without_extra_tensor_counts_as_loaded(self):
        import torch
        m = self._load(self._model(tied=True), {"a.weight": torch.ones(4, 4)})
        self.assertTrue(torch.equal(m.b.weight, torch.ones(4, 4)))

    def test_tied_weight_counts_as_loaded(self):
        import torch
        m = self._load(self._model(tied=True), {"a.weight": torch.ones(4, 4), "extra.weight": torch.ones(4)})
        self.assertTrue(torch.equal(m.b.weight, torch.ones(4, 4)))


if __name__ == "__main__":
    unittest.main()
