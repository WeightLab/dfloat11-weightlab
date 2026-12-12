"""Stand-ins so the package imports on a machine without a GPU: cupy (RawModule, cuda.Device, cuda.ExternalStream,
runtime), torch.cuda.current_stream, and dahuffman if it is not installed. install() is idempotent; the official-kernel
launches go to the list it returns. The stand-in tracks CuPy's current device and stream: each official launch records
both in `cp._streams` / `cp._devices`, each `cp.asarray` (a host-to-device copy) records them in `cp._uploads`, and
`cp._current_stream()` / `cp._current_device()` report them to tests that stand in for the other kernels."""
import importlib
import os
import sys
import types


def install():
    if "cupy" in sys.modules and getattr(sys.modules["cupy"], "_stub", False):
        return sys.modules["cupy"]._launches
    try:
        import cupy  # noqa: F401

        return None  # a real cupy: the stand-in is not needed
    except ImportError:
        pass

    launches = []
    current = [0]  # the stream handle CuPy would launch on; 0 is the legacy default stream
    device = [0]  # CuPy's current device
    streams = []  # the stream of each official launch
    devices = []  # the device of each official launch
    uploads = []  # (stream, device) of each cp.asarray

    class _Dev:
        def __init__(self, i=None):
            self._i = i

        @property
        def id(self):
            return device[0] if self._i is None else self._i

        def __enter__(self):
            self._saved, device[0] = device[0], self.id
            return self

        def __exit__(self, *a):
            device[0] = self._saved
            return False

    class ExternalStream:
        def __init__(self, ptr, device_id=-1):
            self.ptr = ptr

        def __enter__(self):
            self._saved, current[0] = current[0], self.ptr
            return self

        def __exit__(self, *a):
            current[0] = self._saved
            return False

    calls = []  # (device the function was loaded on, device at launch, stream at launch) of every launch

    class Function:
        """A loaded kernel: it belongs to the device that was current when its module was made."""

        def __init__(self, official):
            self.official, self.device = official, device[0]

        def __call__(self, grid, block, args=None, shared_mem=0):
            calls.append((self.device, device[0], current[0]))
            if self.official:
                launches.append((grid, block, shared_mem, list(args)))
                streams.append(current[0])
                devices.append(device[0])

    class RawModule:
        def __init__(self, path=None, code=None, backend=None, options=None):
            self._fn = Function(official=path is not None)  # decode.ptx is loaded by path, the others from source

        def get_function(self, name):
            return self._fn

    cp = types.ModuleType("cupy")
    cp._stub, cp._launches, cp._streams, cp._devices, cp._uploads = True, launches, streams, devices, uploads
    cp._current_stream = lambda: current[0]
    cp._current_device = lambda: device[0]
    cp._calls = calls
    cp.RawModule = RawModule
    cp.cuda = types.SimpleNamespace(Device=_Dev, ExternalStream=ExternalStream, runtime=types.SimpleNamespace(is_hip=False))
    def asarray(a):
        uploads.append((current[0], device[0]))
        return a

    cp.asarray = asarray
    cp.empty = lambda *a, **k: None
    cp.uint16 = None
    sys.modules["cupy"] = cp
    import torch

    # without CUDA, PyTorch cannot report its current stream: a stand-in that reports the default stream (handle 0);
    # tests/test_stream.py replaces it with a non-zero handle
    torch.cuda.current_stream = lambda device=None: types.SimpleNamespace(cuda_stream=0)
    try:
        import dahuffman  # noqa: F401
    except ImportError:
        sys.modules["dahuffman"] = types.SimpleNamespace(HuffmanCodec=object)
    return launches


def import_fresh(decoder):
    """Imports the dfloat11 modules afresh with DFLOAT11_DECODER set to `decoder` (it is read at import), then puts the
    variable back as it was, so no test leaves it set for the next (REVIEW C12). Returns dfloat11.dfloat11; the
    decoder modules it imported are in sys.modules."""
    saved = os.environ.get("DFLOAT11_DECODER")
    os.environ["DFLOAT11_DECODER"] = decoder
    try:
        for m in [k for k in sys.modules if k.startswith("dfloat11")]:
            del sys.modules[m]
        return importlib.import_module("dfloat11.dfloat11")
    finally:
        if saved is None:
            del os.environ["DFLOAT11_DECODER"]
        else:
            os.environ["DFLOAT11_DECODER"] = saved
