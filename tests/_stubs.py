"""Stand-ins so the package imports on a machine without a GPU: cupy (RawModule, cuda.Device, cuda.ExternalStream,
runtime), torch.cuda.current_stream, and dahuffman if it is not installed. install() is idempotent; the official-kernel launches go to the list it returns."""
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

    class _Dev:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    launches = []
    current = [0]  # the stream handle CuPy would launch on; 0 is the legacy default stream
    streams = []  # the stream of each official launch

    class ExternalStream:
        def __init__(self, ptr, device_id=-1):
            self.ptr = ptr

        def __enter__(self):
            self._saved, current[0] = current[0], self.ptr
            return self

        def __exit__(self, *a):
            current[0] = self._saved
            return False

    def _decode(grid, block, shared_mem, args):
        launches.append((grid, block, shared_mem, list(args)))
        streams.append(current[0])

    class RawModule:
        def __init__(self, path=None, code=None, backend=None, options=None):
            pass

        def get_function(self, name):
            return _decode

    cp = types.ModuleType("cupy")
    cp._stub, cp._launches, cp._streams = True, launches, streams
    cp._current_stream = lambda: current[0]
    cp.RawModule = RawModule
    cp.cuda = types.SimpleNamespace(Device=_Dev, ExternalStream=ExternalStream, runtime=types.SimpleNamespace(is_hip=False))
    cp.asarray = lambda a: a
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
