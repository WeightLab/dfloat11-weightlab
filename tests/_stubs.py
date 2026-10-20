"""Stand-ins so the package imports on a machine without a GPU: cupy (RawModule, cuda.Device, runtime) and dahuffman
if it is not installed. install() is idempotent; the official-kernel launches go to the list it returns."""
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

    def _decode(grid, block, shared_mem, args):
        launches.append((grid, block, shared_mem, list(args)))

    class RawModule:
        def __init__(self, path=None, code=None, backend=None, options=None):
            pass

        def get_function(self, name):
            return _decode

    cp = types.ModuleType("cupy")
    cp._stub, cp._launches = True, launches
    cp.RawModule = RawModule
    cp.cuda = types.SimpleNamespace(Device=_Dev, runtime=types.SimpleNamespace(is_hip=False))
    cp.asarray = lambda a: a
    cp.empty = lambda *a, **k: None
    cp.uint16 = None
    sys.modules["cupy"] = cp
    try:
        import dahuffman  # noqa: F401
    except ImportError:
        sys.modules["dahuffman"] = types.SimpleNamespace(HuffmanCodec=object)
    return launches
