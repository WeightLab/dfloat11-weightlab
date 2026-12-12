"""Mutant runs for tests/ (NORMS 5.1): patch a module, run the named test, restore, print the outcome.
Run from the repo root: PYTHONPATH=. python -m tests.mutants_run | tee tests/mutants_run.log
(tests.test_loader needs transformers 5; it prints SKIP otherwise)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOAD = """    # Load offloaded tensors to GPU if not already there
    if hasattr(module, 'offloaded_tensors'):
        for tensor_name, tensor in module.offloaded_tensors.items():
            if not (
                hasattr(module, tensor_name) and (getattr(module, tensor_name).device == device)
            ):
                module.register_buffer(tensor_name, tensor.to(device, non_blocking=True))
"""
MUTANTS = [
    ("R1", "dfloat11/decoder_v2.py", "    return (cum[0] | (cum[1] << 4)).astype(np.uint16)",
     "    return (cum[0]).astype(np.uint16)", "tests.test_reference"),
    ("R2", "dfloat11/decoder_v2.py", "    ok &= length <= bits\n", "    ok &= length <= 16\n", "tests.test_reference"),
    ("R3", "dfloat11/decoder_v2.py", "    table = syms | (used << lsh) | (count << (lsh + 4))",
     "    table = syms | (used << lsh) | ((count + 1) << (lsh + 4))", "tests.test_reference"),
    ("D1", "dfloat11/dfloat11.py", "    if _decoder == 'v2':\n        decoder_v2.decode_unit",
     "    if False:\n        decoder_v2.decode_unit", "tests.test_dispatch"),
    ("D2", "dfloat11/dfloat11.py", "decoder_v2.decode_unit(module, reconstructed.data_ptr(), n_elements)",
     "decoder_v2.decode_unit(module, reconstructed.data_ptr(), n_bytes)", "tests.test_dispatch"),
    ("D3", "dfloat11/dfloat11.py", "    if name not in DECODERS:\n        raise ValueError",
     "    if False:\n        raise ValueError", "tests.test_dispatch"),
    ("D4", "dfloat11/dfloat11.py", "if _decoder not in DECODERS:  # an unknown", "if False:  # an unknown", "tests.test_dispatch"),
    # idx8 path and loader rule (2026-10-26)
    ("I1", "dfloat11/decoder_idx8.py", "    return b.view(-1, 4).flip(1).reshape(-1).contiguous()",
     "    return b.contiguous()", "tests.test_idx8"),
    ("I2", "dfloat11/dfloat11.py", "    if decoder_idx8.is_idx8(module):  # an idx8 unit",
     "    if False:  # an idx8 unit", "tests.test_idx8"),
    ("I3", "dfloat11/decoder_idx8.py", "    if 'encoded_exponent' in off:", "    if False:", "tests.test_idx8"),
    ("U1", "dfloat11/dfloat11.py", "    if not_loaded:\n        problems +=", "    if True:\n        problems +=",
     "tests.test_unexpected"),
    ("U2", "dfloat11/dfloat11.py", "    not_loaded = [k for k, t in state.items()", "    not_loaded = [k for k, t in {}.items()",
     "tests.test_unexpected"),
    ("U3", "dfloat11/dfloat11.py", "(problems if parts[-1] in df11_suffixes else unexpected)", "(unexpected)",
     "tests.test_unexpected"),
    ("U4", "dfloat11/dfloat11.py", " and not (t.data_ptr() and t.data_ptr() in loaded_ptrs)\n", "\n", "tests.test_unexpected"),
    # 2026-12-12 (REVIEW_2026-12-12.md C1): the check runs without an unexpected tensor too, parameters only
    ("U5", "dfloat11/dfloat11.py", "                  and (unexpected or k in params)]", "                  and unexpected]",
     "tests.test_unexpected"),
    ("U6", "dfloat11/dfloat11.py", "                  and (unexpected or k in params)]", "                  ]",
     "tests.test_unexpected"),
    # device check (2026-10-27)
    ("G1", "dfloat11/dfloat11.py", "    _check_on_gpu(module, device)\n", "", "tests.test_device"),
    ("G2", "dfloat11/dfloat11.py", " or any(d != device for d in devices.values()):", ":", "tests.test_device"),
    ("G3", "dfloat11/dfloat11.py", LOAD + "    _check_on_gpu(module, device)\n", "    _check_on_gpu(module, device)\n" + LOAD,
     "tests.test_device"),
    # launches on PyTorch's current stream (2026-12-12, LeanModels/DFloat11 issue #44)
    ("S1", "dfloat11/dfloat11.py", "    with cp.cuda.Device(device.index), torch_stream(device):\n        _decode_fn()(",
     "    with cp.cuda.Device(device.index):\n        _decode_fn()(", "tests.test_stream"),
    ("S2", "dfloat11/decoder_v2.py", ", torch_stream(module.luts.device):\n        _launch(",
     ":\n        _launch(", "tests.test_stream"),
    ("S3", "dfloat11/decoder_idx8.py", "    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):",
     "    with cp.cuda.Device(module.luts.device.index):", "tests.test_stream"),
    ("S4", "dfloat11/streams.py", "ExternalStream(torch.cuda.current_stream(device).cuda_stream)", "ExternalStream(0)",
     "tests.test_stream"),
    # 2026-12-12 (REVIEW_2026-12-12.md C3, C4, C6): tables on the launch stream, kernels per device, device checked
    ("S5", "dfloat11/decoder_v2.py", "        with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n            tabs",
     "        with cp.cuda.Device(module.luts.device.index):\n            tabs", "tests.test_stream"),
    ("S6", "dfloat11/streams.py", "current_stream(device)", "current_stream()", "tests.test_stream"),
    ("S7", "dfloat11/dfloat11.py", "    with cp.cuda.Device(device.index), torch_stream(device):\n        _decode_fn()(",
     "    with torch_stream(device):\n        _decode_fn()(", "tests.test_stream"),
    ("S8", "dfloat11/decoder_v2.py", "    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        _launch(",
     "    with torch_stream(module.luts.device):\n        _launch(", "tests.test_stream"),
    ("S9", "dfloat11/decoder_idx8.py", "    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        kernel()(",
     "    with torch_stream(module.luts.device):\n        kernel()(", "tests.test_stream"),
    ("S10", "dfloat11/decoder_v2.py", "    fn = _fns.get(dev)", "    fn = _fns.get(0)", "tests.test_stream"),
    ("S11", "dfloat11/decoder_idx8.py", "    dev = cp.cuda.Device().id", "    dev = 0", "tests.test_stream"),
    ("S12", "dfloat11/dfloat11.py", "    fn = _decode_fns.get(dev)\n    if fn is None:\n        fn = _decode_fns[dev]",
     "    fn = _decode_fns.get(0)\n    if fn is None:\n        fn = _decode_fns[0]", "tests.test_stream"),
    # 2026-12-12 (REVIEW_2026-12-12.md C5): the loader on transformers 5, tests/test_loader.py
    ("L1", "dfloat11/dfloat11.py", "tensor_value = torch.cat([tensor_value, tensor_value.new_zeros(8)])\n                            # Register",
     "pass\n                            # Register", "tests.test_loader"),
    ("L2", "dfloat11/dfloat11.py", "                fused[param_name][index].copy_(next(iter(tensors.values()))[0])",
     "                pass", "tests.test_loader"),
    ("L3", "dfloat11/dfloat11.py", "    if not attr_names or not rename.converters:\n        return None",
     "    if True:\n        return None", "tests.test_loader"),
    ("L4", "dfloat11/dfloat11.py", "    if model is not None and not _has_module(model, experts_path):",
     "    if False:", "tests.test_loader"),
    # recheck of 2026-12-12: the add-prefix branch, the first-match break, a unit missing a field
    ("L5", "dfloat11/dfloat11.py", "        elif prefix != '.' and _has_module(model, prefix + experts_path):",
     "        elif False:", "tests.test_loader"),
    ("L6", "dfloat11/dfloat11.py", "                                break  # the first matching",
     "                                pass  # the first matching", "tests.test_loader"),
    ("L7", "dfloat11/dfloat11.py", "            if lacking:\n", "            if False:\n", "tests.test_loader"),
    # final review of 2026-12-12: the field check for idx8 and offloaded units; buffers counted with an unexpected tensor
    ("L8", "dfloat11/dfloat11.py", "(idx8_unit_fields if 'idx8_lengths' in have else df11_unit_fields)",
     "df11_unit_fields", "tests.test_idx8"),
    ("L9", "dfloat11/dfloat11.py", " | set(getattr(module, 'offloaded_tensors', {}))\n", "\n", "tests.test_idx8"),
    ("U7", "dfloat11/dfloat11.py", "                  and (unexpected or k in params)]", "                  and k in params]",
     "tests.test_unexpected"),
    ("I4", "dfloat11/decoder_idx8.py", "words.pin_memory() if cpu.is_pinned() else words", "words", "tests.test_idx8"),
    ("S13", "dfloat11/decoder_v2.py", "    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        _launch(kernel(),",
     "    fn = kernel()\n    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        _launch(fn,",
     "tests.test_stream"),
    ("S14", "dfloat11/decoder_idx8.py", "    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        kernel()(",
     "    fn = kernel()\n    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):\n        fn(",
     "tests.test_stream"),
    ("S15", "dfloat11/decoder_v2.py", "_max_shared.get(id(fn), 0) < shared", "max(_max_shared.values(), default=0) < shared",
     "tests.test_stream"),
    ("S16", "dfloat11/decoder_v2.py", ' or tabs["device"] != module.luts.device:', ":", "tests.test_stream"),
]


def run(test):
    r = subprocess.run([sys.executable, "-m", "unittest", test], check=False, cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    lines = [ln for ln in r.stderr.splitlines() if ln.startswith(("FAIL:", "ERROR:", "OK", "FAILED", "AssertionError"))]
    return lines[-3:] or r.stderr.splitlines()[-2:]


def header():
    """Date, commit (and whether the tree had changes) and library versions, for the log (NORMS 1.4)."""
    import datetime
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    vers = subprocess.run([sys.executable, "-c", "import sys, numpy, torch\ntry:\n import transformers as t; tv = t.__version__\n"
                           "except ImportError: tv = 'none'\nprint(sys.version.split()[0], numpy.__version__, torch.__version__, tv)"],
                          capture_output=True, text=True).stdout.split()
    print(f"# {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%MZ}, commit {git('rev-parse', '--short', 'HEAD')}"
          f"{' with uncommitted changes' if git('status', '--porcelain', '--untracked-files=no', '--', '.', ':!tests/mutants_run.log') else ''}; python, numpy,"
          f" torch, transformers: {' '.join(vers)}")


def main():
    header()
    for tag, rel, old, new, test in MUTANTS:
        p = ROOT / rel
        src = p.read_text()
        if src.count(old) != 1:
            print(f"{tag}: pattern not found exactly once in {rel}")
            continue
        p.write_text(src.replace(old, new))
        try:
            out = run(test)
        finally:
            p.write_text(src)
            for pyc in (ROOT / rel).parent.glob("__pycache__/*.pyc"):
                pyc.unlink()
        print(f"{tag} ({rel}: {old.strip()[:50]!r} -> {new.strip()[:40]!r}) {test}")
        for ln in out:
            print("    " + ln)
    print("restored:", " | ".join(run(t)[-1] for t in ("tests.test_reference", "tests.test_dispatch", "tests.test_idx8", "tests.test_unexpected",
                                                     "tests.test_device", "tests.test_stream",
                                                     "tests.test_loader")))


if __name__ == "__main__":
    main()
