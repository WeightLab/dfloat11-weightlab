# Changelog

All changes relative to LeanModels/DFloat11 at commit 4577338 ("Add CUDA kernel", dfloat11 0.5.0). Dates are absolute.
Evidence lives in WeightLab/df11-kernels (private as of 2026-10-20) and in `tests/`.

## Unreleased

- 2026-10-26: first GPU run of this package with the v2 decoder integrated: GTX 1050 Ti (compute capability 6.1),
  Qwen3-0.6B, transformers 5.17.0. Same 128 tokens with `decoder="v2"` and `decoder="official"`, 28/28 compressed
  modules the same bits, mutant (every gap read as 0) caught on 28/28; kernel alone 1.90x `decode.ptx`
  (df11-kernels/cuda/results/gtx1050ti/SESSION.md).
- `decoder_v2.py`: a duplicated `import numpy as np` and an unused `import math` removed.
- 2026-10-26 (branch idx8, merged into main 2026-10-27): idx8 units (df11pack `--index idx8`) decoded by
  `decoder_idx8.py` (idx8-kernels' decode_idx8_v4s3 at 256 threads; tests/test_idx8.py, mutants I1-I3); checked on
  the GTX 1050 Ti on Qwen3-0.6B (28/28 bit for bit) and in ComfyUI.
- 2026-10-26 (branch idx8): a checkpoint tensor without a module is an error only when a model weight is also left
  unloaded, or when it belongs to a DFloat11 unit; otherwise reported and ignored (tests/test_unexpected.py, U1-U4).
  Before, Lumina-Image-2.0 did not load in ComfyUI (`norm_final.weight`).
- 2026-10-27: `_decode_unit` checks, after loading the offloaded streams, that every tensor the kernel reads is on the
  CUDA device of the unit's tables, and raises `RuntimeError` otherwise (tests/test_device.py, mutants G1-G3). On
  2026-10-26 in ComfyUI a unit left on the CPU reached `decode.ptx` with host pointers: "an illegal memory access",
  and ComfyUI's worker died. ~~Checked on the CPU only so far.~~ 2026-10-27: on the GTX 1050 Ti in ComfyUI the check
  raised for a unit on the CPU, and ComfyUI ran the next prompt; `dfloat11` 0.5.0 hit the illegal memory access in the
  same setting (df11-kernels/cuda/results/gtx1050ti_comfyui/SESSION.md, runs 4a and 4b).
- 2026-12-12: every decode launch (official, v2, idx8, and the compression-time check) runs on PyTorch's current CUDA
  stream through `dfloat11/streams.py` (`cupy.cuda.ExternalStream`), after LeanModels/DFloat11 issue #44
  (2026-12-09): on CuPy's default stream the decode is left out of a captured CUDA graph and is not ordered with work
  on a non-default stream. tests/test_stream.py, mutants S1-S4 (each caught). ~~Checked on the CPU only so far.~~
  2026-12-12, GTX 1050 Ti, Qwen3-0.6B: before the change a captured graph replayed without the decode (0 of 8 units
  equal to eager, whole-model logits cosine 0.3256, no error raised); after it, graph replay equals eager bit for
  bit, official and v2; the side-stream race of the issue did not occur in either (df11-kernels
  cuda/results/gtx1050ti_stream/SESSION.md). The idx8 path is checked on the CPU only.

## 0.5.0+weightlab.1 (2026-10-20)

- Repository created from the fork branch `fix/transformers-compat` (commits 33b25b8, 0b1bfc5, 18c2c9d, 54821e2 of
  2026-09-27/28) with the full upstream history; the fork's README note replaced by the "What changed" section.
- Loader: transformers 4.52+ and 5.x compatibility, MoE fused experts, fail instead of partial load (2026-09-27/28;
  checked on the 20 official releases and 5 models on GPU, df11-kernels/cuda/results/{transformers5,dfloat11_fix,
  dfloat11_fix2,pr43}).
- Loader: `gaps` padded by 8 zero bytes so `decode.cu`'s read past the buffer stays inside the allocation
  (2026-09-28; the fault was seen once on an L40S with Mistral-Nemo layer 21; bound computed for the 20 releases in
  df11-kernels/cuda/results/dfloat11_fix/gaps_bound.txt).
- Decoder: `dfloat11/decoder_v2.py`, `df11_decode_fast2` (df11-kernels, 2026-09-27/28) integrated as the default,
  selectable with `decoder=` / `set_decoder` / `DFLOAT11_DECODER`; launch arguments cached per unit. ~~Not yet run on a
  GPU in this integrated form (2026-10-20).~~ First GPU run 2026-10-26 (GTX 1050 Ti, Qwen3-0.6B; see below).
- Tests: `tests/` (CPU): reference decoder vs source on a synthetic unit, multi-code tables vs reference window by
  window, decoder dispatch with stand-ins; mutants in `tests/MUTANTS.md`.
- `setup.py`: version `0.5.0+weightlab.1`; NOTICE added; NORMS.md and REPORTING.md as in the sibling repositories.

## Not included (and why)

- The fused DF11 decode + matvec kernels of df11-kernels: exact, but 1.85-3.07x slower than cuBLAS on the GPUs
  tested (2026-09-28), so not useful to ship.
- The Intel OpenCL DF11 decoder (df11-kernels/intel): a separate runtime, not a cupy kernel; could become an optional
  backend later.
