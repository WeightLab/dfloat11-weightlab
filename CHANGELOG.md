# Changelog

All changes relative to LeanModels/DFloat11 at commit 4577338 ("Add CUDA kernel", dfloat11 0.5.0). Dates are absolute.
Evidence lives in [WeightLab/df11-kernels](https://github.com/WeightLab/df11-kernels) (`cuda/`) and in `tests/`.

## 0.5.0+weightlab.2 (2026-12-12)

- 2026-10-26: first GPU run of this package with the v2 decoder integrated: GTX 1050 Ti (compute capability 6.1),
  Qwen3-0.6B, transformers 5.17.0. Same 128 tokens with `decoder="v2"` and `decoder="official"`, 28/28 compressed
  modules the same bits, mutant (every gap read as 0) caught on 28/28; kernel alone 1.90x `decode.ptx`
  (df11-kernels/cuda/results/gtx1050ti/SESSION.md).
- `decoder_v2.py`: a duplicated `import numpy as np` and an unused `import math` removed.
- 2026-10-26 (branch idx8, merged into main 2026-10-27): idx8 units (df11pack `--index idx8`) decoded by
  `decoder_idx8.py` (idx8-kernels' decode_idx8_v4s3 at 256 threads; tests/test_idx8.py, mutants I1-I3); checked on
  the GTX 1050 Ti on Qwen3-0.6B (28/28 bit for bit) and in ComfyUI.
- 2026-10-26 (branch idx8, merged 2026-10-27): a checkpoint tensor without a module is an error only when a model weight is also left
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
  bit, official and v2; our side-stream check saw no race in either, but a race injected on purpose did not show
  in it either, so it could not have seen one (df11-kernels cuda/results/gtx1050ti_stream/SESSION.md,
  gtx1050ti_stream_control/SESSION.md). The idx8 path is checked on the CPU only.
- 2026-12-12 (REVIEW_2026-12-12.md C1): a model parameter that the checkpoint does not fill is an error even when no
  unexpected tensor is present; before, a checkpoint missing a weight (or a whole shard) loaded partially without
  error (tests/test_unexpected.py, U5-U6).
- 2026-12-12 (C2): `DFLOAT11_DECODER` is validated at import; an unknown value (`V2`) selected the official kernel
  silently (mutant D4).
- 2026-12-12 (C3): decoder_v2 copies its lookup tables on PyTorch's current stream, the stream its kernel runs on;
  they were copied on CuPy's default stream, not ordered with the launch on another stream (not observed on a GPU).
- 2026-12-12 (C4): the three kernels (v2, idx8, `decode.ptx`) are loaded once per GPU, on first use there; they were
  loaded once for the whole process, and on a second GPU the launch would get a function of the first GPU's context
  (not run on more than one GPU). `decode.ptx` is no longer loaded at import.
- 2026-12-12 (C7): `prepare_unit` keeps a pinned offloaded idx8 stream pinned ~~(not tested, see tests/MUTANTS.md)~~
  (tested since the recheck, mutant I4).
- 2026-12-12 (C6, C12): the CPU tests check the device of every launch and copy (S5-S12); the tests restore
  `DFLOAT11_DECODER` after importing with it.
- 2026-12-12 (C8): a MoE checkpoint loaded into its base model (`bfloat16_model=Qwen3MoeModel`) finds its experts
  without the `model.` prefix, as transformers renames the other tensors; before, `get_submodule` raised
  AttributeError (test_into_the_base_model, L4). (C10) In the loader's pattern loop the tensor's name is no longer
  overwritten, and the first matching pattern ends it.
- 2026-12-12, GTX 1050 Ti, Qwen3-0.6B, at 2b738b0 (after C3, C4, C7): stream checks, the same tokens with v2 and the
  official kernel with 28 of 28 modules the same bits, and the idx8 path 28 units bit for bit against the source
  (df11-kernels cuda/results/gtx1050ti_head/SESSION.md).
- 2026-12-12 (recheck): a DFloat11 unit with only some of its fields in the checkpoint (a unit split across shards,
  one missing) is a load error; before, it loaded and failed at its first forward. The loader's message for experts
  it cannot place names both causes. Tests added for the base-model checkpoint loaded into the full model (C8), two
  patterns for one unit (C10), a pinned idx8 copy (C7), tables rebuilt on another GPU (C9), and each launch using its
  own GPU's kernel and shared-memory opt-in (C4); mutants L5-L7, I4, S13-S16.
- 2026-12-12 (C5, D19): `tests/test_loader.py`, the loader on transformers 5 on the CPU: a tiny Qwen3-MoE model
  compressed one unit per expert, loaded into the fused-experts model, logits bit-equal to the source model's, `gaps`
  padded (mutants L1-L3).
- 2026-12-12 (REVIEW_2026-12-12.md D1-D20): repository renamed WeightLab/dfloat11-weightlab; README retitled, with
  install instructions for this repository (it is not on PyPI) and the scope of every figure; NOTICE lists the
  changed upstream files and `decoder_idx8.py`; `setup.py` version 0.5.0+weightlab.2, `url`, `license`, and the
  `tests` package no longer installed; `.gitignore` back to upstream's (it had been cut on 2026-10-20).

## 0.5.0+weightlab.1 (2026-10-20)

- Repository created from the fork branch `fix/transformers-compat` (commits 33b25b8, 0b1bfc5, 18c2c9d, 54821e2 of
  2026-09-27/28) with the full upstream history; the fork's README note replaced by the "What changed" section.
- Loader: transformers 4.52+ and 5.x compatibility, MoE fused experts, fail instead of partial load (2026-09-27/30;
  checked on the configs of the official releases (`results/transformers5`, `results/pr43`), on Gemma-3-4B-it and
  Qwen3-8B on GPU (`results/dfloat11_fix`, `results/dfloat11_fix2`), on three more families on an L40S
  (`results/families`) and on Qwen3-30B-A3B on an A100 (`results/pr43`), all in df11-kernels `cuda/`; README item 1 has the scope).
- Loader: `gaps` padded by 8 zero bytes so `decode.cu`'s read past the buffer stays inside the allocation
  (2026-09-28; the fault was seen once on an L40S with Mistral-Nemo layer 21; bound computed for the 20 releases in
  df11-kernels/cuda/results/dfloat11_fix/gaps_bound.txt).
- Decoder: `dfloat11/decoder_v2.py`, `df11_decode_fast2` (df11-kernels, 2026-09-27/28) integrated as the default,
  selectable with `decoder=` / `set_decoder` / `DFLOAT11_DECODER`; launch arguments cached per unit. ~~Not yet run on a
  GPU in this integrated form (2026-10-20).~~ First GPU run 2026-10-26 (GTX 1050 Ti, Qwen3-0.6B; under
  0.5.0+weightlab.2 above).
- Tests: `tests/` (CPU): reference decoder vs source on a synthetic unit, multi-code tables vs reference window by
  window, decoder dispatch with stand-ins; mutants in `tests/MUTANTS.md`.
- `setup.py`: version `0.5.0+weightlab.1`; NOTICE added; NORMS.md and REPORTING.md as in the sibling repositories.

## Not included (and why)

- The fused DF11 decode + matvec kernels of df11-kernels: results within 2^-8 of the largest |y| of a float64
  product, but the best variant took 3.07x the time of cuBLAS's BF16 matvec (RTX A5000, Qwen3-8B, 2026-09-28; the
  two decode passes alone 1.85x), so not useful to ship (df11-kernels `cuda/RESULTS.md` section 6).
- The Intel OpenCL DF11 decoder (df11-kernels/intel): a separate runtime, not a cupy kernel; could become an optional
  backend later.
