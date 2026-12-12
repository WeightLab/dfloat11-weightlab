# Mutant runs (NORMS 5.1)

Runner `tests/mutants_run.py`, output `tests/mutants_run.log`; each mutant applied alone to the source, the named test
module run with `python -m unittest`, the source restored (and its `.pyc` deleted). CPU only, cupy stood in by
`tests/_stubs.py`.

## 2026-10-20 (tests/test_reference.py, tests/test_dispatch.py)

| mutant | change | test | observed |
|---|---|---|---|
| R1 | `multi_lut_prefix`: second cumulative length dropped | test_every_window_with_multi_code_tables | FAIL: a window loses its last two codes |
| R2 | `fast_lut`: keeps entries whose code is longer than `bits` (`<= 16`) | test_reference | **passed** (see below) |
| R3 | `multi_lut`: count stored one too high | test_every_window_with_multi_code_tables | FAIL: spurious symbols 70/71 decoded |
| D1 | `_decode_unit` ignores the decoder choice (always decode.ptx) | test_v2_routes_to_decoder_v2 | FAIL: an official launch recorded, no v2 call |
| D2 | v2 branch passes `n_bytes` instead of `n_elements` | test_v2_routes_to_decoder_v2 | FAIL: 4000 != 3000 |
| D3 | `set_decoder` does not validate the name | test_set_decoder_validates | FAIL: ValueError not raised |

R2 survived: on a complete prefix code (DF11's tables), an entry whose code is longer than `bits` always has at
least two continuations that decode to different symbols, so the agreement check of `fast_lut` already rejects it;
the `length <= bits` line only matters for the leftover entries of DF11's tables that a real stream never reaches.
The mutant is equivalent on this test data; kept here as a record, not as a test weakness to fix.

## 2026-10-26 (branch idx8: tests/test_idx8.py)

| mutant | change | test | observed |
|---|---|---|---|
| I1 | `words_be` without the byte swap | test_words_be | FAIL: arrays differ |
| I2 | `_decode_unit` ignores idx8 units | test_idx8_unit_routes_to_idx8_decoder | ERROR: the unit reaches the DF11 path, which needs `output_positions` |
| I3 | `prepare_unit` converts the GPU buffer even when the unit is offloaded | test_prepare_converts_the_offloaded_copy | FAIL: 10 != 20 |
| U1 | every tensor without a module is an error again | test_extra_tensor_ignored_when_all_weights_load, test_tied_weight_counts_as_loaded | ERROR: ValueError raised |
| U2 | unloaded model weights never found | test_extra_tensor_with_an_unloaded_weight_is_an_error | FAIL: ValueError not raised |
| U3 | a DFloat11 unit's tensor without a module only reported | test_df11_tensor_without_module_is_an_error | FAIL: ValueError not raised |
| U4 | the shared-storage (tied weight) check dropped | test_tied_weight_counts_as_loaded | ERROR: ValueError raised |

U1-U4 test tests/test_unexpected.py (the loader change of 2026-10-26 on branch idx8). Not rerun for that change:
df11-kernels' `dfloat11_fix/run_mutants.py` and `release_load_check.py` (the transformers loading cases), whose
scratch models were not kept.

## 2026-10-27 (tests/test_device.py; every mutant above rerun with it, same outcomes)

| mutant | change | test | observed |
|---|---|---|---|
| G1 | `_check_on_gpu` not called | test_cpu_unit_refused_on_every_path, test_one_tensor_off_the_tables_gpu_refused | FAIL: RuntimeError not raised |
| G2 | only the tables' device type checked | test_one_tensor_off_the_tables_gpu_refused | FAIL: RuntimeError not raised |
| G3 | the check before the offloaded streams are loaded | test_offloaded_streams_loaded_before_the_check | ERROR: RuntimeError on an offloaded unit |

The fixtures of tests/test_dispatch.py now put their stand-in tensors on "cuda:0" and allocate the output on the CPU;
tests/test_idx8.py's routing test disables the check (its tensors are real CPU tensors).

## 2026-12-12 (tests/test_stream.py: launches on PyTorch's current stream)

| mutant | change | test | observed |
|---|---|---|---|
| S1 | the official launch in `_decode_unit` without `torch_stream` | test_official_launch_on_torch_stream | FAIL: launched on stream 0 |
| S2 | the v2 launch without `torch_stream` | test_v2_launch_on_torch_stream | FAIL: launched on stream 0 |
| S3 | the idx8 launch without `torch_stream` | test_idx8_launch_on_torch_stream | FAIL: launched on stream 0 |
| S4 | `torch_stream` returns the default stream (handle 0) | all three | FAIL: 3 failures |

Every earlier mutant rerun the same day with the same outcome (`tests/mutants_run.log`).

