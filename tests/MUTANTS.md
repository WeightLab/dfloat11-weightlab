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

## 2026-10-26 (tests/test_idx8.py, tests/test_unexpected.py; made on the branch idx8, merged 2026-10-27)

| mutant | change | test | observed |
|---|---|---|---|
| I1 | `words_be` without the byte swap | test_words_be | FAIL: arrays differ |
| I2 | `_decode_unit` ignores idx8 units | test_idx8_unit_routes_to_idx8_decoder | ERROR: the unit reaches the DF11 path, which needs `output_positions` |
| I3 | `prepare_unit` converts the GPU buffer even when the unit is offloaded | test_prepare_converts_the_offloaded_copy | FAIL: 10 != 20 |
| U1 | every tensor without a module is an error again | test_extra_tensor_ignored_when_all_weights_load, test_tied_weight_counts_as_loaded | ERROR: ValueError raised |
| U2 | unloaded model weights never found | test_extra_tensor_with_an_unloaded_weight_is_an_error | FAIL: ValueError not raised |
| U3 | a DFloat11 unit's tensor without a module only reported | test_df11_tensor_without_module_is_an_error | FAIL: ValueError not raised |
| U4 | the shared-storage (tied weight) check dropped | test_tied_weight_counts_as_loaded | ERROR: ValueError raised |

U1-U4 test tests/test_unexpected.py (the loader change of 2026-10-26). Not rerun for that change:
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


## 2026-12-12, later (REVIEW_2026-12-12.md C1-C4, C6, C12)

| mutant | change | test | observed |
|---|---|---|---|
| D4 | `DFLOAT11_DECODER` not validated at import (C2) | test_env_rejects_unknown_value | FAIL: ValueError not raised |
| U5 | unloaded weights checked only when an unexpected tensor is present (C1, the old behaviour) | test_missing_weight_without_extra_tensor_is_an_error | FAIL: ValueError not raised |
| U6 | every unloaded tensor counts, buffers too | test_missing_buffer_without_extra_tensor_is_not_an_error | ERROR: ValueError raised |
| S5 | v2 tables copied without `torch_stream` (C3) | test_v2_tables_copied_on_torch_stream | FAIL: copied on stream 0 |
| S6 | `torch_stream` asks for the current stream without the device (C6) | four tests | FAIL: another device's stream |
| S7 | the official launch without `cp.cuda.Device` (C6) | test_official_launch_on_torch_stream | FAIL: launched on device 0, unit on 1 |
| S8 | the v2 launch without `cp.cuda.Device` | test_v2_launch_on_torch_stream | FAIL: launched on device 0 |
| S9 | the idx8 launch without `cp.cuda.Device` | test_idx8_launch_on_torch_stream | FAIL: launched on device 0 |
| S10 | the v2 kernel cached once for every device (C4, the old behaviour) | test_kernels_loaded_once_per_device | FAIL: one cache entry, two devices |
| S11 | the same for the idx8 kernel | test_kernels_loaded_once_per_device | FAIL: one cache entry |
| S12 | the same for `decode.ptx` | test_kernels_loaded_once_per_device | FAIL: one cache entry |

The stand-in for cupy now tracks the current device and records the device and stream of each launch and each
`cp.asarray`; the units of tests/test_stream.py sit on cuda:1, with one stream handle per device. ~~Not tested:
`prepare_unit` keeping an offloaded idx8 stream pinned (C7), since `pin_memory` needs CUDA.~~ Tested since the recheck
with `is_pinned` and `pin_memory` stood in (I4, below). Every earlier mutant
rerun the same day with the same outcome (`tests/mutants_run.log`); R2 still survives (above).

## 2026-12-12, later (tests/test_loader.py: the loader on transformers 5, REVIEW C5, C8)

Run with transformers 5.17.0 and torch 2.14.1 (CPU).

| mutant | change | test | observed |
|---|---|---|---|
| L1 | `gaps` not padded | test_gaps_padded_by_8_zero_bytes | FAIL: 320 != 328 bytes |
| L2 | the decoded expert not copied into the fused parameter | test_logits_equal_the_source_model | FAIL: logits differ by up to 0.0248 |
| L3 | the fused-expert plan never found | every test | ERROR in setUpClass: the model does not load |
| L4 | the experts' path not adjusted to the model's base-model prefix (C8) | test_into_the_base_model | ERROR: the model does not load |

~~Not tested: the `break` after the first matching pattern (C10); no pattern dict here has two patterns for one
unit.~~ Tested since the recheck (L6, below).
All 35 mutants in `tests/mutants_run.log`; every one but R2 makes its test fail.

## 2026-12-12, recheck (REVIEW_2026-12-12.md "Recheck")

`tests/mutants_run.log` now starts with its date, commit and library versions.

| mutant | change | test | observed |
|---|---|---|---|
| L5 | the base-model prefix not added (a base-model checkpoint loaded into the full model, C8) | test_base_model_checkpoint_into_the_full_model | ERROR: the model does not load |
| L6 | no `break` after the first matching pattern (C10) | test_two_patterns_for_one_unit | ERROR: the second pattern deletes the weights again |
| L7 | a unit missing a field not reported | test_unit_missing_a_field_is_an_error | FAIL: ValueError not raised |
| I4 | the converted offloaded copy not pinned again (C7) | test_prepare_keeps_a_pinned_copy_pinned | FAIL: not pinned |
| S13 | v2's kernel looked up before entering the unit's device (C4) | test_each_launch_uses_its_devices_kernel | FAIL: device 0's function launched on device 1 |
| S14 | the same for idx8 | test_each_launch_uses_its_devices_kernel | FAIL: the same |
| S15 | the shared-memory opt-in remembered for any function, not per function | test_each_launch_uses_its_devices_kernel | FAIL: device 1's function not opted in |
| S16 | v2's tables not rebuilt on another device (C9) | test_v2_tables_rebuilt_on_another_device | FAIL: no copy on device 0 |

The stand-in for cupy now gives each loaded module its own function, which remembers the device it was loaded on.
All 43 mutants in the log; every one but R2 makes its test fail. Mutants the recheck found surviving in code that
predates this review (the 48 KB opt-in call itself, `shared_mem_size`'s factor, `pin_memory` at load,
`from_pretrained(decoder=...)`, the `cpu_offload_blocks` count, the missing-experts error, the experts hook's skip,
v2's `n_gaps`, idx8's table move to the unit's device) are listed here as known gaps, not tested yet.

## 2026-12-12, final review

| mutant | change | test | observed |
|---|---|---|---|
| L8 | every unit checked for the DF11 fields, idx8 units too | test_idx8_unit_missing_a_field_is_an_error (and test_real_idx8_file_loads) | FAIL: the wrong fields reported |
| L9 | offloaded fields not counted by the field check | test_idx8_unit_missing_a_field_is_an_error | FAIL: ValueError not raised for the offloaded unit |
| U7 | buffers not counted when an unexpected tensor is present | test_extra_tensor_with_a_missing_buffer_is_an_error | FAIL: ValueError not raised |

`tests/testdata/idx8/` is idx8-kernels' `cuda/testdata/idx8` (fe24eab): a real df11pack 0.1.1 idx8 file, one unit.

All 46 mutants run at 0a98705 (`tests/mutants_run.log`; its header says "with uncommitted changes" because the log
itself was being rewritten): every one but R2 makes its test fail.
