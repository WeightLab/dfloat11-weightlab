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
