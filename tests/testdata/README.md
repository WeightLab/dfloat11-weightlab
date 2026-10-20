# Synthetic test unit with large exponents

The source is `../../idx8-kernels/intel/testdata/source` (made by `../../idx8-kernels/intel/make_testdata.py`,
seed 2026): one unit, two 256 x 256 BF16 matrices of N(0, 8^2) weights (80% of the
exponents >= 128). `df11/` is its DF11 compression by df11pack 0.1.1 (default index,
`--safe`, `--arch arch.toml`). On it the old fast_lut returned wrong short codes (tables.py
fast_lut docstring). Used by test_reference.py `LargeExponents`.
