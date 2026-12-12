# Synthetic test unit with large exponents

The source is idx8-kernels' [`intel/testdata/source`](https://github.com/WeightLab/idx8-kernels/tree/main/intel/testdata)
(made by `intel/make_testdata.py` there, seed 2026): one unit, two 256 x 256 BF16 matrices of N(0, 8^2) weights (80%
of the exponents >= 128). `df11/` is its DF11 compression by df11pack 0.1.1 (default index, `--safe`, `--arch
arch.toml`). On it the old fast_lut returned wrong short codes (`dfloat11/decoder_v2.py`, fast_lut docstring). Used by
test_reference.py `LargeExponents`. `arch.toml` names df11-new-decoders, the old name of df11-kernels' `cuda/`, where
these files were made; it is kept as it was used.

`idx8/` is idx8-kernels' [`cuda/testdata/idx8`](https://github.com/WeightLab/idx8-kernels/tree/main/cuda/testdata) (at
fe24eab): the same kind of unit compressed by df11pack 0.1.1 `--index idx8 --safe`, with its `arch.toml`. Used by
test_idx8.py to load a real idx8 file through the loader.
