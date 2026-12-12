"""CPU checks of the decoder's table logic on tests/testdata (a synthetic DF11 unit with large exponents, made by
df11pack 0.1.1 from two 256 x 256 BF16 matrices of N(0, 8^2) weights; tests/testdata/README.md), without a GPU:

- the CPU reference of decode.cu (reference.py) reproduces the source weights bit for bit;
- the fast kernel's window decoding (decoder_v2.multi_lut, 3 codes per lookup, cut at the window's end with
  multi_lut_prefix; reference.window_symbols_multi) gives the codes the plain reference gives, window by window, with
  11-bit (the decoder's width) and 12-bit tables, and the end-of-window path is exercised.

Mutants that make these tests fail (tests/MUTANTS.md): R1 multi_lut_prefix second length dropped; R3 multi_lut count
stored one too high. R2 (fast_lut keeps entries whose code is longer than `bits`) passes: equivalent on this data,
explained in tests/MUTANTS.md.

    python -m unittest tests.test_reference
"""
import os
import unittest

import numpy as np

from . import _stubs

_stubs.install()
from dfloat11.decoder_v2 import multi_lut, multi_lut_prefix  # noqa: E402

from . import reference as df11dec
from .df11format import DF11_FIELDS, Dir, load_unit, source_bf16, words_be

HERE = os.path.dirname(os.path.abspath(__file__))


class LargeExponents(unittest.TestCase):
    def setUp(self):
        d, src = Dir(os.path.join(HERE, "testdata/df11")), Dir(os.path.join(HERE, "testdata/source"))
        self.u = d.units()[0]
        self.t = load_unit(d, self.u, DF11_FIELDS)
        self.want = source_bf16(src, self.u, ["up_proj", "down_proj"])

    def test_reference_gives_the_source(self):
        op = self.t["output_positions"].view("<u4")
        got = np.concatenate([df11dec.decode_group(self.t, g)[1] for g in range(op.size - 1)])
        np.testing.assert_array_equal(got, self.want)
        self.assertEqual(got.size, 2 * 256 * 256)

    def test_every_window_with_multi_code_tables(self):
        t = self.t
        L = t["luts"].reshape(-1, 256)
        words = words_be(t["encoded_exponent"])
        tabs = {b: (multi_lut(t["luts"], 3, b), multi_lut_prefix(t["luts"], b)) for b in (11, 12)}
        cut = 0
        for w in range((t["encoded_exponent"].size + 7) // 8):
            g = df11dec.gap(t["gaps"], w)
            a = df11dec.window_symbols(words, L, w, g)
            for bits, (mlut, mcum) in tabs.items():
                b = df11dec.window_symbols_multi(words, L, w, g, mlut, mcum, bits)
                self.assertEqual(a, b, f"window {w}, {bits}-bit tables")
            end, p = (w + 1) * 64, w * 64 + g
            for v in a:
                p += int(L[-1][v])
            cut += p > end
        self.assertGreater(cut, 100)  # lookups straddling the window's end are exercised


if __name__ == "__main__":
    unittest.main()
