"""Reading standard DFloat11 units from safetensors files (df11pack's default output or
the official compressor's), without torch. Copied from WeightLab/df11-kernels (cuda/df11format.py, MIT) on 2026-10-20.
"""
import json, struct
from pathlib import Path

import numpy as np

DF11_FIELDS = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


class Dir:
    """Every tensor in every .safetensors of a directory, read on demand."""

    def __init__(self, d):
        self.index = {}
        for f in sorted(Path(d).glob("*.safetensors")):
            base, h = header(f)
            for name, v in h.items():
                self.index[name] = (f, base + v["data_offsets"][0],
                                    v["data_offsets"][1] - v["data_offsets"][0], v)

    def names(self):
        return list(self.index)

    def read(self, name):
        f, off, n, _ = self.index[name]
        with open(f, "rb") as fh:
            fh.seek(off)
            return np.frombuffer(fh.read(n), np.uint8)

    def units(self):
        return sorted({n.rsplit(".", 1)[0] for n in self.index if n.endswith(".encoded_exponent")},
                      key=lambda s: [int(t) if t.isdigit() else t for t in s.replace(".", " ").split()])


def load_unit(d, unit, fields):
    return {k: d.read(f"{unit}.{k}") for k in fields}


def words_be(stream):
    """The exponent bitstream as big-endian u32 words, padded by two words so a
    32-bit window never reads past the end (the kernel's peek32)."""
    pad = (-stream.size) % 4 + 8
    b = np.concatenate([stream, np.zeros(pad, np.uint8)])
    return b.view(">u4").astype(np.uint32)


def peek32(words, p):
    wi, s = p >> 5, p & 31
    hi = int(words[wi])
    return hi if s == 0 else ((hi << s) & 0xFFFFFFFF) | (int(words[wi + 1]) >> (32 - s))


def source_bf16(src, unit, tensors):
    """The unit's source weights, concatenated in the definition's order, as u16."""
    return np.concatenate([src.read(f"{unit}.{a}.weight").view("<u2") for a in tensors])


def unit_weight_names(directory, unit):
    """The source weight names a DF11 or idx8 unit holds, in its order, from the
    pattern_dict in the directory's config.json (dfloat11_config or
    df11pack_idx8_config): "{unit}.{attr}.weight" per attr, or "{unit}.weight" for a unit
    that is one tensor."""
    import re
    cfg = json.loads((Path(directory) / "config.json").read_text())
    pd = (cfg.get("dfloat11_config") or cfg.get("df11pack_idx8_config"))["pattern_dict"]
    for pattern, attrs in pd.items():
        if re.fullmatch(pattern, unit):
            return [f"{unit}.{a}.weight" for a in attrs] if attrs else [f"{unit}.weight"]
    raise KeyError(f"{unit}: no pattern in {directory}/config.json")
