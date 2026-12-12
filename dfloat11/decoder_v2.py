"""A faster decoder for DFloat11 units: df11_decode_fast2 (WeightLab/df11-kernels, MIT), compiled at run time by
cupy (NVRTC on NVIDIA; the source also compiles with hiprtc on AMD, run there only as df11-kernels' HIP build, not
in this package) and launched in place of decode.ptx by `dfloat11._decode_unit` when the decoder
is "v2" (the default; `dfloat11.set_decoder("official")` or `DFloat11Model.from_pretrained(..., decoder="official")`
selects the original kernel; the environment variable DFLOAT11_DECODER sets the default).

Same inputs as decode.cu (luts, encoded_exponent, sign_mantissa, output_positions, gaps), same output bit for bit
(checked against the source weights on Qwen3-0.6B, Qwen3-8B, DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407
and Phi-4-reasoning-plus, RTX 3090 / A40 / L40S, and on Qwen3-0.6B on a GTX 1050 Ti: README "What changed", item 3).
What differs from decode.cu: up to three codes per lookup of `bits` bits (multi_lut) in both passes, DF11's own
tables for longer codes; a warp-shuffle prefix sum instead of a scan in shared memory; sign/mantissa bytes read in a
coalesced write-out, four weights per 8-byte store. Its speed against decode.ptx depends on the GPU (README item
3). The grouping is the format's: one thread per 8-byte window, 512 windows per block, the block's first output at
output_positions[block]. The `gaps` read of decode.cu one byte past the array is bounded here (n_gaps).

The per-module tables (multi_lut, multi_lut_prefix) are built on the host on first use and kept on the module, keyed by
table bits and device, so a unit moved to another GPU rebuilds them; the launch arguments are cached next to them,
keyed by every buffer's address, the output pointer, the element count and the table bits. The kernel is compiled
once per GPU.
"""

import cupy as cp
import numpy as np

from .streams import torch_stream

FAST_BITS = 12
BITS = 11  # table width used by the decoder (the df11-kernels default)


def fast_lut(luts, bits=FAST_BITS):
    """A one-lookup table: entry x (the next `bits` bits of the stream) is
    length << 8 | symbol when the code there is at most `bits` long,
    else 0 (the kernel then walks DF11's tables).

    Corrected 2026-10-04 (found in idx8-kernels' intel/, its RESULTS.md section 5): this used to decode x
    followed by zeros, assuming a prefix code decodes the same whatever follows it. DF11's
    tables (official encoder) hold leftover bytes at positions a real stream never reaches;
    after a code longer than `bits` the zero padding can reach them and return a wrong short
    code. Now an entry is kept only if every value of the bits after x, up to 16, decodes
    within the first two tables (16 real bits) to the same symbol of length <= `bits`."""
    assert 8 < bits <= 16
    L = luts.reshape(-1, 256)
    lens = L[-1].astype(np.int64)
    x = np.arange(1 << bits, dtype=np.int64)
    agreed = np.full(x.size, -1, np.int64)
    ok = np.ones(x.size, bool)
    for c in range(1 << (16 - bits)):
        w = ((x << (16 - bits)) | c) << 16           # 16 real bits, zeros after
        v = L[0, (w >> 24) & 0xFF].astype(np.int64)
        jump = v >= 240
        v2 = L[np.where(jump, 256 - v, 0), (w >> 16) & 0xFF].astype(np.int64)
        sym = np.where(jump, v2, v)
        resolved = sym < 240                         # within the first two tables
        ok &= resolved & ((agreed < 0) | (agreed == sym))
        agreed = np.where(agreed < 0, sym, agreed)
    length = np.where(ok, lens[np.clip(agreed, 0, 255)], 99)
    ok &= length <= bits
    return np.where(ok, (length << 8) | np.clip(agreed, 0, 255), 0).astype(np.uint16)


def multi_lut(luts, max_syms=3, bits=FAST_BITS):
    """The multi-code table: up to max_syms symbols per lookup. Entry x (the next
    `bits` bits of the stream) holds the codes that lie wholly inside x, at most
    max_syms of them: symbol k in bits 8k..8k+7, their total length at bit
    8 * max_syms (4 bits), their count above it (3 bits). Count 0: the first code is
    longer than `bits`. max_syms 3 fits in u32 entries, 4 needs u64."""
    assert max_syms in (3, 4)
    one = fast_lut(luts, bits).astype(np.int64)       # length << 8 | symbol, or 0
    mask = (1 << bits) - 1
    x = np.arange(1 << bits, dtype=np.int64)
    rest, used = x.copy(), np.zeros_like(x)
    count, syms = np.zeros_like(x), np.zeros_like(x)
    live = np.ones(x.size, bool)
    for k in range(max_syms):
        e = one[rest]                           # the code at the top of what is left
        ln = e >> 8
        ok = live & (e != 0) & (used + ln <= bits)
        syms |= np.where(ok, (e & 0xFF) << (8 * k), 0)
        used = np.where(ok, used + ln, used)
        count += ok
        rest = np.where(ok, (rest << ln) & mask, rest)
        live &= ok
    lsh = 8 * max_syms
    table = syms | (used << lsh) | (count << (lsh + 4))
    return table.astype(np.uint32 if max_syms == 3 else np.uint64)


def multi_lut_prefix(luts, bits=FAST_BITS):
    """For multi_lut(luts, 3): entry x holds the length of its first code (bits 0-3) and
    of its first two (bits 4-7), so a decoder can keep only the codes that start
    before a limit (DF11's windows). 0 where the entry has fewer codes."""
    one = fast_lut(luts, bits).astype(np.int64)
    mask = (1 << bits) - 1
    x = np.arange(1 << bits, dtype=np.int64)
    rest, used = x.copy(), np.zeros_like(x)
    live = np.ones(x.size, bool)
    cum = []
    for k in range(2):
        e = one[rest]
        ln = e >> 8
        ok = live & (e != 0) & (used + ln <= bits)
        used = np.where(ok, used + ln, used)
        cum.append(np.where(ok, used, 0))
        rest = np.where(ok, (rest << ln) & mask, rest)
        live &= ok
    return (cum[0] | (cum[1] << 4)).astype(np.uint16)


# ------------------------------------------------------------------------------------------------------------ kernel
SRC = r'''
// Shuffles within groups of 32 lanes: a CUDA warp, or half of an AMD wave64 (the
// width argument splits the wave; HIP's non-sync shuffles take no mask). Kernels
// here call such a group a warp: lane = tid & 31, warp = tid >> 5.
#if defined(__HIP__) || defined(__HIPCC_RTC__)
#define SHFL_UP32(v, o)   __shfl_up((v), (o), 32)
#define SHFL_DOWN32(v, o) __shfl_down((v), (o), 32)
#else
#define SHFL_UP32(v, o)   __shfl_up_sync(0xffffffffu, (v), (o))
#define SHFL_DOWN32(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#endif
typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
typedef unsigned long long u64;

__device__ __forceinline__ u32 bswap32(u32 x) { return __byte_perm(x, 0, 0x0123); }

template <bool WRITE>
__device__ __forceinline__ int window_pass(u64 hi, u32 margin, int gap, int bits,
    const u32* s_mlut, const u16* s_mcum, const u8* s_lut, const u8* s_lens,
    u8* stage, int ex, int n_out)
{
    constexpr int MS = 3;
    u64 buf = hi << gap;
    int nb = 64 - gap, pos = gap, cnt = 0;
    bool refilled = false;
    const int shift = 64 - bits;
    while (pos < 64) {
        if (nb < 32 && !refilled) { buf |= (u64)margin << (32 - nb); nb += 32; refilled = true; }
        const u32 x = (u32)(buf >> shift);
        const u32 m = s_mlut[x];
        int k = (int)(m >> 28);
        if (k) {
            int l = (int)(m >> 24) & 15;
            if (pos + l > 64) {                             // keep the codes that start inside
                const u32 c = s_mcum[x];
                const int l1 = c & 15, l12 = (c >> 4) & 15;
                int kk = 1, step = l1;
                if (k >= 2 && pos + l1 < 64) { kk = 2; step = l12; }
                if (k >= 3 && pos + l12 < 64) { kk = 3; step = l; }
                k = kk; l = step;
            }
            if (WRITE) {
                #pragma unroll
                for (int j = 0; j < MS; ++j)
                    if (j < k && ex + cnt + j < n_out) stage[ex + cnt + j] = (u8)(m >> (8 * j));
            }
            buf <<= l; nb -= l; pos += l; cnt += k;
            continue;
        }
        const u32 w = (u32)(buf >> 32);
        int table = 0, sh = 24;
        u8 v = s_lut[(w >> 24) & 0xFF];
        while (v >= 240 && sh > 0) {
            table = 256 - v;
            sh -= 8;
            v = s_lut[table * 256 + ((w >> sh) & 0xFF)];
        }
        if (WRITE && ex + cnt < n_out) stage[ex + cnt] = v;
        const int l = s_lens[v];
        buf <<= l; nb -= l; pos += l; ++cnt;
    }
    return cnt;
}

extern "C" __global__ void df11_decode_fast2(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps,
    u16* __restrict__ outputs, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps)
{
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_stage = s_lut + ((lut_bytes + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 t = (i64)blockIdx.x * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    // decode.cu reads gaps[gi + 1] even for the last window, one byte past the array;
    // here that byte counts as 0 (it only ever holds padding bits).
    const u32 lo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | lo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    const int cnt = live ? window_pass<false>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, 0, 0, 0) : 0;

    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;

    const i64 first = position_offsets[blockIdx.x];
    const i64 last = min((i64)position_offsets[blockIdx.x + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live) window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, s_stage, ex, n_out);
    __syncthreads();

    const int head = min(n_out, (int)((4 - (first & 3)) & 3));
    if (tid < head) {
        const u32 sm = sign_mantissa[first + tid];
        outputs[first + tid] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[tid] << 7) | (sm & 0x7F));
    }
    for (int k = head + tid * 4; k < n_out; k += T * 4) {
        const i64 g = first + k;
        if (k + 4 <= n_out) {
            const u32 sm4 = *(const u32*)(sign_mantissa + g);
            u64 o = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                o |= (u64)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F)) << (16 * j);
            }
            *(u64*)(outputs + g) = o;
        } else {
            for (int j = 0; k + j < n_out; ++j) {
                const u32 sm = sign_mantissa[g + j];
                outputs[g + j] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F));
            }
        }
    }
}
'''

_fns = {}  # CUDA device id -> kernel: a loaded function belongs to one device's context (REVIEW C4)
_max_shared = {}
THREADS = 512


def kernel():
    """The kernel for CuPy's current device, compiled and loaded on first use there."""
    dev = cp.cuda.Device().id
    fn = _fns.get(dev)
    if fn is None:
        fn = _fns[dev] = cp.RawModule(code=SRC, backend="nvrtc", options=("-std=c++14",)).get_function(
            "df11_decode_fast2")
    return fn


def _launch(fn, grid, block, args, shared):
    if shared > 48 * 1024 and _max_shared.get(id(fn), 0) < shared:
        if cp.cuda.runtime.is_hip:  # AMD: no opt-in; a fixed limit per work-group
            limit = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["sharedMemPerBlock"]
            if shared > limit:
                raise ValueError(f"{shared} bytes of shared memory, over this GPU's {limit}")
        else:
            fn.max_dynamic_shared_size_bytes = shared  # opt in above the 48 KB default
        _max_shared[id(fn)] = shared
    fn(grid, block, args, shared_mem=shared)


def _tables(module, bits):
    """The module's lookup tables and sizes, built on first use from its DF11 buffers (on the unit's device). The
    tables are copied on PyTorch's current stream, the stream the kernel then runs on, so the launch is ordered after
    the copy (REVIEW C3; on CuPy's default stream it was not)."""
    tabs = getattr(module, "_df11_v2_tables", None)
    if tabs is None or tabs["bits"] != bits or tabs["device"] != module.luts.device:
        luts = module.luts.detach().cpu().numpy().reshape(-1)
        op = module.output_positions.detach().cpu().numpy().view("<u4")
        stage_len = int((op[1:].astype(np.int64) - op[:-1]).max())
        n_luts = luts.size // 256
        with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):
            tabs = {
                "bits": bits,
                "device": module.luts.device,
                "mlut": cp.asarray(multi_lut(luts, 3, bits)),
                "mcum": cp.asarray(multi_lut_prefix(luts, bits)),
                "stage_len": stage_len,
                "grid": (op.size - 1,),
                "shared": (1 << bits) * 6 + 128 + ((n_luts * 256 + 15) & ~15) + stage_len,
            }
        object.__setattr__(module, "_df11_v2_tables", tabs)  # a plain attribute, not a buffer
    return tabs


def decode_unit(module, out_ptr, n_elements, bits=BITS):
    """Launch df11_decode_fast2 for one unit whose five DF11 buffers are on its device, writing n_elements BF16 values
    at out_ptr (a device pointer). The launch arguments are cached on the module, keyed by every pointer, the element
    count and the table bits."""
    key = (
        module.luts.data_ptr(), module.encoded_exponent.data_ptr(), module.sign_mantissa.data_ptr(),
        module.output_positions.data_ptr(), module.gaps.data_ptr(), out_ptr, n_elements, bits,
    )
    hit = getattr(module, "_df11_v2_launch", None)
    if hit is None or hit[0] != key:
        tabs = _tables(module, bits)
        n_bytes = module.encoded_exponent.numel()
        n_luts = module.luts.shape[0]
        args = (
            np.uint64(module.luts.data_ptr()), np.int32(n_luts),
            np.uint64(module.encoded_exponent.data_ptr()), np.int64(n_bytes),
            np.uint64(module.sign_mantissa.data_ptr()), np.uint64(module.output_positions.data_ptr()),
            np.uint64(module.gaps.data_ptr()), np.uint64(out_ptr), np.int64(n_elements),
            tabs["mlut"], tabs["mcum"], np.int32(bits), np.int32(tabs["stage_len"]), np.int64(module.gaps.numel()),
        )
        hit = (key, tabs["grid"], args, tabs["shared"])
        object.__setattr__(module, "_df11_v2_launch", hit)
    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):
        _launch(kernel(), hit[1], (THREADS,), hit[2], hit[3])
