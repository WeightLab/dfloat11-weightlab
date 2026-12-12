"""Decoder for units stored with df11pack's idx8 index (`df11pack compress --index idx8 --idx8-block 64`): the same
Huffman-coded exponents, DF11 lookup tables and sign/mantissa bytes as a DFloat11 unit, with an 8-bit length per block
of 64 weights, a u32 base per 32 blocks and an escape table in place of `gaps` and `output_positions`. Not a
DFloat11 file: only this package reads it.

The kernel is decode_idx8_v4s3 of WeightLab/idx8-kernels (cuda/kernels.py at 0412743, MIT): one thread per block of
64 weights, its start found by a warp prefix sum over the block lengths, up to three codes per 12-bit lookup
(multi_lut), DF11's own tables for longer codes. In idx8-kernels the idx8 decode was exact against the source weights
on Qwen3-0.6B/8B/14B and three more families (A40, A100, H100, L40S; idx8-kernels cuda/README.md "Tested on", each
result naming its kernel version), and v4 at 256 threads on Qwen3-0.6B on a GTX 1050 Ti (2026-10-26); inside this
package, in ComfyUI (README item 4).

`prepare_unit` converts a unit once after loading: the exponent stream becomes big-endian u32 words padded by two
words (the kernel's peek32 reads one word ahead), and the index tensors are kept as raw bytes; then `decode_unit`
launches the kernel. Launch arguments are cached per unit, keyed by every buffer address, the output pointer, the
element count and the thread count.
"""
import math

import cupy as cp
import numpy as np
import torch

from .decoder_v2 import multi_lut
from .streams import torch_stream

THREADS = 256   # 48 KB of shared memory per block on compute capability < 7.0; 768 needs more
FIELDS = ('idx8_lengths', 'idx8_superblocks', 'idx8_meta', 'idx8_escape_blocks', 'idx8_escape_lengths')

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
typedef unsigned int   u32;
typedef unsigned char  u8;
typedef unsigned short u16;
typedef long long      i64;

// MSB-aligned 32-bit window at bit p; words[] are big-endian u32.
// From bf16-exponent-compression/gpu_kernels.py.
__device__ __forceinline__ u32 peek32(const u32* __restrict__ w, i64 p)
{
    i64 wi = p >> 5;
    int s = (int)(p & 31);
    u32 hi = w[wi];
    if (s == 0) return hi;
    return (hi << s) | (w[wi + 1] >> (32 - s));
}

// One thread per idx8 block of `block` weights. A block's start is its
// superblock's base plus the lengths of the blocks before it in the warp
// (an exclusive prefix sum over the lanes); code 255 means the length is in the
// escape table. Symbols are decoded with DF11's hierarchical 8-bit LUTs; output
// is staged in shared memory and written coalesced.
// The v2/v3 kernels' body, for thread block `bx`, over blocks b0 .. n_blocks-1 (b0
// a multiple of 32, so warps stay aligned to superblocks). Element g goes to
// out_a[g - out0] below `split`, else to out_b[g - split].
// FAST (v3): each thread keeps its bits in a 64-bit register buffer, loading a
// word only when fewer than 32 bits are left, and decodes with `flut` (units.py
// fast_lut: 4096 entries of length << 8 | symbol) in one lookup, walking DF11's
// tables only for codes longer than 12 bits.
// MS (v4, 3 or 4; 0 = off): look up `mlut` (units.py multi_lut) instead of `flut`:
// up to MS symbols per 12-bit window, walking DF11's tables only when the window
// starts with a longer code. A lookup may run past the block's last symbol: the
// row has MS - 1 spare bytes for that, and the extra symbols are never read.
template <int MS> struct MEntry { typedef u32 T; };
template <> struct MEntry<4> { typedef unsigned long long T; };

// NOWRITE (measurement only, bench_parts.py): decode, but instead of staging the
// symbols and writing BF16, write each block's sum of exponent symbols (mod 2^16)
// to out_a[b]: the cost of decoding alone.
template <bool FAST, int MS, bool NOWRITE = false>
__device__ __forceinline__ void idx8_body(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block_arg, int n_blocks, i64 n_elements,
    u16* __restrict__ out_a, i64 split, u16* __restrict__ out_b, int bx0, int nbx,
    i64 b0, i64 out0, const u16* __restrict__ flut,
    const typename MEntry<MS>::T* __restrict__ mlut)
{
    typedef typename MEntry<MS>::T ME;
    constexpr int block = 64;               // idx8's block; checked on the host
    constexpr int stride = block + (MS ? MS - 1 : 1);   // bytes; spreads the banks
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u16* s_flut = (u16*)(smem + ((lut_bytes + 15) & ~15));
    ME* s_mlut = (ME*)s_flut;               // v4 uses mlut in flut's place
    u8* s_exp = (u8*)s_flut + (MS ? 4096 * sizeof(ME) : FAST ? 4096 * 2 : 0);
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    if (MS)
        for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    else if (FAST)
        for (int k = tid; k < 4096; k += T) s_flut[k] = flut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    // Tiles of T idx8 blocks each; a thread block does nbx of them, so the tables
    // above are loaded once per nbx tiles.
    for (int bx = bx0; bx < bx0 + nbx; ++bx) {
        const i64 first = b0 + (i64)bx * T;
        if (first >= n_blocks) break;       // uniform across the thread block
        const i64 b = first + tid;
        int len = 0;
        if (b < n_blocks) {
            u32 code = lengths[b];
            if (code == 255u) {
                int lo = 0, hi = n_esc - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (esc_blocks[mid] < (u32)b) lo = mid + 1; else hi = mid;
                }
                len = (int)esc_lens[lo];
            } else {
                len = (int)code + minlen;
            }
        }
        int sum = len;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = SHFL_UP32(sum, off);
            if (lane >= off) sum += v;
        }
        __syncthreads();                    // tables loaded; previous tile written out

        if (b < n_blocks) {
            i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
            const i64 start = b * block;
            const int cnt = (int)min((i64)block, n_elements - start);
            if (FAST) {
                i64 wi = p >> 5;
                const int sh = (int)(p & 31);
                unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
                int nb = 64 - sh;
                wi += 2;
                u32 acc = 0;
                for (int i = 0; i < cnt; ) {
                    if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
                    u32 e = 0;
                    if (MS) {
                        const ME m = s_mlut[(u32)(buf >> 52)];
                        const int k = (int)(m >> (8 * MS + 4));
                        if (k) {            // bytes past the k-th are rewritten or unused
                            #pragma unroll
                            for (int j = 0; j < MS; ++j)
                                if (!NOWRITE) s_exp[tid * stride + i + j] = (u8)(m >> (8 * j));
                                else if (j < k && i + j < cnt) acc += (u32)(m >> (8 * j)) & 0xFF;
                            const int l = (int)(m >> (8 * MS)) & 15;
                            buf <<= l;
                            nb -= l;
                            i += k;
                            continue;
                        }
                    } else {
                        e = s_flut[(u32)(buf >> 52)];
                    }
                    u8 v; int l;
                    if (e) { v = (u8)(e & 0xFF); l = (int)(e >> 8); }
                    else {
                        const u32 w = (u32)(buf >> 32);
                        int table = 0, shift = 24;
                        v = s_lut[(w >> 24) & 0xFF];
                        while (v >= 240 && shift > 0) {
                            table = 256 - v;
                            shift -= 8;
                            v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                        }
                        l = s_lens[v];
                    }
                    if (NOWRITE) acc += v; else s_exp[tid * stride + i] = v;
                    buf <<= l;
                    nb -= l;
                    ++i;
                }
                if (NOWRITE) out_a[b] = (u16)acc;
            } else {
                for (int i = 0; i < cnt; ++i) {
                    const u32 w = peek32(words, p);
                    int table = 0, shift = 24;
                    u8 v = s_lut[(w >> 24) & 0xFF];
                    while (v >= 240 && shift > 0) {
                        table = 256 - v;
                        shift -= 8;
                        v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                    }
                    s_exp[tid * stride + i] = v;
                    p += s_lens[v];
                }
            }
        }
        __syncthreads();
        if (NOWRITE) continue;

        // Write-out, four weights per step: one u32 read of sign/mantissa bytes,
        // one u64 store (tiles, splits and rows are all multiples of 4 weights).
        const i64 base = first * block;
        const int total = T * block;
        for (int k = tid * 4; k < total; k += T * 4) {
            const i64 g = base + k;
            if (g >= n_elements) break;
            const u8* e = s_exp + (k >> 6) * stride + (k & 63);
            if (g + 4 <= n_elements) {
                const u32 sm4 = *(const u32*)(sign_mantissa + g);
                unsigned long long o = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                    o |= (unsigned long long)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F)) << (16 * j);
                }
                if (g < split) *(unsigned long long*)(out_a + (g - out0)) = o;
                else           *(unsigned long long*)(out_b + (g - split)) = o;
            } else {
                for (int j = 0; g + j < n_elements; ++j) {
                    const u32 sm = sign_mantissa[g + j];
                    const u16 v = (u16)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F));
                    if (g + j < split) out_a[g + j - out0] = v; else out_b[g + j - split] = v;
                }
            }
        }
    }
}



// v4: v3 plus the multi-symbol table, MS = 3 (u32 entries) or 4 (u64).
#define DECODE_V4(MS)                                                                   \
extern "C" __global__ void decode_idx8_v4s##MS(                                         \
    const u8*  __restrict__ luts, int n_luts,                                           \
    const u32* __restrict__ words,                                                      \
    const u8*  __restrict__ sign_mantissa,                                              \
    const u8*  __restrict__ lengths,                                                    \
    const u32* __restrict__ superblocks,                                                \
    const u32* __restrict__ esc_blocks,                                                 \
    const u32* __restrict__ esc_lens, int n_esc,                                        \
    int minlen, int block, int n_blocks, i64 n_elements,                                \
    u16* __restrict__ out, const u16* __restrict__ flut /* unused */,                   \
    const MEntry<MS>::T* __restrict__ mlut, int tiles)                                  \
{                                                                                       \
    idx8_body<true, MS>(luts, n_luts, words, sign_mantissa, lengths, superblocks,       \
                        esc_blocks, esc_lens, n_esc, minlen, block, n_blocks, n_elements, \
                        out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, mlut); \
}
DECODE_V4(3)
'''

_fns = {}  # CUDA device id -> kernel: a loaded function belongs to one device's context (REVIEW C4)


def kernel():
    """The kernel for CuPy's current device, compiled and loaded on first use there."""
    dev = cp.cuda.Device().id
    fn = _fns.get(dev)
    if fn is None:
        fn = _fns[dev] = cp.RawModule(code=SRC, backend="nvrtc").get_function("decode_idx8_v4s3")
    return fn


def is_idx8(module):
    return hasattr(module, 'idx8_lengths')


def words_be(stream):
    """The exponent byte stream (uint8 tensor) as big-endian u32 words, padded by two words, returned as uint8 bytes in
    the order the kernel reads them (little-endian u32 loads of byte-swapped words)."""
    pad = (-stream.numel()) % 4 + 8
    b = torch.cat([stream.view(torch.uint8).reshape(-1), stream.new_zeros(pad, dtype=torch.uint8)])
    return b.view(-1, 4).flip(1).reshape(-1).contiguous()


def prepare_unit(module):
    """Once per unit after loading: the exponent stream as kernel words (in the GPU buffer or in its CPU offloaded
    copy), the index fields as uint8 bytes, the host-side constants and the multi-code table."""
    if getattr(module, '_idx8_ready', False):
        return
    off = getattr(module, 'offloaded_tensors', {})
    if 'encoded_exponent' in off:
        cpu = off['encoded_exponent']
        words = words_be(cpu)
        off['encoded_exponent'] = words.pin_memory() if cpu.is_pinned() else words  # keep pinned copies pinned (C7)
    else:
        module.register_buffer('encoded_exponent', words_be(module.encoded_exponent))
    meta = module.idx8_meta.detach().cpu().view(torch.int64).tolist()
    block, minlen = int(meta[0]), int(meta[1])
    if block != 64:
        raise ValueError(f"idx8 block of {block} weights; this decoder needs 64 (df11pack --idx8-block 64)")
    luts = module.luts.detach().cpu().numpy().reshape(-1)
    n_blocks = module.idx8_lengths.numel()
    n_esc = module.idx8_escape_blocks.numel()
    dev = module.luts.device
    consts = {
        'minlen': minlen, 'n_blocks': n_blocks, 'n_esc': n_esc,
        'mlut': torch.from_numpy(multi_lut(luts, 3, 12).view(np.uint8).copy()).to(dev),
        # an empty escape table still needs a valid address; the kernel reads it only for a length code of 255
        'esc_pad': torch.zeros(4, dtype=torch.uint8, device=dev),
    }
    object.__setattr__(module, '_idx8_consts', consts)
    object.__setattr__(module, '_idx8_ready', True)


def decode_unit(module, out_ptr, n_elements, threads=THREADS):
    """Launch decode_idx8_v4s3 for one prepared unit whose buffers are on its device, writing n_elements BF16 values at
    out_ptr (a device pointer)."""
    c = module._idx8_consts
    if c['mlut'].device != module.luts.device:
        c['mlut'] = c['mlut'].to(module.luts.device)
        c['esc_pad'] = c['esc_pad'].to(module.luts.device)
    esc_b = module.idx8_escape_blocks if c['n_esc'] else c['esc_pad']
    esc_l = module.idx8_escape_lengths if c['n_esc'] else c['esc_pad']
    key = (module.luts.data_ptr(), module.encoded_exponent.data_ptr(), module.sign_mantissa.data_ptr(),
           module.idx8_lengths.data_ptr(), module.idx8_superblocks.data_ptr(), esc_b.data_ptr(), esc_l.data_ptr(),
           c['mlut'].data_ptr(), out_ptr, n_elements, threads)
    hit = getattr(module, '_idx8_launch', None)
    if hit is None or hit[0] != key:
        n_luts = module.luts.numel() // 256
        args = (
            np.uint64(module.luts.data_ptr()), np.int32(n_luts), np.uint64(module.encoded_exponent.data_ptr()),
            np.uint64(module.sign_mantissa.data_ptr()), np.uint64(module.idx8_lengths.data_ptr()),
            np.uint64(module.idx8_superblocks.data_ptr()), np.uint64(esc_b.data_ptr()), np.uint64(esc_l.data_ptr()),
            np.int32(c['n_esc']), np.int32(c['minlen']), np.int32(64), np.int32(c['n_blocks']), np.int64(n_elements),
            np.uint64(out_ptr), np.uint64(0), np.uint64(c['mlut'].data_ptr()), np.int32(1),
        )
        grid = (math.ceil(c['n_blocks'] / threads),)
        shared = ((n_luts * 256 + 15) & ~15) + 4096 * 4 + threads * (64 + 2)
        hit = (key, grid, args, shared)
        object.__setattr__(module, '_idx8_launch', hit)
    _, grid, args, shared = hit
    with cp.cuda.Device(module.luts.device.index), torch_stream(module.luts.device):
        kernel()(grid, (threads,), args, shared_mem=shared)
