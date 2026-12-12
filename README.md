# dfloat11-weightlab

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and test runs; the author chose
> what to build and measure, and decides what is published.

[LeanModels/DFloat11](https://github.com/LeanModels/DFloat11) (Apache-2.0) at its commit 4577338 of 2025-11-24,
carried on by WeightLab in a separate repository: the same Python package name (`dfloat11`), file format, compressor
and loader API, with the fixes and the faster decoder listed under [What changed](#what-changed). It is not
LeanModels' project and is not on PyPI: `pip install dfloat11` installs LeanModels' package, not this one. The
fixes of items 1 and 2 were also offered to LeanModels as
[PR #43](https://github.com/LeanModels/DFloat11/pull/43) (opened 2026-09-28 from the author's fork, open on
2026-12-12). LeanModels' README follows [below](#leanmodels-readme-at-4577338), kept as documentation of the format and
the API.

Evidence for each item is in [WeightLab/df11-kernels](https://github.com/WeightLab/df11-kernels) (`cuda/RESULTS.md`,
cited by section) and in `tests/`; `CHANGELOG.md` has the dates.

## Install

    git clone https://github.com/WeightLab/dfloat11-weightlab
    cd dfloat11-weightlab
    pip install ".[cuda12]"        # or ".[cuda11]"

This installs the package `dfloat11`, version 0.5.0+weightlab.2, in place of LeanModels' `dfloat11` if that is
installed. It needs an NVIDIA GPU, PyTorch and CuPy; CuPy compiles the v2 and idx8 kernels at their first use on each
GPU. The usage is LeanModels' (`DFloat11Model.from_pretrained`, below), plus `decoder=`. `examples/` is LeanModels'
and unchanged: its `pip install` lines install LeanModels' package, and the examples were not run with this one.

## What changed

Relative to LeanModels/DFloat11 at 4577338:

1. **Loads with transformers 4.52+ and 5.x**, including MoE checkpoints, whose experts transformers 5 fuses, through
   the library's own checkpoint renamings; raises `ValueError` instead of loading a model partially when a tensor
   cannot be placed (`dfloat11/dfloat11.py`, `load_and_replace_tensors`). Checked with the fork branch this
   repository started from (df11-kernels `cuda/RESULTS.md` sections 4, 5, 7): Gemma-3-4B-it-DF11 and Qwen3-8B-DF11 on
   transformers 4.51.3, 4.57.6 and 5.17.0 load every unit and every other parameter byte-identical to `dfloat11` 0.5.0
   on 4.51.3, with the same tokens on the same GPU (RTX A5000, RTX 3090); small Qwen3-MoE and Mixtral models with
   random weights give logits bit-identical to transformers' own BF16 load; on transformers 5.17,
   DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus give the same tokens with v2 and
   the official kernel (L40S), and Qwen3-30B-A3B (compressed with df11pack) 64 tokens identical to BF16 (A100).
   `tests/test_loader.py` repeats the MoE case on the CPU.
2. **Bounded `gaps` read.** `decode.cu`'s last thread reads one byte past the `gaps` buffer (in all 973 units of 20
   official releases, from their headers); when the buffer ends at the end of its memory segment, that read faults
   (seen once: Mistral-Nemo, model.layers.21, on an L40S). The loader pads `gaps` with 8 zero bytes; the byte read
   never changes a decoded value (sections 5 and 7).
3. **A faster decoder, `dfloat11/decoder_v2.py`** (`df11_decode_fast2` from df11-kernels, MIT), the default;
   `decoder="official"` or `DFLOAT11_DECODER=official` selects `decode.ptx`. Every unit the same bits as the source
   weights, as with `decode.ptx`, on Qwen3-0.6B and Qwen3-8B (RTX 3090), DeepSeek-R1-Distill-Llama-8B,
   Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus (L40S), and Qwen3-0.6B (GTX 1050 Ti); on the A40, Qwen3-8B's
   38 modules the same bits as `decode.ptx` decodes them inside the package. Speed depends on the GPU
   (official kernel's time / v2's): kernel alone, Qwen3-8B 1.57x on an RTX 3090, the three L40S models 0.964-0.966x,
   Qwen3-0.6B 1.90x on a GTX 1050 Ti; per generated token, Qwen3-8B 1.26x on an A40 (v2 patched into `dfloat11`
   0.5.0, transformers 4.57.6), the three models 0.975-0.979x on the L40S, Qwen3-0.6B 1.051-1.085x on the GTX 1050 Ti in
   two runs (in this package; our reading: that machine's CPU sets the pace) (sections 1, 3, 5, 9). The kernel is compiled at run time by CuPy
   (NVRTC). Its source also compiles with hiprtc for AMD: df11-kernels' HIP build of it was bit for bit on an
   MI300X and a Radeon Vega iGPU (gfx90c) (sections 8, 11); this package has not run on AMD. Launch arguments are
   cached per unit; each kernel is loaded once per GPU (not run on more than one GPU).
4. **idx8 files** (df11pack `--index idx8`) load with the same API and decode with the idx8 kernel of
   [WeightLab/idx8-kernels](https://github.com/WeightLab/idx8-kernels) (`dfloat11/decoder_idx8.py`), whatever the
   decoder choice. idx8 files are not standard DFloat11 files: only this package reads them. In ComfyUI (2026-10-26/27,
   GTX 1050 Ti with 4 GiB; mingyi456's ComfyUI-DFloat11-Extended node with this package in place of `dfloat11`, its
   cpu_offload on; Lumina-Image-2.0 and Anima Turbo v1.1, 512 x 512, 8 steps, one seed) the official kernel, v2 and
   idx8 each gave the BF16 reference image pixel for pixel (section 10).
5. **A checkpoint tensor the model has no module for** is reported and ignored when every model weight is loaded
   (Lumina-Image-2.0's `norm_final.weight` in ComfyUI); it is an error when a model weight is left unloaded, and
   always for a DFloat11 unit's tensor. A model parameter that the checkpoint does not fill is always an error
   (`tests/test_unexpected.py`).
6. **Device check before each launch**: a unit whose tensors are not all on one CUDA device raises `RuntimeError`
   instead of handing the kernel host pointers. Found in ComfyUI on a 4 GiB GPU (2026-10-26), which left the units on
   the CPU: an illegal memory access; with the check, a `RuntimeError` ComfyUI survives (section 10, runs 4a and 4b).
7. **Every decode launched on PyTorch's current CUDA stream** (`dfloat11/streams.py`), for the official kernel, v2
   and idx8, and v2's tables copied on that stream. `dfloat11` 0.5.0, and this package before the change, launch on
   CuPy's default stream, so under `torch.cuda.graph` the decode is not captured. Measured on this package before the
   change (GTX 1050 Ti, Qwen3-0.6B): after a graph replay 0 of 8 units equal to eager, whole-model logits cosine
   0.3256 to eager's, no error raised; after it, graph replay equals eager bit for bit, official and v2 (section 12). On a
   non-default `torch.cuda.Stream`, by CUDA's stream semantics, the matrix product is not ordered after a decode on
   another stream: the race reported in LeanModels/DFloat11 issue #44 (2026-12-09). Our side-stream check did not see
   it, before or after the change, but it could not have: a race injected on purpose did not show either (no working
   positive control, section 12).
8. **Tests on the CPU** (`python -m unittest discover -s tests -t .`, with stand-ins for CuPy): the CPU reference of
   `decode.cu` against the source weights of a synthetic unit; the decoder's multi-code tables against that reference
   window by window; the decoder selection; the idx8 path; the loader rule of item 5; the device check; the launch
   stream and device; the loader on transformers 5 with a tiny MoE model (needs transformers 5). Mutants in
   `tests/MUTANTS.md`. The kernels themselves run only on a GPU, checked in df11-kernels.

## Tested on (2026-12-12)

This package itself (not as a patch of `dfloat11` 0.5.0) has run on one GPU, a GTX 1050 Ti (compute capability 6.1),
with torch 2.14.1: Qwen3-0.6B on transformers 5.17.0, and in ComfyUI Lumina-Image-2.0 and Anima Turbo v1.1 on
transformers 5.20.2:

| date, commit | checks | df11-kernels `cuda/RESULTS.md` |
|---|---|---|
| 2026-10-26, 974238c | same 128 tokens with v2 and the official kernel, 28 of 28 modules the same bits | section 9 |
| 2026-10-26 to 2026-10-27, 3a80524 to 6f3d820 | ComfyUI (item 4); the device check (item 6) | section 10 |
| 2026-12-12, 614f1a4 | stream checks of item 7 | section 12 |
| 2026-12-12, 2b738b0 (after the review fixes) | stream checks, same tokens and 28 of 28 modules, idx8 28 units bit for bit against the source | section 13 |

Later commits changed the loader only, checked on the CPU (`tests/`, including a real df11pack idx8 file). Not run in this form on a datacenter GPU, on AMD
or on more than one GPU. Why v2's speed ratio differs between GPUs: df11-kernels `cuda/SPEED_ACROSS_GPUS.md` (a
hypothesis).

Compressing: [df11pack](https://github.com/WeightLab/df11pack) writes DFloat11 files from a BF16 checkpoint without a
GPU, byte-identical to the official releases its README lists; `compress_model` here is LeanModels' compressor.

## How this was made

Written with Claude Code (Anthropic), under the author's direction: Claude Code wrote most of the code and
documentation and ran the tests; the author chose what to build and measure, and decides what to publish. Every
WeightLab commit carries a `Co-Authored-By` trailer. The rules the work follows are in `NORMS.md`; how to report a
problem, in `REPORTING.md`.

## Licence

Apache-2.0 (`LICENSE`), as LeanModels/DFloat11; `NOTICE` lists the modifications and the code taken from WeightLab's
MIT repositories.

---

# LeanModels' README (at 4577338)

Its title was "DFloat11: Lossless Compression of LLMs and Diffusion Models for Efficient GPU Inference". Kept
unchanged below, except for the PyPI badge, removed. Its installation section installs LeanModels' package from PyPI;
for this repository see [Install](#install).

[![arXiv](https://img.shields.io/badge/arXiv-2504.11651-b31b1b.svg)](https://arxiv.org/abs/2504.11651)
[![Hugging Face](https://img.shields.io/badge/Model-%F0%9F%A4%97-yellow.svg)](https://huggingface.co/DFloat11)

**DFloat11** is a lossless compression framework that reduces the size of Large Language Models (LLMs) and diffusion models (e.g. FLUX.1, Qwen-Image, etc.) by approximately **30%** while preserving **bit-for-bit identical outputs** to the original model. It enables efficient GPU inference on resource-constrained hardware without sacrificing any accuracy.

## 📰 News
- [09/18/2025] Our research paper is accepted to NeurIPS 2025! Hope to see you at the San Diego Convention Center in December!
- [08/24/2025] Compression code released!
  * Reduce the size of any model by 30% with DFloat11 compression.
  * Get started here: [examples/compress_flux1](https://github.com/LeanModels/DFloat11/tree/master/examples/compress_flux1).
- [07/29/2025] Efficient CPU Offloading Now Supported!
  * Our latest update enables highly memory-efficient inference by keeping only one transformer block in GPU memory at a time. For example, CPU offloading reduces peak GPU memory for inference of **FLUX.1-Krea-dev from 17.5 to 9.8 GB, Qwen3-8B from 12.4 to 2.3 GB, and HiDream-I1-Full from 26.4 to 9.6 GB**.
  * An example of using CPU offloading with FLUX.1-Krea-dev-DF11 can be found [here](https://huggingface.co/DFloat11/FLUX.1-Krea-dev-DF11).
  * To enable CPU offloading, simply set `cpu_offload=True` when calling `DFloat11Model.from_pretrained(...)`.
- [05/23/2025] **Wan2.1** support is now live! [`DFloat11/Wan2.1-T2V-14B-Diffusers-DF11`](https://huggingface.co/DFloat11/Wan2.1-T2V-14B-Diffusers-DF11)
  * Text-to-video generation with DFloat11 *Wan2.1 14B* using only 24GB VRAM!
  * Get started here: [examples/wan2.1](https://github.com/LeanModels/DFloat11/tree/master/examples/wan2.1).
- [05/06/2025] **DFloat11 now supports [`FLUX.1-dev`](https://huggingface.co/black-forest-labs/FLUX.1-dev)**
  * 🖼️ Generate stunning text-to-image results on GPUs with **less than 24GB VRAM** --- no quality lost!
  * 📂 Get started here: [examples/flux.1](https://github.com/LeanModels/DFloat11/tree/master/examples/flux.1).
- [05/05/2025] The `dfloat11` pip package has been upgraded to `v0.2.0`! Run `pip install -U dfloat11[cuda12]` to upgrade to the latest version. We have made the following important changes:
  * We added support for Qwen 3, Gemma 3, and Phi 4!
  * The GPU decompression kernel is now 20-40% faster! We achieved it by improving thread occupancy and implementing tons of optimizations.
  * The DFloat11 models are now stored in safetensors format for better safety and loading performance.
  * When using a DFloat11 model, only the compressed model is downloaded, not the original model.

## 📦 Installation

Requires a CUDA-compatible GPU (with CUDA 12) and [PyTorch](https://pytorch.org/get-started/locally/) installed.

To install from PyPI:
```bash
pip install -U dfloat11[cuda12]
```

[Optional] To compile the GPU kernel and install locally:
```bash
nvcc -O3 -ptx dfloat11/decode.cu -o dfloat11/decode.ptx
pip install .[cuda12]
```

## 🔍 How It Works

DFloat11 compresses model weights using **Huffman coding** of BFloat16 exponent bits, combined with **hardware-aware algorithmic designs** that enable efficient on-the-fly decompression directly on the GPU. During inference, the weights remain compressed in GPU memory and are **decompressed just before matrix multiplications**, then **immediately discarded after use** to minimize memory footprint.

Key benefits:

* **No CPU decompression or host-device data transfer**: all operations are handled entirely on the GPU.
* **Decompression overhead is constant** per forward pass and **independent of batch size**, making DFloat11 increasingly efficient at larger batch sizes.
* DFloat11 is **much faster than CPU-offloading approaches**, enabling practical deployment in memory-constrained environments.
* At batch size = 1, inference is approximately 2× slower than the original BF16 model, but the performance gap narrows significantly with larger batches.
* The compression is **fully lossless**, guaranteeing that the model’s outputs are **bit-for-bit identical** to those of the original model.

## 🚀 Quick Start

1. Install the `dfloat11` pip package. See [Installation](#-installation).
2. Run the following code in Python, which automatically downloads the DFloat11 `Qwen3-8B` model and generates a response.
  ```python
  import torch
  from dfloat11 import DFloat11Model
  from transformers import AutoTokenizer

  model_id = "DFloat11/Qwen3-8B-DF11"

  model = DFloat11Model.from_pretrained(model_id, device_map="auto")

  tokenizer = AutoTokenizer.from_pretrained(model_id)
  tokenizer.pad_token = tokenizer.eos_token

  prompt = "Question: What is a binary tree and its applications? Answer:"
  inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)

  with torch.no_grad():
      output = model.generate(
          **inputs,
          max_new_tokens=256,
          do_sample=True,
      )

  print(tokenizer.batch_decode(output, skip_special_tokens=True))
  ```
3. Replace the `model_id` in the script above with any pre-compressed model in the [Model Hub](#-model-hub).

## 🏎️ Benchmarking Performance

To test the speed and memory consumption a DFloat11 LLM during inference:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --model_name_or_path DFloat11/Qwen3-8B-DF11 \
  --prompt "Question: What is a binary tree and its applications? Answer:" \
  --num_tokens 512 \
  --batch_size 1
```

> 💡 **Tip**: If you specify multiple CUDA devices (e.g., `CUDA_VISIBLE_DEVICES=0,1`), the model will be automatically distributed across them using 🤗 Accelerate's `device_map="auto"`.

### Arguments

- `--model_name_or_path`: HuggingFace name or local path of the DFloat11 model (e.g., `DFloat11/Qwen3-8B-DF11`). See the [Model Hub](#-model-hub) section for a list of available DFloat11 models.
- `--bf16`: *(Optional)* Turn on this flag when passing a BFloat16 model to `--model_name_or_path`
- `--prompt`: Input prompt string for text generation
- `--num_tokens`: Number of new tokens to generate per sample
- `--batch_size`: Number of prompts to process in parallel
- `--seed`: *(Optional)* Random seed for reproducible results

### Output

The script prints:
- Generated responses
- Total decoding latency
- Tokens per second (throughput)
- GPU memory usage (allocated and peak)

## 📚 Model Hub

| Model | DFloat11 Link |
|-------|---------------|
| Wan2.1 T2V 14B (see [examples/wan2.1](https://github.com/LeanModels/DFloat11/tree/master/examples/wan2.1)) | [DFloat11/Wan2.1-T2V-14B-Diffusers-DF11](https://huggingface.co/DFloat11/Wan2.1-T2V-14B-Diffusers-DF11) |
| FLUX.1 dev (see [examples/flux.1](https://github.com/LeanModels/DFloat11/tree/master/examples/flux.1)) | [DFloat11/FLUX.1-dev-DF11](https://huggingface.co/DFloat11/FLUX.1-dev-DF11) |
| Qwen 3 32B | [DFloat11/Qwen3-32B-DF11](https://huggingface.co/DFloat11/Qwen3-32B-DF11) |
| Qwen 3 14B | [DFloat11/Qwen3-14B-DF11](https://huggingface.co/DFloat11/Qwen3-14B-DF11) |
| Qwen 3 8B | [DFloat11/Qwen3-8B-DF11](https://huggingface.co/DFloat11/Qwen3-8B-DF11) |
| Qwen 3 4B | [DFloat11/Qwen3-4B-DF11](https://huggingface.co/DFloat11/Qwen3-4B-DF11) |
| Phi 4 Reasoning Plus | [DFloat11/Phi-4-reasoning-plus-DF11](https://huggingface.co/DFloat11/Phi-4-reasoning-plus-DF11) |
| Gemma 3 27B Instruct | [DFloat11/gemma-3-27b-it-DF11](https://huggingface.co/DFloat11/gemma-3-27b-it-DF11) |
| Gemma 3 12B Instruct | [DFloat11/gemma-3-12b-it-DF11](https://huggingface.co/DFloat11/gemma-3-12b-it-DF11) |
| Gemma 3 4B Instruct  | [DFloat11/gemma-3-4b-it-DF11](https://huggingface.co/DFloat11/gemma-3-4b-it-DF11) |
| Llama 3.1 8B Instruct | [DFloat11/Llama-3.1-8B-Instruct-DF11](https://huggingface.co/DFloat11/Llama-3.1-8B-Instruct-DF11) |
| DeepSeek R1 Distill Qwen 32B | [DFloat11/DeepSeek-R1-Distill-Qwen-32B-DF11](https://huggingface.co/DFloat11/DeepSeek-R1-Distill-Qwen-32B-DF11) |
| DeepSeek R1 Distill Qwen 14B | [DFloat11/DeepSeek-R1-Distill-Qwen-14B-DF11](https://huggingface.co/DFloat11/DeepSeek-R1-Distill-Qwen-14B-DF11) |
| DeepSeek R1 Distill Qwen 7B  | [DFloat11/DeepSeek-R1-Distill-Qwen-7B-DF11](https://huggingface.co/DFloat11/DeepSeek-R1-Distill-Qwen-7B-DF11) |
| DeepSeek R1 Distill Llama 8B | [DFloat11/DeepSeek-R1-Distill-Llama-8B-DF11](https://huggingface.co/DFloat11/DeepSeek-R1-Distill-Llama-8B-DF11) |
| ... | [Discover more models on our HF page!](https://huggingface.co/DFloat11) |

### How to Use a DFloat11 Model

1. Download a model using the HuggingFace command line tool:
  ```bash
  huggingface-cli download \
    DFloat11/Llama-3.1-8B-Instruct-DF11 \     # DFloat11 model name
    --local-dir ./Llama-3.1-8B-Instruct-DF11  # local path to download the DFloat11 model
  ```
2. Run the following in Python to load the model and tokenizer:
  ```python
  from dfloat11 import DFloat11Model
  from transformers import AutoTokenizer

  model_path = "./Llama-3.1-8B-Instruct-DF11"
  model = DFloat11Model.from_pretrained(model_path, device_map="auto")
  tokenizer = AutoTokenizer.from_pretrained(model_path)
  ```

## 🗜️ Compressing Models (BFloat16 → DFloat11)

The DFloat11 compression utility is exposed via the `compress_model` function.

Check [examples/compress_flux1](https://github.com/LeanModels/DFloat11/tree/master/examples/compress_flux1) for a detailed example on compressing the FLUX.1 model.

## 🔗 Links

👉 Explore pre-compressed DFloat11 models ready to use on HuggingFace: **[https://huggingface.co/DFloat11](https://huggingface.co/DFloat11)**

📂 Official Code Repository: [https://github.com/LeanModels/DFloat11](https://github.com/LeanModels/DFloat11)

## 🧠 Contributions

This work is brought to you by the team at Rice University and [xMAD.ai](https://xmad.ai/).

The GPU kernel was designed and implemented by [Tianyi Zhang](https://github.com/tonyzhang617).

## 📚 Citation

If you found our work useful or interesting, please consider citing our paper:

```bibtex
@inproceedings{
  zhang2025,
  title={70\% Size, 100\% Accuracy: Lossless {LLM} Compression for Efficient {GPU} Inference via Dynamic-Length Float ({DF}loat11)},
  author={Tianyi Zhang and Mohsen Hariri and Shaochen Zhong and Vipin Chaudhary and Yang Sui and Xia Hu and Anshumali Shrivastava},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://openreview.net/forum?id=xdNAVP7TGy}
}
```
