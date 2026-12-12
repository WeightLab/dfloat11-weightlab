# DFloat11: Lossless Compression of LLMs and Diffusion Models for Efficient GPU Inference

> **WeightLab's DFloat11.** This repository is LeanModels/DFloat11 (Apache-2.0, at its commit 4577338 of
> 2025-11-24) carried on independently: the same package name, file format, compressor and loader API, plus the fixes and
> the faster decoder listed under [What changed](#what-changed). It is not a fork on GitHub and sends nothing
> upstream; whoever wants it can clone it. The changes are AI-built and human-directed: Claude Code (Anthropic) did
> most of the coding, debugging and test runs; the author chose what to build and measure, and decides what is
> published. The rest of this file is LeanModels' README, kept as documentation of the format and the API.

## What changed

Relative to LeanModels/DFloat11 at 4577338 (`CHANGELOG.md` has the dates and the evidence for each item):

1. **Loads with transformers 4.52+ and 5.x**, including MoE checkpoints with fused experts (transformers 5), through
   the library's own checkpoint renamings; fails with a `ValueError` instead of loading a model partially when a
   tensor cannot be placed (`dfloat11/dfloat11.py`, `load_and_replace_tensors`). Checked on the 20 official DFloat11
   releases (meta-device load) and on GPU for Qwen3-0.6B, Qwen3-8B, DeepSeek-R1-Distill-Llama-8B,
   Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus: same tokens as `dfloat11` 0.5.0 on transformers 4.57.
2. **Bounded `gaps` read.** `decode.cu` reads one byte past the `gaps` buffer for the last threads; when the buffer
   ends at the end of its memory segment that read faults (seen once, Mistral-Nemo layer 21 on an L40S). The loader
   pads `gaps` with 8 zero bytes; the byte read never changes a decoded value.
3. **A faster decoder, `dfloat11/decoder_v2.py`** (`df11_decode_fast2` from WeightLab/df11-kernels, MIT), the
   default; `decoder="official"` or `DFLOAT11_DECODER=official` selects `decode.ptx`. Same weights bit for bit as
   `decode.ptx` on the five models above; its speed depends on the GPU: Qwen3-8B 1.57x the official kernel on an
   RTX 3090, 1.26x per generated token on an A40, 0.96x on an L40S (measured as a patch of `dfloat11` 0.5.0,
   df11-kernels/cuda/README.md "Tested on"); Qwen3-0.6B 1.90x on a GTX 1050 Ti (kernel alone, 2026-10-26). The kernel is compiled at run time by cupy (NVRTC); it also compiles with
   hiprtc for AMD (32-lane shuffles), untested on AMD datacenter GPUs. The launch arguments are cached per unit.
4. **idx8 files** (df11pack `--index idx8`) load with the same API and decode with the idx8 kernel of
   WeightLab/idx8-kernels (`dfloat11/decoder_idx8.py`), whatever the decoder choice. In ComfyUI (2026-10-26, GTX 1050
   Ti, Lumina-Image-2.0 and Anima Turbo v1.1) the official kernel, v2 and idx8 gave the BF16 image pixel for pixel
   (df11-kernels/cuda/results/gtx1050ti_comfyui/SESSION.md).
5. **A checkpoint tensor the model has no module for** is reported and ignored when every model weight is loaded
   (Lumina-Image-2.0's `norm_final.weight` in ComfyUI); it stays an error when a model weight is left unloaded, and
   always for a DFloat11 unit's tensor.
6. **Device check before each launch**: a unit whose tensors are not all on one CUDA device raises `RuntimeError`
   instead of handing the kernel host pointers (an illegal memory access in ComfyUI, 2026-10-26, with the model kept
   on the CPU of a 4 GiB GPU).
7. **Every decode launched on PyTorch's current CUDA stream** (`dfloat11/streams.py`), for the official kernel, v2
   and idx8. `dfloat11` 0.5.0 launches on CuPy's default stream, so under `torch.cuda.graph` the decode is not
   captured and a replay reads stale weights, and on a non-default `torch.cuda.Stream` the matrix product is not
   ordered after the decode (LeanModels/DFloat11 issue #44, 2026-12-09).
8. **Tests on the CPU** (`python -m unittest discover -s tests -t .`): the CPU reference of `decode.cu` against the
   source weights of a synthetic unit, the multi-code tables of the decoder against that reference window by window,
   the decoder selection, the idx8 path, the loader rule of item 5, the device check and the launch stream, with
   stand-ins for cupy.
   Mutants in `tests/MUTANTS.md`.

~~**Status, 2026-10-20:** the integrated form of item 3 (inside this package rather than as a patch) has not run on a
GPU yet; the kernel and the launch path are the ones measured in df11-kernels. First GPU session pending.~~

**Status, 2026-10-26:** the integrated form has run on one GPU, a GTX 1050 Ti (compute capability 6.1), with
Qwen3-0.6B and transformers 5.17.0: the same 128 generated tokens with `decoder="v2"` and `decoder="official"`, all 28
compressed modules the same bits, a mutant caught; the kernel alone 1.90x the official kernel on that GPU
(df11-kernels/cuda/results/gtx1050ti/SESSION.md). Not yet run on a datacenter GPU in this form; why the speed ratio
differs between GPUs: df11-kernels/cuda/SPEED_ACROSS_GPUS.md.

Compressing: [df11pack](https://github.com/WeightLab/df11pack) writes the same files from a BF16 checkpoint without a
GPU; `compress_model` here is the original compressor.

---

[![PyPI version](https://img.shields.io/pypi/v/dfloat11.svg?color=blue)](https://pypi.org/project/dfloat11/)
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
