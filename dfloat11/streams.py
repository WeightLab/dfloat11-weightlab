"""CuPy stream bound to PyTorch's current CUDA stream.

Kernels launched by CuPy go to CuPy's current stream, which is the legacy default stream unless set. PyTorch work may
run on another stream: a non-default `torch.cuda.Stream`, or the side stream that `torch.cuda.graph` captures on. A
decode launched on the default stream then is not ordered with the matrix product that reads its output, and is left
out of a captured graph, whose replay then runs without the decode. Reported in LeanModels/DFloat11 issue #44
(2026-12-09) for dfloat11 0.5.0; every launch in this package goes through `torch_stream`.
"""
import cupy as cp
import torch


def torch_stream(device):
    """The CuPy stream for PyTorch's current stream on `device`, to enter (`with`) around a launch; create it inside
    `cp.cuda.Device(device.index)`."""
    return cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
