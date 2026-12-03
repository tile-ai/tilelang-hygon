# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Cached PyTorch entry point for the HCU WASP convolution demo."""

from functools import lru_cache

import torch
import tilelang.hcu.language as T

from perf.convolution.conv_wasp import _conv_geometry, conv_wasp_persistent


def _resolve_hcu_device(device):
    if not torch.cuda.is_available():
        raise RuntimeError("WASP convolution requires an HCU gfx946/gfx948 device")
    selected = (
        torch.device("cuda", device) if isinstance(device, int) else torch.device(device) if device is not None else torch.device("cuda")
    )
    if selected.type != "cuda":
        raise ValueError("WASP convolution requires a CUDA/HIP device")
    device_index = selected.index if selected.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_index)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        raise RuntimeError(f"WASP convolution requires gfx946/gfx948, got {arch!r}")
    return device_index, props, arch


@lru_cache(maxsize=128)
def _cached_kernel(device_index, nhw, **options):
    # Cache compiled kernels and scalar configuration, never input tensors.
    # A dynamic specialization shares one set of symbols across NHW shapes.
    with torch.cuda.device(device_index):
        n, h, w = nhw if nhw is not None else (T.dynamic("N"), T.dynamic("H"), T.dynamic("W"))
        return conv_wasp_persistent(N=n, H=h, W=w, **options)


def get_conv_wasp_kernel(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_H: int = 3,
    kernel_W: int | None = None,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 64,
    num_persistent_blocks: int | None = None,
    use_matrix_store: bool = True,
    use_matrix_load_filter: bool = True,
    input_bypass_l1: bool = False,
    filter_bypass_l1: bool = True,
    unroll_samples: bool = True,
    matrix_store_batch_atoms: int = 2,
    k_stagger_groups: int = 0,
    dynamic_nhw: bool = False,
    device: torch.device | str | int | None = None,
):
    """Return a cached kernel accepting NHWC input and OC/KH/KW/IC weight.

    The raw kernel returns [N*OH*OW, OC]. Use :func:`conv2d_wasp` for NHWC
    output and tensor validation. Defaults match the measured BM256/BN256/BK64
    schedule: sample unroll, MLS filter+BPS, TLS input without BPS, two-atom
    stores. K staggering is explicitly enabled with ``k_stagger_groups=16``.

    The grid defaults to one persistent CTA per device CU. Alignment is the
    largest power-of-two divisor of output M, capped at twice block_M. With
    dynamic_nhw=True, different NHW shapes reuse a kernel when their alignment
    class and other configuration agree. IC/OC and filter geometry stay static.
    """
    for name, size in (("N", N), ("H", H), ("W", W), ("IC", IC), ("OC", OC)):
        if type(size) is not int or size <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max(N, H, W, IC) > 65535:
        raise ValueError("TLS N/H/W/IC dimensions must be in [1, 65535]")
    if block_M not in (128, 256) or block_N not in (128, 256) or block_K not in (32, 64):
        raise ValueError("WASP requires block_M/N=128/256 and block_K=32/64")
    kernel_W = kernel_H if kernel_W is None else kernel_W
    padding, oh, ow = _conv_geometry(H, W, kernel_H, kernel_W, stride, dilation, padding)
    if max(oh, ow) > 65535:
        raise ValueError("TLS output H/W must fit in 16 bits")
    m = N * oh * ow
    if m > 2**31 - 1:
        raise ValueError("WASP output pixel count N*OH*OW must fit in signed 32 bits")
    max_m_align = min(m & -m, 2 * block_M)
    device_index, props, arch = _resolve_hcu_device(device)
    if input_bypass_l1 and arch != "gfx948":
        raise ValueError("TLS input bypass_l1 requires gfx948/B1")
    if filter_bypass_l1 and not use_matrix_load_filter and arch != "gfx948":
        raise ValueError("TLS filter bypass_l1 requires gfx948/B1; select MLS or disable bypass")
    if num_persistent_blocks is None:
        num_persistent_blocks = props.multi_processor_count
    if type(num_persistent_blocks) is not int or num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be a positive integer")
    return _cached_kernel(
        device_index,
        None if dynamic_nhw else (N, H, W),
        IC=IC,
        OC=OC,
        kernel_H=kernel_H,
        kernel_W=kernel_W,
        stride=stride,
        dilation=dilation,
        padding=padding,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_persistent_blocks=num_persistent_blocks,
        use_matrix_store=use_matrix_store,
        use_matrix_load_filter=use_matrix_load_filter,
        input_bypass_l1=input_bypass_l1,
        filter_bypass_l1=filter_bypass_l1,
        unroll_samples=unroll_samples,
        matrix_store_batch_atoms=matrix_store_batch_atoms,
        k_stagger_groups=k_stagger_groups,
        max_m_align=max_m_align,
    )


def conv2d_wasp(
    input: torch.Tensor,
    weight: torch.Tensor,
    *,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    **kernel_options,
) -> torch.Tensor:
    """Forward FP16 convolution: NHWC x OC/KH/KW/IC -> NHWC.

    Inputs must be contiguous tensors on the same HCU device. No global
    im2col, weight repacking, or implicit tensor copies are performed. This
    inference/demo entry point does not implement autograd. Optional tuning
    parameters are documented by :func:`get_conv_wasp_kernel`.

    Example::

        y = conv2d_wasp(x, w, padding=0, k_stagger_groups=16)  # 1x1
        y = conv2d_wasp(x, w, padding=1)                       # 3x3
    """
    for name, tensor in (("input", input), ("weight", weight)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 4 or tensor.dtype != torch.float16:
            raise ValueError(f"{name} must be a four-dimensional FP16 tensor")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous in NHWC / OC-KH-KW-IC order")
    if input.device != weight.device or input.device.type != "cuda":
        raise ValueError("input and weight must be on the same CUDA/HIP device")
    n, h, w, ic = input.shape
    oc, kh, kw, weight_ic = weight.shape
    if weight_ic != ic:
        raise ValueError("input and weight IC must match")
    padding, oh, ow = _conv_geometry(h, w, kh, kw, stride, dilation, padding)
    kernel = get_conv_wasp_kernel(
        n,
        h,
        w,
        ic,
        oc,
        kernel_H=kh,
        kernel_W=kw,
        stride=stride,
        dilation=dilation,
        padding=padding,
        device=input.device,
        **kernel_options,
    )
    with torch.cuda.device(input.device):
        return kernel(input, weight).view(n, oh, ow, oc)
