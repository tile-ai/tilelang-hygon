# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Cached PyTorch interface for HCU BF16 Conv3d."""

from functools import lru_cache
from typing import Optional, Tuple, Union

import torch
import tilelang

from perf.convolution.conv3d_bf16 import (
    _make_general_conv3d_prim_func,
    _triple,
    gemm_bf16_wasp_bias,
    is_zerocopy_patchembed,
    select_bf16_auto_schedule,
)
from perf.convolution.conv_wasp_api import _resolve_hcu_device

__all__ = [
    "conv3d_bf16",
    "gemm_bf16_wasp_bias",
    "get_conv3d_bf16_kernel",
    "is_zerocopy_patchembed",
    "select_bf16_auto_schedule",
]


@lru_cache(maxsize=64)
def _cached_wasp_kernel(device_index, M, N, K, **options):
    if device_index is None:
        return gemm_bf16_wasp_bias(M, N, K, **options)
    with torch.cuda.device(device_index):
        return gemm_bf16_wasp_bias(M, N, K, **options)


@lru_cache(maxsize=128)
def _cached_general_runner(
    device_index: int | None,
    N: int,
    IC: int,
    D: int,
    H: int,
    W: int,
    OC: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int] = (1, 1, 1),
    padding: Tuple[int, int, int] = (0, 0, 0),
    dilation: Tuple[int, int, int] = (1, 1, 1),
    has_bias: bool = True,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 512,
    k_pack: int = 2,
    swizzle_panel: int = 8,
    double_lds: bool = True,
):
    main_func = _make_general_conv3d_prim_func(
        N=N,
        IC=IC,
        D=D,
        H=H,
        W=W,
        OC=OC,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        has_bias=has_bias,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        threads=threads,
        k_pack=k_pack,
        swizzle_panel=swizzle_panel,
        double_lds=double_lds,
    )
    out_idx = [3] if has_bias else [2]
    if device_index is None:
        kernel = tilelang.compile(main_func, out_idx=out_idx)
    else:
        with torch.cuda.device(device_index):
            kernel = tilelang.compile(main_func, out_idx=out_idx)

    def run(x, weight, bias=None):
        return kernel(x, weight, bias) if has_bias else kernel(x, weight)

    run.main_kernel = kernel
    return run


def get_conv3d_bf16_kernel(
    M: int,
    N: int,
    K: int,
    *,
    num_persistent_blocks: int | None = None,
    auto_schedule: bool = True,
    device: torch.device | str | int | None = None,
    **options,
):
    """Return a cached matrix kernel for a static flattened shape."""
    if num_persistent_blocks is not None and (type(num_persistent_blocks) is not int or num_persistent_blocks <= 0):
        raise ValueError("num_persistent_blocks must be a positive integer")
    device_index = None
    if num_persistent_blocks is None or device is not None:
        device_index, props, _ = _resolve_hcu_device(device)
        if num_persistent_blocks is None:
            num_persistent_blocks = props.multi_processor_count
    if auto_schedule:
        options = {**select_bf16_auto_schedule(M, N, K, num_persistent_blocks), **options}
    options["num_persistent_blocks"] = num_persistent_blocks
    return _cached_wasp_kernel(device_index, M, N, K, **options)


def conv3d_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    num_persistent_blocks: Optional[int] = None,
    auto_schedule: bool = True,
    **kernel_opts,
) -> torch.Tensor:
    """Run BF16 Conv3d with a zero-copy matrix fast path and a general fallback."""
    if kernel_opts.pop("split_k", 1) != 1:
        raise ValueError("BF16 Conv3d requires split_k=1")
    if num_persistent_blocks is not None and (type(num_persistent_blocks) is not int or num_persistent_blocks <= 0):
        raise ValueError("num_persistent_blocks must be a positive integer")
    for name, tensor in (("x", x), ("weight", weight), ("bias", bias)):
        if name == "bias" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be a BF16 tensor")
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous and on the input device")
    if x.ndim != 5 or weight.ndim != 5 or min(*x.shape, *weight.shape) <= 0:
        raise ValueError("x and weight must have five positive dimensions")
    N_b, IC, D, H, W = x.shape
    OC, W_IC, KD, KH, KW = weight.shape
    if IC != W_IC:
        raise ValueError("input channels must match weight")
    if bias is not None and bias.shape != (OC,):
        raise ValueError(f"bias must have shape ({OC},)")
    st = _triple(stride)
    pad = _triple(padding)
    dil = _triple(dilation)
    if min(st) <= 0 or min(dil) <= 0 or min(pad) < 0:
        raise ValueError("stride and dilation must be positive and padding nonnegative")
    if any(size + 2 * padding_dim <= rate * (width - 1)
           for size, padding_dim, rate, width in zip(x.shape[2:], pad, dil, weight.shape[2:])):
        raise ValueError("effective kernel exceeds padded input")

    device_index = x.device.index if x.device.type == "cuda" else None
    if is_zerocopy_patchembed(D, H, W, (KD, KH, KW), st, pad, dil):
        M = N_b
        K = IC * KD * KH * KW
        if num_persistent_blocks is None:
            num_persistent_blocks = torch.cuda.get_device_properties(x.device).multi_processor_count
        opts = select_bf16_auto_schedule(M, OC, K, num_persistent_blocks) if auto_schedule else {}
        opts.update(kernel_opts)
        opts["num_persistent_blocks"] = num_persistent_blocks
        opts["has_bias"] = bias is not None
        kernel = _cached_wasp_kernel(device_index, M, OC, K, **opts)
        dummy_bias = bias if bias is not None else torch.empty(OC, device=x.device, dtype=torch.bfloat16)
        if x.device.type == "cuda":
            with torch.cuda.device(x.device):
                out = kernel(x.view(M, K), weight.view(OC, K), dummy_bias)
        else:
            out = kernel(x.view(M, K), weight.view(OC, K), dummy_bias)
        return out.view(M, OC, 1, 1, 1)

    runner = _cached_general_runner(
        device_index=device_index,
        N=N_b,
        IC=IC,
        D=D,
        H=H,
        W=W,
        OC=OC,
        kernel_size=(KD, KH, KW),
        stride=st,
        padding=pad,
        dilation=dil,
        has_bias=(bias is not None),
        block_M=kernel_opts.get("block_M", 64),
        block_N=kernel_opts.get("block_N", 64),
        block_K=kernel_opts.get("block_K", 32),
        threads=kernel_opts.get("threads", 256),
        k_pack=kernel_opts.get("k_pack", 1),
        swizzle_panel=kernel_opts.get("swizzle_panel", 0),
        double_lds=kernel_opts.get("double_lds", False),
    )
    if x.device.type == "cuda":
        with torch.cuda.device(x.device):
            return runner(x, weight, bias)
    return runner(x, weight, bias)
