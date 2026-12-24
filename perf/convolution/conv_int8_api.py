# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Cached PyTorch interface for fused HCU INT8 WASP convolution."""

from functools import lru_cache

import torch

from perf.convolution.conv_int8 import (
    _MLS_B8_BYPASS_ALIGNMENT,
    _int8_geometry,
    conv_int8_bias_relu,
    select_int8_auto_schedule,
)
from perf.convolution.conv_wasp_api import _resolve_hcu_device


@lru_cache(maxsize=128)
def _cached_kernel(device_index, shape, **options):
    with torch.cuda.device(device_index):
        return conv_int8_bias_relu(*shape, **options)


def get_conv_int8_kernel(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 128,
    num_persistent_blocks: int | None = None,
    use_matrix_load_filter: bool = True,
    k_stagger_groups: int = 0,
    requantize: bool = False,
    use_dsl_matrix_store: bool = False,
    group_oc_tiles_on_die: bool = True,
    group_tail_oc_tiles_on_die: bool | None = None,
    use_adaptive_dual_die_layout: bool | None = None,
    use_s_barrier: bool = True,
    use_matrix_load_input: bool | None = None,
    has_residual: bool = False,
    has_residual_scale: bool = False,
    use_tail_balance: bool | None = None,
    tail_balance_m: int | None = None,
    tail_balance_n: int | None = None,
    auto_schedule: bool = False,
    device: torch.device | str | int | None = None,
):
    """Return a compiled kernel specialized to the static NHWC shape and device.

    The raw output has shape [N*OH*OW, OC]. It accepts a length-one FP32
    activation scale and length-OC FP32 weight scale and bias. With
    requantize=True it takes a length-one FP32 inverse output scale
    after bias and writes INT8. use_dsl_matrix_store selects
    the T.matrix_store epilogue for INT8 output. The grid
    defaults to one persistent CTA per device CU, capped by the output
    tile count. The cache retains kernels and scalar configuration only.
    OC tiles of the same M tile are grouped by default for a two-die launch
    that alternates raw CTA IDs. This applies with multiple OC tiles when
    the grid is divisible by twice the number of OC tiles.
    For balanced tails, group_tail_oc_tiles_on_die=True groups the OC tiles
    of each M stripe on one die within complete CTA groups, regardless of the
    main-tile policy. False uses raw CTA order; None follows the requested
    group_oc_tiles_on_die flag without the main-tile divisibility check.
    The default uses a single producer and CTA barriers. Set
    use_s_barrier=False to select the ebarrier schedule.
    For 1x1 with stride 1, padding 0 and a 16-byte-aligned row stride, the input
    defaults to MLS with L1 bypass, including a partial K tile. The input
    pointer must also be 16-byte aligned. Set use_matrix_load_input=False for TLS.
    With has_residual=True, the kernel accepts an additional [N*OH*OW, OC]
    residual tensor matching the output dtype immediately before O.
    With has_residual_scale=True, pass a length-one FP32 tensor before the INT8
    residual. The unscaled specialization keeps its original argument list.
    With use_tail_balance=True, eligible single-producer CTA-barrier schedules split a
    partial wave into 128x128 output tiles without splitting K.
    Set tail_balance_m=64 to try 64x128 (or 64x256 with tail_balance_n=256)
    tiles with FP16 or INT8 output (with or without residual).
    Set auto_schedule=True to automatically choose dual-die adaptive layout and
    TO-only / Two-Level / LO-only tail tiers (64x128, 128x128, 128x256 with
    K-depth gating) based on the static shape and CU count; any explicitly passed
    use_adaptive_dual_die_layout, use_tail_balance, tail_balance_m, or
    tail_balance_n overrides the automatic selection.
    """
    padding, _, _ = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    device_index, props, _ = _resolve_hcu_device(device)
    if num_persistent_blocks is None:
        num_persistent_blocks = props.multi_processor_count
    if auto_schedule:
        plan = select_int8_auto_schedule(
            N,
            H,
            W,
            IC,
            OC,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            block_M=block_M,
            block_N=block_N,
            block_K=block_K,
            num_persistent_blocks=num_persistent_blocks,
            requantize=requantize,
            use_dsl_matrix_store=use_dsl_matrix_store,
            group_oc_tiles_on_die=group_oc_tiles_on_die,
            use_s_barrier=use_s_barrier,
            use_tail_balance=use_tail_balance,
            tail_balance_m=tail_balance_m,
            tail_balance_n=tail_balance_n,
            use_adaptive_dual_die_layout=use_adaptive_dual_die_layout,
        )
        resolved_adaptive = plan["use_adaptive_dual_die_layout"]
        resolved_tail_balance = plan["use_tail_balance"]
        resolved_tail_m = plan["tail_balance_m"]
        resolved_tail_n = plan["tail_balance_n"]
    else:
        resolved_adaptive = False if use_adaptive_dual_die_layout is None else use_adaptive_dual_die_layout
        resolved_tail_balance = False if use_tail_balance is None else use_tail_balance
        resolved_tail_m = 128 if tail_balance_m is None else tail_balance_m
        resolved_tail_n = tail_balance_n
    return _cached_kernel(
        device_index,
        (N, H, W, IC, OC),
        kernel_size=kernel_size,
        stride=stride,
        dilation=dilation,
        padding=padding,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_persistent_blocks=num_persistent_blocks,
        use_matrix_load_filter=use_matrix_load_filter,
        k_stagger_groups=k_stagger_groups,
        requantize=requantize,
        use_dsl_matrix_store=use_dsl_matrix_store,
        group_oc_tiles_on_die=group_oc_tiles_on_die,
        group_tail_oc_tiles_on_die=group_tail_oc_tiles_on_die,
        use_adaptive_dual_die_layout=resolved_adaptive,
        use_s_barrier=use_s_barrier,
        use_matrix_load_input=use_matrix_load_input,
        has_residual=has_residual,
        has_residual_scale=has_residual_scale,
        use_tail_balance=resolved_tail_balance,
        tail_balance_m=resolved_tail_m,
        tail_balance_n=resolved_tail_n,
    )


def conv2d_int8_bias_relu(
    input: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    output_inv_scale: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    **kernel_options,
) -> torch.Tensor:
    """Run INT8 NHWC convolution, dequantization, bias and ReLU.

    The input and weight use symmetric INT8 quantization with zero point zero
    and layouts NHWC and OC/KH/KW/IC. The FP32 activation scale is per tensor.
    The FP32 weight scale and bias are per output channel. All tensors must
    be contiguous on the same HCU device. This is a forward inference API.
    The output defaults to FP16. Pass a scalar or length-one FP32
    output_inv_scale (positive and finite) for symmetric per-tensor INT8.
    The result is multiplied by this inverse scale, rounded to nearest even,
    and saturated to [0, 127] after ReLU.
    An optional residual tensor of shape (N, OH, OW, OC) or (N*OH*OW, OC) and
    output dtype (FP16 by default, INT8 when output_inv_scale is provided) is
    added after bias and before ReLU/requantization.
    For INT8 residuals, residual_scale is a positive finite scalar or length-one
    FP32 tensor on the same HCU. The kernel adds residual * residual_scale in
    FP32 with zero point zero. Omit it for unit scale. FP16 residuals are already
    in real units and do not accept residual_scale. Scale values are a caller
    precondition and are not read back by the API.
    """
    tensors = (
        ("input", input, torch.int8),
        ("weight", weight, torch.int8),
        ("activation_scale", activation_scale, torch.float32),
        ("weight_scale", weight_scale, torch.float32),
        ("bias", bias, torch.float32),
    )
    if output_inv_scale is not None:
        tensors += (("output_inv_scale", output_inv_scale, torch.float32),)
    if residual is not None:
        residual_dtype = torch.int8 if output_inv_scale is not None else torch.float16
        tensors += (("residual", residual, residual_dtype),)
    if residual_scale is not None:
        if residual is None or output_inv_scale is None:
            raise ValueError("residual_scale requires INT8 residual fusion with INT8 output")
        tensors += (("residual_scale", residual_scale, torch.float32),)
    for name, tensor, dtype in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with dtype {dtype}")
        if input.device.type != "cuda" or tensor.device != input.device:
            raise ValueError("all tensors must be on the same CUDA/HIP device")
    if input.ndim != 4 or weight.ndim != 4:
        raise ValueError("input and weight must be NHWC and OC/KH/KW/IC tensors")
    n, h, w, ic = input.shape
    oc, kh, kw, weight_ic = weight.shape
    if ic != weight_ic:
        raise ValueError("input and weight channel counts must match")
    if kh != kw:
        raise ValueError("INT8 WASP convolution requires a square filter")
    if activation_scale.shape not in ((), (1,)):
        raise ValueError("activation_scale must be a scalar or a length-one tensor")
    if output_inv_scale is not None and output_inv_scale.shape not in ((), (1,)):
        raise ValueError("output_inv_scale must be a scalar or a length-one tensor")
    if residual_scale is not None and residual_scale.shape not in ((), (1,)):
        raise ValueError("residual_scale must be a scalar or a length-one tensor")
    if weight_scale.shape != (oc,) or bias.shape != (oc,):
        raise ValueError("weight_scale and bias must be length-OC tensors")
    padding, oh, ow = _int8_geometry(n, h, w, ic, oc, kh, stride, dilation, padding)
    if residual is not None and residual.shape not in ((n, oh, ow, oc), (n * oh * ow, oc)):
        raise ValueError("residual must have shape (N, OH, OW, OC) or (N*OH*OW, OC)")
    if input.data_ptr() % _MLS_B8_BYPASS_ALIGNMENT:
        if kernel_options.get("use_matrix_load_input"):
            raise ValueError("MLS input requires a 16-byte-aligned activation pointer")
        kernel_options["use_matrix_load_input"] = False
    kernel = get_conv_int8_kernel(
        n,
        h,
        w,
        ic,
        oc,
        kernel_size=kh,
        stride=stride,
        dilation=dilation,
        padding=padding,
        requantize=output_inv_scale is not None,
        has_residual=residual is not None,
        has_residual_scale=residual_scale is not None,
        device=input.device,
        **kernel_options,
    )
    with torch.cuda.device(input.device):
        args = (input, weight, activation_scale.reshape(1), weight_scale, bias)
        if output_inv_scale is not None:
            args += (output_inv_scale.reshape(1),)
        if residual_scale is not None:
            args += (residual_scale.reshape(1),)
        if residual is not None:
            args += (residual.view(n * oh * ow, oc),)
        return kernel(*args).view(n, oh, ow, oc)
