# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""HCU packed 4-bit TLS-via-B16 lowering and convolution tests.

Packed 4-bit tensors [N, H, W, C] are transported via native TLS B16
(4x4-bit = 1xB16, C_b16 = C/4) into compact 4-bit LDS (50% less LDS,
50% fewer TLS issues) and read via ds_read_matrix_trans_format_u16
directly into K=64 FP4/MXFP4 MMAC with zero repack.
"""

from contextlib import nullcontext
from itertools import product
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import tilelang as tl
import tilelang.hcu.language as T
from tilelang import tvm

from perf.convolution import conv_fp4_api
from perf.convolution.conv_fp4_api import conv2d_fp4, conv2d_int4, get_conv_fp4_geometry, get_conv_fp4_kernel


def _require_gfx946_or_gfx948():
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948 or PMD")
    return arch


_E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _pack_fp4_last_dim(nibbles: np.ndarray) -> np.ndarray:
    u = nibbles.astype(np.uint8) & 0x0F
    packed = u[..., 0::2] | (u[..., 1::2] << 4)
    return np.ascontiguousarray(packed).view(np.int8)


def _conv2d_4bit_cpu_ref(
    a_nib: np.ndarray,
    b_nib: np.ndarray,
    *,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
    value_lut: np.ndarray = _E2M1_TABLE,
) -> np.ndarray:
    """Decode nibbles and compute NHWC convolution in the LUT dtype."""
    N, H, W, C = a_nib.shape
    OC, KH, KW, IC = b_nib.shape
    assert C == IC
    OH = (H + 2 * padding - dilation * (KH - 1) - 1) // stride + 1
    OW = (W + 2 * padding - dilation * (KW - 1) - 1) // stride + 1
    a_values = value_lut[a_nib & 0x0F]
    b_values = value_lut[b_nib & 0x0F]
    out = np.zeros((N, OH, OW, OC), dtype=value_lut.dtype)
    for n in range(N):
        for oy in range(OH):
            for ox in range(OW):
                for r in range(KH):
                    iy = oy * stride + r * dilation - padding
                    if iy < 0 or iy >= H:
                        continue
                    for ck in range(KW):
                        ix = ox * stride + ck * dilation - padding
                        if ix < 0 or ix >= W:
                            continue
                        out[n, oy, ox, :] += b_values[:, r, ck, :] @ a_values[n, iy, ix, :]
    return out.reshape(N * OH * OW, OC)


def test_packed4_geometry():
    for kernel, stride, dilation, padding, height in product((1, 3, 5, 7), (1, 2), (1, 2, 3), range(4), range(1, 257)):
        width = 33
        reach = dilation * (kernel - 1)
        if height + 2 * padding <= reach:
            continue
        plan = get_conv_fp4_geometry(height, width, kernel_size=kernel, stride=stride, dilation=dilation, padding=padding)
        left, right, top, bottom = plan.input_pad
        assert 0 <= plan.tls_padding < kernel and plan.tls_padding <= reach // 2
        assert left == top == padding - plan.tls_padding
        for logical, physical, output, before, after in (
            (height, plan.tls_height, plan.output_h, top, bottom), (width, plan.tls_width, plan.output_w, left, right),
        ):
            assert physical == logical + before + after and after == before + (-logical) % stride
            assert output == (logical + 2 * padding - reach - 1) // stride + 1
            assert physical + 2 * plan.tls_padding - reach == output * stride <= physical


def test_packed4_geometry_pad_input():
    packed = torch.arange(3 * 6 * 2, dtype=torch.uint8).reshape(1, 3, 6, 2)
    assert get_conv_fp4_geometry(3, 6).pad_input(packed) is packed
    plan = get_conv_fp4_geometry(3, 6, stride=2, padding=2)
    expected = torch.zeros((1, 6, 8, 2), dtype=packed.dtype)
    expected[:, 1:4, 1:7] = packed
    torch.testing.assert_close(plan.pad_input(packed), expected)


@pytest.mark.parametrize("use_matrix_load_filter", [True, False], ids=["mls", "tls"])
def test_raw_fp4_kernel_with_geometry(use_matrix_load_filter):
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx946":
        pytest.skip("requires gfx946 or gfx946 PMD")
    rng = np.random.default_rng(2026)
    activation = rng.integers(16, size=(16, 5, 7, 128), dtype=np.uint8)
    weight = rng.integers(16, size=(32, 1, 1, 128), dtype=np.uint8)
    expected = _conv2d_4bit_cpu_ref(activation, weight, padding=3, stride=2)
    options = dict(kernel_size=1, padding=3, stride=2)
    plan = get_conv_fp4_geometry(5, 7, **options)
    kernel = get_conv_fp4_kernel(16, 5, 7, 128, 32, use_matrix_load_filter=use_matrix_load_filter, **options)
    packed, filt = [torch.from_numpy(_pack_fp4_last_dim(operand)).cuda() for operand in (activation, weight)]
    result = kernel(plan.pad_input(packed), filt.view(32, -1) if use_matrix_load_filter else filt)
    np.testing.assert_array_equal(result.cpu().numpy(), expected)


@pytest.mark.parametrize("use_matrix_load_filter", [True, False], ids=["mls", "tls"])
@pytest.mark.parametrize(
    "batch,height,width,channels,kernel_size,stride,dilation,padding",
    [
        (2, 2, 24, 128, 1, 1, 1, 0),
        (1, 8, 8, 256, 3, 1, 1, 1),
        (1, 16, 16, 256, 3, 2, 2, 2),
        (1, 16, 15, 128, 1, 2, 1, 0),
        (2, 15, 12, 256, 3, 2, 1, 1),
        (2, 15, 11, 256, 3, 2, 1, 1),
        (1, 4, 8, 128, 5, 1, 1, 2),
        (1, 4, 8, 128, 7, 1, 1, 3),
        (2, 6, 8, 128, 3, 1, 1, 2),
        (8, 5, 7, 128, 3, 2, 1, 2),
        (8, 4, 6, 128, 5, 2, 1, 3),
        (32, 5, 6, 128, 7, 2, 1, 3),
        (2, 4, 8, 128, 3, 1, 3, 3),
        (1, 8, 8, 128, 5, 1, 1, 2),
        (1, 16, 16, 128, 5, 2, 2, 3),
        (1, 8, 8, 128, 7, 1, 1, 3),
        (1, 16, 16, 128, 7, 2, 1, 3),
    ],
    ids=["1x1", "3x3", "3x3-stride2-dilation2", "odd-width", "odd-height-cross-batch", "odd-hw-cross-batch", "5x5", "7x7",
         "large-pad-even", "large-pad-odd-stride2", "5x5-large-pad", "7x7-odd-height", "3x3-dilated-descriptor-cap",
         "5x5-8x8", "5x5-stride2-dilation2", "7x7-8x8", "7x7-stride2"],
)
def test_conv2d_fp4_api(batch, height, width, channels, kernel_size, stride, dilation, padding, use_matrix_load_filter):
    _require_gfx946_or_gfx948()
    oc = 64
    rng = np.random.default_rng(2026)
    a_nib = rng.integers(0, 16, size=(batch, height, width, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(oc, kernel_size, kernel_size, channels), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=stride, padding=padding, dilation=dilation)
    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib).view(np.uint8)).cuda()

    output = conv2d_fp4(a_gpu, b_gpu, stride=stride, dilation=dilation, padding=padding, use_matrix_load_filter=use_matrix_load_filter)

    output_h, output_w = [(extent + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1 for extent in (height, width)]
    assert output.shape == (batch, output_h, output_w, oc)
    assert output.dtype == torch.float32
    np.testing.assert_array_equal(output.cpu().numpy().reshape(-1, oc), ref)


@pytest.mark.parametrize("use_matrix_load_filter", [True, False], ids=["mls", "tls"])
@pytest.mark.parametrize(
    "consumer_waves,tile_size,batch,height,width,channels,oc,kernel_size,stride,padding",
    [
        (1, None, 1, 4, 8, 128, 32, 1, 1, 0),
        (1, None, 1, 4, 8, 384, 32, 1, 1, 0),
        (1, None, 2, 15, 11, 128, 32, 3, 2, 1),
        (2, None, 1, 8, 8, 128, 32, 1, 1, 0),
        (2, None, 1, 8, 8, 384, 32, 1, 1, 0),
        (2, None, 4, 15, 11, 128, 32, 3, 2, 1),
        (8, None, 1, 8, 16, 128, 128, 1, 1, 0),
        (8, None, 1, 8, 16, 384, 128, 1, 1, 0),
        (8, None, 8, 15, 11, 128, 256, 3, 2, 1),
        (8, 256, 1, 16, 16, 128, 256, 1, 1, 0),
        (8, 256, 1, 16, 16, 384, 512, 1, 1, 0),
        (8, 256, 16, 15, 11, 128, 256, 3, 2, 1),
        (8, None, 1, 8, 16, 128, 128, 7, 1, 3),
        (8, 256, 1, 16, 16, 128, 256, 5, 1, 2),
        (8, 256, 1, 16, 16, 512, 256, 7, 1, 3),
    ],
    ids=[
        "single-handoff",
        "reuse-ping",
        "3x3-odd-hw-cross-batch",
        "2c-single-handoff",
        "2c-reuse-ping",
        "2c-3x3-odd-hw-cross-batch",
        "8c-single-handoff",
        "8c-reuse-ping",
        "8c-3x3-odd-hw-cross-batch",
        "8c-tile256-single-handoff",
        "8c-tile256-reuse-ping-multi-n",
        "8c-tile256-3x3-odd-hw-cross-batch-multi-m",
        "8c-7x7",
        "8c-tile256-5x5-persistent",
        "8c-tile256-7x7-bk256-persistent",
    ],
)
def test_conv2d_fp4_wasp(consumer_waves, tile_size, batch, height, width, channels, oc, kernel_size, stride, padding, use_matrix_load_filter):
    _require_gfx946_or_gfx948()
    rng = np.random.default_rng(2026)
    a_nib = rng.integers(0, 16, size=(batch, height, width, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(oc, kernel_size, kernel_size, channels), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=stride, padding=padding)
    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib)).cuda()
    options = dict(stride=stride, padding=padding, use_matrix_load_filter=use_matrix_load_filter)

    baseline_options = dict(use_wasp=True, wasp_consumer_waves=8) if tile_size is not None else {}
    baseline = conv2d_fp4(a_gpu, b_gpu, **baseline_options, **options)
    output = conv2d_fp4(a_gpu, b_gpu, use_wasp=True, wasp_consumer_waves=consumer_waves, wasp_tile_size=tile_size, **options)

    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
    np.testing.assert_array_equal(output.cpu().numpy().reshape(-1, oc), ref)


@pytest.mark.parametrize("use_matrix_load_filter", [True, False], ids=["mls", "tls"])
@pytest.mark.parametrize(
    "num_blocks,batch,height,width,channels,oc,kernel_size,stride,padding",
    [
        (1, 1, 16, 32, 128, 512, 1, 1, 0),
        (3, 1, 16, 32, 384, 512, 1, 1, 0),
        (2, 16, 15, 11, 128, 256, 3, 2, 1),
        (8, 1, 16, 16, 128, 256, 1, 1, 0),
        (1, 1, 16, 32, 512, 256, 3, 1, 1),
        (1, 2, 6, 14, 128, 256, 3, 1, 2),
        (1, 1, 16, 16, 128, 256, 5, 1, 2),
        (1, 1, 16, 16, 256, 256, 7, 1, 3),
    ],
    ids=[
        "one-cta-four-tiles",
        "uneven-grid-three-steps",
        "3x3-odd-hw-stride2",
        "cap-grid-to-tiles",
        "3x3-bk256-two-tiles",
        "large-pad",
        "5x5-persistent",
        "7x7-bk256-persistent",
    ],
)
def test_conv2d_fp4_persistent(num_blocks, batch, height, width, channels, oc, kernel_size, stride, padding, use_matrix_load_filter):
    _require_gfx946_or_gfx948()
    rng = np.random.default_rng(2026)
    a_nib = rng.integers(0, 16, size=(batch, height, width, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(oc, kernel_size, kernel_size, channels), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=stride, padding=padding)
    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib)).cuda()
    options = dict(
        stride=stride,
        padding=padding,
        use_matrix_load_filter=use_matrix_load_filter,
        use_wasp=True,
        wasp_consumer_waves=8,
        wasp_tile_size=256,
    )

    baseline = conv2d_fp4(a_gpu, b_gpu, **options)
    output = conv2d_fp4(a_gpu, b_gpu, num_persistent_blocks=num_blocks, **options)

    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
    np.testing.assert_array_equal(output.cpu().numpy().reshape(-1, oc), ref)


@pytest.mark.parametrize(
    "num_blocks,tile_size,error,message",
    [
        (0, 256, ValueError, "must be positive"),
        (True, 256, TypeError, "must be an int"),
        (1, 128, ValueError, "requires wasp_tile_size=256"),
    ],
)
def test_conv2d_fp4_persistent_requires_valid_grid(num_blocks, tile_size, error, message):
    packed_input = torch.empty((1, 16, 16, 64), dtype=torch.int8)
    packed_weight = torch.empty((256, 1, 1, 64), dtype=torch.int8)

    with pytest.raises(error, match=message):
        conv2d_fp4(
            packed_input, packed_weight, use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=tile_size, num_persistent_blocks=num_blocks
        )


@pytest.mark.parametrize("signed", [True, False], ids=["int4", "uint4"])
@pytest.mark.parametrize("use_matrix_load_filter", [True, False], ids=["mls", "tls"])
@pytest.mark.parametrize(
    "batch,height,width,channels,oc,kernel_size,stride,padding,schedule",
    [
        (1, 4, 8, 128, 32, 1, 1, 0, {}),
        (2, 15, 11, 128, 32, 3, 2, 1, {"use_wasp": True}),
        (1, 4, 8, 128, 32, 5, 1, 2, {"use_wasp": True}),
        (8, 5, 7, 128, 32, 3, 2, 2, {"use_wasp": True}),
        (
            1, 16, 16, 384, 512, 1, 1, 0,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            8, 15, 15, 128, 256, 3, 2, 1,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            1, 16, 32, 256, 256, 1, 1, 0,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            1, 16, 16, 128, 256, 5, 1, 2,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            1, 16, 16, 128, 256, 7, 1, 3,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            8, 15, 15, 128, 256, 5, 2, 2,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
        (
            8, 15, 15, 128, 256, 7, 2, 3,
            {"use_wasp": True, "wasp_consumer_waves": 8, "wasp_tile_size": 256, "num_persistent_blocks": 1},
        ),
    ],
    ids=[
        "1x1-single-wave",
        "3x3-wasp-odd-hw-stride2",
        "5x5-wasp",
        "3x3-large-pad-odd",
        "1x1-persistent-two-tiles",
        "3x3-persistent-odd-hw",
        "1x1-bk256-two-tiles",
        "5x5-persistent",
        "7x7-persistent",
        "5x5-odd-hw-stride2",
        "7x7-odd-hw-stride2",
    ],
)
def test_conv2d_int4(batch, height, width, channels, oc, kernel_size, stride, padding, schedule, use_matrix_load_filter, signed):
    _require_gfx946_or_gfx948()
    rng = np.random.default_rng(2026)
    a_nib = rng.integers(0, 16, size=(batch, height, width, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(oc, kernel_size, kernel_size, channels), dtype=np.uint8)
    values = np.arange(16, dtype=np.int32)
    if signed:
        values[8:] -= 16
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=stride, padding=padding, value_lut=values)
    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib).view(np.uint8)).cuda()
    output = conv2d_int4(
        a_gpu, b_gpu, signed=signed, stride=stride, padding=padding, use_matrix_load_filter=use_matrix_load_filter, **schedule
    )

    assert output.dtype == torch.int32
    np.testing.assert_array_equal(output.cpu().numpy().reshape(-1, oc), ref)


@pytest.mark.parametrize("consumer_waves,tile_size,oc", [(2, None, 32), (8, None, 128), (8, 256, 256)])
def test_conv2d_fp4_dual_wasp_partial_pixel_tile(consumer_waves, tile_size, oc):
    from test_hcu_tls import _require_gfx946

    _require_gfx946()
    packed_input = torch.full((1, 4, 8, 64), 0x22, dtype=torch.int8, device="cuda")
    packed_weight = torch.full((oc, 1, 1, 64), 0x22, dtype=torch.int8, device="cuda")
    actual = conv2d_fp4(packed_input, packed_weight, use_wasp=True, wasp_consumer_waves=consumer_waves, wasp_tile_size=tile_size)
    torch.testing.assert_close(actual.cpu(), torch.full((1, 4, 8, oc), 128.0), rtol=0, atol=0)


@pytest.mark.parametrize("tile_size,block_n", [(None, 128), (256, 256)])
def test_raw_fp4_mls_rejects_partial_channel_tile(tile_size, block_n):
    with pytest.raises(ValueError, match=f"OC divisible by {block_n}"):
        get_conv_fp4_kernel(1, 16, 16, 128, block_n // 2, kernel_size=1, use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=tile_size)


def test_conv2d_fp4_api_rejects_padded_extent_overflow():
    packed_input = torch.empty((1, 1, 65535, 64), dtype=torch.int8, device="meta")
    packed_weight = torch.empty((32, 3, 3, 64), dtype=torch.int8, device="meta")

    with pytest.raises(ValueError, match="fit the TLS descriptor"):
        conv2d_fp4(packed_input, packed_weight, stride=2)


def test_packed4_geometry_rejects_large_border_before_compile():
    with pytest.raises(ValueError, match="fit the TLS descriptor"):
        get_conv_fp4_kernel(1, 65535, 32, 128, 32, kernel_size=3, dilation=3, padding=3)
    for padding in (-1, 4):
        with pytest.raises(ValueError, match="padding"):
            get_conv_fp4_geometry(8, 8, kernel_size=1, padding=padding)


@pytest.mark.parametrize("scale", [-1, 256, 1.5, True])
def test_static_fp4_invalid_scale(scale):
    packed = torch.empty((1, 1, 1, 64), dtype=torch.int8)
    with pytest.raises(ValueError, match="output_scale_e8m0"):
        conv2d_fp4(packed, packed, output_dtype="fp4", output_scale_e8m0=scale)


def test_static_fp4_rejects_unsupported_schedule_and_integer_input():
    packed = torch.empty((1, 1, 1, 64), dtype=torch.int8)
    with pytest.raises(ValueError, match="wasp_consumer_waves=8"):
        conv2d_fp4(packed, packed, use_wasp=True, output_dtype="fp4")
    with pytest.raises(ValueError, match="only supported for conv2d_fp4"):
        conv2d_int4(packed, packed, output_dtype="fp4")


def test_uint4_large_filter_accumulator_overflow():
    with pytest.raises(ValueError, match="overflow an INT32"):
        get_conv_fp4_kernel(1, 4, 8, 196608, 32, kernel_size=7, packed_int4_signed=False)


@pytest.mark.parametrize("channels", [64, 160])
def test_raw_fp4_mls_rejects_channel_tail(channels):
    with pytest.raises(ValueError, match="IC divisible by 128"):
        get_conv_fp4_kernel(1, 4, 8, channels, 32)


@pytest.mark.parametrize("channels", [0, True, 6, 9])
def test_packed4_invalid_logical_ic(channels):
    packed = torch.empty((1, 1, 1, 4), dtype=torch.int8)
    with pytest.raises(ValueError, match="input_channels"):
        conv2d_fp4(packed, packed, input_channels=channels)


def _pipelined_packed4():
    dtype = T.float4_e2m1fn

    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 512), dtype), B: T.Tensor((32, 1, 1, 512), dtype), O: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=64):
            activation = T.alloc_shared((32, 128), dtype)
            weight = T.alloc_shared((32, 128), dtype)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            for channel in T.Pipelined(4, num_stages=2):
                T.img2col_load(A, activation, filter_size=1, padding=0, coffset=channel)
                T.filter_load(B, weight, coffset=channel)
                T.gemm(activation, weight, accum, transpose_B=True)
            T.copy(accum, O)

    return main


def test_pipelined_fp4_wait_contract():
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        source = tl.lower(_pipelined_packed4(), target=target, enable_device_compile=False).kernel_source
    assert "img2col_load_state_b16" in source
    first_wait = source.index("tl::cp_async_wait<1>()")
    drain = source.index("tl::cp_async_wait<0>()")
    for operand in ("a", "b"):
        reader = f"tl::mls::ds_read_format_tensor_{operand}<"
        assert source.index("tl::cp_async_commit()") < first_wait < source.index(reader) < drain < source.rindex(reader)


def test_pipelined_fp4_e2e():
    rng = np.random.default_rng(57)
    activation = rng.integers(0, 16, size=(1, 4, 8, 512), dtype=np.uint8)
    weight = rng.integers(0, 16, size=(32, 1, 1, 512), dtype=np.uint8)
    kernel = tl.compile(_pipelined_packed4(), out_idx=[-1], target={"kind": "hcu", "mcpu": "gfx946"})
    output = kernel(torch.from_numpy(_pack_fp4_last_dim(activation)).cuda(), torch.from_numpy(_pack_fp4_last_dim(weight)).cuda())
    np.testing.assert_array_equal(output.cpu().numpy(), _conv2d_4bit_cpu_ref(activation, weight, padding=0))


def _conv2d_mxfp4_cpu_ref(
    a_nib: np.ndarray,
    b_nib: np.ndarray,
    scale_a_u8: np.ndarray,
    scale_b_u8: np.ndarray,
    *,
    stride: int = 1,
    padding: int = 1,
    gran_k: int = 32,
) -> np.ndarray:
    """NHWC x [OC, KH, KW, IC] MXFP4 (E2M1 + UE8M0 per gran_k) -> [N*OH*OW, OC] float32."""
    N, H, W, C = a_nib.shape
    OC, KH, KW, IC = b_nib.shape
    assert C == IC and C % gran_k == 0
    OH = (H + 2 * padding - KH) // stride + 1
    OW = (W + 2 * padding - KW) // stride + 1
    a_f = _E2M1_TABLE[a_nib & 0x0F]
    b_f = _E2M1_TABLE[b_nib & 0x0F]
    sa_f = np.ldexp(1.0, scale_a_u8.astype(np.int32) - 127).astype(np.float32)
    sb_f = np.ldexp(1.0, scale_b_u8.astype(np.int32) - 127).astype(np.float32)
    out = np.zeros((N, OH, OW, OC), dtype=np.float32)
    for n in range(N):
        for oy in range(OH):
            for ox in range(OW):
                for r in range(KH):
                    iy = oy * stride + r - padding
                    if iy < 0 or iy >= H:
                        continue
                    for ck in range(KW):
                        ix = ox * stride + ck - padding
                        if ix < 0 or ix >= W:
                            continue
                        s_idx = r * KW + ck
                        for kg in range(C // gran_k):
                            k0, k1 = kg * gran_k, (kg + 1) * gran_k
                            a_blk = a_f[n, iy, ix, k0:k1] * sa_f[n, iy, ix, kg]
                            b_blk = b_f[:, r, ck, k0:k1] * sb_f[s_idx, kg, :][:, None]
                            out[n, oy, ox, :] += b_blk @ a_blk
    return out.reshape(N * OH * OW, OC)


@pytest.mark.parametrize("pixels,channels,features", [(33, 132, 35), (37, 64, 67)])
def test_raw_tail_output_guards(pixels, channels, features):
    from perf.convolution.conv_fp4 import _conv_fp4_kernel
    from test_hcu_tls import _require_gfx946

    _require_gfx946()
    program = _conv_fp4_kernel(1, 1, pixels, channels, features, 1, 1, 1, 0, False, None)
    kernel = tl.compile(program, target={"kind": "hcu", "mcpu": "gfx946"})
    activation = torch.full((1, 1, pixels, channels // 2), 0x22, dtype=torch.int8, device="cuda")
    weight = torch.full((features, 1, 1, channels // 2), 0x22, dtype=torch.int8, device="cuda")
    guard = 64 * 64
    storage = torch.full((2 * guard + pixels * features,), -12345.0, device="cuda")
    kernel(activation, weight, storage[guard:-guard].view(pixels, features))
    observed = storage.cpu()
    assert torch.all(observed[:guard] == -12345) and torch.all(observed[-guard:] == -12345)
    assert torch.all(observed[guard:-guard] == channels)


@pytest.mark.parametrize("coffset,samples,threads,read_start", [(0, 1, 64, 0), (1, 1, 64, 0), (1, 2, 128, 0), (0, 1, 128, 16)])
def test_packed4_tls_tail_readback(coffset, samples, threads, read_start):
    from test_hcu_tls import _require_gfx946

    _require_gfx946()
    channels, features = 132, 24
    first_feature = 4 if read_start else 8
    read_rows = 32 - read_start
    block_k = 128 * samples

    @T.prim_func
    def main(
        A: T.Tensor((1, 4, 8, channels), T.float4_e2m1fn),
        B: T.Tensor((features, 3, 3, channels), T.float4_e2m1fn),
        AO: T.Tensor((read_rows, block_k), T.float4_e2m1fn),
        BO: T.Tensor((read_rows, block_k), T.float4_e2m1fn),
    ):
        with T.Kernel(1, threads=threads):
            activation = T.alloc_shared((32, block_k), T.float4_e2m1fn)
            weight = T.alloc_shared((32, block_k), T.float4_e2m1fn)
            afrag = T.alloc_fragment((read_rows, block_k), T.float4_e2m1fn)
            bfrag = T.alloc_fragment((read_rows, block_k), T.float4_e2m1fn)
            T.img2col_load(A, activation, coffset=coffset, sample_idx=3, sample_num=samples)
            T.filter_load(B, weight, output_channel=first_feature, coffset=coffset, sample_idx=3, sample_num=samples)
            T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            T.ds_read_format(activation[read_start:32, :], afrag)
            T.ds_read_format(weight[read_start:32, :], bfrag)
            T.copy(afrag, AO)
            T.copy(bfrag, BO)

    rng = np.random.default_rng(680)
    activation = torch.from_numpy(rng.integers(-128, 128, (1, 4, 8, 66), dtype=np.int8))
    weight = torch.from_numpy(rng.integers(-128, 128, (features, 3, 3, 66), dtype=np.int8))
    expected_a = torch.zeros((4, 8, block_k // 2), dtype=torch.int8)
    expected_b = torch.zeros((32, block_k // 2), dtype=torch.int8)
    src = slice(64 * coffset, min(64 * (coffset + 1), channels // 2))
    for sample in range(samples):
        dest = slice(64 * sample, 64 * sample + src.stop - src.start)
        expected_a[:, 1 - sample:, dest] = activation[0, :, :7 + sample, src]
        expected_b[:features - first_feature, dest] = weight[first_feature:, 1, sample, src]
    kernel = tl.compile(main, out_idx=[2, 3], target={"kind": "hcu", "mcpu": "gfx946"})
    actual_a, actual_b = kernel(activation.cuda(), weight.cuda())
    torch.testing.assert_close(actual_a.cpu(), expected_a.flatten(0, 1)[read_start:], atol=0, rtol=0)
    torch.testing.assert_close(actual_b.cpu(), expected_b[read_start:], atol=0, rtol=0)


@pytest.mark.parametrize("pixels", [16, 32])
@pytest.mark.parametrize("channels", [128, 256])
@pytest.mark.parametrize("arch", ["gfx946", "gfx948"])
def test_tls_fp4_packed_lowering_contract(pixels, channels, arch):
    """Verify packed 4-bit TLS lowers to compact TLS B16 + zero-repack ds_read_u16."""
    @T.prim_func
    def main(
        A: T.Tensor((1, 4, 8, channels), T.float4_e2m1fn),
        B: T.Tensor((32, 3, 3, channels), T.float4_e2m1fn),
        O: T.Tensor((pixels, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_lds = T.alloc_shared((pixels, channels), T.float4_e2m1fn)
            b_lds = T.alloc_shared((32, channels), T.float4_e2m1fn)
            a_frag = T.alloc_fragment((pixels, channels), T.float4_e2m1fn)
            b_frag = T.alloc_fragment((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((pixels, 32), T.float32)
            T.clear(accum)
            for s in T.unroll(9):
                T.img2col_load(A, a_lds, filter_size=3, padding=1, sample_idx=s)
                T.filter_load(B, b_lds, sample_idx=s)
                T.s_waitcnt(0, "vmcnt")
                T.sync_threads()
                T.ds_read_format(a_lds, a_frag)
                T.ds_read_format(b_lds, b_frag)
                T.gemm(a_frag, b_frag, accum, transpose_B=True)
                T.s_waitcnt(0, "lgkmcnt")
                T.sync_threads()
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    src = artifact.kernel_source
    assert f"tl::tls::img2col_load_state_b16<1, 4, 8, {channels // 4}," in src
    assert f"tl::sequence<{pixels}, {channels // 4}>, tl::sequence<{pixels}, 32>" in src
    assert f"half_t, 1, true, tl::hcu_target_enum::{arch}, half_t, 16, 16>" in src
    assert "img2col_load_state_b4" not in src


@pytest.mark.parametrize("tls_operands", ["a", "b", "ab"])
def test_tls_fp4_direct_shared_gemm_reader_contract(tls_operands):
    dtype = T.float4_e2m1fn
    a_shape = (1, 4, 8, 256) if "a" in tls_operands else (32, 256)
    b_shape = (32, 1, 1, 256) if "b" in tls_operands else (32, 256)

    @T.prim_func
    def main(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), O: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=64):
            a_lds = T.alloc_shared((32, 256), dtype)
            b_lds = T.alloc_shared((32, 256), dtype)
            accum = T.alloc_fragment((32, 32), T.float32)
            if "a" in tls_operands:
                T.img2col_load(A, a_lds, filter_size=1, padding=0)
            else:
                T.matrix_load(A, a_lds)
            if "b" in tls_operands:
                T.filter_load(B, b_lds)
            else:
                T.matrix_load(B, b_lds, bypass_l1=True)
            T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            T.gemm(a_lds, b_lds, accum, transpose_B=True, clear_accum=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    for operand in ("a", "b"):
        readers = [line for line in artifact.kernel_source.splitlines() if f"tl::mls::ds_read_format_tensor_{operand}<" in line]
        assert len(readers) == 1
        if operand in tls_operands:
            assert "tl::sequence<32, 64>, tl::sequence<32, 64>, tl::sequence<32, 32>" in readers[0]
            assert "half_t, 1, true, tl::hcu_target_enum::gfx946, half_t, 16, 16" in readers[0]
        else:
            assert "tl::sequence<32, 256>, tl::sequence<32, 256>" in readers[0]
            assert "tl::pk_fp4_t, 1, true, tl::hcu_target_enum::gfx946" in readers[0]


def test_tls_fp4_rejects_mixed_writers_for_one_lds_buffer():
    dtype = T.float4_e2m1fn
    descriptor = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(16, 128, True, 1, 4)
    annotations = {"tl.mls_lds_descriptor": descriptor}

    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 128), dtype), B: T.Tensor((32, 128), dtype), O: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 128), dtype)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.img2col_load(A, shared, filter_size=1, padding=0, annotations=annotations)
            T.s_waitcnt(0, "vmcnt")
            T.matrix_load(B, shared, annotations=annotations)
            T.s_waitcnt(0, "vmcnt")
            T.gemm(shared, shared, accum, transpose_B=True, clear_accum=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(Exception, match="Packed FP4 TLS and native FP4 MLS cannot write the same LDS buffer"):
        tl.lower(main, target=target, enable_device_compile=False)


def test_tls_fp4_conv3x3_e2e_tls_a_tls_b():
    """End-to-end 3x3 FP4 Conv (A=TLS-via-B16, B=TLS-via-B16, C=256, 2 coffset steps)."""
    arch = _require_gfx946_or_gfx948()
    N, H, W, C, OC = 1, 4, 8, 256, 32
    block_m, block_n, block_k = 32, 32, 128

    @tl.jit(target={"kind": "hcu", "mcpu": arch})
    def conv3x3_fp4():
        @T.prim_func
        def main(
            A: T.Tensor((N, H, W, C), T.float4_e2m1fn),
            B: T.Tensor((OC, 3, 3, C), T.float4_e2m1fn),
            O: T.Tensor((N * H * W, OC), T.float32),
        ):
            with T.Kernel(1, 1, threads=64):
                a_lds = T.alloc_shared((block_m, block_k), T.float4_e2m1fn)
                b_lds = T.alloc_shared((block_n, block_k), T.float4_e2m1fn)
                a_frag = T.alloc_fragment((block_m, block_k), T.float4_e2m1fn)
                b_frag = T.alloc_fragment((block_n, block_k), T.float4_e2m1fn)
                accum = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(accum)
                for s in T.unroll(9):
                    for ch in T.serial(C // block_k):
                        T.img2col_load(A, a_lds, coffset=ch, filter_size=3, padding=1, sample_idx=s)
                        T.filter_load(B, b_lds, coffset=ch, sample_idx=s)
                        T.s_waitcnt(0, "vmcnt")
                        T.sync_threads()
                        T.ds_read_format(a_lds, a_frag)
                        T.ds_read_format(b_lds, b_frag)
                        T.gemm(a_frag, b_frag, accum, transpose_B=True)
                        T.s_waitcnt(0, "lgkmcnt")
                        T.sync_threads()
                T.copy(accum, O)

        return main

    rng = np.random.default_rng(123)
    a_nib = rng.integers(0, 16, size=(N, H, W, C), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(OC, 3, 3, C), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=1, padding=1)

    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib)).cuda()
    out_gpu = torch.empty((N * H * W, OC), dtype=torch.float32, device="cuda")

    kernel = conv3x3_fp4()
    kernel(a_gpu, b_gpu, out_gpu)
    torch.cuda.synchronize()

    np.testing.assert_allclose(out_gpu.cpu().numpy(), ref, rtol=0, atol=0)


def test_tls_fp4_conv3x3_e2e_tls_a_mls_b():
    """End-to-end 3x3 FP4 Conv: A=compact TLS-via-B16 + B=MLS packed B4 (bypass_l1=True)."""
    arch = _require_gfx946_or_gfx948()
    N, H, W, C, OC = 1, 4, 8, 128, 32
    block_m, block_n, block_k = 32, 32, 128

    @tl.jit(target={"kind": "hcu", "mcpu": arch})
    def conv3x3_fp4_hybrid():
        @T.prim_func
        def main(
            A: T.Tensor((N, H, W, C), T.float4_e2m1fn),
            B: T.Tensor((OC, 9 * C), T.float4_e2m1fn),
            O: T.Tensor((N * H * W, OC), T.float32),
        ):
            with T.Kernel(1, 1, threads=64):
                a_lds = T.alloc_shared((block_m, block_k), T.float4_e2m1fn)
                b_lds = T.alloc_shared((block_n, block_k), T.float4_e2m1fn)
                a_frag = T.alloc_fragment((block_m, block_k), T.float4_e2m1fn)
                b_frag = T.alloc_fragment((block_n, block_k), T.float4_e2m1fn)
                accum = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(accum)
                for s in T.unroll(9):
                    T.img2col_load(A, a_lds, coffset=0, filter_size=3, padding=1, sample_idx=s)
                    T.matrix_load(B[0:block_n, s * C : s * C + block_k], b_lds, bypass_l1=True)
                    T.s_waitcnt(0, "vmcnt")
                    T.sync_threads()
                    T.ds_read_format(a_lds, a_frag)
                    T.ds_read_format(b_lds, b_frag)
                    T.gemm(a_frag, b_frag, accum, transpose_B=True)
                    T.s_waitcnt(0, "lgkmcnt")
                    T.sync_threads()
                T.copy(accum, O)

        return main

    rng = np.random.default_rng(456)
    a_nib = rng.integers(0, 16, size=(N, H, W, C), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(OC, 3, 3, C), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=1, padding=1)

    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib).reshape(OC, 9 * C // 2)).cuda()
    out_gpu = torch.empty((N * H * W, OC), dtype=torch.float32, device="cuda")

    kernel = conv3x3_fp4_hybrid()
    kernel(a_gpu, b_gpu, out_gpu)
    torch.cuda.synchronize()

    np.testing.assert_allclose(out_gpu.cpu().numpy(), ref, rtol=0, atol=0)


def test_tls_mxfp4_conv3x3_e2e_tls_a_mls_b():
    """End-to-end 3x3 MXFP4 Conv: A=compact TLS-via-B16 + B=MLS packed B4 + E8M0 Scale Buffer."""
    arch = _require_gfx946_or_gfx948()
    N, H, W, C, OC = 1, 4, 8, 128, 32
    block_m, block_n, block_k = 32, 32, 128
    gran_k = 32
    scale_k = block_k // gran_k

    @tl.jit(target={"kind": "hcu", "mcpu": arch})
    def conv3x3_mxfp4_hybrid():
        @T.prim_func
        def main(
            A: T.Tensor((N, H, W, C), T.float4_e2m1fn),
            B: T.Tensor((OC, 9 * C), T.float4_e2m1fn),
            ScaleA: T.Tensor((N, H, W, scale_k), T.uint8),
            ScaleB: T.Tensor((9, scale_k, OC), T.uint8),
            O: T.Tensor((N * H * W, OC), T.float32),
        ):
            with T.Kernel(1, 1, threads=64):
                a_lds = T.alloc_shared((block_m, block_k), T.float4_e2m1fn)
                b_lds = T.alloc_shared((block_n, block_k), T.float4_e2m1fn)
                a_frag = T.alloc_fragment((block_m, block_k), T.float4_e2m1fn)
                b_frag = T.alloc_fragment((block_n, block_k), T.float4_e2m1fn)
                scale_a_lds = T.alloc_shared((scale_k, block_m), T.uint8)
                scale_b_lds = T.alloc_shared((scale_k, block_n), T.uint8)
                scale_a_sbuf = T.alloc_scale_buffer((scale_k, block_m), T.uint8)
                scale_b_sbuf = T.alloc_scale_buffer((scale_k, block_n), T.uint8)
                accum = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(accum)
                for s in T.unroll(9):
                    r = s // 3
                    ck = s % 3
                    T.img2col_load(A, a_lds, coffset=0, filter_size=3, padding=1, sample_idx=s)
                    T.matrix_load(B[0:block_n, s * C : s * C + block_k], b_lds, bypass_l1=True)
                    with T.Parallel(scale_k, block_m) as (kg, m):
                        oy = m // W
                        ox = m % W
                        iy = oy + r - 1
                        ix = ox + ck - 1
                        in_bounds = (iy >= 0) and (iy < H) and (ix >= 0) and (ix < W)
                        scale_a_lds[kg, m] = T.if_then_else(
                            in_bounds,
                            ScaleA[0, iy, ix, kg],
                            T.uint8(127),
                        )
                    T.copy(ScaleB[s, :, :], scale_b_lds)
                    T.s_waitcnt(0, "vmcnt")
                    T.sync_threads()
                    scale_a_view = T.scale_view(
                        scale_a_lds, logical_shape=(scale_k, block_m), format=T.scale_identity()
                    )
                    scale_b_view = T.scale_view(
                        scale_b_lds, logical_shape=(scale_k, block_n), format=T.scale_identity()
                    )
                    T.copy_scale(scale_a_view, scale_a_sbuf)
                    T.copy_scale(scale_b_view, scale_b_sbuf)
                    T.ds_read_format(a_lds, a_frag)
                    T.ds_read_format(b_lds, b_frag)
                    T.gemm_blockscaled(
                        a_frag,
                        b_frag,
                        accum,
                        scale_a_sbuf,
                        scale_b_sbuf,
                        transpose_A=False,
                        transpose_B=True,
                        sf_a_granularity_m=1,
                        sf_a_granularity_k=gran_k,
                        sf_b_granularity_n=1,
                        sf_b_granularity_k=gran_k,
                    )
                    T.s_waitcnt(0, "lgkmcnt")
                    T.sync_threads()
                T.copy(accum, O)

        return main

    rng = np.random.default_rng(789)
    a_nib = rng.integers(0, 16, size=(N, H, W, C), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(OC, 3, 3, C), dtype=np.uint8)
    sa_u8 = rng.integers(125, 130, size=(N, H, W, scale_k), dtype=np.uint8)
    sb_u8 = rng.integers(125, 130, size=(9, scale_k, OC), dtype=np.uint8)
    ref = _conv2d_mxfp4_cpu_ref(a_nib, b_nib, sa_u8, sb_u8, stride=1, padding=1, gran_k=gran_k)

    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_gpu = torch.from_numpy(_pack_fp4_last_dim(b_nib).reshape(OC, 9 * C // 2)).cuda()
    sa_gpu = torch.from_numpy(sa_u8).cuda()
    sb_gpu = torch.from_numpy(sb_u8).cuda()
    out_gpu = torch.empty((N * H * W, OC), dtype=torch.float32, device="cuda")

    kernel = conv3x3_mxfp4_hybrid()
    kernel(a_gpu, b_gpu, sa_gpu, sb_gpu, out_gpu)
    torch.cuda.synchronize()

    np.testing.assert_allclose(out_gpu.cpu().numpy(), ref, rtol=1e-4, atol=1e-4)


def _fp32_to_fp4_e2m1_ref(x: torch.Tensor) -> torch.Tensor:
    sign = (x < 0).to(torch.uint8)
    ax = x.abs()
    code = torch.zeros_like(sign)
    code = torch.where(ax > 0.25, torch.tensor(1, dtype=torch.uint8), code)
    code = torch.where(ax >= 0.75, torch.tensor(2, dtype=torch.uint8), code)
    code = torch.where(ax > 1.25, torch.tensor(3, dtype=torch.uint8), code)
    code = torch.where(ax >= 1.75, torch.tensor(4, dtype=torch.uint8), code)
    code = torch.where(ax > 2.5, torch.tensor(5, dtype=torch.uint8), code)
    code = torch.where(ax >= 3.5, torch.tensor(6, dtype=torch.uint8), code)
    code = torch.where(ax > 5.0, torch.tensor(7, dtype=torch.uint8), code)
    return (sign << 3) | code


@pytest.mark.parametrize(
    "batch,height,width,channels,oc,kernel_size,padding,scale_e8m0,tile_size,num_persistent_blocks",
    [
        (1, 16, 16, 512, 256, 3, 1, 133, 256, None),
        (1, 16, 16, 256, 512, 3, 1, 132, 256, 1),
        (1, 16, 8, 128, 128, 3, 1, 131, 128, None),
        (1, 6, 14, 128, 128, 3, 2, 131, 128, None),
    ],
    ids=["tile256-bk256", "tile256-persistent-2tiles", "tile128-bk128", "tile128-large-pad"],
)
def test_conv2d_fp4_static_fp4_output(
    batch, height, width, channels, oc, kernel_size, padding, scale_e8m0, tile_size, num_persistent_blocks
):
    _require_gfx946_or_gfx948()
    torch.manual_seed(42)
    a_gpu = torch.randint(-128, 127, (batch, height, width, channels // 2), dtype=torch.int8, device="cuda")
    b_gpu = torch.randint(-128, 127, (oc, kernel_size, kernel_size, channels // 2), dtype=torch.int8, device="cuda")
    common = dict(
        stride=1,
        dilation=1,
        padding=padding,
        use_matrix_load_filter=True,
        use_wasp=True,
        wasp_consumer_waves=8,
        wasp_tile_size=tile_size,
        num_persistent_blocks=num_persistent_blocks,
    )
    ref_f32 = conv2d_fp4(a_gpu, b_gpu, output_dtype="float32", **common).cpu()
    out_fp4 = conv2d_fp4(a_gpu, b_gpu, output_dtype="fp4", output_scale_e8m0=scale_e8m0, **common).cpu()

    output_h, output_w = [extent + 2 * padding - (kernel_size - 1) for extent in (height, width)]
    assert out_fp4.shape == (batch, output_h, output_w, oc // 2)
    assert out_fp4.dtype == torch.int8
    out_u8 = out_fp4.view(torch.uint8)
    got = torch.stack([out_u8 & 0x0F, (out_u8 >> 4) & 0x0F], dim=-1).view(batch, output_h, output_w, oc)
    ref = _fp32_to_fp4_e2m1_ref(ref_f32 / (2.0 ** (scale_e8m0 - 127)))
    match = (got == ref) | (((got & 7) == 0) & ((ref & 7) == 0))
    assert match.all(), f"static FP4 output mismatch count: {(~match).sum().item()}/{got.numel()}"
    assert ((got & 7) < 7).any(), "expected non-saturated E2M1 outputs"


# Cached PyTorch API, validation and pipeline contracts (aligned with 16-bit/8-bit tests)


@pytest.fixture
def fake_fp4_compiler(monkeypatch):
    calls = []

    def compile_kernel(arch, args, **options):
        calls.append((args, options))
        assert arch == "gfx946"
        return object()

    conv_fp4_api._cached_kernel.cache_clear()
    monkeypatch.setattr(conv_fp4_api, "compile_packed4_kernel", compile_kernel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx946:sramecc+:xnack-", multi_processor_count=48),
    )
    yield calls
    conv_fp4_api._cached_kernel.cache_clear()


def test_fp4_api_cache_keys_and_default_grid(fake_fp4_compiler):
    shape = (1, 16, 16, 256, 256)
    schedule = dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256)

    def get_kernel(*dimensions, **options):
        return get_conv_fp4_kernel(*dimensions, **(schedule | options))

    kernel = get_kernel(*shape)
    assert get_kernel(*shape, padding=1, device="cuda:0", num_persistent_blocks=48) is kernel
    assert get_kernel(*shape, output_scale_e8m0=133) is kernel
    assert len(fake_fp4_compiler) == 1
    args, options = fake_fp4_compiler[0]
    assert args[:5] == shape and options["grid"] == 48 and not options["output_fp4"]
    packed = get_kernel(*shape, output_dtype="fp4", output_scale_e8m0=133)
    assert get_kernel(*shape, output_dtype="float4_e2m1fn", output_scale_e8m0=133) is packed
    assert get_kernel(*shape, output_dtype="fp4", output_scale_e8m0=132) is not packed
    assert get_kernel(*shape, device=1) is not kernel
    assert get_kernel(*shape, kernel_size=5) is not kernel
    assert get_kernel(*shape, kernel_size=7) is not kernel
    assert get_kernel(*shape, use_matrix_load_filter=False) is not kernel
    assert get_kernel(*shape, packed_int4_signed=True) is not kernel
    assert get_kernel(*shape, packed_int4_signed=False) is not kernel
    assert get_kernel(2, *shape[1:]) is not kernel
    assert get_kernel(*shape, wasp_tile_size=128) is not kernel
    assert fake_fp4_compiler[-1][1]["grid"] is None


@pytest.mark.parametrize(
    "fn,kwargs,error,match",
    [
        (
            conv2d_int4,
            dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, output_dtype="fp4"),
            ValueError,
            "only supported for conv2d_fp4",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, output_dtype="float16"),
            ValueError,
            "output_dtype must be",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, output_dtype="fp4", output_scale_e8m0=-1),
            ValueError,
            "output_scale_e8m0 must be an int in",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, output_dtype="fp4", output_scale_e8m0=256),
            ValueError,
            "output_scale_e8m0 must be an int in",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, output_dtype="fp4", output_scale_e8m0=True),
            ValueError,
            "output_scale_e8m0 must be an int in",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=False, output_dtype="fp4"),
            ValueError,
            "FP4 output requires use_wasp=True and wasp_consumer_waves=8",
        ),
        (
            conv2d_fp4,
            dict(use_wasp=True, wasp_consumer_waves=2, output_dtype="fp4"),
            ValueError,
            "FP4 output requires use_wasp=True and wasp_consumer_waves=8",
        ),
    ],
)
def test_fp4_api_rejects_invalid_static_fp4_output_options(fn, kwargs, error, match):
    packed_input = torch.empty((1, 16, 16, 64), dtype=torch.int8)
    packed_weight = torch.empty((256, 3, 3, 64), dtype=torch.int8)
    with pytest.raises(error, match=match):
        fn(packed_input, packed_weight, **kwargs)


def test_fp4_api_rejects_invalid_geometry_and_tensors(fake_fp4_compiler):
    with pytest.raises(ValueError, match="static square"):
        conv_fp4_api.get_conv_fp4_kernel(1, 16, 16, 128, 256, kernel_size=9)
    with pytest.raises(ValueError, match=r"padding.*\[0, 3\]"):
        conv_fp4_api.get_conv_fp4_kernel(1, 16, 16, 128, 256, kernel_size=5, stride=2, dilation=2, padding=4)
    with pytest.raises(ValueError, match="IC divisible by 128"):
        conv_fp4_api.get_conv_fp4_kernel(1, 16, 16, 64, 256, kernel_size=3)
    assert not fake_fp4_compiler

    with pytest.raises(ValueError, match="square filter"):
        conv2d_fp4(torch.empty((1, 16, 16, 64), dtype=torch.int8), torch.empty((32, 3, 5, 64), dtype=torch.int8))
    with pytest.raises(ValueError, match="CUDA/HIP device"):
        conv2d_fp4(torch.empty((1, 16, 16, 64), dtype=torch.int8), torch.empty((32, 3, 3, 64), dtype=torch.int8))
    with pytest.raises(TypeError, match="signed must be a bool"):
        conv2d_int4(torch.empty((1, 16, 16, 64), dtype=torch.int8), torch.empty((32, 3, 3, 64), dtype=torch.int8), signed=1)


@pytest.mark.parametrize("arch", ["gfx946", "gfx948"])
@pytest.mark.parametrize("filter_size", [1, 3, 5, 7])
def test_tls_fp4_filter_sizes_lowering_contract(arch, filter_size):
    """Verify 1x1/3x3/5x5/7x7 packed 4-bit TLS lowers cleanly on gfx946 and gfx948."""
    padding = filter_size // 2

    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 8, 128), T.float4_e2m1fn),
        B: T.Tensor((32, filter_size, filter_size, 128), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_lds = T.alloc_shared((32, 128), T.float4_e2m1fn)
            b_lds = T.alloc_shared((32, 128), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            for s in T.unroll(filter_size * filter_size):
                T.img2col_load(A, a_lds, filter_size=filter_size, padding=padding, sample_idx=s)
                T.filter_load(B, b_lds, sample_idx=s)
                T.s_waitcnt(0, "vmcnt")
                T.sync_threads()
                T.gemm(a_lds, b_lds, accum, transpose_B=True)
                T.s_waitcnt(0, "lgkmcnt")
                T.sync_threads()
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    src = artifact.kernel_source
    assert f"tl::tls::img2col_load_state_b16<1, 8, 8, 32, tl::sequence<32, 32>, tl::sequence<32, 32>, 1, 1, tl::hcu_target_enum::{arch}, {filter_size}, {padding}," in src
    assert f"half_t, 1, true, tl::hcu_target_enum::{arch}, half_t, 16, 16" in src
    assert "img2col_load_state_b4" not in src


@pytest.mark.parametrize("stages", [0, 1, 2])
def test_tls_fp4_pipeline_owns_async_groups_and_waits(stages):
    """Verify T.Pipelined + inject_async_copy_wait contract for packed 4-bit TLS-via-B16."""

    @T.prim_func
    def main(
        X: T.Tensor((1, 4, 8, 128), T.float4_e2m1fn),
        W: T.Tensor((32, 3, 3, 128), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((32, 128), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, 128), T.float4_e2m1fn)
            a = T.alloc_fragment((32, 128), T.float4_e2m1fn)
            b = T.alloc_fragment((32, 128), T.float4_e2m1fn)
            c = T.alloc_fragment((32, 32), T.float32)
            T.clear(c)
            for tap in T.Pipelined(9, num_stages=stages):
                T.img2col_load(X, a_shared, filter_size=3, padding=1, sample_idx=tap)
                T.filter_load(W, b_shared, sample_idx=tap)
                T.ds_read_format(a_shared, a)
                T.ds_read_format(b_shared, b)
                T.gemm(a, b, c, transpose_B=True)
            T.copy(c, O)

    captured = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.PipelinePlanning", "tl.InjectSoftwarePipeline"):
                captured[info.name] = mod

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tl.lower(main, target=target, enable_device_compile=False)

    loops, producers = [], []

    def collect_plan(node):
        if isinstance(node, tvm.tirx.For) and "software_pipeline_async_producers" in node.annotations:
            loops.append(node)

    def collect_producer(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.hcu_img2col_load":
            producers.append(node)

    for func in captured["tl.PipelinePlanning"].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, collect_plan)
    for func in captured["tl.InjectSoftwarePipeline"].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, collect_producer)
    source = artifact.kernel_source
    assert "tl::tls::img2col_load_state_b16<" in source
    assert "img2col_load_state_b4" not in source
    if stages:
        assert len(loops) == 1
        flags = [int(value) for value in loops[0].annotations["software_pipeline_async_producers"]]
        assert flags == [1, 1, 0, 0, 0]
        assert producers and all(int(call.annotations["no_implicit_async_commit_wait"]) == 1 for call in producers)
        assert "tl::cp_async_commit()" in source
        assert "tl::cp_async_wait<" in source
    else:
        assert not loops
        assert all("no_implicit_async_commit_wait" not in call.annotations for call in producers)
        assert "tl::cp_async_commit();" in source
        assert "tl::cp_async_wait<0>();" in source
    assert "__syncthreads()" in source


@pytest.mark.parametrize("stages", [0, 2])
@pytest.mark.parametrize("b_mode", ["tls", "mls"])
def test_tls_fp4_pipelined_convolution(stages, b_mode):
    """End-to-end T.Pipelined 3x3 FP4 convolution aligned with test_tls_b8_int32_convolution."""
    arch = _require_gfx946_or_gfx948()
    h, w, channels, features = 4, 8, 128, 32
    weight_shape = (features, 3, 3, channels) if b_mode == "tls" else (features, 9 * channels)

    @T.prim_func
    def main(
        A: T.Tensor((1, h, w, channels), T.float4_e2m1fn),
        B: T.Tensor(weight_shape, T.float4_e2m1fn),
        O: T.Tensor((h * w, features), T.float32),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((h * w, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((features, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((h * w, features), T.float32)
            T.clear(accum)
            for tap in T.Pipelined(9, num_stages=stages):
                T.img2col_load(A, a_shared, filter_size=3, padding=1, sample_idx=tap)
                if b_mode == "tls":
                    T.filter_load(B, b_shared, sample_idx=tap)
                else:
                    T.matrix_load(B[:, tap * channels : tap * channels + channels], b_shared, bypass_l1=True)
                T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    rng = np.random.default_rng(321)
    a_nib = rng.integers(0, 16, size=(1, h, w, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(features, 3, 3, channels), dtype=np.uint8)
    ref = _conv2d_4bit_cpu_ref(a_nib, b_nib, stride=1, padding=1)
    a_gpu = torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda()
    b_packed = _pack_fp4_last_dim(b_nib)
    if b_mode == "mls":
        b_packed = b_packed.reshape(features, 9 * channels // 2)
    b_gpu = torch.from_numpy(b_packed).cuda()

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    kernel = tl.compile(main, target=target, out_idx=[2])
    src = kernel.get_kernel_source()
    assert "tl::tls::img2col_load_state_b16<" in src
    assert "img2col_load_state_b4" not in src
    actual = kernel(a_gpu, b_gpu).cpu().numpy()
    np.testing.assert_array_equal(actual, ref)


# ---------------------------------------------------------------------------
# TLS resource hoisting contracts for packed 4-bit sources
#
# Mirrors the hoist_tls_resource group in test_hcu_tls.py. The pass itself is
# dtype agnostic, so only the cases whose expected output actually depends on
# the 4-bit dtype are duplicated here: every case below drives a real
# float4_e2m1fn source, which is the only route that emits the
# img2col_load_state_b16 factory with C/4 descriptor dimensions. The raw-TIR
# cases (flat binding, same-name variables, access_pointer views, memory-loaded
# origins) build their own b16 call and therefore exercise nothing new.
# ---------------------------------------------------------------------------


def _fp4_setup_count(source):
    return len(re.findall(r"_tl_tls_resource_\d+_t _tl_tls_resource_\d+\(", source))


@pytest.mark.parametrize("dynamic_axes", [(0,), (1, 2), (0, 1, 2)])
def test_tls_fp4_dynamic_nhw_constructor_and_shared_reduction_setup(dynamic_axes):
    dimensions = [
        tvm.tirx.Var(name, "int32") if index in dynamic_axes else extent
        for index, (name, extent) in enumerate(zip(("n", "h", "w"), (1, 8, 32)))
    ]
    n, h, w = dimensions
    channels = 256

    @T.prim_func
    def main(
        A: T.Tensor((n, h, w, channels), T.float4_e2m1fn),
        B: T.Tensor((32, 1, 1, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        T.assume(n > 0)
        T.assume(h > 0)
        T.assume(w > 0)
        with T.Kernel(4, threads=64) as block:
            a_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            T.img2col_load(
                A,
                a_shared,
                filter_size=1,
                padding=0,
                output_coord=(block * 32 % w, block * 32 // w % h, block * 32 // (h * w)),
            )
            T.filter_load(B, b_shared)
            T.s_waitcnt(0, "vmcnt")
            T.gemm(a_shared, b_shared, accum, transpose_B=True)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    expected_dims = [0 if axis in dynamic_axes else int(extent) for axis, extent in enumerate(dimensions)]
    # 4-bit channels are transported as C/4 B16 slots.
    assert "img2col_load_state_b16<" + ", ".join(map(str, expected_dims + [channels // 4])) in source
    constructors = [
        match
        for match in re.findall(r"_tl_tls_resource_\d+_t _tl_tls_resource_\d+\([^;]+;", source)
        if "*)A)" in match
    ]
    assert len(constructors) == 1
    assert re.search(r", " + ", ".join(map(str, dimensions)) + r"\);$", constructors[0])
    # Runtime extents stay constructor operands; no radix decode leaks into
    # setup. The constant "+ 0 / 2" is the packed-4-bit byte-to-slot offset and
    # folds away, so only a modulo (the real decode remainder) is rejected.
    assert "%" not in constructors[0]


def test_tls_fp4_dynamic_ic_is_rejected():
    channels = tvm.tirx.Var("channels", "int32")

    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 32, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, 128), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, 128), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            T.img2col_load(A, a_shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(Exception, match="IC and filter dimensions must be static"):
        tl.lower(main, target=target, enable_device_compile=False)


def test_tls_fp4_repeated_loads_share_one_setup():
    channels = 256

    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 8, channels), T.float4_e2m1fn),
        B: T.Tensor((32, 3, 3, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            # Same source, same static extents, only the tap changes: one setup.
            for tap in T.serial(3):
                T.img2col_load(A, a_shared, filter_size=3, padding=1, sample_idx=tap)
                T.filter_load(B, b_shared, sample_idx=tap)
                T.s_waitcnt(0, "vmcnt")
                T.gemm(a_shared, b_shared, accum, transpose_B=True)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    # Exactly one constructor per source: the tap index is an issue operand,
    # so repeated taps must not multiply the setup state.
    assert _fp4_setup_count(source) == 2
    assert "img2col_load_state_b16<1, 8, 8, " + str(channels // 4) in source
    assert "img2col_load_state_b4" not in source


def test_tls_fp4_effectful_origin_is_not_hoisted():
    channels = 256

    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 8, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            T.img2col_load(
                A,
                a_shared,
                filter_size=1,
                padding=0,
                output_coord=(T.call_extern("int32", "mutable_origin"), 0, 0),
            )
            T.s_waitcnt(0, "vmcnt")
            T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    # An effectful origin cannot be cached: the direct b16 call stays in place.
    assert "mutable_origin()" in source
    assert "img2col_load_state_b16<" not in source


def test_tls_fp4_keeps_setup_inside_active_wave_scope():
    channels = 256

    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 8, channels), T.float4_e2m1fn),
        B: T.Tensor((32, 1, 1, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(4, threads=64) as block:
            a_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            if block == 3:
                T.img2col_load(A, a_shared, filter_size=1, padding=0)
                T.filter_load(B, b_shared)
                T.s_waitcnt(0, "vmcnt")
                T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    assert "img2col_load_state_b16<1, 8, 8, " + str(channels // 4) in source
    # The constructor must not float above the guard it belongs to.
    assert _fp4_setup_count(source) == 2
    guard = source.index("if (")
    assert all(match.start() > guard for match in re.finditer(r"_tl_tls_resource_\d+_t _tl_tls_resource_\d+\(", source))


@pytest.mark.xfail(
    strict=True,
    reason="packed-4-bit TLS setups are emitted inside the serial loop while the "
    "B16 path hoists them above it; see plan_merge_fp4_into_b8.md open item",
)
def test_tls_fp4_setup_hoisting_matches_b16():
    """Constructors should be loop invariant for packed 4-bit, as they are for B16."""

    def build(dtype, channels):
        @T.prim_func
        def main(
            A: T.Tensor((1, 8, 8, channels), dtype),
            B: T.Tensor((32, 1, 1, channels), dtype),
            O: T.Tensor((32, 32), T.float32),
        ):
            with T.Kernel(1, threads=64):
                a_shared = T.alloc_shared((32, channels), dtype)
                b_shared = T.alloc_shared((32, channels), dtype)
                accum = T.alloc_fragment((32, 32), T.float32)
                T.clear(accum)
                for tap in T.serial(3):
                    T.img2col_load(A, a_shared, filter_size=1, padding=0, sample_idx=tap)
                    T.filter_load(B, b_shared)
                    T.s_waitcnt(0, "vmcnt")
                    T.gemm(a_shared, b_shared, accum, transpose_B=True)
                T.copy(accum, O)

        return main

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    hoisted = {}
    for label, dtype, channels in (("b16", "float16", 64), ("fp4", T.float4_e2m1fn, 256)):
        with target:
            source = tl.lower(build(dtype, channels), target=target, enable_device_compile=False).kernel_source
        constructors = re.findall(r"_tl_tls_resource_\d+_t _tl_tls_resource_\d+\(", source)
        loop_at = source.find("for (int tap")
        hoisted[label] = bool(constructors) and all(
            source.index(match) < loop_at for match in constructors
        )
    assert hoisted["b16"] is True
    assert hoisted["fp4"] == hoisted["b16"]


# ---------------------------------------------------------------------------
# Packed 4-bit TLS rejection paths
#
# Mirrors the rejects group in test_hcu_tls.py. The 4-bit channel group is 128
# logical channels (32 B16 slots), so the "padded K per sample" cases use
# multiples of 128 instead of 32.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filter_size", [(1, 7), (7, 1), (3, 5)])
def test_tls_fp4_rejects_rectangular_filters(filter_size):
    source = tvm.tirx.decl_buffer((1, 8, 8, 128), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 128), T.float4_e2m1fn, scope="shared")
    with pytest.raises(ValueError, match="filter_size"):
        T.img2col_load(source, destination, filter_size=filter_size)


@pytest.mark.parametrize("sample_num", [0, -1, True, 1.5])
def test_tls_fp4_rejects_invalid_sample_counts(sample_num):
    source = tvm.tirx.decl_buffer((1, 8, 8, 128), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 128), T.float4_e2m1fn, scope="shared")
    with pytest.raises(ValueError, match="positive compile-time integer"):
        T.img2col_load(source, destination, sample_num=sample_num)


def test_tls_fp4_small_ic_requires_padded_k_per_sample():
    # 64 packed channels is half of one request, so two samples cannot share 128 K.
    source = tvm.tirx.decl_buffer((1, 8, 8, 64), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 128), T.float4_e2m1fn, scope="shared")
    with pytest.raises(ValueError, match="IC=64.*sample_num=2.*destination K=128") as error:
        T.img2col_load(source, destination, sample_num=2)
    # The suggested span doubles to two full 4-bit requests.
    assert "=256" in str(error.value) and "fragment and GEMM K" in str(error.value)


def test_tls_fp4_rejects_misaligned_destination_k():
    source = tvm.tirx.decl_buffer((1, 8, 8, 256), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 192), T.float4_e2m1fn, scope="shared")
    with pytest.raises(ValueError, match="multiple of 128"):
        T.img2col_load(source, destination)


@pytest.mark.parametrize("threads", [32, 96])
def test_tls_fp4_requires_complete_producer_waves(threads):
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 128), T.float4_e2m1fn)):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((16, 128), T.float4_e2m1fn)
            T.img2col_load(A, shared, filter_size=1, padding=0)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(Exception, match="TLS producer thread extent must be a positive multiple of 64"):
        tl.lower(main, target=target, enable_device_compile=False)


@pytest.mark.parametrize("filter_mode", [False, True])
def test_tls_fp4_sample_window_cannot_cross_filter_end(filter_mode):
    # 5x5 has 25 taps; a 2-sample window starting at 24 runs past the end.
    shape = (32, 5, 5, 128) if filter_mode else (1, 8, 8, 128)
    source = tvm.tirx.decl_buffer(shape, T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 256), T.float4_e2m1fn, scope="shared")
    load = T.filter_load if filter_mode else T.img2col_load
    with pytest.raises(ValueError, match="sample_idx.*sample_num.*filter window"):
        load(source, destination, sample_idx=24, sample_num=2)


@pytest.mark.parametrize("kh,kw", [(1, 7), (7, 1), (3, 5)])
def test_tls_fp4_filter_load_rejects_rectangular_weights(kh, kw):
    source = tvm.tirx.decl_buffer((32, kh, kw, 128), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 128), T.float4_e2m1fn, scope="shared")
    with pytest.raises(ValueError, match="square"):
        T.filter_load(source, destination)


def test_tls_fp4_accepts_square_five_and_seven_taps():
    # Positive control: the same 25/49-tap windows must not be rejected.
    source = tvm.tirx.decl_buffer((1, 8, 8, 128), T.float4_e2m1fn)
    destination = tvm.tirx.decl_buffer((32, 256), T.float4_e2m1fn, scope="shared")
    for size in (5, 7):
        T.img2col_load(source, destination, filter_size=size, padding=size // 2, sample_idx=size * size - 2, sample_num=2)


@pytest.mark.parametrize("arch", ["gfx946", "gfx948"])
@pytest.mark.parametrize("use_tls", [False, True], ids=["plain", "tls"])
def test_tls_fp4_header_is_included_only_when_used(arch, use_tls):
    """A packed 4-bit kernel pulls the TLS header only when it issues TLS."""
    channels = 128

    @T.prim_func
    def plain(O: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=64):
            fragment = T.alloc_fragment((32, 32), T.float32)
            T.clear(fragment)
            T.copy(fragment, O)

    @T.prim_func
    def tls(
        A: T.Tensor((1, 8, 8, channels), T.float4_e2m1fn),
        B: T.Tensor((32, 1, 1, channels), T.float4_e2m1fn),
        O: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            b_shared = T.alloc_shared((32, channels), T.float4_e2m1fn)
            accum = T.alloc_fragment((32, 32), T.float32)
            T.clear(accum)
            T.img2col_load(A, a_shared, filter_size=1, padding=0)
            T.filter_load(B, b_shared)
            T.s_waitcnt(0, "vmcnt")
            T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    with target:
        source = tl.lower(tls if use_tls else plain, target=target, enable_device_compile=False).kernel_source
    assert ("#include <tl_templates/hcu/tls/tls_img2col.hpp>" in source) == use_tls


@pytest.mark.parametrize("coffset", [0, 1])
@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.parametrize("read_start", [0, 16])
def test_tls_fp4_input_and_filter_readback(coffset, samples, read_start):
    """Read the TLS-written LDS back with plain DS and compare nibble for nibble.

    This is the transport check that the end-to-end convolution cannot provide:
    it pins the padded K span, the per-request channel group (128 packed
    channels = 64 B), the zero fill outside the sample window, and the row
    offset used when a fragment starts part way into the LDS tile.
    """
    arch = _require_gfx946_or_gfx948()
    h, w, pixels, features = 4, 8, 32, 24
    channels = 256
    channels_per_request = 128
    block_k = channels_per_request * samples
    read_pixels = pixels - read_start
    first_tap = 3
    first_feature = 4 if read_start else 8
    assert channels % channels_per_request == 0

    @T.prim_func
    def main(
        A: T.Tensor((1, h, w, channels), T.float4_e2m1fn),
        B: T.Tensor((features, 3, 3, channels), T.float4_e2m1fn),
        AO: T.Tensor((read_pixels, block_k), T.float4_e2m1fn),
        BO: T.Tensor((read_pixels, block_k), T.float4_e2m1fn),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((pixels, block_k), T.float4_e2m1fn)
            b_shared = T.alloc_shared((pixels, block_k), T.float4_e2m1fn)
            a_fragment = T.alloc_fragment((read_pixels, block_k), T.float4_e2m1fn)
            b_fragment = T.alloc_fragment((read_pixels, block_k), T.float4_e2m1fn)
            T.img2col_load(A, a_shared, coffset=coffset, sample_idx=first_tap, sample_num=samples)
            T.filter_load(
                B,
                b_shared,
                output_channel=first_feature,
                coffset=coffset,
                sample_idx=first_tap,
                sample_num=samples,
            )
            T.ds_read_format(a_shared[read_start:pixels, :], a_fragment)
            T.ds_read_format(b_shared[read_start:pixels, :], b_fragment)
            T.copy(a_fragment, AO)
            T.copy(b_fragment, BO)

    rng = np.random.default_rng(2026)
    a_nib = rng.integers(0, 16, size=(1, h, w, channels), dtype=np.uint8)
    b_nib = rng.integers(0, 16, size=(features, 3, 3, channels), dtype=np.uint8)
    a_ref = np.zeros((pixels, block_k), dtype=np.uint8)
    b_ref = np.zeros_like(a_ref)
    channel = coffset * channels_per_request
    valid = min(channels - channel, channels_per_request)
    for sample in range(samples):
        fy, fx = divmod(first_tap + sample, 3)
        start_k = sample * channels_per_request
        span = slice(start_k, start_k + valid)
        for pixel in range(pixels):
            y, x = divmod(pixel, w)
            iy, ix = y + fy - 1, x + fx - 1
            if 0 <= iy < h and 0 <= ix < w:
                a_ref[pixel, span] = a_nib[0, iy, ix, channel : channel + valid]
        b_ref[: features - first_feature, span] = b_nib[first_feature:, fy, fx, channel : channel + valid]

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    kernel = tl.compile(main, target=target, out_idx=[2, 3])
    source = kernel.get_kernel_source()
    state = "tl::tls::img2col_load_state_b16<"
    full_tile = f"tl::sequence<{pixels}, {block_k // 4}>"
    read_tile = f"tl::sequence<{read_pixels}, {block_k // 4}>"
    producer_tile = f"tl::sequence<{16 if samples == 1 else 32}, 32>"
    assert f"{state}1, {h}, {w}, {channels // 4}, {full_tile}, {producer_tile}," in source
    assert f"{state}{features}, 3, 3, {channels // 4}, {full_tile}, {producer_tile}," in source
    assert "img2col_load_state_b4" not in source
    ds_reads = [line for line in source.splitlines() if "ds_read_format_tensor_common<" in line]
    assert len(ds_reads) == 2
    assert all(f"<{full_tile}, {read_tile}, {producer_tile}," in line and ", half_t, 16, 16>" in line for line in ds_reads)

    a_out, b_out = kernel(torch.from_numpy(_pack_fp4_last_dim(a_nib)).cuda(), torch.from_numpy(_pack_fp4_last_dim(b_nib)).cuda())
    # Bit-transparent transport: compare packed bytes, never decoded floats.
    np.testing.assert_array_equal(a_out.cpu().numpy().view(np.uint8), _pack_fp4_last_dim(a_ref[read_start:]).view(np.uint8))
    np.testing.assert_array_equal(b_out.cpu().numpy().view(np.uint8), _pack_fp4_last_dim(b_ref[read_start:]).view(np.uint8))


def test_tls_fp4_readback_rejects_unaligned_row_origin():
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 256), T.float4_e2m1fn), O: T.Tensor((16, 256), T.float4_e2m1fn)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((32, 256), T.float4_e2m1fn)
            fragment = T.alloc_fragment((16, 256), T.float4_e2m1fn)
            T.img2col_load(A, shared, sample_idx=3, sample_num=2)
            T.ds_read_format(shared[8:24, :], fragment)
            T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(tvm.error.InternalError, match="slice origin_mn=8 must be divisible by 16"):
        tl.lower(main, target=target, enable_device_compile=False)


@pytest.mark.parametrize(
    "option,value",
    [
        ("use_wasp", "yes"),
        ("use_matrix_load_filter", 1),
        ("packed_int4_signed", "true"),
        ("wasp_consumer_waves", True),
    ],
)
def test_fp4_api_rejects_non_bool_switch_options(fake_fp4_compiler, option, value):
    """Switches must be real bools/ints; bool is not a valid int for the wave count."""
    with pytest.raises(TypeError):
        conv_fp4_api.get_conv_fp4_kernel(1, 16, 16, 128, 256, **{option: value})
    assert not fake_fp4_compiler


@pytest.mark.parametrize("shape,mls_error", [((1, 8, 10, 128, 256), None), ((1, 16, 16, 128, 48), "OC divisible"),
                                          ((1, 16, 16, 192, 256), "IC divisible")],
                         ids=["pixel-multiple", "oc-multiple", "ic-multiple"])
def test_fp4_raw_tile_tails_by_weight_layout(fake_fp4_compiler, shape, mls_error):
    if mls_error:
        with pytest.raises(ValueError, match=mls_error):
            get_conv_fp4_kernel(*shape, kernel_size=1)
        assert not fake_fp4_compiler
    else:
        get_conv_fp4_kernel(*shape, kernel_size=1)
        assert fake_fp4_compiler[-1][0][-1] is True
    get_conv_fp4_kernel(*shape, kernel_size=1, use_matrix_load_filter=False)
    assert fake_fp4_compiler[-1][0][-1] is False


def test_fp4_geometry_rejects_nonpositive_output(fake_fp4_compiler):
    # 7x7 with dilation 3 on an 8x8 input has no valid output position.
    with pytest.raises(ValueError, match="nonempty output"):
        conv_fp4_api.get_conv_fp4_kernel(1, 8, 8, 128, 256, kernel_size=7, dilation=3, padding=3)
    assert not fake_fp4_compiler


# ---------------------------------------------------------------------------
# Guards for the shared _validate_tls_dst gate
#
# The packed 4-bit allowance lives in a helper that 8-bit and 16-bit TLS also
# go through. These two cases pin the scalar behaviour from the 4-bit side so
# the relaxation cannot silently widen into the B8/B16 paths.
# ---------------------------------------------------------------------------


def test_tls_scalar_b16_keeps_32_slot_channel_groups():
    source = tvm.tirx.decl_buffer((1, 8, 8, 16), "float16")
    destination = tvm.tirx.decl_buffer((32, 32), "float16", scope="shared")
    with pytest.raises(ValueError, match="IC=16.*sample_num=2.*destination K=32") as error:
        T.img2col_load(source, destination, sample_num=2)
    # A B16 request still spans 32 channels, so the suggested span is 64.
    assert "=64" in str(error.value)


def test_tls_scalar_b8_keeps_64_slot_channel_groups():
    source = tvm.tirx.decl_buffer((1, 8, 8, 32), "int8")
    destination = tvm.tirx.decl_buffer((32, 64), "int8", scope="shared")
    with pytest.raises(ValueError, match="IC=32.*sample_num=2.*destination K=64") as error:
        T.img2col_load(source, destination, sample_num=2)
    # A B8 request spans 64 channels, so the suggested span is 128.
    assert "=128" in str(error.value)


@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_tls_rejects_four_bit_dtypes_that_are_not_packed_fp4(dtype):
    """Only float4_e2m1fn is transportable; int4/uint4 must stay rejected."""
    source = tvm.tirx.decl_buffer((1, 8, 8, 128), dtype)
    destination = tvm.tirx.decl_buffer((32, 128), dtype, scope="shared")
    with pytest.raises(ValueError, match="8-bit or 16-bit"):
        T.img2col_load(source, destination)
