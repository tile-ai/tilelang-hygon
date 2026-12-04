"""Public packed API on the original logical inputs, including M, OC and IC tails."""

import numpy as np
import pytest
import torch

from hcu_conv_cases import (
    B8_FUSED_CASES, B8_FUSED_HW, B8_NATIVE_SHAPE, B8_REQUANT_CASES, B8_REQUANT_HW, B16_CHANNEL_TAIL_CASES,
    B16_STAGGER_CASES, B16_STORE_TILES, DILATIONS, FILTER_SIZES, PADDINGS, STRIDES, input_shape,
)
from perf.convolution.conv_fp4_api import conv2d_fp4, conv2d_int4
from test_hcu_tls import _require_gfx946
from test_hcu_tls_fp4 import _E2M1_TABLE, _fp32_to_fp4_e2m1_ref, _pack_fp4_last_dim


def _check_public(shape, kernel_size, stride=1, dilation=1, padding=None, *, signed=None, mls=True, schedule=None, packed_output=False):
    batch, height, width, channels, features = shape
    padding = kernel_size // 2 if padding is None else padding
    geometry = dict(stride=stride, padding=padding, dilation=dilation)
    _require_gfx946()
    rng = np.random.default_rng(321)
    activation = rng.integers(16, size=(batch, height, width, channels), dtype=np.uint8)
    weight = rng.integers(16, size=(features, kernel_size, kernel_size, channels), dtype=np.uint8)
    values = _E2M1_TABLE
    if signed is not None:
        codes = np.arange(16, dtype=np.int32)
        values = np.where(codes >= 8, codes - 16, codes) if signed else codes
    expected = torch.nn.functional.conv2d(
        torch.from_numpy(values[activation]).permute(0, 3, 1, 2).float(),
        torch.from_numpy(values[weight]).permute(0, 3, 1, 2).float(), **geometry,
    ).permute(0, 2, 3, 1)
    _, output_h, output_w, _ = expected.shape
    if channels % 2:
        activation, weight = [np.pad(array, ((0, 0), (0, 0), (0, 0), (0, 1)), constant_values=7) for array in (activation, weight)]
    pixels = batch * output_h * output_w
    if schedule is None:
        waves = 8 if pixels % 128 == 0 and features % 128 == 0 else 2 if pixels % 64 == 0 else 1
        schedule = dict(use_wasp=waves != 1, wasp_consumer_waves=waves)
    options = dict(**geometry, **schedule, use_matrix_load_filter=mls, input_channels=channels)
    operands = [torch.from_numpy(_pack_fp4_last_dim(nibbles)).cuda() for nibbles in (activation, weight)]
    if signed is None:
        if packed_output:
            options.update(output_dtype="fp4", output_scale_e8m0=131)
        actual = conv2d_fp4(*operands, **options)
    else:
        actual = conv2d_int4(*operands, signed=signed, **options)
        expected = expected.to(torch.int32)
    if channels % 2:
        assert torch.all((operands[1][..., -1].cpu().view(torch.uint8) >> 4) == 7)
    if packed_output:
        assert actual.shape == (batch, output_h, output_w, (features + 1) // 2) and actual.dtype == torch.int8
        raw = actual.cpu().view(torch.uint8)
        if features % 2:
            assert (raw[..., -1] >> 4).count_nonzero() == 0
        decoded = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)[..., :features]
        reference = _fp32_to_fp4_e2m1_ref(expected / 16)
        assert ((decoded == reference) | (((decoded & 7) == 0) & ((reference & 7) == 0))).all()
    else:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("filter_size", FILTER_SIZES)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("dilation", DILATIONS)
def test_public_b16_geometry(filter_size, stride, dilation):
    padding = filter_size // 2
    shape = (2, *input_shape(filter_size, stride, dilation, padding, align=True), 64, 48)
    _check_public(shape, filter_size, stride, dilation, padding)


@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("filter_size", FILTER_SIZES)
def test_public_b16_padding(filter_size, padding):
    shape = (2, *input_shape(filter_size, 2, 2, padding, align=True), 16, 48)
    _check_public(shape, filter_size, 2, 2, padding, mls=False)


def test_public_b16_stride2_odd_input():
    _check_public((2, 7, 9, 64, 48), 3, stride=2, mls=False)


@pytest.mark.parametrize("channels,block_k,filter_size,request_mls,unroll", B16_CHANNEL_TAIL_CASES)
def test_public_b16_channel_tail(channels, block_k, filter_size, request_mls, unroll):
    for batch in (1, 2):
        _check_public((batch, 4, 32, channels, 128), filter_size, mls=request_mls)


@pytest.mark.parametrize("block_m,block_n", B16_STORE_TILES)
def test_public_b16_store2_shape(block_m, block_n):
    _check_public((1, 9, 64, 96, block_n + 32), 3,
                  schedule=dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=block_m))


@pytest.mark.parametrize("channels,filter_size,dynamic", B16_STAGGER_CASES)
def test_public_b16_stagger_shape(channels, filter_size, dynamic):
    _check_public((1, 16, 32, channels, 112), filter_size)


def _b8_shapes():
    shapes = {(*B8_NATIVE_SHAPE, 3)}
    for batch, kernel, channels, _, features, _, _ in B8_FUSED_CASES:
        shapes.add((batch, *B8_FUSED_HW, channels, features, kernel))
    for case in B8_REQUANT_CASES:
        batch, kernel, channels, features, _, _, _ = getattr(case, "values", case)
        shapes.add((batch, *B8_REQUANT_HW, channels, features, kernel))
    return sorted(shapes)


@pytest.mark.parametrize("batch,height,width,channels,features,kernel_size", _b8_shapes())
@pytest.mark.parametrize("signed", [None, True, False], ids=["fp4", "int4", "uint4"])
def test_public_b8_conv_core(batch, height, width, channels, features, kernel_size, signed):
    _check_public((batch, height, width, channels, features), kernel_size, signed=signed, mls=signed is not False)


@pytest.mark.parametrize("mls", [False, True], ids=["force-tls", "prefer-mls"])
@pytest.mark.parametrize("waves,tile", [(0, None), (1, None), (2, None), (8, 128), (8, 256)])
def test_public_combined_tail(waves, tile, mls):
    schedule = dict(use_wasp=bool(waves), wasp_consumer_waves=waves or 1, wasp_tile_size=tile)
    if tile == 256:
        schedule["num_persistent_blocks"] = 1
    _check_public((1, 3, 11, 129, 35), 3, schedule=schedule, mls=mls)


@pytest.mark.parametrize("channels,features,width", [(128, 32, 31), (96, 32, 32), (128, 33, 32), (1, 1, 1), (131, 37, 33), (130, 35, 33)])
@pytest.mark.parametrize("signed", [None, True, False], ids=["fp4", "int4", "uint4"])
def test_public_single_and_mixed_tails(channels, features, width, signed):
    _check_public((1, 1, width, channels, features), 1, signed=signed)


@pytest.mark.parametrize("tile,channels,features", [(128, 127, 127), (256, 5, 257)])
def test_public_packed_output_tail(tile, channels, features):
    _check_public((1, 3, 11, channels, features), 1, packed_output=True,
                  schedule=dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=tile))


def test_persistent_last_pixel_and_channel():
    _check_public((1, 1, 257, 5, 257), 1,
                  schedule=dict(use_wasp=True, wasp_consumer_waves=8, wasp_tile_size=256, num_persistent_blocks=1))


@pytest.mark.parametrize("channels,filter_size,mls", [(64, 1, False), (128, 1, True), (128, 1, False), (128, 3, True), (128, 3, False)])
def test_public_b16_shared_gemm_shapes(channels, filter_size, mls):
    _check_public((1, 4, 8, channels, 32), filter_size, mls=mls)
