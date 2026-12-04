"""Replay B16/B8 convolution geometries, distinguishing TLS from the packed public API."""

import numpy as np
import pytest
import torch

from examples.convolution.example_tls_img2col import convolution_filter
from hcu_conv_cases import B8_NATIVE_SHAPE, B8_NATIVE_STAGES, DILATIONS, FILTER_SIZES, PADDINGS, STAGES, STRIDES, input_shape
from perf.convolution.conv_fp4_api import get_conv_fp4_geometry
from test_hcu_tls import _require_gfx946
from test_hcu_tls_fp4 import _conv2d_4bit_cpu_ref, _pack_fp4_last_dim


def _check_tls_shape(shape, filter_size, stride, dilation, padding, stages, block_m, samples, threads, *, geometry=None):
    _require_gfx946()
    batch, height, width, channels, features = shape
    rng = np.random.default_rng(42)
    activation = rng.integers(0, 16, size=(batch, height, width, channels), dtype=np.uint8)
    weights = rng.integers(0, 16, size=(features, filter_size, filter_size, channels), dtype=np.uint8)
    expected = _conv2d_4bit_cpu_ref(activation, weights, stride=stride, dilation=dilation, padding=padding)
    packed_input = torch.from_numpy(_pack_fp4_last_dim(activation)).cuda()
    if geometry is not None:
        packed_input = geometry.pad_input(packed_input)
        height, width, padding = geometry.tls_height, geometry.tls_width, geometry.tls_padding
    kernel = convolution_filter.compile(
        N=batch, H=height, W=width, C=channels, F=features,
        filter_size=filter_size, stride=stride, dilation=dilation, padding=padding,
        block_m=block_m, block_k=128, sample_num=min(samples, filter_size**2), threads=threads,
        num_stages=stages, packed_fp4=True,
    )
    actual = kernel(packed_input, torch.from_numpy(_pack_fp4_last_dim(weights)).cuda())
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("filter_size", FILTER_SIZES)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("dilation", DILATIONS)
@pytest.mark.parametrize("stages", STAGES)
def test_packed4_b16_geometry(filter_size, stride, dilation, stages):
    padding = filter_size // 2
    shape = (2, *input_shape(filter_size, stride, dilation, padding, align=True), 64, 48)
    _check_tls_shape(shape, filter_size, stride, dilation, padding, stages, 32, 2, 128)


@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("filter_size", FILTER_SIZES)
@pytest.mark.parametrize("stages", STAGES)
def test_packed4_b16_padding_ic16(filter_size, padding, stages):
    shape = (2, *input_shape(filter_size, 2, 2, padding, align=True), 16, 48)
    geometry = get_conv_fp4_geometry(*shape[1:3], kernel_size=filter_size, stride=2, dilation=2, padding=padding)
    _check_tls_shape(shape, filter_size, 2, 2, padding, stages, 16, 4, 64, geometry=geometry)


@pytest.mark.parametrize("stages", STAGES)
def test_packed4_b16_stride2_odd_input(stages):
    shape = (2, 7, 9, 64, 48)
    geometry = get_conv_fp4_geometry(*shape[1:3], kernel_size=3, stride=2, dilation=1, padding=1)
    _check_tls_shape(shape, 3, 2, 1, 1, stages, 32, 2, 128, geometry=geometry)


@pytest.mark.parametrize("stages", B8_NATIVE_STAGES)
def test_packed4_b8_native_geometry(stages):
    _check_tls_shape(B8_NATIVE_SHAPE, 3, 1, 1, 1, stages, 32, 1, 128)
