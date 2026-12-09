# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Persistent WASP convolution precision, channel tails and cached PyTorch API."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import tilelang.hcu.language as T

from perf.convolution.conv_wasp import conv_wasp_persistent
from perf.convolution import conv_wasp_api as api


# Persistent kernel correctness


@pytest.mark.parametrize(
    "channels,block_k,filter_size,request_mls,unroll",
    [
        (16, 64, 3, False, True),
        (32, 64, 3, True, True),
        (48, 64, 1, False, True),
        (96, 64, 3, True, True),
        (80, 32, 5, False, True),
        (127, 64, 1, False, True),
        (129, 64, 3, False, False),
        (32, 64, 7, False, True),
        (63, 64, 3, False, True),
        (97, 64, 3, True, True),
    ],
)
def test_conv_wasp_channel_tail(channels, block_k, filter_size, request_mls, unroll):
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948")
    kernel = conv_wasp_persistent(
        T.dynamic("N"),
        T.dynamic("H"),
        T.dynamic("W"),
        channels,
        128,
        block_M=128,
        block_N=128,
        block_K=block_k,
        num_persistent_blocks=1,
        kernel_H=filter_size,
        kernel_W=filter_size,
        use_matrix_load_filter=request_mls,
        filter_bypass_l1=request_mls,
        unroll_samples=unroll,
    )
    rng = np.random.default_rng(133)
    weight = rng.integers(-2, 3, (128, filter_size, filter_size, channels)).astype(np.float16)
    weight_gpu = torch.from_numpy(weight).cuda()
    # One compiled kernel covers single and multiple persistent output tiles.
    for batch in (1, 2):
        data = rng.integers(-2, 3, (batch, 4, 32, channels)).astype(np.float16)
        reference = (
            torch.nn.functional.conv2d(
                torch.from_numpy(data).permute(0, 3, 1, 2).float(),
                torch.from_numpy(weight).permute(0, 3, 1, 2).float(),
                padding=filter_size // 2,
            )
            .permute(0, 2, 3, 1)
            .reshape(-1, 128)
            .half()
            .numpy()
        )
        actual = kernel(torch.from_numpy(data).cuda(), weight_gpu).cpu().numpy()
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("block_m,block_n", [(128, 128), (128, 256), (256, 128), (256, 256)])
def test_conv_wasp_store2_static_ic96(block_m, block_n):
    """Two CTAs revisit ping/pong slots and store partial M/N output tiles."""
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948")
    channels, features = 96, block_n + 32
    kernel = conv_wasp_persistent(
        1,
        9,
        64,
        channels,
        features,
        block_M=block_m,
        block_N=block_n,
        block_K=32,
        num_persistent_blocks=2,
        use_matrix_load_filter=True,
        filter_bypass_l1=True,
    )
    rng = np.random.default_rng(96)
    data = rng.integers(-2, 3, (1, 9, 64, channels)).astype(np.float16)
    weight = rng.integers(-2, 3, (features, 3, 3, channels)).astype(np.float16)
    reference = (
        torch.nn.functional.conv2d(
            torch.from_numpy(data).permute(0, 3, 1, 2).float(),
            torch.from_numpy(weight).permute(0, 3, 1, 2).float(),
            padding=1,
        )
        .permute(0, 2, 3, 1)
        .reshape(-1, features)
        .half()
        .numpy()
    )
    actual = kernel(torch.from_numpy(data).cuda(), torch.from_numpy(weight).cuda()).cpu().numpy()
    np.testing.assert_array_equal(actual, reference)


# Cached PyTorch API and staggered persistent tails


@pytest.fixture
def fake_compiler(monkeypatch):
    calls = []

    def compile_kernel(**options):
        calls.append(options)
        return object()

    api._cached_kernel.cache_clear()
    monkeypatch.setattr(api, "conv_wasp_persistent", compile_kernel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName="gfx946:sramecc+:xnack-", multi_processor_count=48)
    )
    yield calls
    api._cached_kernel.cache_clear()


def test_static_kernel_cache_includes_shape_and_device(fake_compiler):
    first = api.get_conv_wasp_kernel(1, 96, 128, 4608, 1536, kernel_H=1, k_stagger_groups=16)
    assert api.get_conv_wasp_kernel(1, 96, 128, 4608, 1536, kernel_H=1, k_stagger_groups=16) is first
    assert len(fake_compiler) == 1
    assert fake_compiler[0]["max_m_align"] == 512
    assert fake_compiler[0]["num_persistent_blocks"] == 48
    assert api.get_conv_wasp_kernel(2, 96, 128, 4608, 1536, kernel_H=1, k_stagger_groups=16) is not first
    assert api.get_conv_wasp_kernel(1, 96, 128, 4608, 1536, kernel_H=1, k_stagger_groups=16, device=1) is not first


def test_int8_api_cache_keys_and_default_grid(fake_compiler, monkeypatch):
    from perf.convolution import conv_int8_api

    calls = []

    def compile_kernel(*shape, **options):
        calls.append((shape, options))
        return object()

    conv_int8_api._cached_kernel.cache_clear()
    monkeypatch.setattr(conv_int8_api, "conv_int8_bias_relu", compile_kernel)
    get_kernel = conv_int8_api.get_conv_int8_kernel
    shape = (512, 14, 14, 256, 256)
    try:
        kernel = get_kernel(*shape)
        assert get_kernel(*shape, padding=1, device="cuda:0", num_persistent_blocks=48) is kernel
        assert len(calls) == 1
        assert calls[0][0] == shape
        assert calls[0][1]["num_persistent_blocks"] == 48
        assert calls[0][1]["use_s_barrier"] is True
        assert get_kernel(*shape, use_s_barrier=True) is kernel
        assert get_kernel(*shape, use_s_barrier=False) is not kernel
        assert calls[-1][1]["use_s_barrier"] is False
        assert calls[0][1]["group_oc_tiles_on_die"] is True
        assert get_kernel(*shape, group_oc_tiles_on_die=True) is kernel
        assert get_kernel(*shape, group_oc_tiles_on_die=False) is not kernel
        assert calls[-1][1]["group_oc_tiles_on_die"] is False
        assert get_kernel(*shape, device=1) is not kernel
        assert get_kernel(*shape, block_N=128) is not kernel
        assert get_kernel(128, *shape[1:]) is not kernel
    finally:
        conv_int8_api._cached_kernel.cache_clear()


def test_dynamic_kernel_reuses_alignment_class(fake_compiler):
    first = api.get_conv_wasp_kernel(1, 8, 32, 128, 128, block_M=128, dynamic_nhw=True)
    assert api.get_conv_wasp_kernel(2, 8, 32, 128, 128, block_M=128, dynamic_nhw=True) is first
    assert len(fake_compiler) == 1
    assert fake_compiler[0]["max_m_align"] == 256
    assert str(fake_compiler[0]["N"]) == "N"
    assert api.get_conv_wasp_kernel(1, 9, 32, 128, 128, block_M=128, dynamic_nhw=True) is not first
    assert fake_compiler[1]["max_m_align"] == 32


def test_tls_bypass_rejected_on_gfx946(fake_compiler):
    with pytest.raises(ValueError, match="TLS input bypass_l1 requires gfx948"):
        api.get_conv_wasp_kernel(1, 8, 32, 128, 128, input_bypass_l1=True)
    assert not fake_compiler


@pytest.mark.parametrize(
    "shape,match",
    [((1, 8, 32, 65536, 128), "N/H/W/IC"), ((2, 65535, 32769, 32, 128), "output pixel count")],
)
def test_api_rejects_unrepresentable_dimensions(shape, match, fake_compiler):
    with pytest.raises(ValueError, match=match):
        api.get_conv_wasp_kernel(*shape, kernel_H=1)
    assert not fake_compiler


@pytest.mark.parametrize("kh,kw", [(1, 7), (7, 1), (3, 5)])
def test_invalid_geometry_before_compilation(kh, kw, fake_compiler):
    with pytest.raises(ValueError, match="static square"):
        api.get_conv_wasp_kernel(1, 8, 32, 128, 128, kernel_H=kh, kernel_W=kw)
    assert not fake_compiler


def test_api_rejects_cpu_tensors():
    with pytest.raises(ValueError, match="same CUDA/HIP device"):
        api.conv2d_wasp(torch.empty(1, 8, 32, 128, dtype=torch.float16), torch.empty(128, 3, 3, 128, dtype=torch.float16))


@pytest.mark.parametrize("ic,kh,dynamic", [(256, 1, False), (160, 3, True)])
def test_staggered_api_persistent_tail(ic, kh, dynamic):
    """Nonzero CTA phases, two persistent rounds, and 3x3 leftover pairs/tile."""
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948")
    generator = torch.Generator().manual_seed(89)
    data = torch.randint(-2, 3, (1, 16, 32, ic), generator=generator).half()
    weight = torch.randint(-2, 3, (112, kh, kh, ic), generator=generator).half()
    expected = (
        torch.nn.functional.conv2d(
            data.permute(0, 3, 1, 2).float(),
            weight.permute(0, 3, 1, 2).float(),
            padding=kh // 2,
        )
        .permute(0, 2, 3, 1)
        .half()
    )
    actual = api.conv2d_wasp(
        data.cuda(),
        weight.cuda(),
        block_M=128,
        block_N=128,
        block_K=32 if kh == 3 else 64,
        num_persistent_blocks=2,
        k_stagger_groups=16,
        dynamic_nhw=dynamic,
    )
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
