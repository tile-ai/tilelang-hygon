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
        default_tail = get_kernel(*shape, use_tail_balance=True)
        assert get_kernel(*shape, use_tail_balance=True, group_tail_oc_tiles_on_die=None) is default_tail
        grouped_tail = get_kernel(*shape, use_tail_balance=True, group_tail_oc_tiles_on_die=True)
        assert grouped_tail is not default_tail
        assert calls[-1][1]["group_tail_oc_tiles_on_die"] is True
        raw_tail = get_kernel(*shape, use_tail_balance=True, group_tail_oc_tiles_on_die=False)
        assert raw_tail is not default_tail and raw_tail is not grouped_tail
        assert calls[-1][1]["group_tail_oc_tiles_on_die"] is False
        tail_n256 = get_kernel(*shape, use_tail_balance=True, use_adaptive_dual_die_layout=True, tail_balance_n=256)
        assert tail_n256 is not default_tail
        assert calls[-1][1]["use_adaptive_dual_die_layout"] is True
        assert calls[-1][1]["tail_balance_n"] == 256
        assert get_kernel(*shape, use_tail_balance=True, use_adaptive_dual_die_layout=True, tail_balance_n=128) is not tail_n256
        # auto_schedule=True resolves to the exact same cache key as equivalent explicit options
        auto_k = get_kernel(*shape, auto_schedule=True)
        assert calls[-1][1]["use_adaptive_dual_die_layout"] is True
        resolved_tail = calls[-1][1]["use_tail_balance"]
        resolved_m = calls[-1][1]["tail_balance_m"]
        resolved_n = calls[-1][1]["tail_balance_n"]
        assert (
            get_kernel(
                *shape,
                use_adaptive_dual_die_layout=True,
                use_tail_balance=resolved_tail,
                tail_balance_m=resolved_m,
                tail_balance_n=resolved_n,
            )
            is auto_k
        )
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


# INT8 fused residual


def test_int8_api_residual_cache_keys(fake_compiler, monkeypatch):
    from perf.convolution import conv_int8_api

    calls = []

    def compile_kernel(*shape, **options):
        calls.append((shape, options))
        return object()

    conv_int8_api._cached_kernel.cache_clear()
    monkeypatch.setattr(conv_int8_api, "conv_int8_bias_relu", compile_kernel)
    shape = (1, 16, 16, 128, 256)
    try:
        k_base = conv_int8_api.get_conv_int8_kernel(*shape)
        assert conv_int8_api.get_conv_int8_kernel(*shape, has_residual=False) is k_base
        k_res = conv_int8_api.get_conv_int8_kernel(*shape, has_residual=True)
        assert k_res is not k_base
        assert conv_int8_api.get_conv_int8_kernel(*shape, has_residual=True) is k_res
        k_tail = conv_int8_api.get_conv_int8_kernel(*shape, has_residual=True, use_tail_balance=True)
        assert k_tail is not k_res
        assert conv_int8_api.get_conv_int8_kernel(*shape, has_residual=True, use_tail_balance=True) is k_tail
        k_small = conv_int8_api.get_conv_int8_kernel(
            *shape,
            requantize=True,
            has_residual=True,
            use_tail_balance=True,
            tail_balance_m=64,
        )
        assert k_small is not conv_int8_api.get_conv_int8_kernel(*shape, requantize=True, has_residual=True, use_tail_balance=True)
        assert len(calls) == 5
        assert calls[0][1]["has_residual"] is False
        assert calls[1][1]["has_residual"] is True
        assert calls[1][1]["use_tail_balance"] is False
        assert calls[2][1]["use_tail_balance"] is True
        assert calls[3][1]["tail_balance_m"] == 64
        assert calls[4][1]["tail_balance_m"] == 128
    finally:
        conv_int8_api._cached_kernel.cache_clear()


def test_int8_api_residual_validation():
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    from perf.convolution import conv_int8_api

    device = torch.device("cuda:0")
    x = torch.zeros((1, 16, 16, 128), dtype=torch.int8, device=device)
    w = torch.zeros((256, 1, 1, 128), dtype=torch.int8, device=device)
    act_scale = torch.ones((1,), dtype=torch.float32, device=device)
    w_scale = torch.ones((256,), dtype=torch.float32, device=device)
    bias = torch.zeros((256,), dtype=torch.float32, device=device)
    out_inv_scale = torch.ones((1,), dtype=torch.float32, device=device)

    with pytest.raises(ValueError, match="dtype"):
        conv_int8_api.conv2d_int8_bias_relu(
            x, w, act_scale, w_scale, bias, residual=torch.zeros((1, 16, 16, 256), dtype=torch.int8, device=device)
        )
    with pytest.raises(ValueError, match="dtype"):
        conv_int8_api.conv2d_int8_bias_relu(
            x,
            w,
            act_scale,
            w_scale,
            bias,
            output_inv_scale=out_inv_scale,
            residual=torch.zeros((1, 16, 16, 256), dtype=torch.float16, device=device),
        )
    with pytest.raises(ValueError, match="contiguous"):
        conv_int8_api.conv2d_int8_bias_relu(
            x,
            w,
            act_scale,
            w_scale,
            bias,
            residual=torch.zeros((1, 16, 16, 256), dtype=torch.float16, device=device).transpose(1, 2),
        )
    with pytest.raises(ValueError, match="shape"):
        conv_int8_api.conv2d_int8_bias_relu(
            x, w, act_scale, w_scale, bias, residual=torch.zeros((1, 16, 16, 128), dtype=torch.float16, device=device)
        )
    with pytest.raises(ValueError, match="same CUDA/HIP device"):
        conv_int8_api.conv2d_int8_bias_relu(x, w, act_scale, w_scale, bias, residual=torch.zeros((1, 16, 16, 256), dtype=torch.float16))
    with pytest.raises(ValueError, match="residual_scale requires INT8 residual"):
        conv_int8_api.conv2d_int8_bias_relu(x, w, act_scale, w_scale, bias, residual_scale=out_inv_scale)
    with pytest.raises(ValueError, match="residual_scale requires INT8 residual"):
        conv_int8_api.conv2d_int8_bias_relu(
            x,
            w,
            act_scale,
            w_scale,
            bias,
            residual=torch.zeros((1, 16, 16, 256), dtype=torch.float16, device=device),
            residual_scale=out_inv_scale,
        )
    residual = torch.zeros((1, 16, 16, 256), dtype=torch.int8, device=device)
    for scale, match in (
        (torch.ones(2, device=device), "residual_scale must be a scalar"),
        (torch.ones(1, dtype=torch.float16, device=device), "residual_scale.*dtype"),
        (torch.ones(1), "same CUDA/HIP device"),
    ):
        with pytest.raises(ValueError, match=match):
            conv_int8_api.conv2d_int8_bias_relu(
                x,
                w,
                act_scale,
                w_scale,
                bias,
                output_inv_scale=out_inv_scale,
                residual=residual,
                residual_scale=scale,
            )


@pytest.mark.parametrize(
    "n,h,w,ic,oc,kh,requantize,use_dsl_store,res_2d",
    [
        (1, 16, 16, 128, 256, 1, False, False, False),
        (1, 16, 16, 128, 256, 1, False, False, True),
        (1, 16, 16, 128, 256, 1, True, False, False),
        (1, 16, 16, 128, 256, 1, True, True, False),
        (1, 9, 17, 128, 192, 3, False, False, False),
        (1, 9, 17, 128, 192, 3, True, False, True),
        (1, 9, 17, 128, 192, 3, True, True, False),
    ],
)
def test_int8_conv_fused_residual(n, h, w, ic, oc, kh, requantize, use_dsl_store, res_2d):
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948")

    from perf.convolution import conv_int8_api

    gen = torch.Generator().manual_seed(2026 + kh + oc + int(requantize) + int(use_dsl_store))
    x_cpu = torch.randint(-8, 8, (n, h, w, ic), generator=gen, dtype=torch.int8)
    w_cpu = torch.randint(-8, 8, (oc, kh, kh, ic), generator=gen, dtype=torch.int8)
    act_scale_cpu = torch.tensor([0.05], dtype=torch.float32)
    w_scale_cpu = torch.linspace(0.01, 0.05, oc, dtype=torch.float32)
    bias_cpu = torch.linspace(-0.5, 0.5, oc, dtype=torch.float32)
    out_inv_scale_cpu = torch.tensor([2.0], dtype=torch.float32) if requantize else None

    pad = kh // 2
    acc = (
        torch.nn.functional.conv2d(
            x_cpu.permute(0, 3, 1, 2).float(),
            w_cpu.permute(0, 3, 1, 2).float(),
            padding=pad,
        )
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    _, oh, ow, _ = acc.shape

    if requantize:
        res_cpu = torch.randint(-16, 16, (n, oh, ow, oc), generator=gen, dtype=torch.int8)
    else:
        res_cpu = (torch.randn((n, oh, ow, oc), generator=gen, dtype=torch.float32) * 0.5).half()

    expected = torch.relu(acc * (act_scale_cpu * w_scale_cpu) + bias_cpu + res_cpu.float())
    if requantize:
        expected = torch.round(torch.clamp(expected * out_inv_scale_cpu, 0.0, 127.0)).to(torch.int8)
    else:
        expected = expected.half()

    res_gpu = res_cpu.view(n * oh * ow, oc).cuda() if res_2d else res_cpu.cuda()
    actual = conv_int8_api.conv2d_int8_bias_relu(
        x_cpu.cuda(),
        w_cpu.cuda(),
        act_scale_cpu.cuda(),
        w_scale_cpu.cuda(),
        bias_cpu.cuda(),
        output_inv_scale=out_inv_scale_cpu.cuda() if requantize else None,
        residual=res_gpu,
        padding=pad,
        num_persistent_blocks=1,
        use_dsl_matrix_store=use_dsl_store,
    )

    assert actual.shape == (n, oh, ow, oc)
    assert actual.dtype == expected.dtype
    if requantize:
        diff = (actual.cpu().int() - expected.int()).abs().max().item()
        assert diff <= 1, f"INT8 requant residual max_diff={diff}"
    else:
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "ic,kh,dual",
    [(512, 1, False), (640, 1, True), (128, 3, False)],
)
def test_int8_s_barrier_rolled_pairs(ic, kh, dual):
    """Exercise the first rendezvous, odd K step and phase carry into a second tile."""
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx946":
        pytest.skip("requires gfx946 hardware or model")
    from perf.convolution.conv_int8 import conv_int8_bias_relu

    gen = torch.Generator().manual_seed(42)
    x = torch.randint(-4, 5, (2, 16, 16, ic), generator=gen, dtype=torch.int8)
    weight = torch.randint(-4, 5, (256, kh, kh, ic), generator=gen, dtype=torch.int8)
    scale = (torch.arange(256) % 5 + 1).float() / 64
    bias = (torch.arange(256) % 7 - 3).float() / 4
    acc = (
        torch.nn.functional.conv2d(
            x.permute(0, 3, 1, 2).float(),
            weight.permute(0, 3, 1, 2).float(),
            padding=kh // 2,
        )
        .permute(0, 2, 3, 1)
        .reshape(-1, 256)
    )
    expected = ((acc * scale + bias) * 2).clamp(0, 127).round().to(torch.int8)
    kernel = conv_int8_bias_relu(
        2,
        16,
        16,
        ic,
        256,
        kernel_size=kh,
        padding=kh // 2,
        num_persistent_blocks=1,
        requantize=True,
        use_s_barrier=True,
        dual_producer=dual,
    )
    actual = kernel(x.cuda(), weight.cuda(), torch.ones(1, device="cuda"), scale.cuda(), bias.cuda(), torch.tensor([2.0], device="cuda"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_int8_s_barrier_consumer_parameter_mapping():
    """Check every OC in both consumer groups, including the second K tile."""
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx946":
        pytest.skip("requires gfx946 hardware or model")
    from perf.convolution.conv_int8 import conv_int8_bias_relu

    # The center tap sums two channel blocks to produce row numbers 1..16.
    # C0 owns rows 1..8, C1 owns rows 9..16. Every (scale, bias) pair is unique.
    x = torch.zeros((1, 16, 16, 256), dtype=torch.int8)
    x[0, :, :, 0] = torch.arange(1, 9, dtype=torch.int8).repeat(2)[:, None]
    x[0, 8:, :, 128] = 8
    weight = torch.zeros((256, 3, 3, 256), dtype=torch.int8)
    weight[:, 1, 1, [0, 128]] = 1
    oc = torch.arange(256)
    scale = (oc // 60 + 1).float()
    bias = (oc % 60).float()
    rows = torch.arange(1, 17).repeat_interleave(16)[:, None]
    expected = (rows * scale + bias).to(torch.int8)  # All results are integers in [1, 123].
    kernel = conv_int8_bias_relu(
        1,
        16,
        16,
        256,
        256,
        kernel_size=3,
        padding=1,
        num_persistent_blocks=1,
        requantize=True,
        use_s_barrier=True,
    )
    one = torch.ones(1, device="cuda")
    actual = kernel(x.cuda(), weight.cuda(), one, scale.cuda(), bias.cuda(), one)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_int8_requant_output_scale_rounding():
    """Pre-scaling the bias and weights changes 2.5 to the next larger float."""
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx946":
        pytest.skip("requires gfx946 hardware or model")
    from perf.convolution.conv_int8 import conv_int8_bias_relu

    x = torch.ones((1, 16, 16, 128), dtype=torch.int8)
    weight = torch.zeros((256, 1, 1, 128), dtype=torch.int8)
    weight[..., 0] = 10
    scale = torch.full((256,), 0.025)
    bias = torch.tensor([1.3125, 0.0, -1.0, 100.0]).repeat(64)
    kernel = conv_int8_bias_relu(1, 16, 16, 128, 256, kernel_size=1, num_persistent_blocks=1, requantize=True)
    actual = kernel(x.cuda(), weight.cuda(), torch.ones(1, device="cuda"), scale.cuda(), bias.cuda(), torch.tensor([1.6], device="cuda"))
    expected = torch.tensor([2, 0, 0, 127], dtype=torch.int8).repeat(256, 64)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_dsl_store", [False, True], ids=["handwritten", "dsl"])
def test_int8_residual_scale_rounding(use_dsl_store):
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in ("gfx946", "gfx948"):
        pytest.skip("requires gfx946/gfx948")

    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu

    data = torch.zeros((1, 16, 16, 128), dtype=torch.int8, device="cuda")
    weight = torch.zeros((256, 1, 1, 128), dtype=torch.int8, device="cuda")
    activation_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    weight_scale = torch.ones(256, dtype=torch.float32, device="cuda")
    bias = torch.tensor([0.25, 0.25, -0.5, 1.0, 100.0, 0.75, 0.0, 0.0], device="cuda").repeat(32)
    residual = torch.tensor([0, 2, 3, -5, 8, -2, 1, -1], dtype=torch.int8, device="cuda").repeat(1, 16, 16, 32)
    output_inv_scale = torch.tensor([2.0], device="cuda")
    for scale, expected_values in (
        (torch.tensor(0.25, device="cuda"), [0, 2, 0, 0, 127, 0, 0, 0]),
        (torch.tensor([0.5], device="cuda"), [0, 2, 2, 0, 127, 0, 1, 0]),
    ):
        result = conv2d_int8_bias_relu(
            data,
            weight,
            activation_scale,
            weight_scale,
            bias,
            output_inv_scale=output_inv_scale,
            residual=residual,
            residual_scale=scale,
            use_dsl_matrix_store=use_dsl_store,
        )
        expected = torch.tensor(expected_values, dtype=torch.int8).repeat(1, 16, 16, 32)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("channels,issued_channels", [(64, 128), (96, 128), (256, 256), (320, 384)])
@pytest.mark.parametrize("tile_units", [1, 4, 8])
@pytest.mark.parametrize("extra_tiles", [1, 2])
def test_int8_benchmark_model_metrics_k_padding(tmp_path, channels, issued_channels, tile_units, extra_tiles):
    from perf.convolution.bench_conv_wasp import _output_tile_distribution, add_model_metrics

    block_m, block_n, block_k, kernel_size = 256, 256, 128, 3
    useful_k = channels * kernel_size**2
    issued_k = issued_channels * kernel_size**2
    issued_mmops = block_m * block_n * issued_k // (16 * 16 * 32 * tile_units)
    stats = tmp_path / "m5out" / "0" / "0" / "stats.txt"
    stats.parent.mkdir(parents=True)
    lines = ["system.gcSimCycles 150000", "gcFrequency 1.5"]
    for die in range(2):
        tiles = tile_units + (die < extra_tiles)
        prefix = f"system.shaders{die}.CUs0."
        lines.extend([f"{prefix}completedWGs 1", f"{prefix}numInstrTypeExecuted::MMOP {tiles * issued_mmops}"])
        for simd in range(4):
            lines.extend([f"{prefix}SIMD{simd}.activeTimeCounter 100", f"{prefix}SIMD{simd}.mmopRunTimeCounter 10"])
    stats.write_text("\n".join(lines) + "\n")
    compute_ops = 2 * 512 * 320 * useful_k
    result = dict(
        grid_size=2,
        dtype="int8",
        gemm_mnk=[512, 320, useful_k],
        compute_ops=compute_ops,
        options=dict(block_M=block_m, block_N=block_n, block_K=block_k, IC=channels, kernel_size=kernel_size),
        mmac_tile_units=tile_units,
        output_tiles_by_cta_distribution=_output_tile_distribution(2, 1, extra_tiles, tile_units),
    )
    add_model_metrics(tmp_path, result)
    assert result["output_tiles_by_cu_distribution"] == result["output_tiles_by_cta_distribution"]
    assert result["tops"] == pytest.approx(compute_ops / 100 / 1e6)


@pytest.mark.parametrize(
    "m,oc,grid,enabled,tail_m,expected",
    [
        (12544, 512, 96, True, 128, 8),
        (12250, 512, 96, True, 128, 0),
        (12544, 512, 96, False, 128, 0),
        (1281, 259, 8, True, 128, 0),
        (1025, 259, 8, True, 128, 3),
        (12544, 512, 96, True, 64, 16),
        (1025, 259, 8, True, 64, 3),
        (2211, 259, 16, True, 64, 9),
        (1024, 320, 6, True, 128, 6),
        (513, 320, 4, True, 128, 3),
        (1792, 320, 12, True, 64, 12),
        (1280, 128, 4, True, 128, 2),
    ],
)
def test_int8_tail_balance_plan(m, oc, grid, enabled, tail_m, expected):
    from perf.convolution.conv_int8 import _int8_tail_balance_count

    assert _int8_tail_balance_count(m, oc, 256, 256, grid, enabled, True, False, tail_m=tail_m) == expected
    assert _int8_tail_balance_count(m, oc, 256, 256, grid, enabled, False, False) == 0
    assert _int8_tail_balance_count(m, oc, 256, 256, grid, enabled, True, True) == 0


@pytest.mark.parametrize("grid,tail_n_blocks", [(4, 3), (8, 3), (12, 3), (12, 4), (96, 4), (96, 2)])
def test_int8_grouped_tail_id_permutation(grid, tail_n_blocks):
    from perf.convolution.conv_int8 import _int8_grouped_tail_id

    mapped = [_int8_grouped_tail_id(cta, tail_n_blocks, grid) for cta in range(grid)]
    assert sorted(mapped) == list(range(grid))
    group_size = 2 * tail_n_blocks
    grouped_extent = grid // group_size * group_size
    assert mapped[grouped_extent:] == list(range(grouped_extent, grid))
    for cta, tile in enumerate(mapped[:grouped_extent]):
        assert tile // tail_n_blocks % 2 == cta % 2


@pytest.mark.parametrize(
    "oc,grid,main_requested,tail_requested,main_grouped,expected",
    [
        (256, 96, True, None, False, [0, 2, 1, 3, 4, 6, 5, 7]),
        (256, 96, True, True, False, [0, 2, 1, 3, 4, 6, 5, 7]),
        (320, 6, True, None, False, [0, 3, 1, 4, 2, 5]),
        (320, 6, True, False, False, [0, 1, 2, 3, 4, 5]),
        (320, 8, False, True, False, [0, 3, 1, 4, 2, 5, 6, 7]),
        (320, 4, True, True, True, [0, 1, 2, 3]),
        (512, 96, True, None, True, [0, 4, 1, 5, 2, 6, 3, 7]),
        (512, 96, True, False, True, [0, 1, 2, 3, 4, 5, 6, 7]),
        (512, 96, False, None, False, [0, 1, 2, 3, 4, 5, 6, 7]),
        (128, 8, True, True, False, [0, 1, 2, 3, 4, 5, 6, 7]),
    ],
)
def test_int8_tail_die_grouping_policy(oc, grid, main_requested, tail_requested, main_grouped, expected):
    from perf.convolution.conv_int8 import _int8_die_grouping, _int8_grouped_tail_id

    n_blocks, tail_n_blocks = (oc + 255) // 256, (oc + 127) // 128
    group_main, group_tail = _int8_die_grouping(main_requested, tail_requested, n_blocks, tail_n_blocks, grid)
    assert group_main is main_grouped
    mapped = [_int8_grouped_tail_id(cta, tail_n_blocks, grid) if group_tail else cta for cta in range(grid)]
    assert mapped[: len(expected)] == expected
    assert sorted(mapped) == list(range(grid))


@pytest.mark.parametrize(
    "m,oc,grid,steps,requantize,tail_n,expected_count,expected_eff_n",
    [
        # rem=32 (16x8=96+32): 4x (128x128) needs 128 > 96, auto 2x (128x256) needs 64 <= 96
        (4096, 2048, 96, 4, False, None, 0, 128),  # shallow-K FP16 gated off
        (4096, 2048, 96, 8, False, None, 64, 256),  # deep-K FP16 auto-enabled
        (4096, 2048, 96, 9, False, None, 64, 256),  # 3x3 IC=128 FP16 auto-enabled
        (4096, 2048, 96, 9, True, None, 0, 128),  # 3x3 IC=128 INT8 gated off (break-even)
        (4096, 2048, 96, 12, True, None, 64, 256),  # steps=12 INT8 auto-enabled
        (4096, 2048, 96, 18, True, None, 64, 256),  # 3x3 IC=256 INT8 auto-enabled
        (4096, 2048, 96, 4, False, 256, 64, 256),  # explicit tail_n=256 overrides K-gate
        (4096, 2048, 96, 9, False, 128, 0, 128),  # explicit tail_n=128 disables 2x fallback
        # rem=34 (26x5=96+34, 2-rect irregular): 2x needs 68 <= 96
        (6656, 1280, 96, 9, False, None, 68, 256),
        # rem=44 (28x5=96+44, 2-rect irregular): 2x needs 88 <= 96
        (7168, 1280, 96, 9, False, None, 88, 256),
        # rem=49 (29x5=96+49): even 2x needs 98 > 96 -> falls back cleanly to 0
        (7424, 1280, 96, 9, False, None, 0, 128),
        # rem=9 (21x5=96+9): 4x (128x128) needs 36 <= 96 -> still prefers 4x even on shallow K
        (5376, 1280, 96, 4, False, None, 36, 128),
    ],
)
def test_int8_p1a_tail_n256_auto_gate(m, oc, grid, steps, requantize, tail_n, expected_count, expected_eff_n):
    from perf.convolution.conv_int8 import _resolve_int8_tail_plan, _select_int8_dual_die_layout

    m_blocks, n_blocks = (m + 255) // 256, (oc + 255) // 256
    full_waves = (m_blocks * n_blocks) // grid
    kind, group = _select_int8_dual_die_layout(
        m_blocks,
        n_blocks,
        256,
        256,
        grid,
        dual_die=True,
        full_waves=full_waves,
        m=m,
        oc=oc,
        use_tail_balance=True,
        tail_m=128,
        tail_n=tail_n,
        steps=steps,
        requantize=requantize,
    )
    rects, count, eff_n = _resolve_int8_tail_plan(
        m,
        oc,
        256,
        256,
        grid,
        True,
        True,
        False,
        tail_m=128,
        tail_n=tail_n,
        layout_kind=kind,
        group_size=group,
        allow_irregular=True,
        steps=steps,
        requantize=requantize,
    )
    assert count == expected_count
    assert eff_n == expected_eff_n
    if count:
        assert len(rects) <= 3
        assert sum(r[5] for r in rects) == count


@pytest.mark.parametrize(
    "shape,ks,grid,requantize,overrides,exp_mode,exp_tb,exp_m,exp_n,exp_grid,exp_tiles",
    [
        # 1) Exact wave multiple (12x8=96): TO-only with adaptive layout
        ((12, 16, 16, 256, 2048), 1, 96, False, {}, "TO-only", False, 128, None, 96, 0),
        # 2) Two-Level small rem=4 (20x5=96+4): picks 64x128 (8x -> 32 tiles)
        ((32, 16, 10, 128, 1280), 3, 96, False, {}, "Two-Level", True, 64, 128, 96, 32),
        # 3) Two-Level small rem=9 (21x5=96+9) pure INT8: picks 64x128 (8x -> 72 tiles)
        ((21, 16, 16, 128, 1280), 3, 96, True, {}, "Two-Level", True, 64, 128, 96, 72),
        # 4) Two-Level medium rem=16 (28x4=96+16): 64x128 needs 128 > 96 -> picks 128x128 (4x -> 64 tiles)
        ((28, 16, 16, 128, 1024), 3, 96, False, {}, "Two-Level", True, 128, 128, 96, 64),
        # 5) Two-Level rem=32 deep K (steps=9 FP16): picks 128x256 (2x -> 64 tiles)
        ((16, 16, 16, 128, 2048), 3, 96, False, {}, "Two-Level", True, 128, 256, 96, 64),
        # 6) Two-Level rem=32 shallow K (steps=4 FP16): gated off -> TO-only
        ((16, 16, 16, 512, 2048), 1, 96, False, {}, "TO-only", False, 128, None, 96, 0),
        # 7) Two-Level rem=32 INT8 steps=9 (<12): gated off -> TO-only
        ((16, 16, 16, 128, 2048), 3, 96, True, {}, "TO-only", False, 128, None, 96, 0),
        # 8) Two-Level rem=32 INT8 steps=18 (>=12): picks 128x256 (2x -> 64 tiles)
        ((16, 16, 16, 256, 2048), 3, 96, True, {}, "Two-Level", True, 128, 256, 96, 64),
        # 9) Two-Level rem=52 (> grid/2): no split fits -> TO-only
        ((37, 16, 16, 256, 1024), 3, 96, False, {}, "TO-only", False, 128, None, 96, 0),
        # 10) LO-only tiny batch (4x2=8 < 96): expands 8 -> 64 CTAs (64x128)
        ((4, 16, 16, 128, 512), 3, 96, False, {}, "LO-only", True, 64, 128, 64, 64),
        # 11) LO-only medium batch (8x2=16 < 96): 8x=128 > 96 -> picks 4x (128x128 -> 64 CTAs)
        ((8, 16, 16, 128, 512), 3, 96, True, {}, "LO-only", True, 128, 128, 64, 64),
        # 12) LO-only larger batch (8x4=32 < 96) deep K: picks 2x (128x256 -> 64 CTAs)
        ((8, 16, 16, 128, 1024), 3, 96, False, {}, "LO-only", True, 128, 256, 64, 64),
        # 13) LO-only partial M/OC (M=130, OC=120 -> 1 coarse block): 64x128 gives 3 fine blocks > 1
        ((1, 10, 13, 128, 120), 3, 96, True, {}, "LO-only", True, 64, 128, 3, 3),
        # 14) LO-only single tiny pixel (M=32, OC=64 -> 1 coarse block, 1 fine block): no expansion -> TO-only
        ((1, 4, 8, 128, 64), 3, 96, True, {}, "TO-only", False, 128, None, 1, 0),
        # 15) Explicit override use_tail_balance=False disables tail splitting even in auto_schedule
        ((32, 16, 10, 128, 1280), 3, 96, False, {"use_tail_balance": False}, "TO-only", False, 128, None, 96, 0),
        # 16) Explicit override tail_balance_m=128 overrides 64x128 preference
        ((32, 16, 10, 128, 1280), 3, 96, False, {"tail_balance_m": 128}, "Two-Level", True, 128, 128, 96, 16),
    ],
)
def test_int8_p2_auto_schedule(shape, ks, grid, requantize, overrides, exp_mode, exp_tb, exp_m, exp_n, exp_grid, exp_tiles):
    from perf.convolution.conv_int8 import select_int8_auto_schedule

    plan = select_int8_auto_schedule(
        *shape,
        kernel_size=ks,
        padding=ks // 2,
        num_persistent_blocks=grid,
        requantize=requantize,
        **overrides,
    )
    assert plan["mode"] == exp_mode
    assert plan["use_tail_balance"] is exp_tb
    assert plan["tail_balance_m"] == exp_m
    assert plan["tail_balance_n"] == exp_n
    assert plan["grid_size"] == exp_grid
    assert plan["tail_tiles"] == exp_tiles


@pytest.mark.parametrize(
    "ic,kh,oc,requantize,tail_m,has_residual",
    [
        (128, 1, 512, True, 128, True),
        (64, 3, 259, False, 128, True),
        (64, 3, 259, True, 128, True),
        (128, 1, 512, True, 64, True),
        (64, 3, 259, True, 64, True),
        (128, 1, 512, True, 128, False),
        (128, 1, 512, True, 64, False),
        (64, 3, 259, True, 64, False),
        (128, 1, 512, False, 64, True),
        (64, 3, 259, False, 64, True),
        (128, 1, 512, False, 64, False),
        (64, 3, 259, False, 64, False),
    ],
)
@pytest.mark.parametrize("block_k", [64, 128], ids=["bk64", "bk128"])
def test_int8_residual_tail_balance(ic, kh, oc, requantize, tail_m, has_residual, block_k):
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch != "gfx946":
        pytest.skip("requires gfx946")

    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu

    generator = torch.Generator().manual_seed(31)
    height, width, grid = (33, 67, 16) if tail_m == 64 else (25, 41, 8)
    data = torch.randint(-2, 3, (1, height, width, ic), generator=generator, dtype=torch.int8)
    weight = torch.randint(-2, 3, (oc, kh, kh, ic), generator=generator, dtype=torch.int8)
    act_scale = torch.tensor([0.25])
    weight_scale = torch.full((oc,), 0.25)
    bias = (torch.arange(oc) % 7 - 3).float() * 0.25
    residual = torch.randint(-4, 5, (1, height, width, oc), generator=generator, dtype=torch.int8) if has_residual else None
    residual_scale = torch.tensor(0.25, device="cuda") if has_residual and requantize else None
    if residual is not None and not requantize:
        residual = residual.half() * 0.25
    expected = torch.nn.functional.conv2d(
        data.permute(0, 3, 1, 2).float(),
        weight.permute(0, 3, 1, 2).float(),
        padding=kh // 2,
    ).permute(0, 2, 3, 1)
    expected = expected * (act_scale * weight_scale) + bias
    if residual is not None:
        expected += residual.float() * (0.25 if requantize else 1.0)
    expected = torch.relu(expected)
    expected = (expected * 2).clamp(0, 127).round().to(torch.int8) if requantize else expected.half()
    actual = conv2d_int8_bias_relu(
        data.cuda(),
        weight.cuda(),
        act_scale.cuda(),
        weight_scale.cuda(),
        bias.cuda(),
        residual=residual.cuda() if residual is not None else None,
        residual_scale=residual_scale,
        output_inv_scale=torch.tensor([2.0], device="cuda") if requantize else None,
        padding=kh // 2,
        block_K=block_k,
        num_persistent_blocks=grid,
        use_tail_balance=True,
        tail_balance_m=tail_m,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,grid,tail_m,channels,block_k",
    [(1024, 6, 128, 128, 128), (513, 4, 128, 128, 128), (1025, 8, 128, 96, 128), (1792, 12, 64, 128, 64)],
)
def test_int8_compact_tail_balance(rows, grid, tail_m, channels, block_k):
    if not torch.cuda.is_available():
        pytest.skip("requires HCU hardware or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch != "gfx946":
        pytest.skip("requires gfx946")

    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu

    oc = 320
    generator = torch.Generator().manual_seed(32)
    data = torch.randint(-3, 4, (1, 1, rows, channels), generator=generator, dtype=torch.int8)
    weights = torch.randint(-3, 4, (oc, 1, 1, channels), generator=generator, dtype=torch.int8)
    residual = torch.randint(-9, 10, (1, 1, rows, oc), generator=generator, dtype=torch.int8)
    activation_scale = torch.tensor([0.25])
    weight_scale = torch.full((oc,), 0.25)
    bias = (torch.arange(oc) % 7 - 3).float() * 0.25
    output_inv_scale = torch.tensor([2.0])
    residual_scale = torch.tensor([0.25])
    expected = (data.float() @ weights.reshape(oc, channels).float().T) * 0.0625 + bias + residual.float() * 0.25
    expected = (expected.relu() * 2).round().clamp(0, 127).to(torch.int8)
    actual = conv2d_int8_bias_relu(
        data.cuda(),
        weights.cuda(),
        activation_scale.cuda(),
        weight_scale.cuda(),
        bias.cuda(),
        output_inv_scale=output_inv_scale.cuda(),
        residual=residual.cuda(),
        residual_scale=residual_scale.cuda(),
        num_persistent_blocks=grid,
        block_K=block_k,
        use_tail_balance=True,
        tail_balance_m=tail_m,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
