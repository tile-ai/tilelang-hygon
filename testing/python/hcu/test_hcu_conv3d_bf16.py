import pytest
import torch
import torch.nn.functional as F

from perf.convolution import conv3d_bf16_api
from perf.convolution.conv3d_bf16 import _plan_tail_balance
from perf.convolution.conv3d_bf16_api import conv3d_bf16, is_zerocopy_patchembed, select_bf16_auto_schedule
from perf.convolution.conv_wasp_api import _resolve_hcu_device


PATCH = (2, 16, 16)


def _require_supported_hcu():
    try:
        _resolve_hcu_device(None)
    except (RuntimeError, ValueError):
        pytest.skip("requires supported HCU device")


@pytest.mark.parametrize(
    "shape,stride,padding,dilation,expected",
    [
        (PATCH, PATCH, (0, 0, 0), (1, 1, 1), True),
        ((4, 16, 16), PATCH, (0, 0, 0), (1, 1, 1), False),
        (PATCH, (1, 1, 1), (0, 0, 0), (1, 1, 1), False),
        (PATCH, PATCH, (1, 0, 0), (1, 1, 1), False),
        (PATCH, PATCH, (0, 0, 0), (1, 2, 1), False),
    ],
)
def test_patch_embed_geometry(shape, stride, padding, dilation, expected):
    assert is_zerocopy_patchembed(*shape, PATCH, stride, padding, dilation) is expected


@pytest.mark.parametrize("rows,expected_tail", [(784, 72), (12544, None)])
def test_patch_embed_schedule_tail(rows, expected_tail):
    schedule = select_bf16_auto_schedule(rows, 1152, 1536, 96)
    assert schedule == dict(
        block_M=256,
        block_N=128,
        block_K=64,
        num_stages=2,
        use_tail_balance=True,
        group_oc_tiles_on_die=True,
        use_s_barrier=True,
    )
    tiles = ((rows + schedule["block_M"] - 1) // schedule["block_M"]) * 9
    tail = _plan_tail_balance(tiles, 96, 256, 128, True, 2)
    if expected_tail is None:
        assert tail is None
    else:
        assert tail["lo_only"] and tail["n2_tiles"] == expected_tail


@pytest.mark.parametrize("rows", [256, 784, 3136, 4096, 12544])
@pytest.mark.parametrize("cus", [48, 96])
def test_patch_embed_schedule(rows, cus):
    schedule = select_bf16_auto_schedule(rows, 1152, 1536, cus)
    assert schedule["use_s_barrier"] and schedule["num_stages"] == 2
    assert schedule["use_tail_balance"]
    assert schedule["group_oc_tiles_on_die"] == (cus == 96 and rows != 256)


@pytest.mark.parametrize(
    "options",
    [
        dict(stride=0),
        dict(padding=-1),
        dict(dilation=(1, 0, 1)),
        dict(stride=(1, 2)),
        dict(num_persistent_blocks=0),
        dict(split_k=2),
        dict(stride=PATCH, split_k=2),
        dict(bias=torch.empty(7, dtype=torch.bfloat16)),
        dict(bias=torch.empty(16, dtype=torch.bfloat16)[::2]),
        dict(bias=torch.empty(8, dtype=torch.bfloat16, device="meta")),
    ],
)
def test_invalid_conv3d_inputs(options):
    with pytest.raises(ValueError):
        conv3d_bf16(
            torch.empty(1, 3, *PATCH, dtype=torch.bfloat16),
            torch.empty(8, 3, *PATCH, dtype=torch.bfloat16),
            **options,
        )


@pytest.mark.parametrize("has_bias", [False, True])
def test_patch_embed_uses_input_views(monkeypatch, has_bias):
    generator = torch.Generator().manual_seed(42)
    data = torch.randn(4, 3, *PATCH, generator=generator).bfloat16()
    weight = torch.randn(8, 3, *PATCH, generator=generator).bfloat16()
    bias = torch.randn(8, generator=generator).bfloat16() if has_bias else None

    def fake_compile(device_index, rows, channels, reduction, **options):
        assert device_index is None
        assert (rows, channels, reduction) == (4, 8, 1536)
        assert options["has_bias"] == has_bias

        def run(matrix, filters, offsets):
            assert matrix.data_ptr() == data.data_ptr()
            assert filters.data_ptr() == weight.data_ptr()
            result = matrix.float() @ filters.float().T
            return result + offsets.float() if has_bias else result

        return run

    monkeypatch.setattr(conv3d_bf16_api, "_cached_wasp_kernel", fake_compile)
    actual = conv3d_bf16(data, weight, bias, stride=PATCH, num_persistent_blocks=96)
    expected = F.conv3d(data.float(), weight.float(), bias.float() if has_bias else None, stride=PATCH)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "rows,shape,filters,stride,padding,dilation,has_bias,options",
    [
        (256, PATCH, (128, 3, *PATCH), PATCH, 0, 1, True, dict(auto_schedule=False, block_M=128, use_tail_balance=False)),
        (2, (4, 8, 8), (32, 3, 3, 3, 3), 1, 1, 1, True, {}),
        (2, (5, 9, 9), (32, 3, 2, 3, 3), 2, (0, 1, 1), (1, 2, 2), False, {}),
    ],
    ids=["patch-embed", "padding", "stride-dilation"],
)
def test_conv3d_bf16(rows, shape, filters, stride, padding, dilation, has_bias, options):
    _assert_conv3d_bf16(rows, shape, filters, stride, padding, dilation, has_bias, options)


def _assert_conv3d_bf16(rows, shape, filters, stride, padding, dilation, has_bias, options):
    _require_supported_hcu()

    generator = torch.Generator().manual_seed(42)
    data = (torch.randn(rows, 3, *shape, generator=generator) * 0.25).bfloat16()
    weight = (torch.randn(filters, generator=generator) * 0.25).bfloat16()
    bias = (torch.randn(filters[0], generator=generator) * 0.25).bfloat16() if has_bias else None
    kwargs = dict(stride=stride, padding=padding, dilation=dilation)
    reference = F.conv3d(data.float(), weight.float(), bias.float() if has_bias else None, **kwargs)
    actual = conv3d_bf16(
        data.cuda(),
        weight.cuda(),
        bias.cuda() if has_bias else None,
        **kwargs,
        **options,
    ).cpu()
    assert actual.dtype == torch.bfloat16
    assert actual.shape == reference.shape
    torch.testing.assert_close(actual.float(), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "rows,patch,options",
    [
        pytest.param(81, (2, 2, 4), dict(block_M=64, num_persistent_blocks=1), id="single-step"),
        pytest.param(257, (2, 4, 4), dict(block_M=128, num_persistent_blocks=2), id="single-pair"),
        pytest.param(257, (2, 4, 8), dict(block_M=128, num_persistent_blocks=2), id="odd-steps"),
        pytest.param(257, (2, 4, 6), dict(block_M=128, num_persistent_blocks=2), id="partial-k"),
        pytest.param(257, PATCH, dict(block_M=256, num_persistent_blocks=8), id="tail-lo-only"),
        pytest.param(257, (2, 8, 8), dict(block_M=256, num_persistent_blocks=1), id="persistent-even"),
        pytest.param(1025, (2, 4, 8), dict(block_M=256, num_persistent_blocks=4, use_tail_balance=False), id="unequal-rounds"),
        pytest.param(1025, (2, 4, 8), dict(block_M=256, num_persistent_blocks=4), id="tail-64"),
        pytest.param(1409, (2, 4, 8), dict(block_M=256, num_persistent_blocks=4), id="tail-128"),
    ],
)
def test_patch_embed_cta_barrier(rows, patch, options):
    _assert_conv3d_bf16(
        rows,
        patch,
        (128, 3, *patch),
        patch,
        0,
        1,
        True,
        dict(auto_schedule=False, use_s_barrier=True, **options),
    )
