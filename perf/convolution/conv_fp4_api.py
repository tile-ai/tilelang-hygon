"""Cached PyTorch interface for prepacked FP4, INT4 and UINT4 NHWC convolution."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from perf.convolution.conv_fp4 import compile_packed4_kernel
from perf.convolution.conv_wasp import _conv_geometry
from perf.convolution.conv_wasp_api import _resolve_hcu_device

_DUAL_WASP_TILES = {2: (32, 32), 8: (64, 128)}


def _filter_block_n(consumer_waves, tile_size):
    if consumer_waves == 8:
        return 256 if tile_size == 256 else _DUAL_WASP_TILES[8][1]
    return 32


@dataclass(frozen=True)
class Packed4Geometry:
    """Logical output, physical TLS descriptor and explicit (left, right, top, bottom) zeros."""

    output_h: int
    output_w: int
    tls_height: int
    tls_width: int
    tls_padding: int
    input_pad: tuple[int, int, int, int]

    def pad_input(self, packed_input: torch.Tensor, extra_bytes: int = 0) -> torch.Tensor:
        """Prepare logical packed NHWC bytes, without a copy if no padding is needed."""
        if extra_bytes or any(self.input_pad):
            return torch.nn.functional.pad(packed_input, (0, extra_bytes, *self.input_pad))
        return packed_input


def get_conv_fp4_geometry(
    height: int, width: int, *, kernel_size: int = 3, stride: int = 1, dilation: int = 1, padding: int | None = None,
) -> Packed4Geometry:
    """Plan once per logical input: limit TLS origin carry and align each request's stride wrap."""
    if type(height) is not int or type(width) is not int:
        raise TypeError("packed 4-bit convolution requires static integer dimensions")
    if min(height, width) <= 0:
        raise ValueError("FP4 convolution dimensions must be positive and fit the TLS descriptor")
    padding, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    radius = dilation * (kernel_size - 1) // 2
    tls_padding = min(padding, radius, kernel_size - 1)
    border = padding - tls_padding
    bottom = border + (-height) % stride
    right = border + (-width) % stride
    tls_height, tls_width = height + border + bottom, width + border + right
    if max(tls_height, tls_width, output_h, output_w) > 65535:
        raise ValueError("FP4 convolution dimensions must be positive and fit the TLS descriptor")
    return Packed4Geometry(output_h, output_w, tls_height, tls_width, tls_padding, (border, right, border, bottom))


@lru_cache(maxsize=128)
def _cached_kernel(device_index, arch, kernel_args, **options):
    with torch.cuda.device(device_index):
        return compile_packed4_kernel(arch, kernel_args, **options)


def get_conv_fp4_kernel(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_size: int = 3,
    packed_int4_signed: bool | None = None,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    use_matrix_load_filter: bool = True,
    use_wasp: bool = False,
    wasp_consumer_waves: int = 1,
    wasp_tile_size: int | None = None,
    num_persistent_blocks: int | None = None,
    output_dtype: str = "float32",
    output_scale_e8m0: int = 127,
    device: torch.device | str | int | None = None,
):
    """Return a device-specific kernel for physical IC and logical OC (in elements).

    Pass logical H/W here. Prepare the raw input with get_conv_fp4_geometry
    for the same arguments and plan.pad_input(input.view(torch.int8)); the
    PyTorch wrapper does this automatically. Raw IC counts physical channels
    in groups of four. Raw MLS requires complete K/N tiles and flattened
    weights; select TLS and pass 4D weights for channel tails. For packed
    output, the raw result has whole physical tiles; the wrapper trims it.
    Only the 256x256 schedule supports a persistent grid.
    Its default limit is the device CU count; 1c/2c schedules keep the grid unset.
    For FP4 output ("fp4" or "float4_e2m1fn", 8-consumer WASP only),
    output_scale_e8m0 is a static exponent in [0, 255]. The epilogue divides
    by 2**(exponent - 127), rounds to nearest even and saturates to [-6, 6].
    The scale is ignored for FP32 output. Integer inputs return INT32 only.
    """
    geometry = get_conv_fp4_geometry(H, W, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=padding)
    return _kernel_for_geometry(
        N, IC, OC, kernel_size, stride, dilation, geometry, packed_int4_signed=packed_int4_signed,
        use_matrix_load_filter=use_matrix_load_filter, use_wasp=use_wasp, wasp_consumer_waves=wasp_consumer_waves,
        wasp_tile_size=wasp_tile_size, num_persistent_blocks=num_persistent_blocks, output_dtype=output_dtype,
        output_scale_e8m0=output_scale_e8m0, device=device,
    )


def _kernel_for_geometry(
    batch, ic, oc, kernel_size, stride, dilation, geometry, *, packed_int4_signed=None, use_matrix_load_filter=True,
    use_wasp=False, wasp_consumer_waves=1, wasp_tile_size=None, num_persistent_blocks=None, output_dtype="float32",
    output_scale_e8m0=127, device=None,
):
    if any(type(extent) is not int for extent in (batch, ic, oc)):
        raise TypeError("packed 4-bit convolution requires static integer dimensions")
    if packed_int4_signed is not None and type(packed_int4_signed) is not bool:
        raise TypeError("packed_int4_signed must be a bool or None")
    if type(use_matrix_load_filter) is not bool:
        raise TypeError("use_matrix_load_filter must be a bool")
    if type(use_wasp) is not bool:
        raise TypeError("use_wasp must be a bool")
    if type(wasp_consumer_waves) is not int:
        raise TypeError("wasp_consumer_waves must be an int")
    if wasp_consumer_waves != 1 and wasp_consumer_waves not in _DUAL_WASP_TILES:
        raise ValueError("wasp_consumer_waves must be 1, 2, or 8")
    if wasp_consumer_waves != 1 and not use_wasp:
        raise ValueError(f"wasp_consumer_waves={wasp_consumer_waves} requires use_wasp=True")
    if wasp_tile_size is not None:
        if type(wasp_tile_size) is not int:
            raise TypeError("wasp_tile_size must be an int or None")
        if wasp_tile_size not in (128, 256) or wasp_consumer_waves != 8:
            raise ValueError("wasp_tile_size must be 128 or 256 and requires wasp_consumer_waves=8")
    if output_dtype not in ("float32", "fp4", "float4_e2m1fn"):
        raise ValueError("output_dtype must be 'float32', 'fp4', or 'float4_e2m1fn'")
    output_fp4 = output_dtype in ("fp4", "float4_e2m1fn")
    if output_fp4:
        if packed_int4_signed is not None:
            raise ValueError("FP4 output is only supported for conv2d_fp4")
        if type(output_scale_e8m0) is not int or not (0 <= output_scale_e8m0 <= 255):
            raise ValueError("output_scale_e8m0 must be an int in [0, 255]")
        if not use_wasp or wasp_consumer_waves != 8:
            raise ValueError("FP4 output requires use_wasp=True and wasp_consumer_waves=8")
    if num_persistent_blocks is not None:
        if type(num_persistent_blocks) is not int:
            raise TypeError("num_persistent_blocks must be an int or None")
        if num_persistent_blocks <= 0:
            raise ValueError("num_persistent_blocks must be positive")
        if wasp_tile_size != 256:
            raise ValueError("num_persistent_blocks requires wasp_tile_size=256")
    tile_shape = _DUAL_WASP_TILES.get(wasp_consumer_waves) if wasp_tile_size is None else (wasp_tile_size // 2, wasp_tile_size)
    if min(batch, ic, oc) <= 0 or max(batch, ic // 4, oc) > 65535:
        raise ValueError("FP4 convolution dimensions must be positive and fit the TLS descriptor")
    pixels = batch * geometry.output_h * geometry.output_w
    if pixels > 2**31 - 1 or ic % 4:
        raise ValueError("raw packed convolution requires IC divisible by 4 and N*OH*OW < 2**31")
    block_n = _filter_block_n(wasp_consumer_waves, wasp_tile_size)
    if use_matrix_load_filter and (ic % 128 or oc % block_n):
        raise ValueError(f"raw MLS weights require IC divisible by 128 and OC divisible by {block_n}")
    if packed_int4_signed is not None:
        max_magnitude = 8 if packed_int4_signed else 15
        if kernel_size**2 * ic * max_magnitude**2 > 2**31 - 1:
            raise ValueError("the packed integer reduction can overflow an INT32 accumulator")
    device_index, props, arch = _resolve_hcu_device(device)
    use_wdra = wasp_tile_size == 256
    if use_wdra and num_persistent_blocks is None:
        num_persistent_blocks = props.multi_processor_count
    return _cached_kernel(
        device_index,
        arch,
        (batch, geometry.tls_height, geometry.tls_width, ic, oc, kernel_size, stride, dilation, geometry.tls_padding, use_matrix_load_filter),
        use_wasp=use_wasp,
        tile_shape=tile_shape,
        consumer_waves=wasp_consumer_waves,
        use_wdra=use_wdra,
        grid=num_persistent_blocks,
        signed=packed_int4_signed,
        output_fp4=output_fp4,
        scale=output_scale_e8m0 if output_fp4 else 127,
    )


def conv2d_fp4(
    input: torch.Tensor,
    weight: torch.Tensor,
    *,
    input_channels: int | None = None,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    use_matrix_load_filter: bool = True,
    use_wasp: bool = False,
    wasp_consumer_waves: int = 1,
    wasp_tile_size: int | None = None,
    num_persistent_blocks: int | None = None,
    output_dtype: str = "float32",
    output_scale_e8m0: int = 127,
) -> torch.Tensor:
    """Convolve prepacked E2M1 bytes; output defaults to FP32, unscaled.

    Input and weight are contiguous int8/uint8 tensors on the same gfx946/gfx948
    device, with shapes [N, H, W, ceil(IC/2)] and [OC, KH, KW, ceil(IC/2)]. The even
    channel occupies the low nibble. Pass input_channels for odd IC; unused high
    nibbles are ignored. Without it, both nibbles of every byte are channels.
    The wrapper handles partial input/output channels and output pixel tiles.
    Square 1x1/3x3/5x5/7x7 filters accept padding in [0, 3] (default: kernel_size // 2).
    Excess TLS padding is applied to all four sides of the packed input; odd
    stride-2 extents are aligned at the bottom/right in the same operation.
    Neither changes logical output shape or sampling coordinates.
    For packed FP4 output, select output_dtype="fp4" and supply a static E8M0 scale.
    The returned int8 storage has ceil(OC/2) bytes per pixel (unused high nibble zero).
    Set use_wasp=True to select the nonpersistent one-producer/one-consumer ping/pong kernel.
    With use_wasp=True, wasp_consumer_waves=2 uses one producer wave and
    two one-wave groups, with a 64x32 output tile. wasp_consumer_waves=8 uses
    four producer waves and two four-wave groups, with a 128x128 output tile
    by default. For this variant, wasp_tile_size=256 selects a 256x256 tile.
    With that tile, num_persistent_blocks caps the grid and lets each CTA
    process multiple output tiles. The default grid is one CTA per CU, capped by tile count.
    Both share one filter tile between groups.
    Prefer MLS weights when aligned; otherwise use TLS. False forces TLS.
    """
    return _conv2d_packed4(
        input,
        weight,
        input_channels=input_channels,
        stride=stride,
        dilation=dilation,
        padding=padding,
        use_matrix_load_filter=use_matrix_load_filter,
        use_wasp=use_wasp,
        wasp_consumer_waves=wasp_consumer_waves,
        wasp_tile_size=wasp_tile_size,
        num_persistent_blocks=num_persistent_blocks,
        output_dtype=output_dtype,
        output_scale_e8m0=output_scale_e8m0,
    )


def conv2d_int4(input: torch.Tensor, weight: torch.Tensor, *, signed: bool = True, **options) -> torch.Tensor:
    """Return I32 NHWC convolution from prepacked INT4 or UINT4 bytes.

    The even channel is in the low nibble. With signed=True both operands
    use two's complement; signed=False selects UINT4 for both. No scaling,
    zero-point correction or type conversion is performed. For odd IC pass
    input_channels; geometry, tail handling and WASP options match conv2d_fp4.
    """
    if type(signed) is not bool:
        raise TypeError("signed must be a bool")
    return _conv2d_packed4(input, weight, packed_int4_signed=signed, **options)


def _conv2d_packed4(input, weight, *, input_channels=None, stride=1, dilation=1, padding=None, use_matrix_load_filter=True, **options):
    for name, tensor in (("input", input), ("weight", weight)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 4 or tensor.dtype not in (torch.int8, torch.uint8) or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous four-dimensional int8/uint8 tensor of packed FP4 bytes")
    batch, height, width, packed_ic = input.shape
    oc, kernel_h, kernel_w, weight_ic = weight.shape
    if packed_ic != weight_ic:
        raise ValueError("input and weight must have matching packed IC")
    if input_channels is None:
        input_channels = packed_ic * 2
    if type(input_channels) is not int or input_channels <= 0 or (input_channels + 1) // 2 != packed_ic:
        raise ValueError("input_channels must be positive and match the packed byte extent")
    if kernel_h != kernel_w:
        raise ValueError("TLS requires a square filter")
    geometry = get_conv_fp4_geometry(height, width, kernel_size=kernel_h, stride=stride, dilation=dilation, padding=padding)
    if input.device != weight.device:
        raise ValueError("input and weight must be on the same HIP device")
    if type(use_matrix_load_filter) is not bool:
        raise TypeError("use_matrix_load_filter must be a bool")
    extra_bytes = packed_ic % 2
    physical_ic = (packed_ic + extra_bytes) * 2
    block_n = _filter_block_n(options.get("wasp_consumer_waves", 1), options.get("wasp_tile_size"))
    use_mls = use_matrix_load_filter and physical_ic % 128 == 0 and oc % block_n == 0
    kernel = _kernel_for_geometry(
        batch, physical_ic, oc, kernel_h, stride, dilation, geometry,
        use_matrix_load_filter=use_mls, device=input.device, **options,
    )
    with torch.cuda.device(input.device):
        packed_input = geometry.pad_input(input.view(torch.int8), extra_bytes)
        packed_weight = weight.view(torch.int8)
        if extra_bytes:
            packed_weight = torch.nn.functional.pad(packed_weight, (0, extra_bytes))
        if input_channels % 2:
            if not extra_bytes:
                packed_weight = packed_weight.clone()
            packed_weight[..., packed_ic - 1].bitwise_and_(15)
        if use_mls:
            packed_weight = packed_weight.view(oc, -1)
        out = kernel(packed_input, packed_weight)
        output_packed = options.get("output_dtype") in ("fp4", "float4_e2m1fn")
        if output_packed:
            out = out[:batch * geometry.output_h * geometry.output_w, :(oc + 1) // 2].contiguous()
            if oc % 2:
                out[..., -1].bitwise_and_(15)
        return out.view(batch, geometry.output_h, geometry.output_w, out.shape[-1])
