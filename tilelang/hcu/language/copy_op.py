"""HCU-only matrix/scale copy language operations."""

from __future__ import annotations

from typing import Any, Literal

from tvm import DataType, tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import copy as _common_copy
from tilelang.language.common import get_let_value, has_let_value
from tilelang.language.utils import (
    _normalize_annotations,
    buffer_load_to_tile_region,
    buffer_region_to_tile_region,
    get_buffer_region_from_load,
)
from tilelang.utils.language import is_fragment, is_global, is_scale_buffer, is_shared, legalize_pairwise_extents, to_buffer_region

from .scale_view import ScaleView


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    prefer_instruction: str | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data with HCU lowering hints.

    ``prefer_instruction="matrix_load"`` preserves the legacy HCU spelling
    while keeping the backend-neutral copy operation free of vendor-specific
    keyword arguments.  The hint is carried as tile-op metadata and consumed
    only by HCU lowering.

    ``prefer_instruction="ds_read_vector"`` requires an MN-major ordinary
    LDS-to-fragment matrix read. Unsupported tiles or incompatible consumer
    layouts raise an error; explicit selection never silently falls back.
    This does not select the MLS layout used by ``ds_read_format``.

    ``disable_tma`` is accepted solely for source compatibility with kernels
    written against the former CUDA-shaped common facade.  HCU has no TMA
    lowering, so either value has identical semantics and no annotation is
    emitted into the target-neutral copy operation.
    """

    del disable_tma

    ann = dict(annotations) if annotations is not None else {}
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)
    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )


def _resolve(value):
    return get_let_value(value) if isinstance(value, tirx.Var) and has_let_value(value) else value


def _buffer(value):
    value = _resolve(value)
    return value.buffer if isinstance(value, (tirx.BufferLoad, tirx.BufferRegion)) else value if isinstance(value, tirx.Buffer) else None


def _extent(value):
    value = _resolve(value)
    if isinstance(value, tirx.Buffer):
        return list(value.shape)
    if isinstance(value, tirx.BufferRegion):
        return [item.extent for item in value.region]
    if isinstance(value, tirx.BufferLoad):
        region = get_buffer_region_from_load(value)
        return None if region is None else [item.extent for item in region.region]
    return None


def _region(value, access_type, extents):
    value = _resolve(value)
    if isinstance(value, tirx.Buffer):
        return to_buffer_region(value, access_type=access_type, extents=extents)
    if isinstance(value, tirx.BufferRegion):
        return buffer_region_to_tile_region(value, access_type, extents)
    if isinstance(value, tirx.BufferLoad):
        region = get_buffer_region_from_load(value)
        if region is not None:
            return buffer_region_to_tile_region(region, access_type, extents)
        return buffer_load_to_tile_region(value, access_type, extents)
    return buffer_load_to_tile_region(value, access_type, extents)


def _boundary_modes(boundary):
    if boundary is None:
        boundary = (None, None)
    if len(boundary) != 2:
        raise ValueError("HCU matrix copy boundary must be (mn, k)")
    return tuple(-1 if value is None else int(bool(value)) for value in boundary)


def matrix_load(
    src,
    dst,
    boundary: tuple[bool | None, bool | None] | None = None,
    *,
    bypass_l1: bool = False,
    annotations: dict | None = None,
):
    """Load a logical matrix tile from global memory to HCU MLS shared memory.

    Standalone loads commit their own async group. With ThreadSync enabled,
    the compiler inserts waits before shared-memory consumption and supplies
    the required barriers. Disabling ThreadSync leaves waits and barriers to
    the caller. Software pipelines own paired
    commit/wait operations regardless of ThreadSync. An explicit
    ``no_implicit_async_commit_wait`` annotation overrides the default.

    ``bypass_l1`` is a compile-time cache policy supported on gfx946/gfx948.
    It does not change the LDS layout, bounds policy or async-group ownership.

    ``annotations={"tl.mls_resource_axis": -1}`` overrides the resource cache
    axis using the source matrix's trailing dimensions: ``-1`` is the innermost
    axis and ``-2`` the other matrix axis. Omit it to retain the compiler's
    loop-aware policy. This affects descriptor/address caching,
    including one-shot lowering, without changing wave partition or LDS layout.
    """

    if not isinstance(bypass_l1, bool):
        raise TypeError("bypass_l1 must be a compile-time bool")
    dst_buffer = _buffer(dst)
    if dst_buffer is None or not is_shared(dst_buffer):
        raise ValueError("matrix_load destination must be a shared buffer")
    dst_extent = _extent(dst)
    if dst_extent is None:
        raise ValueError("matrix_load destination must have an extent")
    src_extent = _extent(src)
    dst_tile = list(dst_extent[-2:])
    src_tile = list(src_extent[-2:]) if src_extent is not None else list(dst_tile)
    if len(src_tile) < 2:
        src_tile = [tirx.IntImm("int32", 1)] * (2 - len(src_tile)) + src_tile
    src_tile, dst_tile = legalize_pairwise_extents(src_tile, dst_tile)
    mn_mode, k_mode = _boundary_modes(boundary)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.matrix_load"),
        _region(src, "r", src_tile),
        _region(dst, "w", list(dst_extent)),
        tirx.IntImm("int32", mn_mode),
        tirx.IntImm("int32", k_mode),
        tirx.IntImm("int32", int(bypass_l1)),
        annotations=_normalize_annotations(annotations),
    )


def _validate_tls_dst(op, src_buffer, extent, sample_num):
    """Validate the destination tile and each sample's padded K span."""
    dtype = DataType(src_buffer.dtype)
    # Packed float4_e2m1fn sources are transported as native B16 requests that
    # carry 4 four-bit elements each, so a request spans 128 logical channels.
    packed_b4 = str(dtype) == "float4_e2m1fn"
    if dtype.lanes != 1 or (not packed_b4 and dtype.bits not in (8, 16)):
        raise ValueError(f"{op} requires scalar 8-bit or 16-bit elements or packed float4_e2m1fn, got {dtype}")
    channels = 64 * 8 // dtype.bits
    if isinstance(sample_num, bool) or not isinstance(sample_num, (int, tirx.IntImm)):
        raise ValueError("img2col_load sample_num must be a positive compile-time integer")
    sample_num = int(sample_num)
    if sample_num <= 0:
        raise ValueError("img2col_load sample_num must be a positive compile-time integer")
    dst_k = extent[-1]
    if extent[-2] < 16:
        raise ValueError(f"{op} destination must be at least 16x{channels}")
    if not isinstance(dst_k, (int, tirx.IntImm)):
        return  # Static shapes are also checked by the TIR lowering.
    total_k = int(dst_k)
    if total_k > 0 and total_k % sample_num == 0:
        per_sample_k = total_k // sample_num
        if per_sample_k >= channels and per_sample_k % channels == 0:
            return
    raise ValueError(
        f"{op} B{dtype.bits}: IC={src_buffer.shape[-1]}, sample_num={sample_num}, destination K={total_k}. "
        f"Each sample requires a positive multiple of {channels} K slots, including channel padding. "
        f"Use destination K={channels}*sample_num={channels * sample_num} or a larger multiple, "
        "with matching fragment and GEMM K. Keep the input's real IC; "
        "pad weight channels within each sample to the same K span."
    )


def _validate_tls_sample_window(sample_idx, sample_num, filter_size):
    if int(sample_num) > filter_size * filter_size:
        raise ValueError("TLS sample_num exceeds the filter's sample count")
    if isinstance(sample_idx, (int, tirx.IntImm)) and not 0 <= int(sample_idx) <= filter_size * filter_size - int(sample_num):
        raise ValueError("TLS sample_idx + sample_num must stay within the filter window")


def img2col_load(
    src,
    dst,
    *,
    output_coord: tuple = (0, 0, 0),
    coffset=0,
    stride: int = 1,
    dilation: int = 1,
    padding: int = 1,
    filter_size: int = 3,
    sample_idx: int = 0,
    sample_num: int = 1,
    check_bounds: bool | None = None,
    bypass_l1: bool = False,
    annotations: dict | None = None,
):
    """Load an NHWC convolution tile of packed E2M1, B8 or B16 elements through HCU TLS.

    The contiguous NHWC source supplies ``N,H,W,C``. ``output_coord`` is
    ``(ox, oy, on)`` and may contain block indices. ``coffset`` selects a
    group of 32 B16, 64 B8 or 128 packed E2M1 channels and may contain a loop index.
    ``sample_idx`` selects a
    row-major filter tap; ``sample_num`` consecutive taps share the destination
    K evenly. Each sample's K span must be a positive multiple of its channel
    group size, with channel padding included. K is sample-major, channel-minor. The input
    retains its real C; shared/fragment/GEMM must declare the padded total K.
    The complete destination is covered by single-sample requests of 16 or 32
    pixels by one channel group. Packed E2M1 uses B16 transport without unpacking.
    A uniform dynamic tap selects an immediate case.
    Square filters of size 1, 3, 5 or 7 are supported.
    N/H/W may be dynamic; each runtime extent must be in [1, 65535] and
    produce a nonempty output. IC remains static. Dynamic dimensions are
    packed into the wave-uniform resource during hoisted setup.

    The destination may feed ``gemm`` directly as its shared A operand, or
    feed ``ds_read_format`` followed by fragment GEMM. Both readers use the
    producer's selected LDS descriptor, including when their wave count
    differs from the load's wave count.

    Coordinates, ``coffset`` and ``sample_idx`` must be uniform within each
    wave. The TLS template scalarizes them before descriptor calculations.
    The producer thread extent must be a positive multiple of the wave size.

    ``bypass_l1`` is a compile-time cache policy, independent of bounds,
    LDS layout and async groups. It defaults to False. BPS requires gfx948/B1
    and uses its typed builtin operand. gfx946 does not support BPS and
    rejects True during lowering. BPS numerical validation on gfx948/B1 is
    independent of the non-BPS gfx946 tests.

    With ``check_bounds=None`` the compiler retains hardware zero fill unless
    it proves the complete load is in bounds. ``True`` forces zero fill and
    ``False`` asserts spatial accesses are valid. Channel padding still
    retains zero fill. Dynamic sample indices must keep the entire requested
    sample window within the filter. A compile-time proof of that window
    removes its runtime range guard, independently of ``check_bounds``;
    dynamic taps still dispatch to ISA-immediate instruction cases.

    Async group defaults follow ``matrix_load``: standalone loads commit their
    own group; ThreadSync-enabled kernels receive consumption waits/barriers.
    Disabling ThreadSync requires a caller-supplied wait/barrier. Managed
    pipelines own the groups.
    ``annotations={"no_implicit_async_commit_wait": 1}`` disables the default
    per-op commit for a manually grouped schedule, as with ``matrix_load``.
    """
    if len(output_coord) != 3:
        raise ValueError("output_coord must be (ox, oy, on)")
    if check_bounds is not None and not isinstance(check_bounds, bool):
        raise TypeError("check_bounds must be None or bool")
    if not isinstance(bypass_l1, bool):
        raise TypeError("bypass_l1 must be a compile-time bool")
    src_buffer = _buffer(src)
    if src_buffer is None or not is_global(src_buffer) or len(src_buffer.shape) != 4:
        raise ValueError("img2col_load source must be a rank-4 NHWC global buffer")
    dst_buffer = _buffer(dst)
    if dst_buffer is None or not is_shared(dst_buffer):
        raise ValueError("img2col_load destination must be shared")
    extent = _extent(dst)
    if extent is None or len(extent) < 2:
        raise ValueError("img2col_load destination must have a 2D matrix tile")
    _validate_tls_dst("img2col_load", src_buffer, extent, sample_num)
    if stride not in (1, 2):
        raise ValueError("TLS stride must be 1 or 2")
    if dilation not in (1, 2, 3):
        raise ValueError("TLS dilation must be 1, 2, or 3")
    if padding not in (0, 1, 2, 3):
        raise ValueError("TLS padding must be in [0, 3]")
    if filter_size not in (1, 3, 5, 7):
        raise ValueError("TLS filter_size must be 1, 3, 5, or 7")
    _validate_tls_sample_window(sample_idx, sample_num, filter_size)
    ox, oy, on = output_coord
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.hcu_img2col_load"),
        _region(src, "r", list(_extent(src) or extent)),
        _region(dst, "w", list(extent)),
        ox,
        oy,
        on,
        coffset,
        stride,
        dilation,
        padding,
        filter_size,
        sample_idx,
        -1 if check_bounds is None else int(check_bounds),
        int(sample_num),
        0,
        int(bypass_l1),
        annotations=_normalize_annotations(annotations),
    )


def filter_load(
    src,
    dst,
    *,
    output_channel=0,
    coffset=0,
    sample_idx: int = 0,
    sample_num: int = 1,
    check_bounds: bool | None = None,
    bypass_l1: bool = False,
    annotations: dict | None = None,
):
    """Load contiguous ``(OC, KH, KW, IC)`` packed E2M1, B8 or B16 weights using HCU TLS.

    ``dst`` is ``(blockN, blockK * sample_num)``, where blockK is the padded
    channel span per sample, a positive multiple of 32 for B16, 64
    for B8 or 128 for packed E2M1. Its K order matches
    ``img2col_load``: sample-major, channel-minor. ``output_channel`` selects
    the first OC; ``coffset`` selects the first channel group within every
    sample. KH/KW are inferred and must be equal and in {1, 3, 5, 7}.

    ``output_channel``, ``coffset`` and ``sample_idx`` must be uniform within
    each wave and are scalarized before TLS descriptor calculations.

    ``bypass_l1`` selects the TLS instruction's BPS cache policy and defaults
    to False. As with ``img2col_load``, it requires gfx948/B1 and uses the
    typed BPS operand; gfx946 rejects True. It does not add waits or change
    the shared/fragment layout.

    Async group defaults and explicit group-control ``annotations`` are the
    same as ``img2col_load`` / ``matrix_load``.

    Consume the shared destination directly through
    ``gemm(a, dst, accum, transpose_B=True)``, or read it through
    ``ds_read_format`` into a fragment first. Both paths use the producer's
    selected LDS descriptor. No global weight repacking is
    needed for channel tails: TLS zero-fills the padded slots. Synchronization
    follows the same async group policy as ``img2col_load``.
    """
    if check_bounds is not None and not isinstance(check_bounds, bool):
        raise TypeError("check_bounds must be None or bool")
    if not isinstance(bypass_l1, bool):
        raise TypeError("bypass_l1 must be a compile-time bool")
    src_buffer, dst_buffer = _buffer(src), _buffer(dst)
    if src_buffer is None or not is_global(src_buffer) or len(src_buffer.shape) != 4:
        raise ValueError("filter_load source must be a rank-4 (OC, KH, KW, IC) global buffer")
    if dst_buffer is None or not is_shared(dst_buffer):
        raise ValueError("filter_load destination must be shared")
    extent = _extent(dst)
    if extent is None or len(extent) < 2:
        raise ValueError("filter_load destination must have a 2D (blockN, K) matrix tile")
    _validate_tls_dst("filter_load", src_buffer, extent, sample_num)
    kh, kw = src_buffer.shape[1:3]
    if not isinstance(kh, (int, tirx.IntImm)) or not isinstance(kw, (int, tirx.IntImm)):
        raise ValueError("filter_load requires static KH and KW")
    filter_size = int(kh)
    if filter_size != int(kw) or filter_size not in (1, 3, 5, 7):
        raise ValueError("TLS filter_size requires square 1/3/5/7 filters")
    _validate_tls_sample_window(sample_idx, sample_num, filter_size)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.hcu_img2col_load"),
        _region(src, "r", list(_extent(src))),
        _region(dst, "w", list(extent)),
        0,
        0,
        output_channel,
        coffset,
        1,
        1,
        0,
        filter_size,
        sample_idx,
        -1 if check_bounds is None else int(check_bounds),
        int(sample_num),
        1,
        int(bypass_l1),
        annotations=_normalize_annotations(annotations),
    )


def matrix_store(src, dst, boundary: tuple[bool | None, bool | None] | None = None):
    """Store a matrix-store-layout fragment to global memory on gfx946/gfx948.

    The fragment and destination must share a dtype. INT8 and UINT8 use
    32-row by 64-column B8 atoms with four adjacent columns per lane.
    """

    src_buffer, dst_buffer = _buffer(src), _buffer(dst)
    if src_buffer is None or not is_fragment(src_buffer):
        raise ValueError("matrix_store source must be a local.fragment buffer")
    if dst_buffer is None or not is_global(dst_buffer):
        raise ValueError("matrix_store destination must be a global buffer")
    src_extent = _extent(src)
    if src_extent is None:
        raise ValueError("matrix_store source must have an extent")
    dst_extent = _extent(dst) or list(src_extent[-2:])
    src_tile, dst_tile = legalize_pairwise_extents(list(src_extent[-2:]), list(dst_extent[-2:]))
    mn_mode, k_mode = _boundary_modes(boundary)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.matrix_store"),
        _region(src, "r", list(src_extent)),
        _region(dst, "w", list(dst_extent)),
        tirx.IntImm("int32", mn_mode),
        tirx.IntImm("int32", k_mode),
    )


def ds_read_format(src, dst, alt: Literal[1, 2, 4] = 1):
    """Read MLS-formatted shared memory into an HCU register fragment."""

    if alt not in (1, 2, 4):
        raise ValueError(f"ds_read_format alt must be 1, 2, or 4, got {alt}")
    if _buffer(src) is None or not is_shared(_buffer(src)):
        raise ValueError("ds_read_format source must be shared memory")
    if isinstance(dst, tirx.BufferRegion):
        raise ValueError("ds_read_format destination must be Buffer or BufferLoad")
    src_extent, dst_extent = _extent(src), _extent(dst)
    if src_extent is None and dst_extent is None:
        raise ValueError("ds_read_format requires at least one known extent")
    src_extent = list(src_extent) if src_extent is not None else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent is not None else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)
    extent = [tirx.max(lhs, rhs) for lhs, rhs in zip(src_extent, dst_extent)]
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.ds_read_format"),
        _region(src, "r", extent),
        _region(dst, "w", extent),
        tirx.IntImm("int32", alt),
    )


def _ds_read_vector_region(src, dst, *, alt=1):
    """Explicit ordinary-LDS matrix read; no automatic copy selection."""
    if isinstance(alt, bool) or alt not in (1, 2):
        raise ValueError("ds_read_vector alt must be 1 or 2")
    if _buffer(dst) is None or not is_fragment(_buffer(dst)):
        raise ValueError("ds_read_vector destination must be a fragment")
    if alt == 2 and (_buffer(src) is None or str(_buffer(src).dtype) != "bfloat16"):
        raise ValueError("ordinary LDS ds_read_vector alt=2 requires bfloat16")
    if _buffer(src) is not None and _buffer(src).dtype != _buffer(dst).dtype:
        raise ValueError("ds_read_vector source and destination dtypes must match")
    read = ds_read_format(src, dst, alt=alt)
    return tirx.call_intrin(
        "handle",
        read.op,
        *read.args,
        annotations={"tl.hcu_linear_ds_read": 1},
    )


def copy_scale(src, dst, *, op_ctrl: int = 0):
    """Copy an LDS scale tile into HCU ``shared.scale`` storage."""

    scale_src = src if isinstance(src, ScaleView) else None
    if scale_src is not None:
        src = scale_src.buffer
        expected = {"identity": 0, "k2": 1, "k4": 2, "k2mn2": 2, "mn2": 1, "mn4": 2}[scale_src.format.name]
        if op_ctrl != expected:
            raise ValueError(f"copy_scale format {scale_src.format.name} requires op_ctrl={expected}, got {op_ctrl}")
    if op_ctrl not in (0, 1, 2):
        raise ValueError(f"copy_scale op_ctrl must be 0/1/2, got {op_ctrl}")
    src_buffer, dst_buffer = _buffer(src), _buffer(dst)
    if src_buffer is None or not is_shared(src_buffer):
        raise ValueError("copy_scale source must be shared LDS")
    if dst_buffer is None or not is_scale_buffer(dst_buffer):
        raise ValueError("copy_scale destination must be shared.scale")
    src_extent, dst_extent = _extent(src), _extent(dst)
    if src_extent is None and dst_extent is None:
        raise ValueError("copy_scale requires at least one known extent")
    src_extent = list(src_extent or dst_extent)
    dst_extent = list(dst_extent or src_extent)
    if scale_src is None:
        src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)
    args = [_region(src, "r", src_extent), _region(dst, "w", dst_extent), tirx.IntImm("int32", op_ctrl)]
    if scale_src is not None:
        args.extend(
            [
                tirx.IntImm("int32", scale_src.format.format_id),
                *scale_src.logical_shape,
                *scale_src.origin,
                *scale_src.extent,
            ]
        )
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.tileop.copy_scale"), *args)


__all__ = ("copy", "matrix_load", "img2col_load", "filter_load", "matrix_store", "ds_read_format", "copy_scale")
