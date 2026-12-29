from __future__ import annotations

from types import SimpleNamespace
import tvm_ffi

from tilelang import _ffi_api
from tilelang import language as T
from tilelang.hcu.intrinsics.hcu_mmac_layout import (
    make_gemm_fragment_a_hcu,
    make_gemm_fragment_b_hcu,
    make_gemm_fragment_hcu,
)
from tilelang.hcu.intrinsics.hcu_mmac_macro_generator import HCUMatrixCoreIntrinEmitter
from tilelang.language.builtin import get_wave_id
from tilelang.layout.swizzle import make_hcu_swizzled_layout, make_linear_layout
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment, is_full_region, is_shared, is_shared_dynamic
from tilelang.hcu.target import target_has_mmac_lit_lts, target_is_hcu
from tvm import DataType, arith, tirx
from tvm.ir import Range
from tvm.target import Target

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.tileop.gemm_blockscaled.gemm_blockscaled_base import GemmBlockScaledMixin

GEMM_INST_HCU_MMAC = "hcu.mmac"
GEMM_INST_HCU_MMAC_BLOCKSCALED = "hcu.mmac.blockscaled"


def _int_annotation(annotations, key: str, default: int = 0) -> int:
    if not annotations:
        return default
    try:
        val = annotations[key]
    except (KeyError, TypeError):
        return default
    if isinstance(val, tirx.IntImm):
        return int(val.value)
    if isinstance(val, (int, bool)):
        return int(val)
    attr_val = getattr(val, "value", None)
    if attr_val is not None:
        return int(attr_val)
    return default


def _has_annotation(annotations, key: str) -> bool:
    if not annotations:
        return False
    try:
        annotations[key]
    except (KeyError, TypeError):
        return False
    return True


def _is_shared_like(buf) -> bool:
    return is_shared(buf) or is_shared_dynamic(buf)


def _is_fp4_dtype(dtype) -> bool:
    return DataType(dtype).is_float4()


def _is_f8f6f4_operand_dtype(dtype) -> bool:
    dtype_str = str(dtype)
    return _is_fp4_dtype(dtype) or "float8_e4m3" in dtype_str or "float8_e5m2" in dtype_str


def _hcu_layout_bits_for_dtype(dtype, *, fp4_mmac_mode: str) -> int:
    dtype = DataType(dtype)
    if fp4_mmac_mode == "f8f6f4" and _is_f8f6f4_operand_dtype(dtype):
        return 8
    return int(dtype.bits)


def _resolve_hcu_mmac_lit(
    annotations,
    target: Target,
    a_dtype,
    b_dtype,
    mmac_mode: str,
    mmac_k: int,
) -> int:
    target_supports_lit = target_has_mmac_lit_lts(target)
    native_f32_k4 = mmac_mode == "native" and str(a_dtype) == "float32" and str(b_dtype) == "float32" and int(mmac_k) == 4
    mmac_lit = _int_annotation(
        annotations,
        "tl.hcu_mmac_lit",
        int(target_supports_lit and not native_f32_k4),
    )
    if mmac_lit and not target_supports_lit:
        raise ValueError("MMAC LIT requested on a target without LIT/LTS support")
    if native_f32_k4 and mmac_lit:
        raise ValueError("native float32 K4 MMAC does not support LIT")
    return mmac_lit


def _mls_local_dtype(dtype, *, fp4_mmac_mode: str, use_tf32: bool = False) -> str:
    dtype = DataType(dtype)
    if use_tf32 and str(dtype) == "float32":
        return "int32"
    if fp4_mmac_mode == "f8f6f4" and _is_f8f6f4_operand_dtype(dtype):
        return "uint8"
    return str(dtype)


def _resolve_hcu_mls_meta(gemm_node, A, B, block_size: int, target: Target):
    """Resolve MLS physical representation and MMAC mode through C++."""
    annotations = getattr(gemm_node, "annotations", None) or {}
    a_from_mls = _int_annotation(annotations, "tl.a_from_mls")
    b_from_mls = _int_annotation(annotations, "tl.b_from_mls")
    a_respect_layout_map = _int_annotation(annotations, "tl.hcu_a_respect_layout_map")
    b_respect_layout_map = _int_annotation(annotations, "tl.hcu_b_respect_layout_map")
    a_from_async_copy_linear = _int_annotation(annotations, "tl.hcu_a_from_async_copy_linear")
    a_at_bn_auto_lds_strategy = _has_annotation(annotations, "tl.hcu_gemm_at_bn_lds_strategy")
    b_from_async_copy_linear = _int_annotation(annotations, "tl.hcu_b_from_async_copy_linear")
    trans_c = _int_annotation(annotations, "trans_c")
    a_ds_read_alt = _int_annotation(annotations, "tl.hcu_a_ds_read_alt", 1)
    b_ds_read_alt = _int_annotation(annotations, "tl.hcu_b_ds_read_alt", 1)
    a_lds_descriptor = annotations.get("tl.hcu_a_lds_descriptor")
    b_lds_descriptor = annotations.get("tl.hcu_b_lds_descriptor")
    trans_a = bool(gemm_node.transA)
    trans_b = bool(gemm_node.transB)
    a_mls_trans = not trans_a
    b_mls_trans = trans_b

    mode = _ffi_api.ResolveHcuMmacMode(
        DataType(A.dtype),
        DataType(B.dtype),
        DataType(gemm_node.cRegion.buffer.dtype),
        bool(is_fragment(A)),
        bool(is_fragment(B)),
        bool(getattr(gemm_node, "sfaRegion", None) is not None and getattr(gemm_node, "sfbRegion", None) is not None),
        int(gemm_node.k),
        _int_annotation(annotations, "tl.hcu.scale_a_format", 0),
        _int_annotation(annotations, "tl.hcu.scale_b_format", 0),
        target,
        bool(_int_annotation(annotations, "tl.hcu.use_tf32", 0)),
    )
    mmac_mode = "f8f6f4" if int(mode[0]) == 1 else "native"
    mmac_lit = _resolve_hcu_mmac_lit(
        annotations,
        target,
        A.dtype,
        B.dtype,
        mmac_mode,
        int(mode[2]),
    )
    return SimpleNamespace(
        a_from_mls=a_from_mls,
        b_from_mls=b_from_mls,
        a_respect_layout_map=a_respect_layout_map,
        b_respect_layout_map=b_respect_layout_map,
        a_from_async_copy_linear=a_from_async_copy_linear,
        a_at_bn_auto_lds_strategy=a_at_bn_auto_lds_strategy,
        b_from_async_copy_linear=b_from_async_copy_linear,
        trans_c=trans_c,
        mmac_lit=mmac_lit,
        a_ds_read_alt=a_ds_read_alt,
        b_ds_read_alt=b_ds_read_alt,
        a_lds_descriptor=a_lds_descriptor,
        b_lds_descriptor=b_lds_descriptor,
        a_mls_trans=int(a_mls_trans),
        b_mls_trans=int(b_mls_trans),
        mmac_mode=mmac_mode,
        gemm_element_bits=int(mode[1]),
        mmac_k=int(mode[2]),
        real_ab_type=int(mode[3]),
    )


def _compute_hcu_warp_partition(gemm, thread_nums: int, target: Target, meta) -> tuple[int, int, int, int, int]:
    """Return (m_warp, n_warp, k_warp, m_per_warp, n_per_warp).

    Floors come from C++ ``ComputeWarpPartitionHCU`` (MLS ∪ scale extra).
    """
    element_bits = int(meta.gemm_element_bits)
    annotations = getattr(gemm.gemm_node, "annotations", None) or {}
    min_m = _int_annotation(annotations, "tl.hcu.scale_min_m_per_warp", 0)
    min_n = _int_annotation(annotations, "tl.hcu.scale_min_n_per_warp", 0)
    if meta.b_from_async_copy_linear:
        min_n = max(min_n, 32)
    floors = _ffi_api.GemmWarpPolicyComputeWarpPartitionHCU(
        gemm.policy,
        int(gemm.M),
        int(gemm.N),
        int(gemm.K),
        int(gemm.k_pack),
        int(element_bits),
        int(thread_nums),
        target,
        int(meta.mmac_k),
        bool(meta.a_from_mls),
        bool(meta.b_from_mls or meta.b_from_async_copy_linear),
        bool(meta.a_mls_trans),
        bool(meta.b_mls_trans) if meta.b_from_mls else False,
        int(min_m),
        int(min_n),
        meta.a_lds_descriptor,
        meta.b_lds_descriptor,
    )
    m_per_warp = int(floors[0])
    n_per_warp = int(floors[1])
    return (
        int(gemm.policy.m_warp),
        int(gemm.policy.n_warp),
        int(gemm.policy.k_warp),
        m_per_warp,
        n_per_warp,
    )


def _thread_bounds_min(thread_bounds: Range) -> int:
    if isinstance(thread_bounds.min, tirx.IntImm):
        return int(thread_bounds.min.value)
    return 0


def _make_hcu_emitter(
    gemm: GemmHCUMMAC,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    target: Target,
    thread_var: tirx.Var,
    thread_bounds_min: int = 0,
    fp4_mmac_mode: str = "native",
    min_n_per_warp: int = 16,
    mmac_k_dim: int | None = None,
) -> HCUMatrixCoreIntrinEmitter:
    annotations = getattr(gemm.gemm_node, "annotations", None)
    use_lit = _resolve_hcu_mmac_lit(
        annotations,
        target,
        gemm.a_dtype,
        gemm.b_dtype,
        fp4_mmac_mode,
        int(mmac_k_dim),
    )
    return HCUMatrixCoreIntrinEmitter(
        a_dtype=gemm.a_dtype,
        b_dtype=gemm.b_dtype,
        accum_dtype=gemm.accum_dtype,
        a_transposed=gemm.trans_A,
        b_transposed=gemm.trans_B,
        block_row_warps=warp_m,
        block_col_warps=warp_n,
        block_m=int(gemm.M),
        block_n=int(gemm.N),
        chunk=gemm.chunk,
        k_pack=gemm.k_pack,
        block_k_warps=warp_k,
        target=target,
        thread_var=thread_var,
        thread_bounds_min=thread_bounds_min,
        min_n_per_warp=min_n_per_warp,
        use_tf32=gemm.use_tf32,
        fp4_mmac_mode=fp4_mmac_mode,
        mmac_k_dim=mmac_k_dim,
        use_lit=use_lit,
        use_lts=bool(_int_annotation(annotations, "trans_c")) and target_has_mmac_lit_lts(target),
        a_lds_descriptor=(annotations or {}).get("tl.hcu_a_lds_descriptor"),
        b_lds_descriptor=(annotations or {}).get("tl.hcu_b_lds_descriptor"),
    )


def _ann_int(annotations, key: str, default: int | None = None) -> int:
    if not annotations:
        if default is None:
            raise KeyError(key)
        return default
    try:
        val = annotations[key]
    except (KeyError, TypeError) as err:
        if default is None:
            raise KeyError(key) from err
        return default
    if isinstance(val, tirx.IntImm):
        return int(val.value)
    if isinstance(val, (int, bool)):
        return int(val)
    attr_val = getattr(val, "value", None)
    if attr_val is not None:
        return int(attr_val)
    if default is None:
        raise KeyError(key)
    return default


def _ann_expr(annotations, key: str) -> tirx.PrimExpr:
    if not annotations:
        raise KeyError(key)
    val = annotations[key]
    if isinstance(val, tirx.PrimExpr):
        return val
    raise TypeError(f"annotation {key} must be PrimExpr, got {type(val)}")


def _parse_scale_shape(shape, k_major: bool) -> tuple[int, int]:
    """Return (scale_shape_mn, scale_shape_k)."""
    if k_major:
        return int(shape[-2]), int(shape[-1])
    return int(shape[-1]), int(shape[-2])


def _scale_slice_layout(layout, region, k_major, gemm_k, gran_k, mmac_k):
    """Preserve the full allocation stride when consuming a static K slice."""
    if is_full_region(region):
        return layout
    mn, k = region.region[-2:]
    if not k_major:
        mn, k = k, mn
    size_mn, size_k = _parse_scale_shape(region.buffer.shape, k_major)
    if not all(isinstance(x, tirx.IntImm) for x in (mn.min, mn.extent, k.min, k.extent)):
        raise ValueError("HCU scale slices require static bounds")
    if int(mn.min) or int(mn.extent) != size_mn:
        raise ValueError("HCU scale slices must cover the full MN dimension")
    start, width = int(k.min), int(k.extent)
    if start < 0 or start + width > size_k or width != (int(gemm_k) + gran_k - 1) // gran_k:
        raise ValueError("HCU scale K slice must match the GEMM K extent and fit the scale buffer")
    if start == 0:
        return layout
    dup = 2 if mmac_k == 64 and gran_k >= 64 else 1
    return f"tl::hcu::ScaleKSlice<{layout}, {start * dup}>"


def _make_hcu_operand_fragment(gemm, meta, partition, feeds_a: bool):
    """Construct one operand using the same Python rules as final inference."""
    wm, wn, wk, _min_m, min_n = partition
    operand = gemm.A if feeds_a else gemm.B
    bits = _hcu_layout_bits_for_dtype(operand.dtype, fp4_mmac_mode=meta.mmac_mode)
    args = (int(gemm.M), int(gemm.N), int(gemm.K), wm, wn, wk, bits, int(gemm.k_pack))
    if feeds_a:
        return make_gemm_fragment_a_hcu(*args, bool(gemm.trans_A), mmac_k_dim=int(meta.mmac_k), interleave=int(meta.a_ds_read_alt))
    return make_gemm_fragment_b_hcu(*args, bool(gemm.trans_B), min_n, mmac_k_dim=int(meta.mmac_k), interleave=int(meta.b_ds_read_alt))


@tvm_ffi.register_global_func("tl.hcu.query_gemm_operand_layout")
def _query_hcu_gemm_operand_layout(gemm_node, target: Target, thread_nums: int, feeds_a: bool):
    """Local consumer query only: no graph traversal or LayoutInference pass.

    The caller supplies a private GemmNode/policy because partitioning updates
    the policy. Return a typed FFI Array, not a Python-only tuple/list handle.
    """
    gemm = GemmHCUMMAC(gemm_node)
    meta = _resolve_hcu_mls_meta(gemm_node, gemm.A, gemm.B, int(thread_nums), target)
    partition = _compute_hcu_warp_partition(gemm, int(thread_nums), target, meta)
    fragment = _make_hcu_operand_fragment(gemm, meta, partition, feeds_a)
    return tvm_ffi.convert([tirx.IntImm("int32", x) for x in partition] + [fragment, tirx.IntImm("int32", int(meta.mmac_k))])


class GemmHCUMMAC(GemmBase):
    """HCU matrix core GEMM: layout and lowering via Python ``HCUMatrixCoreIntrinEmitter``."""

    @property
    def use_tf32(self) -> bool:
        return bool(_int_annotation(getattr(self.gemm_node, "annotations", None), "tl.hcu.use_tf32", 0))

    @property
    def allow_f8f6f4_mixed_dtypes(self) -> bool:
        return True

    def infer_layout(self, target: Target, thread_nums: int):
        if not target_is_hcu(target):
            raise ValueError("GemmHCUMMAC requires an HCU target")
        meta = _resolve_hcu_mls_meta(self.gemm_node, self.A, self.B, int(thread_nums), target)
        interleave = max(meta.a_ds_read_alt, meta.b_ds_read_alt)
        if interleave != 1 and meta.trans_c and not target_has_mmac_lit_lts(target):
            raise ValueError(f"Alt{interleave} GEMM with trans_c=1 requires a target with MMAC LTS")
        block_size = int(thread_nums)
        partition = _compute_hcu_warp_partition(self, block_size, target, meta)
        warp_m, warp_n, warp_k, _m_per_warp, min_n_per_warp = partition
        elem_bits_c = int(DataType(self.C.dtype).bits)
        frag_c = make_gemm_fragment_hcu(
            int(self.M),
            int(self.N),
            warp_m,
            warp_n,
            warp_k,
            elem_bits_c,
            min_n_per_warp,
            lit=bool(meta.mmac_lit),
            lts=bool(meta.trans_c),
            b_interleave=int(meta.b_ds_read_alt),
            a_interleave=int(meta.a_ds_read_alt),
        )
        out = {self.C: frag_c}
        # MLS storage is an opaque descriptor protocol. Applying the ordinary
        # GEMM swizzle here also swizzles leading pipeline-plane addresses.
        if _is_shared_like(self.A):
            if meta.a_from_mls or meta.a_at_bn_auto_lds_strategy or meta.a_respect_layout_map:
                pass
            elif meta.a_from_async_copy_linear:
                out[self.A] = make_linear_layout(self.A)
            else:
                out[self.A] = make_hcu_swizzled_layout(self.A, int(self.k_pack))
        elif is_fragment(self.A):
            out[self.A] = _make_hcu_operand_fragment(self, meta, partition, True)
        else:
            raise ValueError(f"Unsupported A scope for HCU gemm: {self.A.scope()}")
        if _is_shared_like(self.B):
            if meta.b_from_mls or meta.b_respect_layout_map:
                pass
            elif meta.b_from_async_copy_linear:
                out[self.B] = make_linear_layout(self.B)
            else:
                out[self.B] = make_hcu_swizzled_layout(self.B, int(self.k_pack))
        elif is_fragment(self.B):
            out[self.B] = _make_hcu_operand_fragment(self, meta, partition, False)
        else:
            raise ValueError(f"Unsupported B scope for HCU gemm: {self.B.scope()}")
        return out

    def _lower_blockscaled(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
    ):
        """Lower FP4×FP4 + E8M0 gemm_blockscaled via mmac_scale_fp4_body."""
        _ = layout_map
        annotations = getattr(self.gemm_node, "annotations", None) or {}
        a_dtype = str(self.a_dtype)
        b_dtype = str(self.b_dtype)
        if not (_is_f8f6f4_operand_dtype(self.a_dtype) and _is_f8f6f4_operand_dtype(self.b_dtype)):
            raise ValueError(f"HCU gemm_blockscaled requires f8/f6/f4 operands, got A={a_dtype}, B={b_dtype}")
        if not target_has_mmac_lit_lts(target):
            raise ValueError("HCU gemm_blockscaled requires lit/lts target support")

        gran_m = _ann_int(annotations, "tl.hcu.sf_a_granularity_m", 1)
        gran_ka = _ann_int(annotations, "sf_a_granularity_k")
        gran_n = _ann_int(annotations, "tl.hcu.sf_b_granularity_n", 1)
        gran_kb = _ann_int(annotations, "sf_b_granularity_k")
        a_k_major = bool(_ann_int(annotations, "tl.hcu.a_scale_k_major", 0))
        b_k_major = bool(_ann_int(annotations, "tl.hcu.b_scale_k_major", 0))
        row_base_a = _ann_expr(annotations, "tl.hcu.scale_a_row_base")
        row_base_b = _ann_expr(annotations, "tl.hcu.scale_b_row_base")
        row_layout_a = str(annotations["tl.hcu.scale_a_row_layout"].value)
        row_layout_b = str(annotations["tl.hcu.scale_b_row_layout"].value)
        segment_rows_a = _ann_int(annotations, "tl.hcu.scale_a_segment_rows")
        segment_rows_b = _ann_int(annotations, "tl.hcu.scale_b_segment_rows")
        # Check both m0 fields independently. A bank1 +4 displacement belongs
        # to RowLayout's instruction offset, never to the m0 base itself.
        if any(int(base) % 8 for base in (row_base_a, row_base_b)):
            raise ValueError("HCU scale m0 A/B bases must be 8-row aligned")
        if any(rows <= 0 or rows % 8 for rows in (segment_rows_a, segment_rows_b)):
            raise ValueError("HCU scale segment strides must be positive and 8-row aligned")
        scale_format_b = _ann_int(annotations, "tl.hcu.scale_b_format")

        thread_nums = int(thread_bounds.extent)
        meta = _resolve_hcu_mls_meta(self.gemm_node, self.A, self.B, thread_nums, target)
        fp4_mmac_mode = meta.mmac_mode
        mmac_k = meta.mmac_k
        k_per_scale_row = 32
        if gran_ka % k_per_scale_row != 0 or gran_kb % k_per_scale_row != 0:
            raise ValueError(f"sf_*_granularity_k must be divisible by {k_per_scale_row}, got {gran_ka}, {gran_kb}")
        if gran_m >= 16 and gran_m % 16 != 0:
            raise ValueError(f"sf_a_granularity_m={gran_m} must be divisible by 16 when >= 16")
        if gran_m < 16 and 16 % gran_m != 0:
            raise ValueError(f"sf_a_granularity_m={gran_m} must divide 16 when < 16")
        if gran_n >= 16 and gran_n % 16 != 0:
            raise ValueError(f"sf_b_granularity_n={gran_n} must be divisible by 16 when >= 16")
        if gran_n < 16 and 16 % gran_n != 0:
            raise ValueError(f"sf_b_granularity_n={gran_n} must divide 16 when < 16")

        sfa = self.SFARegion.buffer
        sfb = self.SFBRegion.buffer
        _scale_m, scale_ka = _parse_scale_shape(sfa.shape, a_k_major)
        _scale_n, scale_kb = _parse_scale_shape(sfb.shape, b_k_major)
        row_layout_a = _scale_slice_layout(row_layout_a, self.SFARegion, a_k_major, self.K, gran_ka, mmac_k)
        row_layout_b = _scale_slice_layout(row_layout_b, self.SFBRegion, b_k_major, self.K, gran_kb, mmac_k)

        a_from_mls = int(meta.a_from_mls)
        b_from_mls = int(meta.b_from_mls)
        warp_m, warp_n, warp_k, _m_per_warp, min_n_per_warp = _compute_hcu_warp_partition(self, thread_nums, target, meta)
        if warp_k != 1:
            raise ValueError("HCU gemm_blockscaled currently requires warp_k == 1")
        use_gemm_mls = (a_from_mls and not is_fragment(self.A)) or (b_from_mls and not is_fragment(self.B))
        if use_gemm_mls and int(self.k_pack) != 1:
            raise ValueError("HCU gemm_blockscaled MLS operands require k_pack == 1")

        emitter = _make_hcu_emitter(
            self,
            warp_m,
            warp_n,
            warp_k,
            target,
            thread_var,
            _thread_bounds_min(thread_bounds),
            fp4_mmac_mode=fp4_mmac_mode,
            min_n_per_warp=min_n_per_warp,
            mmac_k_dim=mmac_k,
        )
        # Force full-K local layout so one call_extern covers all K atoms.
        emitter._a_full_k = True
        emitter._b_full_k = True

        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion
        A_buf = A_region.buffer
        B_buf = B_region.buffer
        C_buf = C_region.buffer
        clear_accum = self.clear_accum
        # Preserve dynamic clears before operand loads. Only constant clears
        # are folded into the first MMAC through a template specialization.
        dynamic_clear_accum = not isinstance(clear_accum, (bool, int, tirx.IntImm))
        static_clear_accum = not dynamic_clear_accum and bool(clear_accum)
        a_dtype = self.a_dtype
        b_dtype = self.b_dtype
        a_local_dtype = _mls_local_dtype(a_dtype, fp4_mmac_mode=fp4_mmac_mode)
        b_local_dtype = _mls_local_dtype(b_dtype, fp4_mmac_mode=fp4_mmac_mode)
        assert is_full_region(C_region), "Fragment output C must be a full region"

        # m0 is uniform within a wave. Use lane zero so the emitter still
        # handles the consumer scope offset, warp order and N recompute.
        thread_binding = get_wave_id() * emitter.WARP_SIZE if _int_annotation(annotations, "tl.hcu.scale_hw_wave_id") else thread_var

        def _build_m0():
            _, warp_n_idx, warp_m_idx = emitter.extract_thread_binding(thread_binding)
            a_row = row_base_a + warp_m_idx * segment_rows_a
            b_row = row_base_b + warp_n_idx * segment_rows_b
            return (b_row << 16) | a_row

        if use_gemm_mls and a_from_mls and b_from_mls and _is_shared_like(self.A) and _is_shared_like(self.B):

            @T.prim_func
            def _gemm_bs_mls_mls() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_local_dtype)
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                emitter.ldmatrix_mls_a(A_local, A_region)
                emitter.ldmatrix_mls_b(B_local, B_region)
                emitter.mmac_scale_fp4(
                    A_local,
                    B_local,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_mls_mls, inline_let=True)

        if use_gemm_mls and b_from_mls and is_fragment(self.A) and _is_shared_like(self.B):
            assert is_full_region(A_region), "Fragment input A must be a full region"

            @T.prim_func
            def _gemm_bs_r_mls() -> None:
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                emitter.ldmatrix_mls_b(B_local, B_region)
                emitter.mmac_scale_fp4(
                    A_buf,
                    B_local,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_r_mls, inline_let=True)

        if use_gemm_mls and a_from_mls and _is_shared_like(self.A) and is_fragment(self.B):
            assert is_full_region(B_region), "Fragment input B must be a full region"

            @T.prim_func
            def _gemm_bs_mls_r() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                emitter.ldmatrix_mls_a(A_local, A_region)
                emitter.mmac_scale_fp4(
                    A_local,
                    B_buf,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_mls_r, inline_let=True)

        if use_gemm_mls and b_from_mls and _is_shared_like(self.A) and _is_shared_like(self.B):
            inner_k = emitter.inner_k_per_warp()

            @T.prim_func
            def _gemm_bs_s_mls() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_local_dtype)
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                emitter.ldmatrix_mls_b(B_local, B_region)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_a_fullk(A_local, A_region, ki)
                emitter.mmac_scale_fp4(
                    A_local,
                    B_local,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_s_mls, inline_let=True)

        if _is_shared_like(self.A) and _is_shared_like(self.B):
            inner_k = emitter.inner_k_per_warp()

            @T.prim_func
            def _gemm_bs_ss() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_local_dtype)
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_a_fullk(A_local, A_region, ki)
                    emitter.ldmatrix_b_fullk(B_local, B_region, ki)
                emitter.mmac_scale_fp4(
                    A_local,
                    B_local,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_ss, inline_let=True)

        if _is_shared_like(self.A) and is_fragment(self.B):
            assert is_full_region(B_region), "Fragment input B must be a full region"
            inner_k = emitter.inner_k_per_warp()

            @T.prim_func
            def _gemm_bs_sr() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_a_fullk(A_local, A_region, ki)
                emitter.mmac_scale_fp4(
                    A_local,
                    B_buf,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_sr, inline_let=True)

        if is_fragment(self.A) and _is_shared_like(self.B):
            assert is_full_region(A_region), "Fragment input A must be a full region"
            inner_k = emitter.inner_k_per_warp()

            @T.prim_func
            def _gemm_bs_rs() -> None:
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_local_dtype)
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_b_fullk(B_local, B_region, ki)
                emitter.mmac_scale_fp4(
                    A_buf,
                    B_local,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_rs, inline_let=True)

        if is_fragment(self.A) and is_fragment(self.B):
            assert is_full_region(A_region), "Fragment input A must be a full region"
            assert is_full_region(B_region), "Fragment input B must be a full region"

            @T.prim_func
            def _gemm_bs_rr() -> None:
                if dynamic_clear_accum and clear_accum:
                    T.clear(C_buf)
                emitter.mmac_scale_fp4(
                    A_buf,
                    B_buf,
                    C_buf,
                    m0_wave_base=_build_m0(),
                    row_layout_a=row_layout_a,
                    row_layout_b=row_layout_b,
                    gran_m=gran_m,
                    gran_ka=gran_ka,
                    gran_n=gran_n,
                    gran_kb=gran_kb,
                    scale_shape_ka=scale_ka,
                    scale_shape_kb=scale_kb,
                    scale_format_b=scale_format_b,
                    real_ab_type=meta.real_ab_type,
                    clear_accum=static_clear_accum,
                )

            return _Simplify(_gemm_bs_rr, inline_let=True)

        raise ValueError(f"Unsupported HCU gemm_blockscaled operand scopes: A={self.A.scope()}, B={self.B.scope()}")

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        _ = layout_map
        _ = mbar_phase_expr
        if not target_is_hcu(target):
            raise ValueError("GemmHCUMMAC lowering requires an HCU target")

        thread_nums = int(thread_bounds.extent)
        meta = _resolve_hcu_mls_meta(self.gemm_node, self.A, self.B, thread_nums, target)
        a_from_mls = int(meta.a_from_mls)
        b_from_mls = int(meta.b_from_mls)
        b_from_async_copy_linear = int(meta.b_from_async_copy_linear)
        mmac_trans_c = bool(meta.trans_c)
        fp4_mmac_mode = meta.mmac_mode
        warp_m, warp_n, warp_k, _m_per_warp, min_n_per_warp = _compute_hcu_warp_partition(self, thread_nums, target, meta)
        emitter = _make_hcu_emitter(
            self,
            warp_m,
            warp_n,
            warp_k,
            target,
            thread_var,
            _thread_bounds_min(thread_bounds),
            fp4_mmac_mode=fp4_mmac_mode,
            min_n_per_warp=min_n_per_warp,
            mmac_k_dim=int(meta.mmac_k),
        )

        k_pack = emitter.k_pack
        a_dtype = self.a_dtype
        b_dtype = self.b_dtype
        a_mls_local_dtype = _mls_local_dtype(a_dtype, fp4_mmac_mode=fp4_mmac_mode, use_tf32=self.use_tf32)
        b_mls_local_dtype = _mls_local_dtype(b_dtype, fp4_mmac_mode=fp4_mmac_mode, use_tf32=self.use_tf32)
        inner_k = emitter.inner_k_per_warp()
        block_K = emitter.chunk
        micro_size_k = emitter.micro_size_k
        local_size_a = emitter.local_size_a
        local_size_b = emitter.local_size_b

        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion
        A_buf = A_region.buffer
        B_buf = B_region.buffer
        C_buf = C_region.buffer
        clear_accum = self.clear_accum

        assert block_K >= micro_size_k * k_pack, f"block_K ({block_K}) must be >= micro_size_k ({micro_size_k}) * k_pack ({k_pack})"
        assert block_K % (micro_size_k * k_pack) == 0, (
            f"block_K ({block_K}) must be divisible by micro_size_k ({micro_size_k}) * k_pack ({k_pack})"
        )
        assert is_full_region(C_region), "Fragment output C must be a full region"

        a_shared_mls = a_from_mls and _is_shared_like(self.A)
        b_shared_mls = b_from_mls and _is_shared_like(self.B)
        use_gemm_mls = a_shared_mls or b_shared_mls
        use_b_linear_ds_read = b_from_async_copy_linear and not is_fragment(self.B)
        if use_gemm_mls:
            element_bits = int(meta.gemm_element_bits)
            ds_atom_k = 256 // element_bits
            if micro_size_k * k_pack != ds_atom_k:
                raise ValueError(f"gemm_mls requires mmac_k * kPack to match ds_read atom K={ds_atom_k}, got {micro_size_k} * {k_pack}")
            if warp_k != 1:
                raise ValueError("gemm_mls does not support warp on K")
        if use_b_linear_ds_read:
            if b_from_mls:
                raise ValueError("HCU gemm: B cannot be both MLS-fed and async-copy-linear")
            if a_shared_mls:
                raise NotImplementedError("HCU gemm: A MLS + B async-copy-linear is not implemented")
            if self.trans_B:
                raise ValueError("HCU gemm: B async-copy-linear only supports non-transposed B")
            if k_pack != 1 or warp_k != 1:
                raise ValueError("HCU gemm: B async-copy-linear requires kPack == 1 and warp_k == 1")
            if self.use_tf32 or fp4_mmac_mode != "native":
                raise ValueError("HCU gemm: B async-copy-linear only supports native fp16/bf16 MMAC")
            b_dtype_name = str(self.B.dtype).lower()
            if "float16" not in b_dtype_name and "bfloat16" not in b_dtype_name:
                raise ValueError("HCU gemm: B async-copy-linear only supports fp16/bf16")

        if a_shared_mls and b_shared_mls:

            @T.prim_func
            def _gemm_mls_mls() -> None:
                A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_mls_local_dtype)
                B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_mls_local_dtype)
                emitter.ldmatrix_mls_a(A_local, A_region)
                emitter.ldmatrix_mls_b(B_local, B_region)
                # Both full-K fragments live in registers. Keep their MMAC
                # indices constant to avoid dynamic register indexing.
                for ki in T.unroll(0, inner_k):
                    emitter.mmac(A_local, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

            return _Simplify(_gemm_mls_mls, inline_let=True)

        elif b_shared_mls:
            if is_fragment(self.A):
                assert is_full_region(A_region), "Fragment input A must be a full region"

                @T.prim_func
                def _gemm_r_mls() -> None:
                    B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_mls_local_dtype)
                    emitter.ldmatrix_mls_b(B_local, B_region)
                    for ki in T.serial(0, inner_k):
                        emitter.mmac(A_buf, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_r_mls, inline_let=True)

            elif _is_shared_like(self.A):

                @T.prim_func
                def _gemm_s_mls() -> None:
                    A_local = T.alloc_local(emitter.local_elems_a(), a_dtype)
                    B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_mls_local_dtype)
                    emitter.ldmatrix_mls_b(B_local, B_region)
                    for ki in T.serial(0, inner_k):
                        emitter.ldmatrix_a(A_local, A_region, ki)
                        emitter.mmac(A_local, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_s_mls, inline_let=True)

            raise ValueError(f"Unsupported A scope for HCU gemm_mls: {self.A.scope()}")

        elif a_shared_mls:
            if is_fragment(self.B):
                assert is_full_region(B_region), "Fragment input B must be a full region"

                @T.prim_func
                def _gemm_mls_r() -> None:
                    A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_mls_local_dtype)
                    emitter.ldmatrix_mls_a(A_local, A_region)
                    for ki in T.serial(0, inner_k):
                        emitter.mmac(A_local, B_buf, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_mls_r, inline_let=True)

            if _is_shared_like(self.B):

                @T.prim_func
                def _gemm_mls_s() -> None:
                    A_local = T.alloc_local(emitter.local_elems_a(full_k=True), a_mls_local_dtype)
                    B_local = T.alloc_local(emitter.local_elems_b(), b_dtype)
                    emitter.ldmatrix_mls_a(A_local, A_region)
                    for ki in T.serial(0, inner_k):
                        emitter.ldmatrix_b(B_local, B_region, ki)
                        emitter.mmac(A_local, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_mls_s, inline_let=True)

            raise ValueError(f"Unsupported B scope for HCU gemm_mls: {self.B.scope()}")

        elif use_b_linear_ds_read:
            if is_fragment(self.A):
                assert is_full_region(A_region), "Fragment input A must be a full region"

                @T.prim_func
                def _gemm_r_b_linear() -> None:
                    B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_dtype)
                    emitter.ldmatrix_b_linear(B_local, B_region)
                    for ki in T.serial(0, inner_k):
                        emitter.mmac(A_buf, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_r_b_linear, inline_let=True)

            if _is_shared_like(self.A):

                @T.prim_func
                def _gemm_s_b_linear() -> None:
                    A_local = T.alloc_local(emitter.local_elems_a(), a_dtype)
                    B_local = T.alloc_local(emitter.local_elems_b(full_k=True), b_dtype)
                    emitter.ldmatrix_b_linear(B_local, B_region)
                    for ki in T.serial(0, inner_k):
                        emitter.ldmatrix_a(A_local, A_region, ki)
                        emitter.mmac(A_local, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

                return _Simplify(_gemm_s_b_linear, inline_let=True)

            raise ValueError(f"Unsupported A scope for HCU B async-copy-linear gemm: {self.A.scope()}")

        elif _is_shared_like(self.A) and _is_shared_like(self.B):

            @T.prim_func
            def _gemm_ss() -> None:
                A_local = T.alloc_local(emitter.warp_rows * local_size_a * k_pack, a_dtype)
                B_local = T.alloc_local(emitter.warp_cols * local_size_b * k_pack, b_dtype)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_a(A_local, A_region, ki)
                    emitter.ldmatrix_b(B_local, B_region, ki)
                    emitter.mmac(A_local, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

            return _Simplify(_gemm_ss, inline_let=True)

        elif _is_shared_like(self.A) and is_fragment(self.B):
            assert is_full_region(B_region), "Fragment input B must be a full region"

            @T.prim_func
            def _gemm_sr() -> None:
                A_local = T.alloc_local(emitter.warp_rows * local_size_a * k_pack, a_dtype)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_a(A_local, A_region, ki)
                    emitter.mmac(A_local, B_buf, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

            return _Simplify(_gemm_sr, inline_let=True)

        elif is_fragment(self.A) and _is_shared_like(self.B):
            assert is_full_region(A_region), "Fragment input A must be a full region"

            @T.prim_func
            def _gemm_rs() -> None:
                B_local = T.alloc_local(emitter.warp_cols * local_size_b * k_pack, b_dtype)
                for ki in T.serial(0, inner_k):
                    emitter.ldmatrix_b(B_local, B_region, ki)
                    emitter.mmac(A_buf, B_local, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

            return _Simplify(_gemm_rs, inline_let=True)

        elif is_fragment(self.A) and is_fragment(self.B):
            assert is_full_region(A_region), "Fragment input A must be a full region"
            assert is_full_region(B_region), "Fragment input B must be a full region"

            @T.prim_func
            def _gemm_rr() -> None:
                for ki in T.serial(0, inner_k):
                    emitter.mmac(A_buf, B_buf, C_buf, ki, trans_c=mmac_trans_c, clear_accum=clear_accum)

            return _Simplify(_gemm_rr, inline_let=True)

        raise ValueError(f"Unsupported HCU gemm operand scopes: A={self.A.scope()}, B={self.B.scope()}")

    def is_gemm_ss(self) -> bool:
        return _is_shared_like(self.A) and _is_shared_like(self.B)

    def is_gemm_sr(self) -> bool:
        return _is_shared_like(self.A) and is_fragment(self.B)

    def is_gemm_rs(self) -> bool:
        return is_fragment(self.A) and _is_shared_like(self.B)

    def is_gemm_rr(self) -> bool:
        return is_fragment(self.A) and is_fragment(self.B)


class GemmHCUMMACBlockScaled(GemmBlockScaledMixin, GemmHCUMMAC):
    """HCU lowering for the official ``GemmBlockScaledNode`` contract."""

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        _ = mbar_phase_expr
        if not target_is_hcu(target):
            raise ValueError("GemmHCUMMACBlockScaled lowering requires an HCU target")
        if not arith.Analyzer().can_prove_equal(self.sf_k_start, 0):
            raise ValueError("HCU gemm_blockscaled currently supports only k_start=0")
        return self._lower_blockscaled(layout_map, target, thread_bounds, thread_var)
