# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""HCU BF16 Conv3d kernels and scheduling helpers."""

import math

import tilelang as tl
import tilelang.hcu.language as T
import tilelang.language as tl_lang

from perf.convolution.conv_wasp import (
    A_FREE_PING as _BASE_A_FREE_PING,
    A_FREE_PONG as _BASE_A_FREE_PONG,
    A_READY_PING as _BASE_A_READY_PING,
    A_READY_PONG as _BASE_A_READY_PONG,
    A1_FREE_PING as _BASE_A1_FREE_PING,
    A1_FREE_PONG as _BASE_A1_FREE_PONG,
    A1_READY_PING as _BASE_A1_READY_PING,
    A1_READY_PONG as _BASE_A1_READY_PONG,
    B_FREE_PING as _BASE_B_FREE_PING,
    B_FREE_PONG as _BASE_B_FREE_PONG,
    B_READY_PING as _BASE_B_READY_PING,
    B_READY_PONG as _BASE_B_READY_PONG,
    CONV_WASP_PASS_CONFIGS,
    CONV_WASP_SOURCE,
)
from perf.gemm.gemm_wasp import (
    MLS_CONSUMER_MAX_NREG_3BR,
)

_ABARRIER_SLOT_OFFSET = 1
A_FREE_PING = _BASE_A_FREE_PING + _ABARRIER_SLOT_OFFSET
A_FREE_PONG = _BASE_A_FREE_PONG + _ABARRIER_SLOT_OFFSET
A_READY_PING = _BASE_A_READY_PING + _ABARRIER_SLOT_OFFSET
A_READY_PONG = _BASE_A_READY_PONG + _ABARRIER_SLOT_OFFSET
B_FREE_PING = _BASE_B_FREE_PING + _ABARRIER_SLOT_OFFSET
B_FREE_PONG = _BASE_B_FREE_PONG + _ABARRIER_SLOT_OFFSET
B_READY_PING = _BASE_B_READY_PING + _ABARRIER_SLOT_OFFSET
B_READY_PONG = _BASE_B_READY_PONG + _ABARRIER_SLOT_OFFSET
A1_FREE_PING = _BASE_A1_FREE_PING + _ABARRIER_SLOT_OFFSET
A1_FREE_PONG = _BASE_A1_FREE_PONG + _ABARRIER_SLOT_OFFSET
A1_READY_PING = _BASE_A1_READY_PING + _ABARRIER_SLOT_OFFSET
A1_READY_PONG = _BASE_A1_READY_PONG + _ABARRIER_SLOT_OFFSET


BF16_STORE_SOURCE = r"""
namespace bf16_wasp {

TL_DEVICE uint16_t float_to_bf16_bits(float v) {
  auto pk = __builtin_hcu_cvt_pk_bf16_f32(v, 0.0f, false);
  return static_cast<uint16_t>(__builtin_bit_cast(uint32_t, pk) & 0xFFFFu);
}

TL_DEVICE uint32_t pack_two_floats_to_bf16x2(float v0, float v1) {
  auto pk = __builtin_hcu_cvt_pk_bf16_f32(v0, v1, false);
  return __builtin_bit_cast(uint32_t, pk);
}

TL_DEVICE float bf16_bits_to_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  return __builtin_bit_cast(float, u);
}

template <int BlockM, int BlockN, bool HasBias, bool CheckM, bool CheckN>
TL_DEVICE void store_bf16_matrix(const float *src, const void *bias_ptr_v,
                                 void *dst_v, int stride, int rows,
                                 int m_base, int n_base, int wave_base) {
  const auto *bias_ptr = static_cast<const uint16_t *>(bias_ptr_v);
  auto *dst = static_cast<uint16_t *>(dst_v);
  static_assert(BlockM == 64 || BlockM == 128);
  static_assert(BlockN == 128 || BlockN == 256);
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomCols = WaveN / 32;
  constexpr int Atoms = (WaveM / 32) * AtomCols;
  constexpr int AtomsPerBatch = 2;
  static_assert(Atoms % AtomsPerBatch == 0);

  const int wave = ::tl::get_warp_id() - wave_base;
  const int lane = ::tl::get_lane_id();
  const int wm = wave % 2, wn = wave / 2;

  float bias_vals[AtomCols * 2];
  if constexpr (HasBias) {
    const int col_lane = (lane & 15) * 2;
    ::tl::static_for<0, AtomCols, 1>{}([&](auto ca) {
      const int n0 = n_base + wn * WaveN + ca.value * 32 + col_lane;
      const int n1 = n0 + 1;
      bias_vals[ca.value * 2 + 0] = (!CheckN || n0 < stride) ? bf16_bits_to_float(bias_ptr[n0]) : 0.0f;
      bias_vals[ca.value * 2 + 1] = (!CheckN || n1 < stride) ? bf16_bits_to_float(bias_ptr[n1]) : 0.0f;
    });
  }

  uint32_t packed_u32[8 * AtomsPerBatch];
  ::tl::static_for<0, Atoms / AtomsPerBatch, 1>{}([&](auto batch) {
    ::tl::static_for<0, AtomsPerBatch * 8, 1>{}([&](auto pair_j) {
      constexpr int p0 = batch.value * AtomsPerBatch * 16 + pair_j.value * 2;
      constexpr int p1 = p0 + 1;
      constexpr int row_span = 16 * AtomCols;
      constexpr int s0 = (p0 / row_span) * row_span
                       + ((p0 % 16) / 8) * (8 * AtomCols)
                       + ((p0 % row_span) / 16) * 8
                       + (p0 % 2) * 4 + ((p0 % 8) / 2);
      constexpr int s1 = (p1 / row_span) * row_span
                       + ((p1 % 16) / 8) * (8 * AtomCols)
                       + ((p1 % row_span) / 16) * 8
                       + (p1 % 2) * 4 + ((p1 % 8) / 2);
      float v0 = src[s0];
      float v1 = src[s1];
      if constexpr (HasBias) {
        constexpr int c0 = ((p0 / 16) % AtomCols) * 2 + (p0 % 2);
        constexpr int c1 = ((p1 / 16) % AtomCols) * 2 + (p1 % 2);
        v0 += bias_vals[c0];
        v1 += bias_vals[c1];
      }
      packed_u32[pair_j.value] = pack_two_floats_to_bf16x2(v0, v1);
    });
    ::tl::static_for<0, AtomsPerBatch, 1>{}([&](auto j) {
      constexpr int atom = batch.value * AtomsPerBatch + j.value;
      const int m = m_base + wm * WaveM + (atom / AtomCols) * 32;
      const int n = n_base + wn * WaveN + (atom % AtomCols) * 32;
      const int mf = CheckM ? conv_wasp::scalar_store_filter<32>(m + 32 - rows) : 0;
      const int nf = CheckN ? conv_wasp::scalar_store_filter<32>(n + 32 - stride) : 0;
      const auto resource = ::tl::mls::make_mls_resource(
          static_cast<const void *>(dst + static_cast<int64_t>(m) * stride + n),
          stride, nf, mf, ::tl::mls::detail::mfmt_traits<4>::value);
      const auto data = *reinterpret_cast<const ::tl::int32x8_t *>(packed_u32 + j.value * 8);
      __builtin_hcu_matrix_store_32x32_b16(data, resource, 0, true, true, false, false);
    });
    __builtin_amdgcn_sched_barrier(0);
  });
}

template <int BlockM, int BlockN, bool HasBias, bool CheckM, bool CheckN>
TL_DEVICE void store_bf16_m32(const float *src, const void *bias_ptr_v,
                              void *dst_v, int stride, int rows,
                              int m_base, int n_base, int wave_base) {
  const auto *bias_ptr = static_cast<const uint16_t *>(bias_ptr_v);
  auto *dst = static_cast<uint16_t *>(dst_v);
  static_assert(BlockM == 32 && BlockN == 128);
  const int wave = ::tl::get_warp_id() - wave_base;
  const int lane = ::tl::get_lane_id();
  const int wm = wave % 2, wn = wave / 2;
  const int row_base = m_base + wm * 16 + (lane >> 4);
  const int col_base = n_base + wn * 64 + (lane & 15) * 2;

  float bias_vals[4];
  if constexpr (HasBias) {
    ::tl::static_for<0, 2, 1>{}([&](auto ca) {
      const int n0 = col_base + ca.value * 32;
      const int n1 = n0 + 1;
      bias_vals[ca.value * 2 + 0] = (!CheckN || n0 < stride) ? bf16_bits_to_float(bias_ptr[n0]) : 0.0f;
      bias_vals[ca.value * 2 + 1] = (!CheckN || n1 < stride) ? bf16_bits_to_float(bias_ptr[n1]) : 0.0f;
    });
  }

  ::tl::static_for<0, 2, 1>{}([&](auto col_atom) {
    const int n = col_base + col_atom.value * 32;
    ::tl::static_for<0, 4, 1>{}([&](auto r) {
      const int m = row_base + r.value * 4;
      if (!CheckM || m < rows) {
        constexpr int s0 = col_atom.value * 8 + r.value;
        constexpr int s1 = col_atom.value * 8 + 4 + r.value;
        float v0 = src[s0];
        float v1 = src[s1];
        if constexpr (HasBias) {
          v0 += bias_vals[col_atom.value * 2 + 0];
          v1 += bias_vals[col_atom.value * 2 + 1];
        }
        uint16_t *row_ptr = dst + static_cast<int64_t>(m) * stride + n;
        if (!CheckN || n + 2 <= stride) {
          *reinterpret_cast<uint32_t *>(row_ptr) = pack_two_floats_to_bf16x2(v0, v1);
        } else if (n < stride) {
          row_ptr[0] = float_to_bf16_bits(v0);
        }
      }
    });
  });
}

}  // namespace bf16_wasp
"""


def _triple(v: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if type(v) is int:
        return (v, v, v)
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(type(part) is not int for part in v):
        raise ValueError(f"expected int or three integers, got {v}")
    return tuple(v)


def conv3d_out_shape(
    D: int,
    H: int,
    W: int,
    kernel_size: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
) -> tuple[int, int, int]:
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    od = (D + 2 * pd - dd * (kd - 1) - 1) // sd + 1
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return od, oh, ow


def is_zerocopy_patchembed(
    D: int,
    H: int,
    W: int,
    kernel_size: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
) -> bool:
    return kernel_size == (D, H, W) and stride == kernel_size and padding == (0, 0, 0) and dilation == (1, 1, 1)


def _map_tile_id_py(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _map_tile_id_tir(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = T.min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = T.min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _select_adaptive_tile_layout(m_tiles, n_tiles, grid_x, full_m, full_n, active_tiles):
    if m_tiles <= 1 or n_tiles <= 1 or active_tiles <= grid_x:
        return "row", 1
    candidates = [("row", 1)]
    s_gm_f = math.sqrt(grid_x * full_n / full_m)
    for s in {max(1, min(m_tiles, math.floor(s_gm_f))), max(1, min(m_tiles, math.ceil(s_gm_f)))}:
        candidates.append(("group_m", s))
    s_gn_f = math.sqrt(grid_x * full_m / full_n)
    for s in {max(1, min(n_tiles, math.floor(s_gn_f))), max(1, min(n_tiles, math.ceil(s_gn_f)))}:
        candidates.append(("group_n", s))

    best = ("row", 1)
    best_vol = None
    for kind, gs in candidates:
        vol = 0
        for wave_start in range(0, active_tiles, grid_x):
            ms, ns = set(), set()
            for tid in range(wave_start, min(wave_start + grid_x, active_tiles)):
                tm, tn = _map_tile_id_py(tid, m_tiles, n_tiles, kind, gs)
                ms.add(tm)
                ns.add(tn)
            vol += len(ms) * full_m + len(ns) * full_n
        if best_vol is None or vol < best_vol:
            best_vol = vol
            best = (kind, gs)
    return best


def _plan_tail_balance(total_blocks, num_persistent_blocks, block_M, block_N, use_tail_balance, num_stages, allow_m64=True):
    """Plan a two-level or tail-only split for a partial persistent round."""
    if not (use_tail_balance and num_stages in (2, 4) and block_M == 256 and block_N in (128, 256)):
        return None
    n1_waves, rem_tiles = divmod(total_blocks, num_persistent_blocks)
    if rem_tiles == 0:
        return None
    candidates = ((64, 128), (128, 128)) if allow_m64 else ((128, 128),)
    for l2_block_m, l2_block_n in candidates:
        if block_M % l2_block_m != 0 or block_N % l2_block_n != 0:
            continue
        sub_m, sub_n = block_M // l2_block_m, block_N // l2_block_n
        factor = sub_m * sub_n
        if factor > 1 and rem_tiles * factor <= num_persistent_blocks:
            return dict(
                n1_waves=n1_waves,
                n1_tiles=n1_waves * num_persistent_blocks,
                rem_tiles=rem_tiles,
                l2_block_m=l2_block_m,
                l2_half_m=l2_block_m // 2,
                l2_block_n=l2_block_n,
                sub_m=sub_m,
                sub_n=sub_n,
                factor=factor,
                n2_tiles=rem_tiles * factor,
                lo_only=(n1_waves == 0),
            )
    return None


@tl.jit(
    out_idx=[-1],
    pass_configs={**CONV_WASP_PASS_CONFIGS, tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
)
def gemm_bf16_wasp_bias(
    M: int,
    N: int,
    K: int,
    *,
    block_M: int = 256,
    block_N: int = 128,
    block_K: int = 64,
    num_stages: int = 2,
    num_persistent_blocks: int = 48,
    has_bias: bool = True,
    use_tail_balance: bool = True,
    group_oc_tiles_on_die: bool = False,
    bypass_l1_a: bool = True,
    bypass_l1_b: bool = True,
    use_s_barrier: bool = True,
):
    """Compile a BF16 GEMM with fused bias and a persistent pipeline."""
    if block_M not in (64, 128, 256) or block_N not in (128, 256) or block_K not in (32, 64, 128):
        raise ValueError(f"unsupported tile ({block_M}, {block_N}, {block_K})")
    if not use_s_barrier or num_stages != 2:
        raise ValueError("BF16 WASP requires use_s_barrier=True and num_stages=2")
    if num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be positive")
    if num_stages * (block_M + block_N) * block_K * 2 > 131072:
        raise ValueError("BF16 WASP shared memory footprint exceeds limit")

    threads = 768
    num_producer_waves = 4
    num_consumer_waves_per_group = 4
    num_consumer_waves = 8
    producer_tx = 256
    consumer0_tx = 512

    dtype = "bfloat16"
    accum_dtype = "float32"

    steps = (K + block_K - 1) // block_K
    full_k_pairs = steps // 2
    m_blocks = tl.cdiv(M, block_M)
    n_blocks = tl.cdiv(N, block_N)
    total_blocks = m_blocks * n_blocks

    tail_plan = _plan_tail_balance(total_blocks, num_persistent_blocks, block_M, block_N, use_tail_balance, num_stages, allow_m64=True)
    lo_only = tail_plan is not None and tail_plan["lo_only"]
    if lo_only:
        grid_size = tail_plan["n2_tiles"]
    else:
        grid_size = min(num_persistent_blocks, total_blocks)
    l1_limit = tail_plan["n1_tiles"] if tail_plan is not None else total_blocks
    full_rounds, last_round_ctas = divmod(l1_limit, grid_size)

    group_oc_tiles_on_die = group_oc_tiles_on_die and n_blocks > 1 and grid_size >= 4 and grid_size % 2 == 0
    if use_tail_balance and not lo_only and not group_oc_tiles_on_die:
        tile_layout_kind, tile_group_size = _select_adaptive_tile_layout(m_blocks, n_blocks, grid_size, block_M, block_N, l1_limit)
    else:
        tile_layout_kind, tile_group_size = "row", 1

    half_M = block_M // 2
    check_m = M % block_M != 0
    check_n = N % block_N != 0
    eff_bps_a = bypass_l1_a and (K % 8 == 0)
    eff_bps_b = bypass_l1_b and (K % 8 == 0)
    mls_ann_a = {"no_implicit_async_commit_wait": T.int32(1), **({"bypass_l1": T.int32(1)} if eff_bps_a else {})}
    mls_ann_b = {"no_implicit_async_commit_wait": T.int32(1), **({"bypass_l1": T.int32(1)} if eff_bps_b else {})}
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1}

    stage_mask = num_stages - 1
    phase_shift = 1
    period_mask = 2 * num_stages - 1

    l1_store_fn = (
        f"bf16_wasp::store_bf16_m32<{half_M}, {block_N}, {int(has_bias)}, {int(check_m)}, {int(check_n)}>"
        if half_M == 32
        else f"bf16_wasp::store_bf16_matrix<{half_M}, {block_N}, {int(has_bias)}, {int(check_m)}, {int(check_n)}>"
    )
    if tail_plan is not None:
        l2_half_m = tail_plan["l2_half_m"]
        l2_bn = tail_plan["l2_block_n"]
        l2_store_fn = (
            f"bf16_wasp::store_bf16_m32<{l2_half_m}, {l2_bn}, {int(has_bias)}, {int(check_m)}, {int(check_n)}>"
            if l2_half_m == 32
            else f"bf16_wasp::store_bf16_matrix<{l2_half_m}, {l2_bn}, {int(has_bias)}, {int(check_m)}, {int(check_n)}>"
        )
    else:
        l2_store_fn = None

    @T.macro
    def wait_slot(barrier, phase):
        T.call_extern("tl::abarrier_wait_poll", barrier, phase, dtype="void")

    @T.macro
    def producer_step(
        A,
        B,
        A0_shared,
        A1_shared,
        B_shared,
        m_base,
        n_base,
        cur_half_m,
        step_idx,
        phase_base,
        rendezvous,
    ):
        gstep = phase_base + step_idx
        slot = gstep & stage_mask
        phase = (gstep >> phase_shift) & 1
        k_base = step_idx * block_K
        wait_slot(A_FREE_PING + slot * 2, phase)
        T.abarrier_seq(A_READY_PING + slot * 2)
        T.matrix_load(A[m_base, k_base], A0_shared[slot, :, :], annotations=mls_ann_a)
        T.abarrier_arrive(A_READY_PING + slot * 2)

        wait_slot(B_FREE_PING + slot * 2, phase)
        T.abarrier_seq(B_READY_PING + slot * 2)
        T.matrix_load(B[n_base, k_base], B_shared[slot, :, :], annotations=mls_ann_b)
        T.abarrier_arrive(B_READY_PING + slot * 2)

        wait_slot(A1_FREE_PING + slot * 2, phase)
        T.abarrier_seq(A1_READY_PING + slot * 2)
        T.matrix_load(A[m_base + cur_half_m, k_base], A1_shared[slot, :, :], annotations=mls_ann_a)
        T.abarrier_arrive(A1_READY_PING + slot * 2)
        if rendezvous:
            T.sched_barrier(0)
            T.sync_warp()
            T.sched_barrier(0)

    @T.macro
    def produce_tile(A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, phase_base):
        for step_idx in T.unroll(2 * min(full_k_pairs, 1)):
            producer_step(A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, step_idx, phase_base, False)
        if full_k_pairs > 1:
            for pair in T.Serial(1, full_k_pairs, annotations={"tl.hcu_loop_unroll_disable": True}):
                producer_step(A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, pair * 2, phase_base, False)
                producer_step(A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, pair * 2 + 1, phase_base, True)
        if steps % 2:
            producer_step(A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, steps - 1, phase_base, False)

    @T.macro
    def read_slot(a_shared, b_shared, a_frag, b_frag, slot, phase, a_free, a_ready, weight_first):
        if weight_first:
            wait_slot(B_READY_PING + slot * 2, phase)
            T.ds_read_format(b_shared[slot, :, :], b_frag, alt=2)
            T.abarrier_arrive(B_FREE_PING + slot * 2)
            wait_slot(a_ready + slot * 2, phase)
            T.ds_read_format(a_shared[slot, :, :], a_frag)
            T.abarrier_arrive(a_free + slot * 2)
        else:
            wait_slot(a_ready + slot * 2, phase)
            T.ds_read_format(a_shared[slot, :, :], a_frag)
            T.abarrier_arrive(a_free + slot * 2)
            wait_slot(B_READY_PING + slot * 2, phase)
            T.ds_read_format(b_shared[slot, :, :], b_frag, alt=2)
            T.abarrier_arrive(B_FREE_PING + slot * 2)

    @T.macro
    def consume_cta_pair(
        a_shared,
        b_shared,
        a,
        b,
        a_pong,
        b_pong,
        accum,
        a_free,
        a_ready,
        is_c1,
        ping_step,
        first,
        next_pair,
    ):
        pong_step = ping_step + 1
        read_slot(a_shared, b_shared, a, b, ping_step & 1, (ping_step >> 1) & 1, a_free, a_ready, is_c1)
        T.call_extern("tl::set_prio<3>", dtype="void")
        if not is_c1 and not first:
            T.sync_warp()
        T.sched_barrier(0)
        T.gemm(a, b, accum, clear_accum=first, transpose_B=True, k_pack=1, annotations=mmac_annotations)
        T.call_extern("tl::set_prio<0>", dtype="void")
        T.sched_barrier(0)
        read_slot(a_shared, b_shared, a_pong, b_pong, pong_step & 1, (pong_step >> 1) & 1, a_free, a_ready, is_c1)
        if is_c1:
            T.call_extern("tl::set_prio<1>", dtype="void")
        else:
            T.call_extern("tl::set_prio<2>", dtype="void")
        T.gemm(a_pong, b_pong, accum, transpose_B=True, k_pack=1, annotations=mmac_annotations)
        if is_c1 and next_pair:
            T.sched_barrier(0)
            T.sync_warp()
            T.sched_barrier(0)
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def consumer_group_tile(
        A_half_shared,
        B_shared,
        A_frag,
        B_frag,
        C_loc,
        Bias,
        C_out,
        m_base,
        n_base,
        cur_half_m,
        k_base_step,
        is_c1,
        store_fn_name,
    ):
        a_off = cur_half_m if is_c1 else 0
        wave_base = 8 if is_c1 else 4
        m_store = m_base + a_off
        a_free = A1_FREE_PING if is_c1 else A_FREE_PING
        a_ready = A1_READY_PING if is_c1 else A_READY_PING

        if full_k_pairs:
            a_pong = T.alloc_fragment(A_frag.shape, dtype)
            b_pong = T.alloc_fragment(B_frag.shape, dtype)
            consume_cta_pair(
                A_half_shared,
                B_shared,
                A_frag,
                B_frag,
                a_pong,
                b_pong,
                C_loc,
                a_free,
                a_ready,
                is_c1,
                k_base_step,
                True,
                full_k_pairs > 1,
            )
            loop_end = full_k_pairs - 1 if is_c1 else full_k_pairs
            if loop_end > 1:
                for pair in T.Serial(1, loop_end, annotations={"tl.hcu_loop_unroll_disable": True}):
                    consume_cta_pair(
                        A_half_shared,
                        B_shared,
                        A_frag,
                        B_frag,
                        a_pong,
                        b_pong,
                        C_loc,
                        a_free,
                        a_ready,
                        is_c1,
                        k_base_step + pair * 2,
                        False,
                        True,
                    )
            if is_c1 and full_k_pairs > 1:
                consume_cta_pair(
                    A_half_shared,
                    B_shared,
                    A_frag,
                    B_frag,
                    a_pong,
                    b_pong,
                    C_loc,
                    a_free,
                    a_ready,
                    is_c1,
                    k_base_step + (full_k_pairs - 1) * 2,
                    False,
                    False,
                )
        if steps % 2:
            s_last = k_base_step + steps - 1
            read_slot(
                A_half_shared,
                B_shared,
                A_frag,
                B_frag,
                s_last & stage_mask,
                (s_last >> phase_shift) & 1,
                a_free,
                a_ready,
                is_c1,
            )
            T.gemm(A_frag, B_frag, C_loc, clear_accum=(steps == 1), transpose_B=True, k_pack=1, annotations=mmac_annotations)
        T.sched_barrier(0)

        T.call_extern(
            store_fn_name,
            C_loc.access_ptr("r"),
            Bias.access_ptr("r"),
            C_out.access_ptr("w"),
            N,
            M,
            m_store,
            n_base,
            wave_base,
            dtype="void",
        )

    @T.prim_func
    def _gemm_bf16_wasp(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(grid_size, threads=threads) as raw_block_id:
            tx = T.get_thread_binding()
            block_id = (raw_block_id & 1) * (grid_size // 2) + (raw_block_id >> 1) if group_oc_tiles_on_die else raw_block_id
            l1_iters = full_rounds + T.if_then_else(block_id < last_round_ctas, 1, 0) if last_round_ctas else full_rounds

            if lo_only:
                if group_oc_tiles_on_die:
                    l2_n_tiles = n_blocks * tail_plan["sub_n"]
                    lo_m_base = (block_id // l2_n_tiles) * tail_plan["l2_block_m"]
                    lo_n_base = (block_id % l2_n_tiles) * tail_plan["l2_block_n"]
                else:
                    parent_tid = block_id // tail_plan["factor"]
                    sub_id = block_id % tail_plan["factor"]
                    lo_m_base = (parent_tid // n_blocks) * block_M + (sub_id // tail_plan["sub_n"]) * tail_plan["l2_block_m"]
                    lo_n_base = (parent_tid % n_blocks) * block_N + (sub_id % tail_plan["sub_n"]) * tail_plan["l2_block_n"]

            alloc_half_m = tail_plan["l2_half_m"] if (tail_plan is not None and tail_plan["lo_only"]) else half_M
            alloc_block_n = tail_plan["l2_block_n"] if (tail_plan is not None and tail_plan["lo_only"]) else block_N
            a0_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), dtype)
            a1_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), dtype)
            b_shared = T.alloc_shared((num_stages, alloc_block_n, block_K), dtype)
            if tail_plan is not None and not tail_plan["lo_only"]:
                a0_l2_shared = T.view(a0_shared, (num_stages * (half_M // tail_plan["l2_half_m"]), tail_plan["l2_half_m"], block_K))
                a1_l2_shared = T.view(a1_shared, (num_stages * (half_M // tail_plan["l2_half_m"]), tail_plan["l2_half_m"], block_K))
                b_l2_shared = T.view(b_shared, (num_stages * (block_N // tail_plan["l2_block_n"]), tail_plan["l2_block_n"], block_K))

            A_c0 = T.alloc_fragment((half_M, block_K), dtype)
            B_c0 = T.alloc_fragment((block_N, block_K), dtype)
            C_loc0 = T.alloc_fragment((half_M, block_N), accum_dtype)

            A_c1 = T.alloc_fragment((half_M, block_K), dtype)
            B_c1 = T.alloc_fragment((block_N, block_K), dtype)
            C_loc1 = T.alloc_fragment((half_M, block_N), accum_dtype)

            if tail_plan is not None:
                l2_hm = tail_plan["l2_half_m"]
                l2_bn = tail_plan["l2_block_n"]
                A_l2_c0 = T.alloc_fragment((l2_hm, block_K), dtype)
                B_l2_c0 = T.alloc_fragment((l2_bn, block_K), dtype)
                C_l2_0 = T.alloc_fragment((l2_hm, l2_bn), accum_dtype)

                A_l2_c1 = T.alloc_fragment((l2_hm, block_K), dtype)
                B_l2_c1 = T.alloc_fragment((l2_bn, block_K), dtype)
                C_l2_1 = T.alloc_fragment((l2_hm, l2_bn), accum_dtype)

            T.abarrier_init(A_FREE_PING, num_consumer_waves_per_group)
            T.abarrier_init(A_READY_PING, num_producer_waves)
            T.abarrier_init(A_FREE_PONG, num_consumer_waves_per_group)
            T.abarrier_init(A_READY_PONG, num_producer_waves)
            T.abarrier_init(A1_FREE_PING, num_consumer_waves_per_group)
            T.abarrier_init(A1_READY_PING, num_producer_waves)
            T.abarrier_init(A1_FREE_PONG, num_consumer_waves_per_group)
            T.abarrier_init(A1_READY_PONG, num_producer_waves)
            T.abarrier_init(B_FREE_PING, num_consumer_waves)
            T.abarrier_init(B_READY_PING, num_producer_waves)
            T.abarrier_init(B_FREE_PONG, num_consumer_waves)
            T.abarrier_init(B_READY_PONG, num_producer_waves)
            with T.attr(0, "pragma_import_c", CONV_WASP_SOURCE + BF16_STORE_SOURCE):
                T.sync_warp()

            if tx < producer_tx:
                T.set_max_nreg(16, 0)
                if lo_only:
                    produce_tile(A, B, a0_shared, a1_shared, b_shared, lo_m_base, lo_n_base, l2_hm, 0)
                else:
                    for block_iter in T.Serial(l1_iters):
                        raw_tid = block_iter * grid_size + block_id
                        by, bx = _map_tile_id_tir(raw_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = by * block_M
                        n_base = bx * block_N
                        pbase = (block_iter * steps) & period_mask
                        produce_tile(A, B, a0_shared, a1_shared, b_shared, m_base, n_base, half_M, pbase)
                    if tail_plan is not None and not tail_plan["lo_only"] and block_id < tail_plan["n2_tiles"]:
                        T.sync_warp()
                        l2_bm, l2_bn, l2_hm = tail_plan["l2_block_m"], tail_plan["l2_block_n"], tail_plan["l2_half_m"]
                        parent_tid = tail_plan["n1_tiles"] + block_id // tail_plan["factor"]
                        sub_id = block_id % tail_plan["factor"]
                        p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = p_by * block_M + (sub_id // tail_plan["sub_n"]) * l2_bm
                        n_base = p_bx * block_N + (sub_id % tail_plan["sub_n"]) * l2_bn
                        pbase = (l1_iters * steps) & period_mask
                        produce_tile(A, B, a0_l2_shared, a1_l2_shared, b_l2_shared, m_base, n_base, l2_hm, pbase)

            elif tx < consumer0_tx:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(A_FREE_PING)
                T.abarrier_arrive(A_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)

                if lo_only:
                    consumer_group_tile(
                        a0_shared,
                        b_shared,
                        A_l2_c0,
                        B_l2_c0,
                        C_l2_0,
                        Bias,
                        C,
                        lo_m_base,
                        lo_n_base,
                        l2_hm,
                        0,
                        False,
                        l2_store_fn,
                    )
                else:
                    for block_iter in T.Serial(l1_iters):
                        raw_tid = block_iter * grid_size + block_id
                        by, bx = _map_tile_id_tir(raw_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = by * block_M
                        n_base = bx * block_N
                        pbase = (block_iter * steps) & period_mask
                        consumer_group_tile(
                            a0_shared,
                            b_shared,
                            A_c0,
                            B_c0,
                            C_loc0,
                            Bias,
                            C,
                            m_base,
                            n_base,
                            half_M,
                            pbase,
                            False,
                            l1_store_fn,
                        )
                    if tail_plan is not None and not tail_plan["lo_only"] and block_id < tail_plan["n2_tiles"]:
                        T.sync_warp()
                        l2_bm, l2_bn, l2_hm = tail_plan["l2_block_m"], tail_plan["l2_block_n"], tail_plan["l2_half_m"]
                        parent_tid = tail_plan["n1_tiles"] + block_id // tail_plan["factor"]
                        sub_id = block_id % tail_plan["factor"]
                        p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = p_by * block_M + (sub_id // tail_plan["sub_n"]) * l2_bm
                        n_base = p_bx * block_N + (sub_id % tail_plan["sub_n"]) * l2_bn
                        pbase = (l1_iters * steps) & period_mask
                        consumer_group_tile(
                            a0_l2_shared,
                            b_l2_shared,
                            A_l2_c0,
                            B_l2_c0,
                            C_l2_0,
                            Bias,
                            C,
                            m_base,
                            n_base,
                            l2_hm,
                            pbase,
                            False,
                            l2_store_fn,
                        )

            else:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(A1_FREE_PING)
                T.abarrier_arrive(A1_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)

                if lo_only:
                    consumer_group_tile(
                        a1_shared,
                        b_shared,
                        A_l2_c1,
                        B_l2_c1,
                        C_l2_1,
                        Bias,
                        C,
                        lo_m_base,
                        lo_n_base,
                        l2_hm,
                        0,
                        True,
                        l2_store_fn,
                    )
                else:
                    for block_iter in T.Serial(l1_iters):
                        raw_tid = block_iter * grid_size + block_id
                        by, bx = _map_tile_id_tir(raw_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = by * block_M
                        n_base = bx * block_N
                        pbase = (block_iter * steps) & period_mask
                        consumer_group_tile(
                            a1_shared,
                            b_shared,
                            A_c1,
                            B_c1,
                            C_loc1,
                            Bias,
                            C,
                            m_base,
                            n_base,
                            half_M,
                            pbase,
                            True,
                            l1_store_fn,
                        )
                    if tail_plan is not None and not tail_plan["lo_only"] and block_id < tail_plan["n2_tiles"]:
                        T.sync_warp()
                        l2_bm, l2_bn, l2_hm = tail_plan["l2_block_m"], tail_plan["l2_block_n"], tail_plan["l2_half_m"]
                        parent_tid = tail_plan["n1_tiles"] + block_id // tail_plan["factor"]
                        sub_id = block_id % tail_plan["factor"]
                        p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = p_by * block_M + (sub_id // tail_plan["sub_n"]) * l2_bm
                        n_base = p_bx * block_N + (sub_id % tail_plan["sub_n"]) * l2_bn
                        pbase = (l1_iters * steps) & period_mask
                        consumer_group_tile(
                            a1_l2_shared,
                            b_l2_shared,
                            A_l2_c1,
                            B_l2_c1,
                            C_l2_1,
                            Bias,
                            C,
                            m_base,
                            n_base,
                            l2_hm,
                            pbase,
                            True,
                            l2_store_fn,
                        )

    return _gemm_bf16_wasp.with_attr("global_symbol", "_gemm_bf16_wasp_s_barrier")


def _make_general_conv3d_prim_func(
    N: int,
    IC: int,
    D: int,
    H: int,
    W: int,
    OC: int,
    kernel_size: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
    has_bias: bool = True,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 512,
    k_pack: int = 2,
    swizzle_panel: int = 8,
    double_lds: bool = True,
):
    KD, KH, KW = kernel_size
    SD, SH, SW = stride
    PD, PH, PW = padding
    DD, DH, DW = dilation
    OD, OH, OW = conv3d_out_shape(D, H, W, kernel_size, stride, padding, dilation)

    M = N * OD * OH * OW
    K = IC * KD * KH * KW
    OD_OH_OW = OD * OH * OW
    OH_OW = OH * OW
    KD_KH_KW = KD * KH * KW
    KH_KW = KH * KW

    total_k_tiles = (K + block_K - 1) // block_K
    dtype = "bfloat16"
    accum_dtype = "float32"

    @tl_lang.macro
    def load_a_tile(X, dst, by, k_tile_idx):
        for i, j in tl_lang.Parallel(block_M, block_K):
            m = by * block_M + i
            k = k_tile_idx * block_K + j
            n_idx = m // OD_OH_OW
            m_rem = m % OD_OH_OW
            od_idx = m_rem // OH_OW
            m_rem2 = m_rem % OH_OW
            oh_idx = m_rem2 // OW
            ow_idx = m_rem2 % OW

            ci_idx = k // KD_KH_KW
            k_rem = k % KD_KH_KW
            kd_idx = k_rem // KH_KW
            k_rem2 = k_rem % KH_KW
            kh_idx = k_rem2 // KW
            kw_idx = k_rem2 % KW

            id_idx = od_idx * SD - PD + kd_idx * DD
            ih_idx = oh_idx * SH - PH + kh_idx * DH
            iw_idx = ow_idx * SW - PW + kw_idx * DW

            in_bounds = (
                (m < M) and (k < K) and (id_idx >= 0) and (id_idx < D) and (ih_idx >= 0) and (ih_idx < H) and (iw_idx >= 0) and (iw_idx < W)
            )
            dst[i, j] = tl_lang.if_then_else(
                in_bounds,
                X[n_idx, ci_idx, id_idx, ih_idx, iw_idx],
                tl_lang.cast(0, dtype),
            )

    @tl_lang.macro
    def load_b_tile(W_flat, dst, bx, k_tile_idx):
        tl_lang.copy(W_flat[bx * block_N, k_tile_idx * block_K], dst, coalesced_width=8)

    @tl_lang.macro
    def run_k_loop_double_lds(X, W_flat, C_local, bx, by, k_start, k_len):
        A_s0 = tl_lang.alloc_shared((block_M, block_K), dtype)
        A_s1 = tl_lang.alloc_shared((block_M, block_K), dtype)
        B_s0 = tl_lang.alloc_shared((block_N, block_K), dtype)
        B_s1 = tl_lang.alloc_shared((block_N, block_K), dtype)
        A_reg = tl_lang.alloc_fragment((block_M, block_K), dtype)
        B_reg = tl_lang.alloc_fragment((block_N, block_K), dtype)

        if k_len > 0:
            load_a_tile(X, A_s0, by, k_start)
            load_b_tile(W_flat, B_s0, bx, k_start)
            tl_lang.sync_threads()

            for ko in tl_lang.serial(k_len - 1):
                load_a_tile(X, A_reg, by, k_start + ko + 1)
                load_b_tile(W_flat, B_reg, bx, k_start + ko + 1)
                tl_lang.sched_barrier()
                if (ko & 1) == 0:
                    tl_lang.gemm(A_s0, B_s0, C_local, k_pack=k_pack, transpose_B=True)
                    tl_lang.sched_barrier()
                    tl_lang.copy(A_reg, A_s1)
                    tl_lang.copy(B_reg, B_s1)
                else:
                    tl_lang.gemm(A_s1, B_s1, C_local, k_pack=k_pack, transpose_B=True)
                    tl_lang.sched_barrier()
                    tl_lang.copy(A_reg, A_s0)
                    tl_lang.copy(B_reg, B_s0)
                tl_lang.sync_threads()

            if ((k_len - 1) & 1) == 0:
                tl_lang.gemm(A_s0, B_s0, C_local, k_pack=k_pack, transpose_B=True)
            else:
                tl_lang.gemm(A_s1, B_s1, C_local, k_pack=k_pack, transpose_B=True)

    @tl_lang.macro
    def run_k_loop_single_lds(X, W_flat, C_local, bx, by, k_start, k_len):
        A_s = tl_lang.alloc_shared((block_M, block_K), dtype)
        B_s = tl_lang.alloc_shared((block_N, block_K), dtype)
        A_reg = tl_lang.alloc_fragment((block_M, block_K), dtype)
        B_reg = tl_lang.alloc_fragment((block_N, block_K), dtype)

        if k_len > 0:
            load_a_tile(X, A_s, by, k_start)
            load_b_tile(W_flat, B_s, bx, k_start)
            tl_lang.sync_threads()

            for ko in tl_lang.serial(k_len - 1):
                load_a_tile(X, A_reg, by, k_start + ko + 1)
                load_b_tile(W_flat, B_reg, bx, k_start + ko + 1)
                tl_lang.sched_barrier()
                tl_lang.gemm(A_s, B_s, C_local, k_pack=k_pack, transpose_B=True)
                tl_lang.sync_threads()
                tl_lang.copy(A_reg, A_s)
                tl_lang.copy(B_reg, B_s)
                tl_lang.sync_threads()

            tl_lang.gemm(A_s, B_s, C_local, k_pack=k_pack, transpose_B=True)

    if has_bias:

        @tl_lang.prim_func
        def conv3d_general_bias(
            X: tl_lang.Tensor((N, IC, D, H, W), dtype),
            Weight: tl_lang.Tensor((OC, IC, KD, KH, KW), dtype),
            Bias: tl_lang.Tensor((OC,), dtype),
            Y: tl_lang.Tensor((N, OC, OD, OH, OW), dtype),
        ):
            with tl_lang.Kernel(tl_lang.ceildiv(OC, block_N), tl_lang.ceildiv(M, block_M), threads=threads) as (bx, by):
                if swizzle_panel > 0:
                    tl_lang.use_swizzle(panel_size=swizzle_panel)
                C_local = tl_lang.alloc_fragment((block_M, block_N), accum_dtype)
                W_flat = tl_lang.Tensor((OC, K), dtype, Weight.data)
                tl_lang.clear(C_local)
                if double_lds:
                    run_k_loop_double_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)
                else:
                    run_k_loop_single_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)

                for i, j in tl_lang.Parallel(block_M, block_N):
                    m = by * block_M + i
                    oc_idx = bx * block_N + j
                    if m < M and oc_idx < OC:
                        n_idx = m // OD_OH_OW
                        m_rem = m % OD_OH_OW
                        od_idx = m_rem // OH_OW
                        m_rem2 = m_rem % OH_OW
                        oh_idx = m_rem2 // OW
                        ow_idx = m_rem2 % OW
                        val = C_local[i, j] + tl_lang.cast(Bias[oc_idx], accum_dtype)
                        Y[n_idx, oc_idx, od_idx, oh_idx, ow_idx] = tl_lang.cast(val, dtype)

        return conv3d_general_bias
    else:

        @tl_lang.prim_func
        def conv3d_general_nobias(
            X: tl_lang.Tensor((N, IC, D, H, W), dtype),
            Weight: tl_lang.Tensor((OC, IC, KD, KH, KW), dtype),
            Y: tl_lang.Tensor((N, OC, OD, OH, OW), dtype),
        ):
            with tl_lang.Kernel(tl_lang.ceildiv(OC, block_N), tl_lang.ceildiv(M, block_M), threads=threads) as (bx, by):
                if swizzle_panel > 0:
                    tl_lang.use_swizzle(panel_size=swizzle_panel)
                C_local = tl_lang.alloc_fragment((block_M, block_N), accum_dtype)
                W_flat = tl_lang.Tensor((OC, K), dtype, Weight.data)
                tl_lang.clear(C_local)
                if double_lds:
                    run_k_loop_double_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)
                else:
                    run_k_loop_single_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)

                for i, j in tl_lang.Parallel(block_M, block_N):
                    m = by * block_M + i
                    oc_idx = bx * block_N + j
                    if m < M and oc_idx < OC:
                        n_idx = m // OD_OH_OW
                        m_rem = m % OD_OH_OW
                        od_idx = m_rem // OH_OW
                        m_rem2 = m_rem % OH_OW
                        oh_idx = m_rem2 // OW
                        ow_idx = m_rem2 % OW
                        Y[n_idx, oc_idx, od_idx, oh_idx, ow_idx] = tl_lang.cast(C_local[i, j], dtype)

        return conv3d_general_nobias


def select_bf16_auto_schedule(M: int, N: int, K: int, num_cus: int) -> dict:
    """Select the BF16 tile and tail-balance configuration."""
    block_N = 128
    block_K = 64
    num_stages = 2
    use_tail_balance = True
    block_M = 256

    m_blocks = (M + block_M - 1) // block_M
    n_blocks = (N + block_N - 1) // block_N
    die_swizzle = num_cus >= 96 and (m_blocks * n_blocks) >= num_cus
    if num_cus == 96 and (M, N, K) == (784, 1152, 1536):
        die_swizzle = True

    return dict(
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_stages=num_stages,
        use_tail_balance=use_tail_balance,
        group_oc_tiles_on_die=die_swizzle,
        use_s_barrier=True,
    )
