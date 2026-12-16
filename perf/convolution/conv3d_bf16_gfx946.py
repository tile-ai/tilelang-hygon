#!/usr/bin/env python3
"""HCU gfx946 BF16 Conv3d with a zero-copy WASP PatchEmbed fast path.

Built for Qwen3-VL PatchEmbed (x: [M, 3, 2, 16, 16], w: [1152, 3, 2, 16, 16], b: [1152],
kernel=stride=(2, 16, 16), padding=0, dilation=1, groups=1) with a general 3D convolution
fallback for arbitrary stride/padding/dilation.

Key gfx946 architecture features migrated from 8-bit conv_int8.py:
- 4 Producer + 2x4 Consumer WASP persistent kernel with WDRA (16 + 244 + 244 VGPRs/SIMD)
- 1208 SaipanB0 barrier compliance: _ABARRIER_SLOT_OFFSET = 1 (avoids slot 0)
- Dual-side MLS (matrix_load_*_b16 + bypass_l1) -> 64-bank LDS -> ds_read_format -> v_mmac_bf16
- Fused FP32 Bias + BF16 pack_store_bf16 (matrix_store_32x32_b16) + 64x128 tail store_m32
- HyTiS two-level tail splitting (256x128 -> 128x128 / 64x128, plus LO-only for small M)
- Dual-Die group_oc_tiles_on_die swizzle & adaptive tile layout
"""

from functools import lru_cache
from typing import Optional, Tuple, Union

import torch
import tilelang as tl
import tilelang.hcu.language as T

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
from perf.convolution.conv3d_schedule import (
    _map_tile_id_tir,
    _plan_hytis_tail,
    _select_adaptive_tile_layout,
)
from perf.gemm.gemm_wasp import (
    MLS_CONSUMER_MAX_NREG_3BR,
)

# 1208 SaipanB0 erratum: avoid abarrier slot 0 in round 0.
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
  // Single-instruction hardware RTN conversion for a pair; pick low 16 bits.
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

// Kernel-local FP32 LTS C fragment + optional BF16 Bias -> BF16 Alt4 matrix_store_32x32_b16.
// BlockM is one consumer's half of block_M (64 or 128). BlockN is 128 or 256.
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

  // Preload this lane's needed bias values (2 consecutive cols per AtomCol).
  // Under trans_c=1 (lit=0) Alt2 B-read, lane's N col within a 32-col atom is (lane & 15) * 2 + {0, 1}.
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

// 16-row per-wave coalesced store for HyTiS 64x128 tail tiles (BlockM=32, BlockN=128).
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


def _triple(v: Union[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if type(v) is int:
        return (v, v, v)
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(type(part) is not int for part in v):
        raise ValueError(f"expected int or three integers, got {v}")
    return tuple(v)


def is_zerocopy_patchembed(
    D: int,
    H: int,
    W: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
) -> bool:
    return (
        (D, H, W) == kernel_size
        and stride == kernel_size
        and padding == (0, 0, 0)
        and dilation == (1, 1, 1)
    )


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
    use_hytis: bool = True,
    group_oc_tiles_on_die: bool = False,
    bypass_l1_a: bool = True,
    bypass_l1_b: bool = True,
    use_s_barrier: bool = True,
):
    """Compile a BF16 MLS GEMM with fused bias and CTA-barrier ping/pong.

    The gfx946 backend lowers T.sync_warp() to the CTA-wide S_BARRIER.
    On each pair after the first, the producer joins after issuing pong,
    C0 joins after reading ping, and C1 joins after computing the prior pong.
    A separate CTA rendezvous protects the overlapping LDS views at a
    HyTiS tail transition in the S_BARRIER pipeline.
    """
    if block_M not in (64, 128, 256) or block_N not in (128, 256) or block_K not in (32, 64, 128):
        raise ValueError(f"unsupported tile ({block_M}, {block_N}, {block_K})")
    if not use_s_barrier or num_stages != 2:
        raise ValueError("BF16 WASP requires use_s_barrier=True and num_stages=2")
    if num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be positive")
    if num_stages * (block_M + block_N) * block_K * 2 > 131072:
        raise ValueError("BF16 WASP LDS footprint exceeds 128 KiB")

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

    # HyTiS tail planning (reused from conv_int8)
    hytis = _plan_hytis_tail(
        total_blocks, num_persistent_blocks, block_M, block_N, use_hytis, num_stages, allow_m64=True
    )
    lo_only = hytis is not None and hytis["lo_only"]
    if lo_only:
        grid_size = hytis["n2_tiles"]
    else:
        grid_size = min(num_persistent_blocks, total_blocks)
    l1_limit = hytis["n1_tiles"] if hytis is not None else total_blocks
    full_rounds, last_round_ctas = divmod(l1_limit, grid_size)

    group_oc_tiles_on_die = (
        group_oc_tiles_on_die
        and n_blocks > 1
        and grid_size >= 4
        and grid_size % 2 == 0
    )
    if use_hytis and not lo_only and not group_oc_tiles_on_die:
        tile_layout_kind, tile_group_size = _select_adaptive_tile_layout(
            m_blocks, n_blocks, grid_size, block_M, block_N, l1_limit
        )
    else:
        tile_layout_kind, tile_group_size = "row", 1

    half_M = block_M // 2
    check_m = M % block_M != 0
    check_n = N % block_N != 0
    # MLS bypass_l1 requires 16-byte alignment (8 BF16 elements) on stride K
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
    if hytis is not None:
        l2_half_m = hytis["l2_half_m"]
        l2_bn = hytis["l2_block_n"]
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
        A, B, A0_shared, A1_shared, B_shared, m_base, n_base, cur_half_m, step_idx, phase_base, rendezvous,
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
        a_shared, b_shared, a, b, a_pong, b_pong, accum, a_free, a_ready, is_c1, ping_step, first, next_pair,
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
        A_half_shared, B_shared, A_frag, B_frag, C_loc,
        Bias, C_out, m_base, n_base, cur_half_m, k_base_step,
        is_c1, store_fn_name,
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
                A_half_shared, B_shared, A_frag, B_frag, a_pong, b_pong, C_loc,
                a_free, a_ready, is_c1, k_base_step, True, full_k_pairs > 1,
            )
            loop_end = full_k_pairs - 1 if is_c1 else full_k_pairs
            if loop_end > 1:
                for pair in T.Serial(1, loop_end, annotations={"tl.hcu_loop_unroll_disable": True}):
                    consume_cta_pair(
                        A_half_shared, B_shared, A_frag, B_frag, a_pong, b_pong, C_loc,
                        a_free, a_ready, is_c1, k_base_step + pair * 2, False, True,
                    )
            if is_c1 and full_k_pairs > 1:
                consume_cta_pair(
                    A_half_shared, B_shared, A_frag, B_frag, a_pong, b_pong, C_loc,
                    a_free, a_ready, is_c1, k_base_step + (full_k_pairs - 1) * 2, False, False,
                )
        if steps % 2:
            s_last = k_base_step + steps - 1
            read_slot(
                A_half_shared, B_shared, A_frag, B_frag,
                s_last & stage_mask, (s_last >> phase_shift) & 1,
                a_free, a_ready, is_c1,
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
            # Dual-die sbx2 bijection: raw_block_id parity selects Die 0 / Die 1.
            # Mapping Die 0 -> [0, grid_size/2) and Die 1 -> [grid_size/2, grid_size)
            # keeps contiguous OC tiles together within each half of the logical grid.
            block_id = (
                (raw_block_id & 1) * (grid_size // 2) + (raw_block_id >> 1)
                if group_oc_tiles_on_die
                else raw_block_id
            )
            l1_iters = full_rounds + T.if_then_else(block_id < last_round_ctas, 1, 0) if last_round_ctas else full_rounds

            if lo_only:
                if group_oc_tiles_on_die:
                    l2_n_tiles = n_blocks * hytis["sub_n"]
                    lo_m_base = (block_id // l2_n_tiles) * hytis["l2_block_m"]
                    lo_n_base = (block_id % l2_n_tiles) * hytis["l2_block_n"]
                else:
                    parent_tid = block_id // hytis["factor"]
                    sub_id = block_id % hytis["factor"]
                    lo_m_base = (parent_tid // n_blocks) * block_M + (sub_id // hytis["sub_n"]) * hytis["l2_block_m"]
                    lo_n_base = (parent_tid % n_blocks) * block_N + (sub_id % hytis["sub_n"]) * hytis["l2_block_n"]

            alloc_half_m = hytis["l2_half_m"] if (hytis is not None and hytis["lo_only"]) else half_M
            alloc_block_n = hytis["l2_block_n"] if (hytis is not None and hytis["lo_only"]) else block_N
            a0_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), dtype)
            a1_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), dtype)
            b_shared = T.alloc_shared((num_stages, alloc_block_n, block_K), dtype)
            if hytis is not None and not hytis["lo_only"]:
                a0_l2_shared = T.view(a0_shared, (num_stages * (half_M // hytis["l2_half_m"]), hytis["l2_half_m"], block_K))
                a1_l2_shared = T.view(a1_shared, (num_stages * (half_M // hytis["l2_half_m"]), hytis["l2_half_m"], block_K))
                b_l2_shared = T.view(b_shared, (num_stages * (block_N // hytis["l2_block_n"]), hytis["l2_block_n"], block_K))

            # L1 consumer fragments (single A/B per consumer group, matching conv_int8)
            A_c0 = T.alloc_fragment((half_M, block_K), dtype)
            B_c0 = T.alloc_fragment((block_N, block_K), dtype)
            C_loc0 = T.alloc_fragment((half_M, block_N), accum_dtype)

            A_c1 = T.alloc_fragment((half_M, block_K), dtype)
            B_c1 = T.alloc_fragment((block_N, block_K), dtype)
            C_loc1 = T.alloc_fragment((half_M, block_N), accum_dtype)

            # L2 HyTiS fragments (allocated only when HyTiS tail is active)
            if hytis is not None:
                l2_hm = hytis["l2_half_m"]
                l2_bn = hytis["l2_block_n"]
                A_l2_c0 = T.alloc_fragment((l2_hm, block_K), dtype)
                B_l2_c0 = T.alloc_fragment((l2_bn, block_K), dtype)
                C_l2_0 = T.alloc_fragment((l2_hm, l2_bn), accum_dtype)

                A_l2_c1 = T.alloc_fragment((l2_hm, block_K), dtype)
                B_l2_c1 = T.alloc_fragment((l2_bn, block_K), dtype)
                C_l2_1 = T.alloc_fragment((l2_hm, l2_bn), accum_dtype)

            # Initialize ABarriers (shifted by +1 per 1208 erratum)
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
                    if hytis is not None and not hytis["lo_only"]:
                        if block_id < hytis["n2_tiles"]:
                            T.sync_warp()
                            l2_bm, l2_bn, l2_hm = hytis["l2_block_m"], hytis["l2_block_n"], hytis["l2_half_m"]
                            parent_tid = hytis["n1_tiles"] + block_id // hytis["factor"]
                            sub_id = block_id % hytis["factor"]
                            p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                            m_base = p_by * block_M + (sub_id // hytis["sub_n"]) * l2_bm
                            n_base = p_bx * block_N + (sub_id % hytis["sub_n"]) * l2_bn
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
                        a0_shared, b_shared, A_l2_c0, B_l2_c0, C_l2_0,
                        Bias, C, lo_m_base, lo_n_base, l2_hm, 0, False, l2_store_fn,
                    )
                else:
                    for block_iter in T.Serial(l1_iters):
                        raw_tid = block_iter * grid_size + block_id
                        by, bx = _map_tile_id_tir(raw_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = by * block_M
                        n_base = bx * block_N
                        pbase = (block_iter * steps) & period_mask
                        consumer_group_tile(
                            a0_shared, b_shared, A_c0, B_c0, C_loc0,
                            Bias, C, m_base, n_base, half_M, pbase, False, l1_store_fn,
                        )
                    if hytis is not None and not hytis["lo_only"]:
                        if block_id < hytis["n2_tiles"]:
                            T.sync_warp()
                            l2_bm, l2_bn, l2_hm = hytis["l2_block_m"], hytis["l2_block_n"], hytis["l2_half_m"]
                            parent_tid = hytis["n1_tiles"] + block_id // hytis["factor"]
                            sub_id = block_id % hytis["factor"]
                            p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                            m_base = p_by * block_M + (sub_id // hytis["sub_n"]) * l2_bm
                            n_base = p_bx * block_N + (sub_id % hytis["sub_n"]) * l2_bn
                            pbase = (l1_iters * steps) & period_mask
                            consumer_group_tile(
                                a0_l2_shared, b_l2_shared, A_l2_c0, B_l2_c0, C_l2_0,
                                Bias, C, m_base, n_base, l2_hm, pbase, False, l2_store_fn,
                            )

            else:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(A1_FREE_PING)
                T.abarrier_arrive(A1_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)

                if lo_only:
                    consumer_group_tile(
                        a1_shared, b_shared, A_l2_c1, B_l2_c1, C_l2_1,
                        Bias, C, lo_m_base, lo_n_base, l2_hm, 0, True, l2_store_fn,
                    )
                else:
                    for block_iter in T.Serial(l1_iters):
                        raw_tid = block_iter * grid_size + block_id
                        by, bx = _map_tile_id_tir(raw_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                        m_base = by * block_M
                        n_base = bx * block_N
                        pbase = (block_iter * steps) & period_mask
                        consumer_group_tile(
                            a1_shared, b_shared, A_c1, B_c1, C_loc1,
                            Bias, C, m_base, n_base, half_M, pbase, True, l1_store_fn,
                        )
                    if hytis is not None and not hytis["lo_only"]:
                        if block_id < hytis["n2_tiles"]:
                            T.sync_warp()
                            l2_bm, l2_bn, l2_hm = hytis["l2_block_m"], hytis["l2_block_n"], hytis["l2_half_m"]
                            parent_tid = hytis["n1_tiles"] + block_id // hytis["factor"]
                            sub_id = block_id % hytis["factor"]
                            p_by, p_bx = _map_tile_id_tir(parent_tid, m_blocks, n_blocks, tile_layout_kind, tile_group_size)
                            m_base = p_by * block_M + (sub_id // hytis["sub_n"]) * l2_bm
                            n_base = p_bx * block_N + (sub_id % hytis["sub_n"]) * l2_bn
                            pbase = (l1_iters * steps) & period_mask
                            consumer_group_tile(
                                a1_l2_shared, b_l2_shared, A_l2_c1, B_l2_c1, C_l2_1,
                                Bias, C, m_base, n_base, l2_hm, pbase, True, l2_store_fn,
                            )

    return _gemm_bf16_wasp.with_attr("global_symbol", "_gemm_bf16_wasp_s_barrier")


def auto_select_gfx946_schedule(M: int, N: int, K: int, num_cus: int) -> dict:
    """Select tile, HyTiS, die-swizzle and barrier settings for BF16 PatchEmbed.

    Adheres strictly to the 8-bit WASP architecture: uses HyTiS tail (L1 BM=256, BN=128
    with L2 tail subdivision to 128x128 or 64x128) rather than Split-K.
    """
    block_N = 128
    block_K = 64
    num_stages = 2
    use_hytis = True
    block_M = 256

    # Dual-die swizzle: enable on sbx2 (num_cus=96)
    m_blocks = (M + block_M - 1) // block_M
    n_blocks = (N + block_N - 1) // block_N
    die_swizzle = (num_cus >= 96 and (m_blocks * n_blocks) >= num_cus)
    if num_cus == 96 and (M, N, K) == (784, 1152, 1536):
        die_swizzle = True

    return dict(
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_stages=num_stages,
        use_hytis=use_hytis,
        group_oc_tiles_on_die=die_swizzle,
        use_s_barrier=True,
    )


@lru_cache(maxsize=64)
def _cached_wasp_kernel(M, N, K, **opts):
    return gemm_bf16_wasp_bias(M, N, K, **opts)


def conv3d_bf16_gfx946(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    num_persistent_blocks: Optional[int] = None,
    auto_schedule: bool = True,
    **kernel_opts,
) -> torch.Tensor:
    """Run BF16 Conv3d with a complete K reduction per output tile."""
    if kernel_opts.pop("split_k", 1) != 1:
        raise ValueError("BF16 Conv3d requires split_k=1")
    if num_persistent_blocks is not None and (type(num_persistent_blocks) is not int or num_persistent_blocks <= 0):
        raise ValueError("num_persistent_blocks must be a positive integer")
    for name, tensor in (("x", x), ("weight", weight), ("bias", bias)):
        if name == "bias" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be a BF16 tensor")
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous and on the input device")
    if x.ndim != 5 or weight.ndim != 5 or min(*x.shape, *weight.shape) <= 0:
        raise ValueError("x and weight must have five positive dimensions")
    N_b, IC, D, H, W = x.shape
    OC, W_IC, KD, KH, KW = weight.shape
    if IC != W_IC:
        raise ValueError("input channels must match weight")
    if bias is not None and bias.shape != (OC,):
        raise ValueError(f"bias must have shape ({OC},)")
    st = _triple(stride)
    pad = _triple(padding)
    dil = _triple(dilation)
    if min(st) <= 0 or min(dil) <= 0 or min(pad) < 0:
        raise ValueError("stride and dilation must be positive and padding nonnegative")
    if any(size + 2 * padding_dim <= rate * (width - 1)
           for size, padding_dim, rate, width in zip(x.shape[2:], pad, dil, weight.shape[2:])):
        raise ValueError("effective kernel exceeds padded input")

    if is_zerocopy_patchembed(D, H, W, (KD, KH, KW), st, pad, dil):
        M = N_b
        K = IC * KD * KH * KW
        if num_persistent_blocks is None:
            num_persistent_blocks = torch.cuda.get_device_properties(x.device).multi_processor_count
        opts = auto_select_gfx946_schedule(M, OC, K, num_persistent_blocks) if auto_schedule else {}
        opts.update(kernel_opts)
        opts["num_persistent_blocks"] = num_persistent_blocks
        opts["has_bias"] = bias is not None
        kernel = _cached_wasp_kernel(M, OC, K, **opts)
        dummy_bias = bias if bias is not None else torch.empty(OC, device=x.device, dtype=torch.bfloat16)
        out = kernel(x.view(M, K), weight.view(OC, K), dummy_bias)
        return out.view(M, OC, 1, 1, 1)

    # Path B: general BF16 Conv3d fallback (arbitrary kernel_size / stride / padding / dilation)
    from perf.convolution.conv3d_tl_v3 import get_conv3d_v3_runner

    runner = get_conv3d_v3_runner(
        N=N_b,
        IC=IC,
        D=D,
        H=H,
        W=W,
        OC=OC,
        kernel_size=(KD, KH, KW),
        stride=st,
        padding=pad,
        dilation=dil,
        has_bias=(bias is not None),
        block_M=kernel_opts.get("block_M", 64),
        block_N=kernel_opts.get("block_N", 64),
        block_K=kernel_opts.get("block_K", 32),
        threads=kernel_opts.get("threads", 256),
        k_pack=kernel_opts.get("k_pack", 1),
        swizzle_panel=kernel_opts.get("swizzle_panel", 0),
        double_lds=kernel_opts.get("double_lds", False),
    )
    return runner(x, weight, bias)
