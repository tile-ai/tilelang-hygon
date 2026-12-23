# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""HCU INT8 WASP convolution with FP32 bias/ReLU and optional requantization."""

import math

import tilelang as tl
import tilelang.hcu.language as T
from tilelang import tvm

from perf.convolution.conv_wasp import (
    A_FREE_PING,
    A_FREE_PONG,
    A_READY_PING,
    A_READY_PONG,
    A1_FREE_PING,
    A1_FREE_PONG,
    A1_READY_PING,
    A1_READY_PONG,
    B_FREE_PING,
    B_FREE_PONG,
    B_READY_PING,
    B_READY_PONG,
    CONSUMER_PING_EBAR_ID,
    CONSUMER_PONG_EBAR_ID,
    CONV_WASP_PASS_CONFIGS,
    CONV_WASP_SOURCE,
    EBAR_ID,
    _conv_geometry,
)


_MLS_B8_BYPASS_ALIGNMENT = 16


INT8_STORE_SOURCE = r"""
namespace int8_conv {

using FloatPair = float __attribute__((ext_vector_type(2)));

TL_DEVICE int32_t requant_to_int(float rounded) {
  // Keep this conversion in a full VGPR. gfx946 PMD mis-simulates the
  // SDWA byte destination that the compiler can pick for an INT8 cast.
  int32_t result;
  asm("v_cvt_i32_f32 %0, %1" : "=v"(result) : "v"(rounded));
  return result;
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN, bool HasResidual = false>
TL_DEVICE void dequant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             const ::tl::half_t *res,
                             ::tl::half_t *dst, int stride, int rows, int m_base,
                             int n_base, int wave_base) {
  constexpr int AtomCols = BlockN / 2 / 32;
  static_assert(AtomCols == 2 || AtomCols == 4);
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomRows = WaveM == 16 ? 16 : 32;
  constexpr int AtomElements = AtomRows / 2;
  const int wave = ::tl::get_warp_id() - wave_base;
  int lane = threadIdx.x & 63;
  if constexpr (HasResidual) {
    // Keep lane-derived residual offsets in the epilogue so LLVM does not
    // hoist them across the 244-VGPR main K-loop and spill to scratch.
    asm volatile("" : "+v"(lane));
  }
  const int wm = wave % 2, wn = wave / 2;
  float scales[AtomCols * 2];
  ::tl::static_for<0, AtomCols * 2, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  FloatPair values;
  conv_wasp::pack_store_converted<BlockM, BlockN, 2, CheckM, CheckN, true>(
      dst, stride, rows, m_base, n_base, wave_base, [&](auto source, auto packed) {
        constexpr int atom = packed.value / AtomElements;
        constexpr int k = packed.value % AtomElements;
        constexpr int col = (atom % AtomCols) * 2 + k % 2;
        if constexpr (HasResidual) {
          if constexpr (k % 2 == 0) {
            const int position = m_base + wm * WaveM + (atom / AtomCols) * AtomRows + (k / 2) * 4 + (lane >> 4);
            const int channel = n_base + wn * WaveN + (atom % AtomCols) * 32 + (lane & 15) * 2;
            FloatPair skip = {0.0f, 0.0f};
            if ((!CheckM || position < rows) && (!CheckN || channel < stride)) {
              const auto *ptr = res + static_cast<int64_t>(position) * stride + channel;
              skip[0] = float(ptr[0]);
              if (!CheckN || channel + 1 < stride) skip[1] = float(ptr[1]);
            }
            FloatPair accum = {float(src[source.value]), float(src[source.value + 4])};
            FloatPair scale = {scales[col], scales[col + 1]};
            FloatPair offsets = {bias[col], bias[col + 1]};
            values = __builtin_elementwise_fma(accum, scale, offsets) + skip;
          }
          return static_cast<::tl::half_t>(max(values[k % 2], 0.0f));
        } else {
          float value = fmaf(static_cast<float>(src[source.value]), scales[col], bias[col]);
          return static_cast<::tl::half_t>(max(value, 0.0f));
        }
      });
}

template <bool CheckM, bool CheckN>
TL_DEVICE uint32_t load_residual_4b(const int8_t *res_row_base, int lane_off,
                                    int m_elem, int n_lane, int rows,
                                    int stride) {
  if constexpr (CheckM) {
    if (m_elem >= rows) return 0u;
  }
  uint32_t v = 0u;
  if constexpr (!CheckN) {
    __builtin_memcpy(&v, res_row_base + lane_off, sizeof(uint32_t));
  } else {
    if (n_lane + 4 <= stride) {
      __builtin_memcpy(&v, res_row_base + lane_off, sizeof(uint32_t));
    } else if (n_lane < stride) {
      const int8_t *p = res_row_base + lane_off;
      ::tl::static_for<0, 4, 1>{}([&](auto c) {
        if (n_lane + c.value < stride) {
          v |= static_cast<uint32_t>(static_cast<uint8_t>(p[c.value])) << (c.value * 8);
        }
      });
    }
  }
  return v;
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN, bool HasResidual, bool HasResidualScale>
TL_DEVICE void requant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             float output_inv_scale, float residual_scale, const int8_t *res,
                             int8_t *dst, int stride,
                             int rows, int m_base, int n_base, int wave_base) {
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomCols = WaveN / 64;
  constexpr int AtomRows = WaveM == 16 ? 16 : 32;
  constexpr int RowsPerLane = AtomRows / 4;
  const int wave = ::tl::get_warp_id() - wave_base;
  int lane = threadIdx.x & 63;
  if constexpr (HasResidual) {
    // Keep lane-derived residual offsets in the epilogue so LLVM does not
    // hoist them across the 244-VGPR main K-loop and spill to scratch.
    asm volatile("" : "+v"(lane));
  }
  const int wm = wave % 2, wn = wave / 2;
  const int lane_m = lane >> 4;
  const int lane_n = (lane & 15) * 4;
  const int lane_off = lane_m * stride + lane_n;
  float scales[AtomCols * 4];
  ::tl::static_for<0, AtomCols * 4, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  constexpr int Atoms = (WaveM / AtomRows) * AtomCols;
  uint32_t next_rows[RowsPerLane];
  ::tl::static_for<0, Atoms, 1>{}([&](auto atom) {
    constexpr int row_atom = atom.value / AtomCols;
    constexpr int col_atom = atom.value % AtomCols;
    const int m_atom = m_base + wm * WaveM + row_atom * AtomRows;
    const int n_atom = n_base + wn * WaveN + col_atom * 64;
    ::tl::int32x8_t packed;
    if constexpr (HasResidual) {
      const int n_lane = n_atom + lane_n;
      ::tl::static_for<0, RowsPerLane, 1>{}([&](auto row) {
        const int m_row_base = m_atom + row.value * 4;
        const int m_elem = m_row_base + lane_m;
        const int8_t *res_row_base =
            res + static_cast<int64_t>(m_row_base) * stride + n_atom;
        if constexpr (HasResidualScale && atom.value > 0) {
          packed[row.value] = static_cast<int32_t>(next_rows[row.value]);
        } else {
          packed[row.value] = static_cast<int32_t>(
              load_residual_4b<CheckM, CheckN>(res_row_base, lane_off, m_elem,
                                               n_lane, rows, stride));
        }
      });
      __builtin_amdgcn_sched_barrier(0);
      if constexpr (HasResidualScale && atom.value + 1 < Atoms) {
        const int next_m = m_base + wm * WaveM + ((atom.value + 1) / AtomCols) * AtomRows;
        const int next_n = n_base + wn * WaveN + ((atom.value + 1) % AtomCols) * 64;
        ::tl::static_for<0, RowsPerLane, 1>{}([&](auto row) {
          const int base = next_m + row.value * 4;
          next_rows[row.value] = load_residual_4b<CheckM, CheckN>(
              res + static_cast<int64_t>(base) * stride + next_n, lane_off,
              base + lane_m, next_n + lane_n, rows, stride);
        });
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    ::tl::static_for<0, RowsPerLane, 1>{}([&](auto row) {
      const uint32_t res4 = HasResidual ? static_cast<uint32_t>(packed[row.value]) : 0u;
      if constexpr (HasResidual && HasResidualScale) {
        auto convert_pair = [&](auto col) {
          constexpr int source = ((row_atom * 2 + row.value / 4) * AtomCols + col_atom) * 16
                                 + col.value * 4 + row.value % 4;
          constexpr int scale_col = col_atom * 4 + col.value;
          FloatPair value;
          ::tl::static_for<0, 2, 1>{}([&](auto index) {
            constexpr int channel = scale_col + index.value;
            const int8_t skip = static_cast<int8_t>(res4 >> ((col.value + index.value) * 8));
            float conv = fmaf(float(src[source + index.value * 4]), scales[channel], bias[channel]);
            value[index.value] = fmaf(float(skip), residual_scale, conv);
          });
          FloatPair factors = {residual_scale, output_inv_scale};
          asm("v_pk_mul_f32 %0, %1, %2 op_sel:[0,1]" : "=v"(value) : "v"(value), "s"(factors));
          ::tl::static_for<0, 2, 1>{}([&](auto index) {
            float clamped;
            asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped) : "v"(value[index.value]), "s"(127.0f));
            value[index.value] = nearbyintf(clamped);
          });
          return value;
        };
        FloatPair low = convert_pair(::tl::number<0>{});
        FloatPair high = convert_pair(::tl::number<2>{});
        unsigned bytes;
        asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
            : "v"(low[0]), "v"(low[1]));
        asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
            : "v"(high[0]), "v"(high[1]), "v"(bytes));
        packed[row.value] = bytes;
      } else {
        auto convert = [&](auto col) {
          constexpr int source = ((row_atom * 2 + row.value / 4) * AtomCols + col_atom) * 16
                                 + col.value * 4 + row.value % 4;
          constexpr int scale_col = col_atom * 4 + col.value;
          float value = fmaf(static_cast<float>(src[source]),
                             scales[scale_col], bias[scale_col]);
          if constexpr (HasResidual) {
            const int8_t res_i8 = static_cast<int8_t>((res4 >> (col.value * 8)) & 0xffu);
            value += static_cast<float>(res_i8);
          }
          float clamped;
          asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped)
              : "v"(value * output_inv_scale), "s"(127.0f));
          return nearbyintf(clamped);
        };
        unsigned bytes;
        asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
            : "v"(convert(::tl::number<0>{})), "v"(convert(::tl::number<1>{})));
        asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
            : "v"(convert(::tl::number<2>{})), "v"(convert(::tl::number<3>{})), "v"(bytes));
        packed[row.value] = bytes;
      }
    });
    if constexpr (WaveM == 16) {
      const int n = n_atom + lane_n;
      ::tl::static_for<0, RowsPerLane, 1>{}([&](auto row) {
        const int m = m_atom + lane_m + row.value * 4;
        if ((!CheckM || m < rows) && (!CheckN || n < stride)) {
          const uint32_t bytes = static_cast<uint32_t>(packed[row.value]);
          int8_t *out = dst + static_cast<int64_t>(m) * stride + n;
          if (!CheckN || n + 4 <= stride) {
            __builtin_memcpy(out, &bytes, sizeof(bytes));
          } else {
            ::tl::static_for<0, 4, 1>{}([&](auto col) {
              if (n + col.value < stride) {
                out[col.value] = static_cast<int8_t>((bytes >> (col.value * 8)) & 0xffu);
              }
            });
          }
        }
      });
    } else {
      const int m = m_atom;
      const int n = n_atom;
      // A transposed B8 store atom covers 32 output rows and 64 channels.
      const int mf = CheckM ? conv_wasp::scalar_store_filter<32>(m - rows + 32) : 0;
      const int nf = CheckN ? conv_wasp::scalar_store_filter<64>(n - stride + 64) : 0;
      const uintptr_t address = reinterpret_cast<uintptr_t>(dst) +
                                static_cast<int64_t>(m) * stride + n;
      const auto resource = ::tl::mls::make_mls_resource(
          reinterpret_cast<const void *>(address), stride, nf, mf,
          ::tl::mls::detail::mfmt_traits<4>::value);
      asm volatile("matrix_store_64x32_b8 %0, %1 t r" :: "v"(packed), "s"(resource) : "memory");
      __builtin_amdgcn_sched_barrier(0);
    }
  });
}

} // namespace int8_conv
"""


def _int8_geometry(n, h, w, ic, oc, kernel_size, stride, dilation, padding):
    if any(type(extent) is not int or not 1 <= extent <= 65535 for extent in (n, h, w, ic, oc)):
        raise ValueError("TLS N/H/W/IC/OC must be static integers in [1, 65535]")
    padding, oh, ow = _conv_geometry(h, w, kernel_size, kernel_size, stride, dilation, padding)
    if max(oh, ow) > 65535:
        raise ValueError("TLS output H/W must fit in 16 bits")
    if n * oh * ow > 2**31 - 1:
        raise ValueError("the output pixel count must fit in signed 32 bits")
    if kernel_size * kernel_size * ic * 128**2 > 2**31 - 1:
        raise ValueError("the INT8 reduction can overflow an INT32 accumulator")
    return padding, oh, ow


def _int8_tail_coarse_rects(m_blocks, n_blocks, main_blocks, layout_kind="row", group_size=1):
    """Return <= 3 disjoint coarse-tile rectangles (tm0, tm1, tn0, tn1) uncovered by main_blocks."""
    total_blocks = m_blocks * n_blocks
    if main_blocks >= total_blocks:
        return ()
    rects = []
    if layout_kind == "row":
        r0, c0 = divmod(main_blocks, n_blocks)
        if c0:
            rects.append((r0, r0 + 1, c0, n_blocks))
            if r0 + 1 < m_blocks:
                rects.append((r0 + 1, m_blocks, 0, n_blocks))
        else:
            rects.append((r0, m_blocks, 0, n_blocks))
    elif layout_kind == "group_m":
        band_tiles = group_size * n_blocks
        band_m0 = main_blocks // band_tiles * group_size
        cur_s = min(group_size, m_blocks - band_m0)
        rem = main_blocks % band_tiles
        if rem:
            col0, row_off = divmod(rem, cur_s)
            if row_off:
                rects.append((band_m0 + row_off, band_m0 + cur_s, col0, col0 + 1))
                col0 += 1
            if col0 < n_blocks:
                rects.append((band_m0, band_m0 + cur_s, col0, n_blocks))
            if band_m0 + cur_s < m_blocks:
                rects.append((band_m0 + cur_s, m_blocks, 0, n_blocks))
        else:
            rects.append((band_m0, m_blocks, 0, n_blocks))
    elif layout_kind == "group_n":
        band_tiles = m_blocks * group_size
        band_n0 = main_blocks // band_tiles * group_size
        cur_s = min(group_size, n_blocks - band_n0)
        rem = main_blocks % band_tiles
        if rem:
            row0, col_off = divmod(rem, cur_s)
            if col_off:
                rects.append((row0, row0 + 1, band_n0 + col_off, band_n0 + cur_s))
                row0 += 1
            if row0 < m_blocks:
                rects.append((row0, m_blocks, band_n0, band_n0 + cur_s))
            if band_n0 + cur_s < n_blocks:
                rects.append((0, m_blocks, band_n0 + cur_s, n_blocks))
        else:
            rects.append((0, m_blocks, band_n0, n_blocks))
    else:
        raise ValueError(f"unsupported INT8 tile layout: {layout_kind}")
    return tuple(rects)


def _plan_int8_tail_rects(
    m,
    oc,
    block_m,
    block_n,
    grid_size,
    use_tail_balance,
    use_s_barrier,
    use_dsl_matrix_store,
    dual_producer=False,
    tail_m=128,
    tail_n=128,
    layout_kind="row",
    group_size=1,
    allow_irregular=False,
):
    """Plan fine tail rectangles as (m0, n0, rm, rn, offset, count) tuples plus total fine tile count."""
    if not (
        use_tail_balance
        and use_s_barrier
        and not use_dsl_matrix_store
        and not dual_producer
        and (block_m, block_n) == (256, 256)
        and tail_n in (128, 256)
    ):
        return (), 0
    m_blocks = tl.cdiv(m, block_m)
    n_blocks = tl.cdiv(oc, block_n)
    total_blocks = m_blocks * n_blocks
    full_waves, remainder = divmod(total_blocks, grid_size)
    if not remainder:
        return (), 0
    if not allow_irregular and (layout_kind != "row" or grid_size % n_blocks != 0):
        return (), 0
    main_blocks = full_waves * grid_size
    coarse_rects = _int8_tail_coarse_rects(m_blocks, n_blocks, main_blocks, layout_kind, group_size)
    plan = []
    offset = 0
    for tm0, tm1, tn0, tn1 in coarse_rects:
        m0 = tm0 * block_m
        m1 = min(m, tm1 * block_m)
        n0 = tn0 * block_n
        n1 = min(oc, tn1 * block_n)
        if m1 <= m0 or n1 <= n0:
            continue
        rm = tl.cdiv(m1 - m0, tail_m)
        rn = tl.cdiv(n1 - n0, tail_n)
        count = rm * rn
        plan.append((m0, n0, rm, rn, offset, count))
        offset += count
    if not plan or offset > grid_size:
        return (), 0
    return tuple(plan), offset


_INT8_TAIL_N256_MIN_STEPS_FP16 = 8
_INT8_TAIL_N256_MIN_STEPS_INT8 = 12


def _int8_allow_auto_tail_n256(steps, requantize=False):
    """Gate automatic 2x (tail_n=256) fallback by K-reduction depth.

    Unlike 4x (128x128) tail balancing, 2x (128x256) halves A loads and MMACs
    while keeping full 32 KiB B loads per K-step and duplicating the tail loop.
    PMD sbx2 measurements show 2x tail balancing wins once K is deep enough to
    amortize tail-transition and I-cache overhead (steps >= 8 for FP16 output,
    steps >= 12 for heavier INT8 requantize output).
    """
    if steps is None:
        return True
    min_steps = _INT8_TAIL_N256_MIN_STEPS_INT8 if requantize else _INT8_TAIL_N256_MIN_STEPS_FP16
    return steps >= min_steps


def select_int8_auto_schedule(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 128,
    num_persistent_blocks: int = 96,
    requantize: bool = False,
    use_dsl_matrix_store: bool = False,
    group_oc_tiles_on_die: bool = True,
    use_s_barrier: bool = True,
    dual_producer: bool = False,
    use_tail_balance: bool | None = None,
    tail_balance_m: int | None = None,
    tail_balance_n: int | None = None,
    use_adaptive_dual_die_layout: bool | None = None,
):
    """Select an automatic HyTiS-style schedule for INT8 WASP convolution.

    Returns a dictionary with resolved kernel scheduling options plus metadata:
      - mode: 'TO-only', 'Two-Level', or 'LO-only'
      - use_adaptive_dual_die_layout, use_tail_balance, tail_balance_m, tail_balance_n
      - layout_kind, layout_group, tail_tiles, effective_tail_n, full_waves, total_blocks, grid_size
    """
    padding, oh, ow = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    m = N * oh * ow
    channel_tiles = tl.cdiv(IC, block_K)
    steps = kernel_size * kernel_size * channel_tiles
    m_blocks = tl.cdiv(m, block_M)
    n_blocks = tl.cdiv(OC, block_N)
    total_blocks = m_blocks * n_blocks

    resolved_adaptive = True if use_adaptive_dual_die_layout is None else bool(use_adaptive_dual_die_layout)
    tail_eligible = (
        use_s_barrier
        and not use_dsl_matrix_store
        and not dual_producer
        and (block_M, block_N) == (256, 256)
    )

    if use_tail_balance is False or not tail_eligible:
        grid_size = min(num_persistent_blocks, total_blocks)
        full_waves = total_blocks // grid_size
        use_dual = resolved_adaptive and group_oc_tiles_on_die and grid_size >= 2 and grid_size % 2 == 0
        layout_kind, layout_group = (
            _select_int8_dual_die_layout(
                m_blocks,
                n_blocks,
                block_M,
                block_N,
                grid_size,
                dual_die=use_dual,
                full_waves=full_waves,
            )
            if resolved_adaptive
            else ("row", 1)
        )
        return {
            "mode": "TO-only",
            "use_adaptive_dual_die_layout": resolved_adaptive,
            "use_tail_balance": False,
            "tail_balance_m": 128 if tail_balance_m is None else tail_balance_m,
            "tail_balance_n": tail_balance_n,
            "layout_kind": layout_kind,
            "layout_group": layout_group,
            "tail_tiles": 0,
            "effective_tail_n": 128 if tail_balance_n is None else tail_balance_n,
            "full_waves": full_waves,
            "total_blocks": total_blocks,
            "grid_size": grid_size,
            "steps": steps,
        }

    # Evaluate tail tiers in priority order:
    #   1) 64x128 (8x fine split) when rem fits in num_persistent_blocks
    #   2) 128x128 (4x fine split) when rem fits in num_persistent_blocks
    #   3) 128x256 (2x M-split) when rem fits and K-depth meets the empirical gate
    # In LO-only mode (total_blocks < num_persistent_blocks), full_waves == 0 and
    # all tiles are dispatched as fine tiles on up to num_persistent_blocks CTAs.
    is_lo_only = total_blocks < num_persistent_blocks
    grid_cap = num_persistent_blocks
    full_waves = 0 if is_lo_only else total_blocks // grid_cap
    remainder = total_blocks if is_lo_only else total_blocks % grid_cap

    if remainder == 0:
        grid_size = min(num_persistent_blocks, total_blocks)
        use_dual = resolved_adaptive and group_oc_tiles_on_die and grid_size >= 2 and grid_size % 2 == 0
        layout_kind, layout_group = (
            _select_int8_dual_die_layout(
                m_blocks,
                n_blocks,
                block_M,
                block_N,
                grid_size,
                dual_die=use_dual,
                full_waves=full_waves,
            )
            if resolved_adaptive
            else ("row", 1)
        )
        return {
            "mode": "TO-only",
            "use_adaptive_dual_die_layout": resolved_adaptive,
            "use_tail_balance": False,
            "tail_balance_m": 128 if tail_balance_m is None else tail_balance_m,
            "tail_balance_n": tail_balance_n,
            "layout_kind": layout_kind,
            "layout_group": layout_group,
            "tail_tiles": 0,
            "effective_tail_n": 128 if tail_balance_n is None else tail_balance_n,
            "full_waves": full_waves,
            "total_blocks": total_blocks,
            "grid_size": grid_size,
            "steps": steps,
        }

    m_candidates = (tail_balance_m,) if tail_balance_m is not None else (64, 128)
    n_candidates = (
        (tail_balance_n,)
        if tail_balance_n is not None
        else ((128, 256) if (resolved_adaptive and _int8_allow_auto_tail_n256(steps, requantize)) else (128,))
    )
    tier_candidates = []
    for cand_n in n_candidates:
        for cand_m in m_candidates:
            # Avoid 64x256 unless explicitly requested by caller.
            if cand_n == 256 and cand_m == 64 and tail_balance_m is None:
                continue
            tier_candidates.append((cand_m, cand_n))

    for cand_m, cand_n in tier_candidates:
        use_dual = resolved_adaptive and group_oc_tiles_on_die and grid_cap >= 2 and grid_cap % 2 == 0
        if is_lo_only:
            layout_kind, layout_group = "row", 1
        elif resolved_adaptive:
            layout_kind, layout_group = _select_int8_dual_die_layout(
                m_blocks,
                n_blocks,
                block_M,
                block_N,
                grid_cap,
                dual_die=use_dual,
                full_waves=full_waves,
                m=m,
                oc=OC,
                use_tail_balance=True,
                use_s_barrier=use_s_barrier,
                use_dsl_matrix_store=use_dsl_matrix_store,
                dual_producer=dual_producer,
                tail_m=cand_m,
                tail_n=cand_n,
                steps=steps,
                requantize=requantize,
            )
        else:
            layout_kind, layout_group = "row", 1

        rects, count, eff_n = _resolve_int8_tail_plan(
            m,
            OC,
            block_M,
            block_N,
            grid_cap,
            True,
            use_s_barrier,
            use_dsl_matrix_store,
            dual_producer=dual_producer,
            tail_m=cand_m,
            tail_n=cand_n,
            layout_kind=layout_kind,
            group_size=layout_group,
            allow_irregular=resolved_adaptive,
            steps=steps,
            requantize=requantize,
        )
        # In LO-only mode, splitting only pays off if it expands parallelism beyond total_blocks.
        if count and (not is_lo_only or count > total_blocks):
            return {
                "mode": "LO-only" if is_lo_only else "Two-Level",
                "use_adaptive_dual_die_layout": resolved_adaptive,
                "use_tail_balance": True,
                "tail_balance_m": cand_m,
                "tail_balance_n": cand_n,
                "layout_kind": layout_kind,
                "layout_group": layout_group,
                "tail_tiles": count,
                "effective_tail_n": eff_n,
                "full_waves": full_waves,
                "total_blocks": total_blocks,
                "grid_size": min(grid_cap, count) if is_lo_only else grid_cap,
                "steps": steps,
            }

    # No fine tail tier fits (e.g. rem > grid_cap // 2 or shallow K for 2x): fall back to TO-only.
    grid_size = min(num_persistent_blocks, total_blocks)
    use_dual = resolved_adaptive and group_oc_tiles_on_die and grid_size >= 2 and grid_size % 2 == 0
    layout_kind, layout_group = (
        _select_int8_dual_die_layout(
            m_blocks,
            n_blocks,
            block_M,
            block_N,
            grid_size,
            dual_die=use_dual,
            full_waves=total_blocks // grid_size,
        )
        if resolved_adaptive
        else ("row", 1)
    )
    return {
        "mode": "TO-only",
        "use_adaptive_dual_die_layout": resolved_adaptive,
        "use_tail_balance": False,
        "tail_balance_m": 128 if tail_balance_m is None else tail_balance_m,
        "tail_balance_n": tail_balance_n,
        "layout_kind": layout_kind,
        "layout_group": layout_group,
        "tail_tiles": 0,
        "effective_tail_n": 128 if tail_balance_n is None else tail_balance_n,
        "full_waves": total_blocks // grid_size,
        "total_blocks": total_blocks,
        "grid_size": grid_size,
        "steps": steps,
    }


def _resolve_int8_tail_plan(
    m,
    oc,
    block_m,
    block_n,
    grid_size,
    use_tail_balance,
    use_s_barrier,
    use_dsl_matrix_store,
    dual_producer=False,
    tail_m=128,
    tail_n=None,
    layout_kind="row",
    group_size=1,
    allow_irregular=False,
    steps=None,
    requantize=False,
):
    """Resolve (tail_rects, tail_tiles, effective_tail_n).

    When tail_n is None and allow_irregular is True, try 128-wide fine tiles first
    and fall back to 256-wide (2x M-split) tiles when 128-wide overflows grid_size
    and the K-reduction depth meets the auto-gate threshold.
    """
    if tail_n is not None:
        candidates = (tail_n,)
    elif allow_irregular and _int8_allow_auto_tail_n256(steps, requantize):
        candidates = (128, 256)
    else:
        candidates = (128,)
    for cand_n in candidates:
        rects, count = _plan_int8_tail_rects(
            m,
            oc,
            block_m,
            block_n,
            grid_size,
            use_tail_balance,
            use_s_barrier,
            use_dsl_matrix_store,
            dual_producer=dual_producer,
            tail_m=tail_m,
            tail_n=cand_n,
            layout_kind=layout_kind,
            group_size=group_size,
            allow_irregular=allow_irregular,
        )
        if count:
            return rects, count, cand_n
    return (), 0, (tail_n if tail_n is not None else 128)


def _int8_tail_balance_count(
    m,
    oc,
    block_m,
    block_n,
    grid_size,
    use_tail_balance,
    use_s_barrier,
    use_dsl_matrix_store,
    dual_producer=False,
    tail_m=128,
    tail_n=None,
    layout_kind="row",
    group_size=1,
    allow_irregular=False,
    steps=None,
    requantize=False,
):
    _, count, _ = _resolve_int8_tail_plan(
        m,
        oc,
        block_m,
        block_n,
        grid_size,
        use_tail_balance,
        use_s_barrier,
        use_dsl_matrix_store,
        dual_producer=dual_producer,
        tail_m=tail_m,
        tail_n=tail_n,
        layout_kind=layout_kind,
        group_size=group_size,
        allow_irregular=allow_irregular,
        steps=steps,
        requantize=requantize,
    )
    return count


def _int8_die_grouping(group_oc_tiles_on_die, group_tail_oc_tiles_on_die, n_blocks, tail_n_blocks, grid_size):
    group_main = group_oc_tiles_on_die and n_blocks > 1 and grid_size % (2 * n_blocks) == 0
    group_tail = group_oc_tiles_on_die if group_tail_oc_tiles_on_die is None else group_tail_oc_tiles_on_die
    return group_main, group_tail and tail_n_blocks > 1


def _int8_logical_cta_id(raw_block_id, grid_size, dual_die):
    if not (dual_die and grid_size >= 2 and grid_size % 2 == 0):
        return raw_block_id
    half_grid = grid_size // 2
    return raw_block_id % 2 * half_grid + raw_block_id // 2


def _int8_decode_tile_mn(tile_id, m_blocks, n_blocks, layout_kind, group_size):
    if layout_kind == "row":
        return tile_id // n_blocks, tile_id % n_blocks
    if layout_kind == "group_m":
        band_tiles = group_size * n_blocks
        band_m0 = tile_id // band_tiles * group_size
        cur_s = min(group_size, m_blocks - band_m0) if isinstance(tile_id, int) else T.min(group_size, m_blocks - band_m0)
        rem = tile_id % band_tiles
        return band_m0 + rem % cur_s, rem // cur_s
    if layout_kind == "group_n":
        band_tiles = m_blocks * group_size
        band_n0 = tile_id // band_tiles * group_size
        cur_s = min(group_size, n_blocks - band_n0) if isinstance(tile_id, int) else T.min(group_size, n_blocks - band_n0)
        rem = tile_id % band_tiles
        return rem // cur_s, band_n0 + rem % cur_s
    raise ValueError(f"unsupported INT8 tile layout: {layout_kind}")


def _select_int8_dual_die_layout(
    m_blocks,
    n_blocks,
    block_m,
    block_n,
    grid_size,
    dual_die=True,
    full_waves=0,
    tail_tiles=0,
    *,
    m=None,
    oc=None,
    use_tail_balance=False,
    use_s_barrier=True,
    use_dsl_matrix_store=False,
    dual_producer=False,
    tail_m=128,
    tail_n=None,
    steps=None,
    requantize=False,
):
    """Select the minimum per-die semi-perimeter tile layout (row / group_m / group_n)."""
    total_blocks = m_blocks * n_blocks
    if not dual_die or total_blocks <= 1 or n_blocks <= 1 or m_blocks <= 1:
        return "row", 1
    use_dual = grid_size >= 2 and grid_size % 2 == 0
    c_die = grid_size // 2 if use_dual else grid_size
    candidates = [("row", 1)]
    sm = math.sqrt(c_die * block_n / block_m)
    sn = math.sqrt(c_die * block_m / block_n)
    use_multi_rect_tail = (
        use_tail_balance
        and m is not None
        and oc is not None
        and full_waves * grid_size < total_blocks
    )
    for s in sorted({max(1, math.floor(sm)), max(1, math.ceil(sm)), 4, 6, 8}):
        if 1 < s <= m_blocks:
            if use_multi_rect_tail or not tail_tiles or (full_waves * grid_size) % (s * n_blocks) == 0:
                candidates.append(("group_m", s))
    if use_multi_rect_tail or not tail_tiles:
        for s in sorted({max(1, math.floor(sn)), max(1, math.ceil(sn)), 4, 6, 8}):
            if 1 < s <= n_blocks:
                candidates.append(("group_n", s))
    best = None
    for kind, s in candidates:
        if use_multi_rect_tail:
            _, cand_tail, _ = _resolve_int8_tail_plan(
                m,
                oc,
                block_m,
                block_n,
                grid_size,
                use_tail_balance,
                use_s_barrier,
                use_dsl_matrix_store,
                dual_producer=dual_producer,
                tail_m=tail_m,
                tail_n=tail_n,
                layout_kind=kind,
                group_size=s,
                allow_irregular=True,
                steps=steps,
                requantize=requantize,
            )
            has_balanced_tail = cand_tail > 0
            waves = full_waves if has_balanced_tail else tl.cdiv(total_blocks, grid_size)
            active_total = full_waves * grid_size if has_balanced_tail else total_blocks
        else:
            has_balanced_tail = bool(tail_tiles)
            waves = full_waves if has_balanced_tail else tl.cdiv(total_blocks, grid_size)
            active_total = full_waves * grid_size if has_balanced_tail else total_blocks
        cost = 0
        for wave in range(waves):
            die_tiles = ([], []) if use_dual else ([],)
            base = wave * grid_size
            for raw_id in range(grid_size):
                tid = base + _int8_logical_cta_id(raw_id, grid_size, use_dual)
                if tid < active_total:
                    tm, tn = _int8_decode_tile_mn(tid, m_blocks, n_blocks, kind, s)
                    die_tiles[raw_id % 2 if use_dual else 0].append((tm, tn))
            for tiles in die_tiles:
                if tiles:
                    cost += len({r for r, _ in tiles}) * block_m + len({c for _, c in tiles}) * block_n
        # Prefer layouts that keep irregular tail balancing eligible when requested.
        tail_penalty = 0 if (not use_multi_rect_tail or has_balanced_tail) else 1
        key = (tail_penalty, cost, 0 if kind == "row" else 1, s)
        if best is None or key < best[0]:
            best = (key, kind, s)
    return best[1], best[2]


def _int8_decode_tail_mn(tail_id, tail_rects, tail_m, tail_n=128):
    """Map a fine tail tile id in [0, tail_tiles) to (m_start, n_start) across <= 3 rectangles."""
    if not tail_rects:
        return 0, 0
    if len(tail_rects) == 1:
        m0, n0, _, rn, _, _ = tail_rects[0]
        return m0 + tail_id // rn * tail_m, n0 + tail_id % rn * tail_n
    is_int = isinstance(tail_id, int)
    m_expr = 0
    n_expr = 0
    for idx in range(len(tail_rects) - 1, -1, -1):
        m0, n0, _, rn, offset, _ = tail_rects[idx]
        if offset == 0:
            local = tail_id
        elif is_int:
            local = tail_id - offset if tail_id >= offset else 0
        else:
            # Keep local non-negative to avoid signed negative-immediate s_cmpk_lt_i32 in PMD.
            local = T.if_then_else(tail_id >= offset, tail_id - offset, 0)
        cur_m = m0 + local // rn * tail_m
        cur_n = n0 + local % rn * tail_n
        if idx == len(tail_rects) - 1:
            m_expr, n_expr = cur_m, cur_n
        elif is_int:
            if tail_id < offset + tail_rects[idx][5]:
                m_expr, n_expr = cur_m, cur_n
        else:
            end = offset + tail_rects[idx][5]
            m_expr = T.if_then_else(tail_id < end, cur_m, m_expr)
            n_expr = T.if_then_else(tail_id < end, cur_n, n_expr)
    return m_expr, n_expr


def _int8_tail_group_width(tail_rects, tail_tiles, default_tail_n_blocks, grid_size):
    """Choose the OC-grouping width for _int8_grouped_tail_id while preserving dual-die balance."""
    if not tail_rects or tail_tiles <= 1:
        return 0
    if len(tail_rects) == 1:
        rn = tail_rects[0][3]
        if rn <= 1:
            return 0
        # Preserve legacy grouping whenever the tail has >= 2 rows (or full-width divisible case)
        # so both dies get work. For a single-row partial rect (rm == 1, tail_tiles == rn),
        # grouping by rn would push all active tiles onto Die 0; fall back to raw alternating IDs.
        if tail_tiles >= 2 * rn and grid_size >= 2 * rn:
            return rn
        if default_tail_n_blocks == rn and tail_tiles > rn:
            return rn
        return 0
    # Multi-rectangle tail: group only if every rect shares the same rn and fits both dies.
    rn0 = tail_rects[0][3]
    if rn0 > 1 and all(r[3] == rn0 for r in tail_rects) and tail_tiles >= 2 * rn0 and grid_size >= 2 * rn0:
        return rn0
    return 0


def _int8_grouped_tail_id(raw_block_id, tail_n_blocks, grid_size):
    group_size = 2 * tail_n_blocks
    grouped_extent = grid_size // group_size * group_size
    if not grouped_extent:
        return raw_block_id
    grouped_id = raw_block_id // group_size * group_size + raw_block_id % 2 * tail_n_blocks + raw_block_id // 2 % tail_n_blocks
    if grouped_extent == grid_size:
        return grouped_id
    if isinstance(raw_block_id, int):
        return grouped_id if raw_block_id < grouped_extent else raw_block_id
    return T.if_then_else(raw_block_id < grouped_extent, grouped_id, raw_block_id)


@tl.jit(
    out_idx=-1,
    pass_configs={**CONV_WASP_PASS_CONFIGS, tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
)
def conv_int8_bias_relu(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 128,
    num_persistent_blocks: int = 48,
    use_matrix_load_filter: bool = True,
    k_stagger_groups: int = 0,
    requantize: bool = False,
    use_dsl_matrix_store: bool = False,
    group_oc_tiles_on_die: bool = True,
    group_tail_oc_tiles_on_die: bool | None = None,
    use_adaptive_dual_die_layout: bool = False,
    use_s_barrier: bool = True,
    dual_producer: bool = False,
    use_matrix_load_input: bool | None = None,
    has_residual: bool = False,
    has_residual_scale: bool = False,
    use_tail_balance: bool = False,
    tail_balance_m: int = 128,
    tail_balance_n: int | None = None,
):
    """Compile NHWC x OC/KH/KW/IC convolution with a flattened output.

    Use symmetric INT8 inputs with zero point 0, a scalar FP32 activation
    scale, and one FP32 weight scale and bias per output channel. Accumulate
    all filter taps and input channels in INT32, then apply scale, bias and
    ReLU in FP32 before converting to FP16. For requantize=True an additional
    scalar FP32 inverse output scale after bias selects symmetric INT8 output
    with nearest-even rounding and saturation.
    With has_residual_scale=True the INT8 residual is scaled by an additional
    length-one FP32 tensor passed before the residual. Otherwise its scale is 1.
    The default two-stage 256x256x128 tile uses 128 KiB of LDS, with four
    producer waves feeding two consumer groups. The producers load aligned
    weight tiles with MLS and bypass L1 by default. FP16 output uses Alt2
    weight reads and B16 matrix stores. INT8 output uses Alt4 weight reads
    and B8 matrix stores with output boundary filters. A partial input-channel tile
    uses TLS weights with the same read interleave as MLS.
    With INT8 output, use_dsl_matrix_store writes through T.matrix_store,
    including boundary-filtered output tiles.
    Launch up to num_persistent_blocks CTAs and let each CTA traverse
    multiple output tiles with the same producer and consumer waves.
    For 1x1 convolution, k_stagger_groups rotates complete K pairs by the
    initial CTA M stripe. Each CTA reuses its offset on later output tiles.
    By default, place the OC tiles of each M tile on one die when the launch
    alternates CTA IDs between dies and the grid holds a whole number of pairs
    of M tiles. Set group_oc_tiles_on_die=False to use the raw CTA order.
    Set group_tail_oc_tiles_on_die to True or False to control tail grouping
    independently. None follows the requested group_oc_tiles_on_die flag, not
    the main-tile divisibility check.
    By default, the producer issues both stages before the steady-state CTA
    barrier. C0 joins after reading ping and C1 joins after computing the
    preceding pong. Each output tile starts without that rendezvous. Set
    use_s_barrier=False to use the ebarrier schedule.
    With dual_producer, four waves issue A and four waves issue B. In steady
    state A0 and B issue pong before the CTA barrier, and A1 issues pong after it.
    Dense 1x1 convolutions with a 16-byte-aligned activation row stride
    default to MLS with L1 bypass. The activation base must be 16-byte aligned.
    The K boundary filter handles a partial K tile. Set use_matrix_load_input=False
    to select TLS.
    """
    padding, OH, OW = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    M = N * OH * OW
    if block_M != 256 or block_N not in (128, 256) or block_K not in (64, 128):
        raise ValueError("INT8 convolution WASP requires block_M=256, block_N=128/256 and block_K=64/128")
    if type(num_persistent_blocks) is not int or num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be a positive integer")
    if type(k_stagger_groups) is not int or k_stagger_groups < 0 or k_stagger_groups & (k_stagger_groups - 1):
        raise ValueError("k_stagger_groups must be 0 or a positive power of two")
    if k_stagger_groups and kernel_size != 1:
        raise ValueError("INT8 K staggering requires a 1x1 filter")
    if dual_producer and not use_s_barrier:
        raise ValueError("dual_producer requires use_s_barrier")
    if tail_balance_m not in (64, 128):
        raise ValueError("tail_balance_m must be 64 or 128")
    if tail_balance_n not in (None, 128, 256):
        raise ValueError("tail_balance_n must be None, 128 or 256")
    if tail_balance_m == 64 and not use_tail_balance:
        raise ValueError("64-row tail balancing requires use_tail_balance")
    if has_residual_scale and not (has_residual and requantize):
        raise ValueError("residual_scale requires INT8 residual fusion with INT8 output")
    mls_input_supported = kernel_size == 1 and stride == 1 and padding == 0 and IC % _MLS_B8_BYPASS_ALIGNMENT == 0
    if use_matrix_load_input is None:
        use_matrix_load_input = mls_input_supported
    elif use_matrix_load_input and not mls_input_supported:
        raise ValueError("MLS input requires 1x1 convolution, stride 1, padding 0 and a 16-byte-aligned row stride")
    producer_threads = 512 if dual_producer else 256
    threads = producer_threads + 512
    producer_regs = 8 if dual_producer else 16
    consumer_regs = 248 if dual_producer else 244
    channel_tiles = tl.cdiv(IC, block_K)
    channel_pairs = channel_tiles // 2
    stagger_groups = min(k_stagger_groups, 1 << (channel_pairs.bit_length() - 1)) if k_stagger_groups and channel_pairs > 1 else 0
    samples = kernel_size * kernel_size
    steps = samples * channel_tiles
    full_k_pairs = steps // 2
    m_blocks = tl.cdiv(M, block_M)
    n_blocks = tl.cdiv(OC, block_N)
    total_blocks = m_blocks * n_blocks
    grid_size = min(num_persistent_blocks, total_blocks)
    full_waves = total_blocks // grid_size
    tail_m_parts = block_M // tail_balance_m
    tail_half_m = tail_balance_m // 2
    if use_adaptive_dual_die_layout:
        # Support LO-only (total_blocks < num_persistent_blocks) by evaluating fine tail
        # rectangles against num_persistent_blocks CTAs when full_waves == 0.
        lo_only_eligible = use_tail_balance and total_blocks < num_persistent_blocks
        if lo_only_eligible:
            lo_rects, lo_tiles, lo_eff_n = _resolve_int8_tail_plan(
                M,
                OC,
                block_M,
                block_N,
                num_persistent_blocks,
                use_tail_balance,
                use_s_barrier,
                use_dsl_matrix_store,
                dual_producer=dual_producer,
                tail_m=tail_balance_m,
                tail_n=tail_balance_n,
                layout_kind="row",
                group_size=1,
                allow_irregular=True,
                steps=steps,
                requantize=requantize,
            )
            if lo_tiles > total_blocks:
                grid_size = lo_tiles
                full_waves = 0
                use_die_contiguous_cta = False
                main_layout_kind, main_layout_group = "row", 1
                tail_rects, tail_tiles, effective_tail_n = lo_rects, lo_tiles, lo_eff_n
            else:
                lo_only_eligible = False
        if not lo_only_eligible:
            use_die_contiguous_cta = group_oc_tiles_on_die and grid_size >= 2 and grid_size % 2 == 0
            main_layout_kind, main_layout_group = _select_int8_dual_die_layout(
                m_blocks,
                n_blocks,
                block_M,
                block_N,
                grid_size,
                dual_die=use_die_contiguous_cta,
                full_waves=full_waves,
                m=M,
                oc=OC,
                use_tail_balance=use_tail_balance,
                use_s_barrier=use_s_barrier,
                use_dsl_matrix_store=use_dsl_matrix_store,
                dual_producer=dual_producer,
                tail_m=tail_balance_m,
                tail_n=tail_balance_n,
                steps=steps,
                requantize=requantize,
            )
            tail_rects, tail_tiles, effective_tail_n = _resolve_int8_tail_plan(
                M,
                OC,
                block_M,
                block_N,
                grid_size,
                use_tail_balance,
                use_s_barrier,
                use_dsl_matrix_store,
                dual_producer=dual_producer,
                tail_m=tail_balance_m,
                tail_n=tail_balance_n,
                layout_kind=main_layout_kind,
                group_size=main_layout_group,
                allow_irregular=True,
                steps=steps,
                requantize=requantize,
            )
    else:
        use_die_contiguous_cta = False
        main_layout_kind, main_layout_group = "row", 1
        tail_rects, tail_tiles, effective_tail_n = _resolve_int8_tail_plan(
            M,
            OC,
            block_M,
            block_N,
            grid_size,
            use_tail_balance,
            use_s_barrier,
            use_dsl_matrix_store,
            dual_producer=dual_producer,
            tail_m=tail_balance_m,
            tail_n=tail_balance_n,
            layout_kind="row",
            group_size=1,
            allow_irregular=False,
        )
    tail_k_base = (full_waves * steps) & 3
    lo_only_tail = bool(tail_tiles and full_waves == 0)
    tail_n_blocks = tl.cdiv(OC, effective_tail_n)
    tail_n_parts = block_N // effective_tail_n
    tail_parameters_per_lane = effective_tail_n // 32
    group_main_oc_on_die, group_tail_oc_on_die = _int8_die_grouping(
        group_oc_tiles_on_die, group_tail_oc_tiles_on_die, n_blocks, tail_n_blocks, grid_size,
    )
    tail_group_width = (
        _int8_tail_group_width(tail_rects, tail_tiles, tail_n_blocks, grid_size)
        if use_adaptive_dual_die_layout
        else (tail_n_blocks if tail_tiles else 0)
    )
    fixed_n_tile = total_blocks == grid_size or (main_layout_kind == "row" and grid_size % n_blocks == 0)

    half_M = block_M // 2
    check_m, check_n, check_k = M % block_M != 0, OC % block_N != 0, IC % block_K != 0
    store_args = f"{half_M}, {block_N}, {int(check_m)}, {int(check_n)}, {int(has_residual)}"
    tail_store_args = f"{tail_half_m}, {effective_tail_n}, {int(check_m)}, {int(check_n)}, {int(has_residual)}"
    dequant_store = f"int8_conv::dequant_store<{store_args}>"
    requant_store = f"int8_conv::requant_store<{store_args}, {int(has_residual_scale)}>"
    channels_per_wave = block_N // 2
    # A flattened MLS window must stay within the selected filter tap.
    use_matrix_load_filter = use_matrix_load_filter and not (check_k or (tail_tiles and check_n))
    if use_dsl_matrix_store and not requantize:
        raise ValueError("use_dsl_matrix_store requires INT8 output")
    parameters_per_lane = block_N // 32
    if use_dsl_matrix_store:
        # Keep the B8 store fragment on the same 2x2 wave partition as MMAC.
        store_atom = T.Fragment((32, 64), forward_fn=lambda i, j: (j // 4 + 16 * (i % 4), j % 4 + 4 * (i // 4)))
        store_layout = store_atom.repeat([half_M // 64, block_N // 128]).repeat([2, 2], True, False)
    # The LTS accumulator groups output columns by the B read interleave.
    b_read_alt = 4 if requantize else 2
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1}
    # The ready barriers track TLS completion through abarrier_seq.
    tls_annotations = {"no_implicit_async_commit_wait": 1}
    if use_matrix_load_filter or use_matrix_load_input:
        # The transposed 32x64 B8 atom stays within the compact LDS plane.
        # The default 16x128 atom can introduce padding beyond 128 KiB.
        mls_annotations = {
            **tls_annotations,
            "tl.mls_resource_axis": -1,
            "tl.mls_lds_descriptor": tvm.get_global_func("tl.MakeMlsLdsDescriptor")(32, 64, True, 1, 8),
        }

    @T.macro
    def prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start):
        # The 2x2 wave partition assigns half of N to each pair of waves.
        tx = T.get_thread_binding() % 256
        n_wave = n_start + tx // 128 * (scale_shard.shape[0] * 16)
        for j in T.unroll(scale_shard.shape[0]):
            oc = n_wave + j // b_read_alt * (16 * b_read_alt) + tx % 16 * b_read_alt + j % b_read_alt
            scale_shard[j] = T.if_then_else(oc < OC, WeightScale[oc], T.float32(0))
            bias_shard[j] = T.if_then_else(oc < OC, Bias[oc], T.float32(0))
        T.sched_barrier(0)

    @T.macro
    def requantize_value(value, scale_shard, bias_shard, activation_scale, output_inv_scale, residual_scale, residual_val, j):
        # The Alt4 accumulator and these parameter shards own the same OC.
        parameter_index = j % channels_per_wave // 64 * 4 + j % 4
        scale = activation_scale * scale_shard[parameter_index]
        value = T.call_pure_extern("float32", "fmaf", T.cast(value, "float32"), scale, bias_shard[parameter_index])
        if has_residual_scale:
            value = T.call_pure_extern("float32", "fmaf", T.cast(residual_val, "float32"), residual_scale, value)
        elif has_residual:
            value = value + T.cast(residual_val, "float32")
        scaled = T.min(T.max(value, T.float32(0)) * output_inv_scale, T.float32(127))
        rounded = T.call_pure_extern("float32", "nearbyintf", scaled)
        return T.cast(T.call_pure_extern("int32", "int8_conv::requant_to_int", rounded), "int8")

    @T.macro
    def write_epilogue(accum, ActivationScale, OutputInvScale, ResidualScale, scale_shard, bias_shard, Residual, O, m_start, n_start, wave_base):
        T.s_waitcnt(0, "vmcnt")
        activation_scale = ActivationScale[0]
        store_dequant = dequant_store if accum.shape[0] == half_M else f"int8_conv::dequant_store<{tail_store_args}>"
        residual_scale = ResidualScale[0] if has_residual_scale else T.float32(1)
        store_requant = requant_store if accum.shape[0] == half_M else f"int8_conv::requant_store<{tail_store_args}, {int(has_residual_scale)}>"
        if use_dsl_matrix_store:
            quantized = T.alloc_fragment((half_M, block_N), "int8")
            store_fragment = T.alloc_fragment((half_M, block_N), "int8")
            T.annotate_layout({store_fragment: store_layout})
            for i, j in T.Parallel(half_M, block_N):
                if has_residual:
                    if check_m and check_n:
                        res_val = T.if_then_else(
                            m_start + i < M,
                            T.if_then_else(n_start + j < OC, Residual[m_start + i, n_start + j], T.int8(0)),
                            T.int8(0),
                        )
                    elif check_m:
                        res_val = T.if_then_else(m_start + i < M, Residual[m_start + i, n_start + j], T.int8(0))
                    elif check_n:
                        res_val = T.if_then_else(n_start + j < OC, Residual[m_start + i, n_start + j], T.int8(0))
                    else:
                        res_val = Residual[m_start + i, n_start + j]
                else:
                    res_val = T.int8(0)
                quantized[i, j] = requantize_value(
                    accum[i, j], scale_shard, bias_shard, activation_scale, OutputInvScale[0], residual_scale, res_val, j
                )
            T.copy(quantized, store_fragment)
            T.matrix_store(store_fragment, O[m_start, n_start], boundary=(check_m, check_n))
        elif requantize:
            T.call_extern(
                store_requant,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
                OutputInvScale[0],
                residual_scale,
                Residual.data,
                O.data,
                OC,
                M,
                m_start,
                n_start,
                wave_base,
                dtype="void",
            )
        else:
            T.call_extern(
                store_dequant,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
                Residual.data,
                O.data,
                OC,
                M,
                m_start,
                n_start,
                wave_base,
                dtype="void",
            )

    @T.macro
    def wait_slot(barrier, phase):
        if use_s_barrier:
            T.call_extern("tl::abarrier_wait_poll", barrier, phase, dtype="void")
        else:
            T.abarrier_try_wait(barrier, phase)

    @T.macro
    def wait_producer_slot(barrier, phase, first_ping):
        if dual_producer:
            T.call_extern("tl::set_prio<1>", dtype="void")
        wait_slot(barrier, phase)
        if dual_producer:
            if first_ping:
                T.call_extern("tl::set_prio<2>", dtype="void")
            else:
                T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def load_input(A, shared, m_start, channel, sample, slot, phase, free, ready, first_ping):
        wait_producer_slot(free + 2 * slot, phase, first_ping)
        T.abarrier_seq(ready + 2 * slot)
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot * (shared.shape[0] // 2))
        if use_matrix_load_input and (shared.shape[1] >= 128 or (shared.shape[1] >= 64 and block_K >= 128)):
            A_input = T.view(A, (M, IC))
            k_start = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", channel * block_K)
            T.matrix_load(
                A_input[m_start, k_start],
                shared[load_slot, :, :],
                boundary=(check_m, check_k),
                bypass_l1=True,
                annotations=mls_annotations,
            )
        else:
            T.img2col_load(
                A,
                shared[load_slot, :, :],
                output_coord=(m_start % OW, m_start // OW % OH, m_start // (OH * OW)),
                coffset=T.call_pure_extern("int32", "conv_wasp::scoped_k_base", channel * (block_K // 64)),
                filter_size=kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding,
                sample_idx=sample,
                annotations=tls_annotations,
            )
        T.abarrier_arrive(ready + 2 * slot)

    @T.macro
    def load_weight(B, shared, n_start, channel, sample, slot, phase, first_ping):
        wait_producer_slot(B_FREE_PING + 2 * slot, phase, first_ping)
        T.abarrier_seq(B_READY_PING + 2 * slot)
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot * (shared.shape[0] // 2))
        if use_matrix_load_filter:
            k_start = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", sample * IC + channel * block_K)
            T.matrix_load(
                B[n_start, k_start],
                shared[load_slot, :, :],
                boundary=(None, False),
                bypass_l1=True,
                annotations=mls_annotations,
            )
        else:
            T.filter_load(
                B,
                shared[load_slot, :, :],
                output_channel=n_start,
                coffset=T.call_pure_extern("int32", "conv_wasp::scoped_k_base", channel * (block_K // 64)),
                sample_idx=sample,
                annotations=tls_annotations,
            )
        T.abarrier_arrive(B_READY_PING + 2 * slot)

    @T.macro
    def issue_stage(
        A, B_filter, a0_shared, a1_shared, b_shared, m_start, n_start, channel, sample, step, issue_a, issue_b, first_ping, rendezvous
    ):
        slot = step & 1
        phase = (step >> 1) & 1
        if issue_a:
            load_input(A, a0_shared, m_start, channel, sample, slot, phase, A_FREE_PING, A_READY_PING, first_ping)
        if issue_b:
            load_weight(B_filter, b_shared, n_start, channel, sample, slot, phase, first_ping)
        if dual_producer and rendezvous:
            # C0 uses A0 first, and both consumers use B before C1 uses A1.
            T.sched_barrier(0)
            T.sync_warp()
            T.sched_barrier(0)
        if issue_a:
            load_input(A, a1_shared, m_start + a1_shared.shape[1], channel, sample, slot, phase, A1_FREE_PING, A1_READY_PING, False)
        T.sched_barrier(0)
        if not dual_producer and rendezvous:
            T.sync_warp()
            T.sched_barrier(0)

    @T.macro
    def issue_channel_group(
        A,
        B_filter,
        a0_shared,
        a1_shared,
        b_shared,
        m_start,
        n_start,
        channel,
        load_channel,
        channel_count,
        k_base,
        first_group,
        issue_a,
        issue_b,
    ):
        for dc in T.unroll(channel_count):
            # The TLS sample index must remain an immediate.
            for sample in T.unroll(samples):
                offset = dc * samples + sample
                step = channel * samples + offset
                # The first full pair and an unpaired tail have no rendezvous.
                rendezvous = offset % 2 == 1 and (not first_group or offset > 1)
                issue_stage(
                    A,
                    B_filter,
                    a0_shared,
                    a1_shared,
                    b_shared,
                    m_start,
                    n_start,
                    load_channel + dc,
                    sample,
                    k_base + step,
                    issue_a,
                    issue_b,
                    first_group and offset == 0,
                    rendezvous,
                )

    @T.macro
    def produce_s_barrier(A, B_filter, a0_shared, a1_shared, b_shared, m_start, n_start, block_id, k_base, issue_a, issue_b):
        first_channel = block_id // n_blocks % stagger_groups * 2 if stagger_groups > 1 else 0
        if use_matrix_load_filter:
            # Advance two channels at a time to keep the unrolled tap parity fixed.
            if channel_pairs >= 1:
                issue_channel_group(
                    A,
                    B_filter,
                    a0_shared,
                    a1_shared,
                    b_shared,
                    m_start,
                    n_start,
                    0,
                    first_channel,
                    2,
                    k_base,
                    True,
                    issue_a,
                    issue_b,
                )
            if channel_pairs > 1:
                for pair in T.Serial(1, channel_pairs, annotations={"tl.hcu_loop_unroll_disable": True}):
                    load_channel = 2 * pair + first_channel
                    if stagger_groups > 1:
                        load_channel = T.if_then_else(load_channel >= 2 * channel_pairs, load_channel - 2 * channel_pairs, load_channel)
                    issue_channel_group(
                        A,
                        B_filter,
                        a0_shared,
                        a1_shared,
                        b_shared,
                        m_start,
                        n_start,
                        2 * pair,
                        load_channel,
                        2,
                        k_base,
                        False,
                        issue_a,
                        issue_b,
                    )
            if channel_tiles % 2:
                issue_channel_group(
                    A,
                    B_filter,
                    a0_shared,
                    a1_shared,
                    b_shared,
                    m_start,
                    n_start,
                    channel_tiles - 1,
                    channel_tiles - 1,
                    1,
                    k_base,
                    channel_pairs == 0,
                    issue_a,
                    issue_b,
                )
        else:
            # A0, A1 and B each carry TLS descriptor state. Keep a single
            # channel body to avoid retaining separate descriptor copies.
            for channel in T.Serial(channel_tiles, annotations={"tl.hcu_loop_unroll_disable": True}):
                load_channel = channel
                if stagger_groups > 1:
                    load_channel = channel + first_channel
                    load_channel = T.if_then_else(load_channel >= 2 * channel_pairs, load_channel - 2 * channel_pairs, load_channel)
                    load_channel = T.if_then_else(channel < 2 * channel_pairs, load_channel, channel)
                for sample in T.unroll(samples):
                    step = channel * samples + sample
                    issue_stage(
                        A,
                        B_filter,
                        a0_shared,
                        a1_shared,
                        b_shared,
                        m_start,
                        n_start,
                        load_channel,
                        sample,
                        k_base + step,
                        issue_a,
                        issue_b,
                        step == 0,
                        step > 1 and step % 2 == 1,
                    )

    @T.macro
    def produce_s_barrier_tiles(A, B_filter, a0_shared, a1_shared, b_shared, block_id, block_count, issue_a, issue_b):
        for block_iter in T.Serial(block_count):
            tile_id = block_id + block_iter * grid_size
            tm, tn = _int8_decode_tile_mn(tile_id, m_blocks, n_blocks, main_layout_kind, main_layout_group)
            m_start = tm * block_M
            n_start = tn * block_N
            k_base = (block_iter * (steps & 3)) & 3
            produce_s_barrier(
                A,
                B_filter,
                a0_shared,
                a1_shared,
                b_shared,
                m_start,
                n_start,
                tm * n_blocks if use_adaptive_dual_die_layout else block_id,
                k_base,
                issue_a,
                issue_b,
            )

    @T.macro
    def read_input(shared, fragment, slot, phase, free, ready):
        wait_slot(ready + 2 * slot, phase)
        T.ds_read_format(shared[slot * (shared.shape[0] // 2), :, :], fragment)
        T.abarrier_arrive(free + 2 * slot)

    @T.macro
    def read_weight(shared, fragment, slot, phase):
        wait_slot(B_READY_PING + 2 * slot, phase)
        T.ds_read_format(shared[slot * (shared.shape[0] // 2), :, :], fragment, alt=b_read_alt)
        T.abarrier_arrive(B_FREE_PING + 2 * slot)

    @T.macro
    def read_slot(a_shared, b_shared, a, b, slot, phase, free, ready, weight_first):
        if weight_first:
            read_weight(b_shared, b, slot, phase)
            read_input(a_shared, a, slot, phase, free, ready)
        else:
            read_input(a_shared, a, slot, phase, free, ready)
            read_weight(b_shared, b, slot, phase)

    @T.macro
    def release_slots(free):
        T.abarrier_arrive(free)
        T.abarrier_arrive(free + 2)
        T.abarrier_arrive(B_FREE_PING)
        T.abarrier_arrive(B_FREE_PONG)

    @T.macro
    def consume_pair(a_shared, b_shared, accum, a, b, free, ready, weight_first, ping_slot, ping_phase, pong_slot, pong_phase, clear):
        read_slot(a_shared, b_shared, a, b, ping_slot, ping_phase, free, ready, weight_first)
        if weight_first:
            T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, 8)
            T.sched_barrier(0)
        else:
            T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, 8)
            T.call_extern("tl::set_prio<1>", dtype="void")
        T.gemm(a, b, accum, clear_accum=clear, transpose_B=True, annotations=mmac_annotations)
        if weight_first:
            T.sched_barrier(0)
            T.ebarrier_arrive(CONSUMER_PONG_EBAR_ID, 8)
            T.sched_barrier(0)
        else:
            T.call_extern("tl::set_prio<0>", dtype="void")
        read_slot(a_shared, b_shared, a, b, pong_slot, pong_phase, free, ready, weight_first)
        if weight_first:
            T.call_extern("tl::set_prio<2>", dtype="void")
        else:
            T.ebarrier_sync_cnt(CONSUMER_PONG_EBAR_ID, 8)
            T.call_extern("tl::set_prio<3>", dtype="void")
        T.gemm(a, b, accum, transpose_B=True, annotations=mmac_annotations)
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def consume(a_shared, b_shared, accum, a, b, free, ready, weight_first, k_base):
        ping_slot = k_base & 1
        pong_slot = ping_slot ^ 1
        ping_phase = k_base >> 1
        pong_phase = (k_base + 1) >> 1
        if steps >= 2:
            # Use the first MMAC to initialize C at every persistent tile.
            consume_pair(
                a_shared,
                b_shared,
                accum,
                a,
                b,
                free,
                ready,
                weight_first,
                ping_slot,
                ping_phase & 1,
                pong_slot,
                pong_phase & 1,
                True,
            )
        if steps >= 4:
            for pair in T.Serial(1, steps // 2, annotations={"tl.hcu_loop_unroll_disable": True}):
                consume_pair(
                    a_shared,
                    b_shared,
                    accum,
                    a,
                    b,
                    free,
                    ready,
                    weight_first,
                    ping_slot,
                    (ping_phase + pair) & 1,
                    pong_slot,
                    (pong_phase + pair) & 1,
                    False,
                )
        if steps % 2:
            read_slot(a_shared, b_shared, a, b, ping_slot, (ping_phase + steps // 2) & 1, free, ready, weight_first)
            # An unpaired tail has no PONG rendezvous before the next tile.
            if weight_first or total_blocks > grid_size:
                T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, 8)
            else:
                T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, 8)
            T.gemm(a, b, accum, clear_accum=steps == 1, transpose_B=True, annotations=mmac_annotations)
        T.sched_barrier(0)

    @T.macro
    def consume_s_barrier_ping(a_shared, b_shared, accum, a, b, free, ready, second_consumer, ping_slot, ping_phase, first):
        read_slot(a_shared, b_shared, a, b, ping_slot, ping_phase, free, ready, second_consumer)
        T.call_extern("tl::set_prio<3>", dtype="void")
        if not second_consumer and not first:
            T.sync_warp()
        T.sched_barrier(0)
        T.gemm(a, b, accum, clear_accum=first, transpose_B=True, annotations=mmac_annotations)
        T.call_extern("tl::set_prio<0>", dtype="void")
        T.sched_barrier(0)

    @T.macro
    def consume_s_barrier_pong(a_shared, b_shared, accum, a, b, free, ready, second_consumer, pong_slot, pong_phase, rendezvous):
        read_slot(a_shared, b_shared, a, b, pong_slot, pong_phase, free, ready, second_consumer)
        if second_consumer:
            T.call_extern("tl::set_prio<1>", dtype="void")
        else:
            T.call_extern("tl::set_prio<2>", dtype="void")
        T.gemm(a, b, accum, transpose_B=True, annotations=mmac_annotations)
        if second_consumer and rendezvous:
            T.sched_barrier(0)
            T.sync_warp()
            T.sched_barrier(0)
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def consume_s_barrier_pair(
        a_shared,
        b_shared,
        accum,
        a,
        b,
        a_pong,
        b_pong,
        free,
        ready,
        second_consumer,
        ping_slot,
        ping_phase,
        pong_slot,
        pong_phase,
        first,
        rendezvous_after_pong,
    ):
        consume_s_barrier_ping(a_shared, b_shared, accum, a, b, free, ready, second_consumer, ping_slot, ping_phase, first)
        consume_s_barrier_pong(
            a_shared, b_shared, accum, a_pong, b_pong, free, ready, second_consumer, pong_slot, pong_phase, rendezvous_after_pong
        )

    @T.macro
    def consume_s_barrier(a_shared, b_shared, accum, a, b, a_pong, b_pong, free, ready, second_consumer, k_base):
        ping_slot = k_base & 1
        pong_slot = ping_slot ^ 1
        ping_phase = k_base >> 1
        pong_phase = (k_base + 1) >> 1
        if full_k_pairs == 2 and not second_consumer:
            # A one-trip steady loop gets folded, spilling C0's accumulator.
            # Keep both pongs in the same rolled loop for this short reduction.
            consume_s_barrier_ping(a_shared, b_shared, accum, a, b, free, ready, False, ping_slot, ping_phase & 1, True)
            for pair in T.Serial(full_k_pairs, annotations={"tl.hcu_loop_unroll_disable": True}):
                if pair != 0:
                    consume_s_barrier_ping(a_shared, b_shared, accum, a, b, free, ready, False, ping_slot, (ping_phase + pair) & 1, False)
                consume_s_barrier_pong(
                    a_shared, b_shared, accum, a_pong, b_pong, free, ready, False, pong_slot, (pong_phase + pair) & 1, False
                )
        else:
            if full_k_pairs >= 1:
                consume_s_barrier_pair(
                    a_shared,
                    b_shared,
                    accum,
                    a,
                    b,
                    a_pong,
                    b_pong,
                    free,
                    ready,
                    second_consumer,
                    ping_slot,
                    ping_phase & 1,
                    pong_slot,
                    pong_phase & 1,
                    True,
                    full_k_pairs > 1,
                )
            loop_end = full_k_pairs - 1 if second_consumer else full_k_pairs
            if loop_end > 1:
                for pair in T.Serial(1, loop_end, annotations={"tl.hcu_loop_unroll_disable": True}):
                    consume_s_barrier_pair(
                        a_shared,
                        b_shared,
                        accum,
                        a,
                        b,
                        a_pong,
                        b_pong,
                        free,
                        ready,
                        second_consumer,
                        ping_slot,
                        (ping_phase + pair) & 1,
                        pong_slot,
                        (pong_phase + pair) & 1,
                        False,
                        True,
                    )
            if second_consumer and full_k_pairs > 1:
                # Peel C1's final pair so there is no CTA barrier before the epilogue.
                consume_s_barrier_pair(
                    a_shared,
                    b_shared,
                    accum,
                    a,
                    b,
                    a_pong,
                    b_pong,
                    free,
                    ready,
                    second_consumer,
                    ping_slot,
                    (ping_phase + full_k_pairs - 1) & 1,
                    pong_slot,
                    (pong_phase + full_k_pairs - 1) & 1,
                    False,
                    False,
                )
        if steps % 2:
            read_slot(a_shared, b_shared, a, b, ping_slot, (ping_phase + full_k_pairs) & 1, free, ready, second_consumer)
            T.gemm(a, b, accum, clear_accum=steps == 1, transpose_B=True, annotations=mmac_annotations)
        T.sched_barrier(0)

    @T.macro
    def consume_tiles(
        a_shared,
        b_shared,
        a_tail_shared,
        b_tail_shared,
        WeightScale,
        Bias,
        ActivationScale,
        OutputInvScale,
        ResidualScale,
        Residual,
        O,
        block_id,
        block_count,
        has_tail_tile,
        tail_m_start,
        tail_n_start,
        free,
        ready,
        second_consumer,
        wave_base,
    ):
        release_slots(free)
        if not lo_only_tail:
            a = T.alloc_fragment((half_M, block_K), "int8")
            b = T.alloc_fragment((block_N, block_K), "int8")
            if use_s_barrier:
                a_pong = T.alloc_fragment((half_M, block_K), "int8")
                b_pong = T.alloc_fragment((block_N, block_K), "int8")
            accum = T.alloc_fragment((half_M, block_N), "int32")
            scale_shard = T.alloc_local((parameters_per_lane,), "float32")
            bias_shard = T.alloc_local((parameters_per_lane,), "float32")
            if fixed_n_tile:
                _, init_tn = _int8_decode_tile_mn(block_id, m_blocks, n_blocks, main_layout_kind, main_layout_group)
                prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, init_tn * block_N)
            for block_iter in T.Serial(block_count):
                tile_id = block_id + block_iter * grid_size
                tm, tn = _int8_decode_tile_mn(tile_id, m_blocks, n_blocks, main_layout_kind, main_layout_group)
                m_start = tm * block_M + (half_M if second_consumer else 0)
                n_start = tn * block_N
                if not fixed_n_tile:
                    prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start)
                # Carry both the LDS slot and its phase across output tiles.
                k_base = (block_iter * (steps & 3)) & 3
                if use_s_barrier:
                    consume_s_barrier(a_shared, b_shared, accum, a, b, a_pong, b_pong, free, ready, second_consumer, k_base)
                else:
                    consume(a_shared, b_shared, accum, a, b, free, ready, second_consumer, k_base)
                T.call_extern("tl::set_prio<1>", dtype="void")
                write_epilogue(
                    accum, ActivationScale, OutputInvScale, ResidualScale, scale_shard, bias_shard, Residual, O, m_start, n_start, wave_base,
                )
                T.call_extern("tl::set_prio<0>", dtype="void")
        if tail_tiles:
            if has_tail_tile:
                a_tail = T.alloc_fragment((tail_half_m, block_K), "int8")
                b_tail = T.alloc_fragment((effective_tail_n, block_K), "int8")
                a_tail_pong = T.alloc_fragment((tail_half_m, block_K), "int8")
                b_tail_pong = T.alloc_fragment((effective_tail_n, block_K), "int8")
                accum_tail = T.alloc_fragment((tail_half_m, effective_tail_n), "int32")
                tail_scale = T.alloc_local((tail_parameters_per_lane,), "float32")
                tail_bias = T.alloc_local((tail_parameters_per_lane,), "float32")
                prefetch_parameters(WeightScale, Bias, tail_scale, tail_bias, tail_n_start)
                consume_s_barrier(
                    a_tail_shared, b_tail_shared, accum_tail, a_tail, b_tail, a_tail_pong, b_tail_pong,
                    free, ready, second_consumer, tail_k_base,
                )
                T.call_extern("tl::set_prio<1>", dtype="void")
                write_epilogue(
                    accum_tail, ActivationScale, OutputInvScale, ResidualScale, tail_scale, tail_bias, Residual, O,
                    tail_m_start + (tail_half_m if second_consumer else 0), tail_n_start, wave_base,
                )
                T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, ResidualScale, Residual, O):
        if use_matrix_load_filter:
            B_filter = T.view(B, (OC, samples * IC))
        else:
            B_filter = B
        with T.Kernel(grid_size, threads=threads) as raw_block_id:
            if use_adaptive_dual_die_layout:
                block_id = _int8_logical_cta_id(raw_block_id, grid_size, use_die_contiguous_cta)
            else:
                # Raw ID parity selects the die. Give each die's consecutive
                # groups of n_blocks CTAs all OC tiles of one M tile.
                block_id = (
                    (raw_block_id // (2 * n_blocks) * 2 + raw_block_id % 2) * n_blocks + raw_block_id // 2 % n_blocks
                    if group_main_oc_on_die
                    else raw_block_id
                )
            a0_shared = T.alloc_shared((2, half_M, block_K), "int8")
            a1_shared = T.alloc_shared((2, half_M, block_K), "int8")
            b_shared = T.alloc_shared((2, block_N, block_K), "int8")
            block_count = (
                full_waves
                if tail_tiles
                else 1
                if total_blocks == grid_size
                else full_waves + T.if_then_else(block_id < total_blocks - full_waves * grid_size, 1, 0)
            )
            a0_tail_shared = T.view(a0_shared, (2 * tail_m_parts, tail_half_m, block_K)) if tail_tiles else a0_shared
            a1_tail_shared = T.view(a1_shared, (2 * tail_m_parts, tail_half_m, block_K)) if tail_tiles else a1_shared
            b_tail_shared = (
                T.view(b_shared, (2 * tail_n_parts, effective_tail_n, block_K))
                if tail_tiles and effective_tail_n != block_N
                else b_shared
            )
            tail_id = (
                _int8_grouped_tail_id(raw_block_id, tail_group_width, grid_size)
                if tail_tiles and group_tail_oc_on_die and tail_group_width > 1
                else raw_block_id
            )
            tail_m_start, tail_n_start = _int8_decode_tail_mn(tail_id, tail_rects, tail_balance_m, effective_tail_n)
            has_tail_tile = tail_id < tail_tiles
            tx = T.get_thread_binding()

            T.abarrier_init(A_FREE_PING, 4)
            T.abarrier_init(A_FREE_PONG, 4)
            T.abarrier_init(A1_FREE_PING, 4)
            T.abarrier_init(A1_FREE_PONG, 4)
            T.abarrier_init(B_FREE_PING, 8)
            T.abarrier_init(B_FREE_PONG, 8)
            T.abarrier_init(A_READY_PING, 4)
            T.abarrier_init(A_READY_PONG, 4)
            T.abarrier_init(A1_READY_PING, 4)
            T.abarrier_init(A1_READY_PONG, 4)
            T.abarrier_init(B_READY_PING, 4)
            T.abarrier_init(B_READY_PONG, 4)
            with T.attr(0, "pragma_import_c", CONV_WASP_SOURCE + INT8_STORE_SOURCE):
                if use_s_barrier:
                    T.sync_warp()
                else:
                    T.ebarrier_sync_cnt(EBAR_ID, 12)

            if tx < 256:
                T.set_max_nreg(producer_regs, 0)
                if not lo_only_tail:
                    for block_iter in T.Serial(block_count):
                        tile_id = block_id + block_iter * grid_size
                        tm, tn = _int8_decode_tile_mn(tile_id, m_blocks, n_blocks, main_layout_kind, main_layout_group)
                        m_start = tm * block_M
                        n_start = tn * block_N
                        k_base = (block_iter * (steps & 3)) & 3
                        if use_s_barrier:
                            produce_s_barrier(
                                A,
                                B_filter,
                                a0_shared,
                                a1_shared,
                                b_shared,
                                m_start,
                                n_start,
                                tm * n_blocks if use_adaptive_dual_die_layout else block_id,
                                k_base,
                                True,
                                not dual_producer,
                            )
                        elif stagger_groups > 1 and channel_tiles % 2 == 0:
                            k_offset = (tm if use_adaptive_dual_die_layout else block_id // n_blocks) % stagger_groups
                            for pair in T.Serial(channel_pairs, annotations={"tl.hcu_loop_unroll_disable": True}):
                                shifted = pair + k_offset
                                load_pair = T.if_then_else(shifted >= channel_pairs, shifted - channel_pairs, shifted)
                                for pair_step in T.unroll(2):
                                    issue_stage(
                                        A,
                                        B_filter,
                                        a0_shared,
                                        a1_shared,
                                        b_shared,
                                        m_start,
                                        n_start,
                                        load_pair * 2 + pair_step,
                                        0,
                                        k_base + pair * 2 + pair_step,
                                        True,
                                        True,
                                        False,
                                        False,
                                    )
                        else:
                            for channel in T.Serial(channel_tiles, annotations={"tl.hcu_loop_unroll_disable": True}):
                                load_channel = channel
                                if stagger_groups > 1:
                                    # Retain the odd K tail in the same producer loop and descriptor state.
                                    shifted = channel // 2 + (tm if use_adaptive_dual_die_layout else block_id // n_blocks) % stagger_groups
                                    load_pair = T.if_then_else(shifted >= channel_pairs, shifted - channel_pairs, shifted)
                                    load_channel = T.if_then_else(channel < channel_pairs * 2, load_pair * 2 + channel % 2, channel)
                                # Keep sample immediates visible to the TLS lowering.
                                for sample in T.unroll(samples):
                                    issue_stage(
                                        A,
                                        B_filter,
                                        a0_shared,
                                        a1_shared,
                                        b_shared,
                                        m_start,
                                        n_start,
                                        load_channel,
                                        sample,
                                        k_base + channel * samples + sample,
                                        True,
                                        True,
                                        False,
                                        False,
                                    )
                if tail_tiles:
                    if has_tail_tile:
                        tail_parent = tail_m_start // block_M * n_blocks + tail_n_start // block_N
                        produce_s_barrier(
                            A, B_filter, a0_tail_shared, a1_tail_shared, b_tail_shared,
                            tail_m_start, tail_n_start, tail_parent, tail_k_base, True, True,
                        )
            elif dual_producer and tx < producer_threads:
                T.set_max_nreg(producer_regs, 0)
                produce_s_barrier_tiles(A, B_filter, a0_shared, a1_shared, b_shared, block_id, block_count, False, True)
            elif tx < producer_threads + 256:
                T.set_max_nreg(consumer_regs, 0)
                consume_tiles(
                    a0_shared,
                    b_shared,
                    a0_tail_shared,
                    b_tail_shared,
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    ResidualScale,
                    Residual,
                    O,
                    block_id,
                    block_count,
                    has_tail_tile,
                    tail_m_start,
                    tail_n_start,
                    A_FREE_PING,
                    A_READY_PING,
                    False,
                    producer_threads // 64,
                )
            else:
                T.set_max_nreg(consumer_regs, 0)
                consume_tiles(
                    a1_shared,
                    b_shared,
                    a1_tail_shared,
                    b_tail_shared,
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    ResidualScale,
                    Residual,
                    O,
                    block_id,
                    block_count,
                    has_tail_tile,
                    tail_m_start,
                    tail_n_start,
                    A1_FREE_PING,
                    A1_READY_PING,
                    True,
                    producer_threads // 64 + 4,
                )

    if requantize:
        if has_residual_scale:

            @T.prim_func
            def kernel_wasp_int8_scaled_residual(
                A: T.Tensor((N, H, W, IC), "int8"),
                B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
                ActivationScale: T.Tensor((1,), "float32"),
                WeightScale: T.Tensor((OC,), "float32"),
                Bias: T.Tensor((OC,), "float32"),
                OutputInvScale: T.Tensor((1,), "float32"),
                ResidualScale: T.Tensor((1,), "float32"),
                Residual: T.Tensor((M, OC), "int8"),
                O: T.Tensor((M, OC), "int8"),
            ):
                run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, ResidualScale, Residual, O)

            return (
                kernel_wasp_int8_scaled_residual.with_attr("global_symbol", "kernel_wasp_int8_requant_scaled_residual_s_barrier")
                if use_s_barrier
                else kernel_wasp_int8_scaled_residual
            )

        if has_residual:

            @T.prim_func
            def kernel_wasp_int8_residual(
                A: T.Tensor((N, H, W, IC), "int8"),
                B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
                ActivationScale: T.Tensor((1,), "float32"),
                WeightScale: T.Tensor((OC,), "float32"),
                Bias: T.Tensor((OC,), "float32"),
                OutputInvScale: T.Tensor((1,), "float32"),
                Residual: T.Tensor((M, OC), "int8"),
                O: T.Tensor((M, OC), "int8"),
            ):
                run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, ActivationScale, Residual, O)

            return (
                kernel_wasp_int8_residual.with_attr("global_symbol", "kernel_wasp_int8_requant_residual_s_barrier")
                if use_s_barrier
                else kernel_wasp_int8_residual
            )

        @T.prim_func
        def kernel_wasp_int8(
            A: T.Tensor((N, H, W, IC), "int8"),
            B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
            ActivationScale: T.Tensor((1,), "float32"),
            WeightScale: T.Tensor((OC,), "float32"),
            Bias: T.Tensor((OC,), "float32"),
            OutputInvScale: T.Tensor((1,), "float32"),
            O: T.Tensor((M, OC), "int8"),
        ):
            run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, ActivationScale, O, O)

        return kernel_wasp_int8.with_attr("global_symbol", "kernel_wasp_int8_requant_s_barrier") if use_s_barrier else kernel_wasp_int8

    if has_residual:

        @T.prim_func
        def kernel_wasp_residual(
            A: T.Tensor((N, H, W, IC), "int8"),
            B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
            ActivationScale: T.Tensor((1,), "float32"),
            WeightScale: T.Tensor((OC,), "float32"),
            Bias: T.Tensor((OC,), "float32"),
            Residual: T.Tensor((M, OC), "float16"),
            O: T.Tensor((M, OC), "float16"),
        ):
            run_wasp(A, B, ActivationScale, WeightScale, Bias, ActivationScale, ActivationScale, Residual, O)

        return (
            kernel_wasp_residual.with_attr("global_symbol", "kernel_wasp_int8_dequant_residual_s_barrier")
            if use_s_barrier
            else kernel_wasp_residual
        )

    @T.prim_func
    def kernel_wasp(
        A: T.Tensor((N, H, W, IC), "int8"),
        B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
        ActivationScale: T.Tensor((1,), "float32"),
        WeightScale: T.Tensor((OC,), "float32"),
        Bias: T.Tensor((OC,), "float32"),
        O: T.Tensor((M, OC), "float16"),
    ):
        run_wasp(A, B, ActivationScale, WeightScale, Bias, ActivationScale, ActivationScale, O, O)

    return kernel_wasp.with_attr("global_symbol", "kernel_wasp_int8_dequant_s_barrier") if use_s_barrier else kernel_wasp


def conv2d_int8_bias_relu(*args, **kwargs):
    """Compatibility entry point for the cached PyTorch INT8 API."""
    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu as run

    return run(*args, **kwargs)
