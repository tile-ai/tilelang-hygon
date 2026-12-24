"""HCU TLS implicit convolution using the GEMM WASP persistent schedule.

Square 1/3/5/7 filters support static stride, dilation and padding.
NHWC inputs and native OC/R/S/IC
weights are read directly by TLS or the optional MLS filter path. Producers
issue A0, B, A1 with independent handoffs for each A half. This baseline includes the C1 arrive-before-address
scheduling barrier; both TLS bypass policies default to off.
The producer sample period is locally unrolled to expose instruction immediates.
The 256x256x64 A/B ping/pong buffers use
128 KiB LDS, with 128 FLOP per requested input byte (before output stores).
"""

import tilelang as tl
import tilelang.hcu.language as T
from perf.gemm.gemm_wasp import (
    A_FREE_PING,
    A_FREE_PONG,
    A_READY_PING,
    A_READY_PONG,
    B_FREE_PING,
    B_FREE_PONG,
    B_READY_PING,
    B_READY_PONG,
    CONSUMER_PING_EBAR_ID,
    CONSUMER_PONG_EBAR_ID,
    EBAR_ID,
    MLS_CONSUMER_MAX_NREG_3BR,
    WASP_PASS_CONFIGS,
    WARP_SIZE,
    _validate_alignment,
)


# Leave the GEMM register policy unchanged. The three TLS states need a
# larger producer budget: 16 + 244 + 244 = 504 VGPRs per SIMD.
TLS_PRODUCER_MAX_NREG_3BR = 16

# Keep device function placement local to convolution, without mutating GEMM.
CONV_WASP_PASS_CONFIGS = {
    **WASP_PASS_CONFIGS,
    tl.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: [
        *WASP_PASS_CONFIGS.get(tl.PassConfigKey.TL_DEVICE_COMPILE_FLAGS, []),
        "-Xarch_device",
        "-falign-functions=4096",
    ],
}

# Existing A_* slots 0..3 now belong to A0 only; B remains in 4..7.
A1_FREE_PING = 8
A1_READY_PING = 9
A1_FREE_PONG = 10
A1_READY_PONG = 11


# Scheduling constraint specific to this kernel's unrolled producer. Keep
# derived weight addresses in the current iteration instead of retaining all
# sample bases across the persistent loop. The empty asm has no GPU opcode.
CONV_WASP_SOURCE = r"""
#include <tl_templates/hcu/core.hpp>
#include <tl_templates/hcu/mls/tilelang_mls_base.hpp>
namespace conv_wasp {
template <int MinHW>
TL_DEVICE void assume_nhw(int n, int h, int w) {
  __builtin_assume(n > 0 && n <= 65535);
  __builtin_assume(h >= MinHW && h <= 65535);
  __builtin_assume(w >= MinHW && w <= 65535);
}

// These persistent output-tile origins are nonnegative. Preserve the bound
// across readfirstlane so dynamic div/rem need no signed corrections.
TL_DEVICE int nonnegative_pixel(int value) {
  int uniform = __builtin_amdgcn_readfirstlane(value);
  __builtin_assume(uniform >= 0);
  return uniform;
}

TL_DEVICE ::tl::index_t scoped_k_base(::tl::index_t value) {
  asm volatile("" : "+s"(value));
  return value;
}

template <int Tile>
TL_DEVICE int scalar_store_filter(int excess) {
  const int uniform = __builtin_amdgcn_readfirstlane(excess);
  int clipped;
  asm("s_max_i32 %0, %1, 0\n\ts_min_i32 %0, %0, %2"
      : "=&s"(clipped) : "s"(uniform), "n"(Tile));
  return clipped;
}

// Kernel-local FP32 LTS C fragment -> B16 Alt4 store. Both consumer groups
// use the existing 2x2 wave partition for all supported BM/BN=128/256 tiles.
// BlockM is one consumer's half of block_M. All fragment indexing is static;
// global origins and bounds are supplied anew for each persistent tile.
template <int BlockM, int BlockN, int AtomsPerBatch, bool CheckM, bool CheckN, bool ScalarFilters = false, typename Convert>
TL_DEVICE void pack_store_converted(::tl::half_t *dst, int stride, int rows,
                                    int m_base, int n_base, int wave_base, Convert convert) {
  static_assert(BlockM == 32 || BlockM == 64 || BlockM == 128);
  static_assert(BlockN == 128 || BlockN == 256);
  static_assert(AtomsPerBatch == 2);
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomRows = WaveM == 16 ? 16 : 32;
  constexpr int AtomElements = AtomRows / 2;
  constexpr int AtomCols = WaveN / 32;
  constexpr int Atoms = (WaveM / AtomRows) * AtomCols;
  static_assert(Atoms % AtomsPerBatch == 0);
  const int wave = ::tl::get_warp_id() - wave_base;
  const int wm = wave % 2, wn = wave / 2;
  auto boundary_filter = [](int excess, auto tile) {
    if constexpr (ScalarFilters)
      return scalar_store_filter<tile.value>(excess);
    else
      return ::tl::max(0, ::tl::min(static_cast<int>(tile.value), excess));
  };
  ::tl::half_t packed[AtomElements * AtomsPerBatch];
  ::tl::static_for<0, Atoms / AtomsPerBatch, 1>{}([&](auto batch) {
    ::tl::static_for<0, AtomsPerBatch * AtomElements, 1>{}([&](auto j) {
      constexpr int i = batch.value * AtomsPerBatch * AtomElements + j.value;
      constexpr int row_span = AtomElements * AtomCols;
      // The same permutation as T.copy from this GEMM C layout to the
      // 32x32 B16 Alt4 store layout, parameterized by per-wave N extent.
      constexpr int source = (i / row_span) * row_span
                           + ((i % AtomElements) / 8) * (8 * AtomCols)
                           + ((i % row_span) / AtomElements) * 8
                           + (i % 2) * 4 + ((i % 8) / 2);
      packed[j.value] = convert(::tl::number<source>{}, ::tl::number<i>{});
    });
    ::tl::static_for<0, AtomsPerBatch, 1>{}([&](auto j) {
      constexpr int atom = batch.value * AtomsPerBatch + j.value;
      const int m = m_base + wm * WaveM + (atom / AtomCols) * AtomRows;
      const int n = n_base + wn * WaveN + (atom % AtomCols) * 32;
      const int mf = CheckM ? boundary_filter(m + AtomRows - rows, ::tl::number<AtomRows>{}) : 0;
      const int nf = CheckN ? boundary_filter(n + 32 - stride, ::tl::number<32>{}) : 0;
      const auto resource = ::tl::mls::make_mls_resource(
          static_cast<const void *>(dst + static_cast<int64_t>(m) * stride + n),
          stride, nf, mf, ::tl::mls::detail::mfmt_traits<4>::value);
      if constexpr (AtomRows == 16) {
        const auto data = *reinterpret_cast<const ::tl::int32x4_t *>(packed + j.value * AtomElements);
        __builtin_hcu_matrix_store_32x16_b16(data, resource, 0, true, true, false, false);
      } else {
        const auto data = *reinterpret_cast<const ::tl::int32x8_t *>(packed + j.value * AtomElements);
        __builtin_hcu_matrix_store_32x32_b16(data, resource, 0, true, true, false, false);
      }
    });
    // Compiler scheduling constraint only; emits no GPU instruction or wait.
    __builtin_amdgcn_sched_barrier(0);
  });
}

template <int BlockM, int BlockN, int AtomsPerBatch, bool CheckM, bool CheckN>
TL_DEVICE void pack_store(const float *src, ::tl::half_t *dst, int stride,
                          int rows, int m_base, int n_base, int wave_base) {
  pack_store_converted<BlockM, BlockN, AtomsPerBatch, CheckM, CheckN>(
      dst, stride, rows, m_base, n_base, wave_base,
      [&](auto source, auto) { return static_cast<::tl::half_t>(src[source.value]); });
}
}
"""


def _conv_geometry(H, W, kernel_H, kernel_W, stride, dilation, padding):
    if type(kernel_H) is not int or type(kernel_W) is not int or kernel_H != kernel_W or kernel_H not in (1, 3, 5, 7):
        raise ValueError("TLS requires static square kernel_H=kernel_W in (1, 3, 5, 7)")
    if type(stride) is not int or stride not in (1, 2):
        raise ValueError("TLS stride must be a static integer in (1, 2)")
    if type(dilation) is not int or dilation not in (1, 2, 3):
        raise ValueError("TLS dilation must be a static integer in (1, 2, 3)")
    if padding is None:
        padding = kernel_H // 2
    if type(padding) is not int or padding not in (0, 1, 2, 3):
        raise ValueError("TLS padding must be a static integer in [0, 3]")
    output_h = (H + 2 * padding - dilation * (kernel_H - 1) - 1) // stride + 1
    output_w = (W + 2 * padding - dilation * (kernel_W - 1) - 1) // stride + 1
    for size in (output_h, output_w):
        if isinstance(size, int) and size <= 0:
            raise ValueError("convolution must have a nonempty output")
    return padding, output_h, output_w


@tl.jit(
    out_idx=[-1],
    pass_configs=CONV_WASP_PASS_CONFIGS,
)
def conv_wasp_persistent(
    N,
    H,
    W,
    IC: int,
    OC: int,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 64,
    num_persistent_blocks: int = 48,
    use_matrix_store: bool = True,
    input_bypass_l1: bool = False,
    filter_bypass_l1: bool = False,
    use_matrix_load_filter: bool = False,
    unroll_samples: bool = True,
    kernel_H: int = 3,
    kernel_W: int = 3,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    max_m_align: int = 1,
    matrix_store_batch_atoms: int = 2,
    k_stagger_groups: int = 0,
):
    """NHWC x OC/R/S/IC, square 1/3/5/7, static convolution geometry.

    Four producer waves feed two groups of four consumer waves, partitioned
    along M. IC padded to 32 and divisible by 64 retains the requested BK32/64
    path. Other IC uses BK32 and one sample per load; the channel tail is zero-filled
    to 32 slots. Input/weight shapes remain real, without global repacking. num_persistent_blocks=1 runs every
    output tile on one CTA/CU. Reduction order is channel-major, sample-minor.
    A0 and A1 have independent LDS handoffs; B is shared by both consumers.
    kernel_H/kernel_W are static and must match the TLS square-filter modes.
    Stride=1/2, dilation=1/2/3 and padding=0..3 are static. Padding defaults
    to kernel_H//2, preserving H/W when stride=dilation=1. Descriptor dimensions
    N/H/W may be dynamic; all other geometry remains static. Alignment
    for output M is capped at twice block_M. Static filter extents need no
    alignment hints. Callers must honor the chosen M alignment, positive
    16-bit input/output-size contracts and signed 32-bit output pixel count.
    Optional MLS filter loads use a zero-copy [OC, kernel_H*kernel_W*IC] view. Each
    K step stays inside one sample, preserving the TLS input's K order.
    If IC is not divisible by the effective BK, weights use native TLS instead
    of MLS to enforce each sample's channel bound. In that fallback the
    MLS-only bypass request does not apply. No empty sample is added.
    Locally unroll the producer sample period to expose TLS immediates while
    keeping the channel loop rolled. Consumers retain their original loops.
    Remaining pairs are separately unrolled without a runtime guard. MLS
    filter loads explicitly cache the innermost source axis to limit pressure.
    Cache policies are compile-time specializations. TLS BPS requires gfx948/B1;
    the optional MLS filter path supports BPS on gfx946/gfx948.
    Matrix stores pack/write two atoms at a time for every supported block
    shape; matrix_store_batch_atoms=0 retains T.copy + T.matrix_store as a
    comparison. The batching is independent of BK and persistent tile count.
    k_stagger_groups is a compile-time option: 0 disables K staggering; a
    positive power of two requests up to that many CTA M-stripe-dependent
    starts. Each CTA retains its starting phase across persistent output tiles.
    The effective count is capped to a power of two that fits the full producer
    sample periods. Rotate whole periods to preserve immediate sample indices;
    remaining pairs and the final unpaired tile retain their original order.
    """
    if type(k_stagger_groups) is not int or k_stagger_groups < 0 or (k_stagger_groups and k_stagger_groups & (k_stagger_groups - 1)):
        raise ValueError("k_stagger_groups must be 0 or a positive power of two")
    if min(IC, OC, num_persistent_blocks) <= 0:
        raise ValueError("dimensions and persistent block count must be positive")
    for dimension in (N, H, W):
        if isinstance(dimension, int) and not 1 <= dimension <= 65535:
            raise ValueError("TLS N/H/W dimensions must be in [1, 65535]")
    padding, OH, OW = _conv_geometry(H, W, kernel_H, kernel_W, stride, dilation, padding)
    if block_M not in (128, 256) or block_N not in (128, 256):
        raise ValueError("this WASP configuration supports block_M/N=128 or 256")
    if block_K not in (32, 64):
        raise ValueError("block_K must be 32 or 64")
    if matrix_store_batch_atoms not in (0, 2):
        raise ValueError("matrix_store_batch_atoms must be 0 (baseline) or 2")
    # Static specialization: preserve the established divisible-64 kernel;
    # avoid cross-sample packing and empty GEMM samples for all other IC.
    padded_IC = tl.cdiv(IC, 32) * 32
    if padded_IC % 64:
        block_K = 32
    channel_tiles = tl.cdiv(IC, block_K)
    if use_matrix_load_filter and IC % block_K:
        # A flattened MLS view would cross the real per-sample IC boundary.
        # TLS keeps real T# dimensions and zero-fills only that channel tail.
        use_matrix_load_filter = False
        filter_bypass_l1 = False
    # The optional rolled diagnostic keeps dynamic sample-dispatch values
    # alive. Only its new channel-tail specialization needs a larger budget;
    # both policies total 504, and the normal unrolled path stays 16/244/244.
    rolled_channel_tail = IC % 64 != 0 and not unroll_samples
    producer_max_nreg = 24 if rolled_channel_tail else TLS_PRODUCER_MAX_NREG_3BR
    consumer_max_nreg = 240 if rolled_channel_tail else MLS_CONSUMER_MAX_NREG_3BR
    if 2 * (block_M + block_N) * block_K * 2 > 128 * 1024:
        raise ValueError("ping/pong A/B tiles exceed 128 KiB LDS")
    sample_count = kernel_H * kernel_W
    M, K = N * OH * OW, sample_count * IC
    if isinstance(M, int) and M > 2**31 - 1:
        raise ValueError("WASP output pixel count N*OH*OW must fit in signed 32 bits")
    _validate_alignment(max_m_align, "M")
    max_m_align = min(max_m_align, 2 * block_M)
    if isinstance(M, int) and M % max_m_align:
        raise ValueError("M must satisfy max_m_align")
    dtype, accum_dtype = "float16", "float"
    num_producer_waves = 4
    num_consumer_waves_per_group = 4
    num_consumer_waves = num_consumer_waves_per_group * 2
    threads = (num_producer_waves + num_consumer_waves) * WARP_SIZE
    producer_tx = num_producer_waves * WARP_SIZE
    consumer0_tx = (num_producer_waves + num_consumer_waves_per_group) * WARP_SIZE
    m_blocks = M // block_M if max_m_align % block_M == 0 else T.ceildiv(M, block_M)
    n_blocks = tl.cdiv(OC, block_N)
    total_blocks = m_blocks * n_blocks
    # Do not launch idle persistent blocks.
    grid_size = T.min(num_persistent_blocks, total_blocks)
    k_tiles = sample_count * channel_tiles
    full_k_pairs = k_tiles // 2
    # One pair advances two samples. Supported filters have odd sample_count,
    # so sample_count pairs repeat the immediate pattern over two IC groups.
    # A single-K-tile 1x1 convolution has zero pairs and only the ping tail.
    producer_pair_period = min(sample_count, max(1, full_k_pairs)) if unroll_samples else 1
    producer_periods = full_k_pairs // producer_pair_period
    stagger_groups = min(k_stagger_groups, 1 << (producer_periods.bit_length() - 1)) if k_stagger_groups and producer_periods > 1 else 0
    # Valid ping/pong pairs left after the complete unrolled periods.
    producer_remaining_pairs = full_k_pairs % producer_pair_period
    # Match the source [OC, R*S*IC] view's innermost axis. Keep unrolled
    # filter addresses on resource-K without changing the automatic policy.
    mls_annotations = {"tl.mls_resource_axis": -1} if unroll_samples else None
    # MLS is selected only when each K window stays within a valid sample.
    # Constrain address lifetimes in incomplete periods and short dynamic-NHW
    # reductions, where constant weight bases otherwise compete with setup.
    dynamic_nhw = any(not isinstance(extent, int) for extent in (N, H, W))
    min_input_hw = max(1, dilation * (kernel_H - 1) + 1 - 2 * padding)
    scope_filter_k = (
        use_matrix_load_filter and unroll_samples and (producer_remaining_pairs != 0 or (dynamic_nhw and producer_periods <= 1))
    )
    # Rotated full periods stay within the real filter K when MLS is enabled
    # (IC is divisible by BK). Retain automatic OC/MN boundary handling.
    mls_boundary = (None, False) if scope_filter_k or stagger_groups > 1 else None
    # At most one unpaired K tile. In sample-minor order this is the last
    # sample of the last IC group, not a partial or out-of-range sample.
    tail_tiles = k_tiles % 2
    tail_sample = sample_count - 1
    tail_channel = (channel_tiles - 1) * block_K
    tail_filter_k = tail_sample * IC + tail_channel
    has_first_pair = full_k_pairs > 0
    remaining_pair_end = max(1, full_k_pairs)
    tail_clear_accum = not has_first_pair
    if block_M % 2 != 0:
        raise ValueError("M-partitioned consumers require an even block_M")
    half_M = block_M // 2
    batched_matrix_store = use_matrix_store and matrix_store_batch_atoms == 2
    store_function = f"conv_wasp::pack_store<{half_M}, {block_N}, 2, {int(max_m_align % block_M != 0)}, {int(OC % block_N != 0)}>"
    b_ds_read_alt = 2 if use_matrix_store else 1
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1} if use_matrix_store else {"trans_c": True}

    @T.macro
    def issue_pair(A, B_filter, A0_shared, A1_shared, B_shared, bx, by, block_iter, ping_slot, pong_slot, k_pair, load_pair):
        # Compute both phases before the first synchronization point.
        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
        k_ping = load_pair * 2
        k_pong = k_ping + 1
        filter_k_ping = (k_ping % sample_count) * IC + (k_ping // sample_count) * block_K
        filter_k_pong = (k_pong % sample_count) * IC + (k_pong // sample_count) * block_K
        if scope_filter_k:
            filter_k_ping = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", filter_k_ping)
            filter_k_pong = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", filter_k_pong)
        T.abarrier_try_wait(A_FREE_PING + ping_slot * 2, ping_phase)
        T.abarrier_seq(A_READY_PING + ping_slot * 2)
        T.img2col_load(
            A,
            A0_shared[ping_slot, :, :],
            output_coord=(
                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M), 0, 0)
                if dynamic_nhw
                else (
                    (by * block_M) % OW,
                    (by * block_M) // OW % OH,
                    (by * block_M) // (OH * OW),
                )
            ),
            filter_size=kernel_H,
            padding=padding,
            stride=stride,
            dilation=dilation,
            coffset=(k_ping // sample_count) * (block_K // 32),
            sample_idx=k_ping % sample_count,
            bypass_l1=input_bypass_l1,
        )
        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
        T.abarrier_try_wait(B_FREE_PING + ping_slot * 2, ping_phase)
        T.abarrier_seq(B_READY_PING + ping_slot * 2)
        if use_matrix_load_filter:
            T.matrix_load(
                B_filter[bx * block_N, filter_k_ping],
                B_shared[ping_slot, :, :],
                bypass_l1=filter_bypass_l1,
                annotations=mls_annotations,
                boundary=mls_boundary,
            )
        else:
            T.filter_load(
                B_filter,
                B_shared[ping_slot, :, :],
                output_channel=bx * block_N,
                coffset=(k_ping // sample_count) * (block_K // 32),
                sample_idx=k_ping % sample_count,
                bypass_l1=filter_bypass_l1,
            )
        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
        T.abarrier_try_wait(A1_FREE_PING + ping_slot * 2, ping_phase)
        T.abarrier_seq(A1_READY_PING + ping_slot * 2)
        T.img2col_load(
            A,
            A1_shared[ping_slot, :, :],
            output_coord=(
                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M + half_M), 0, 0)
                if dynamic_nhw
                else (
                    (by * block_M + half_M) % OW,
                    (by * block_M + half_M) // OW % OH,
                    (by * block_M + half_M) // (OH * OW),
                )
            ),
            filter_size=kernel_H,
            padding=padding,
            stride=stride,
            dilation=dilation,
            coffset=(k_ping // sample_count) * (block_K // 32),
            sample_idx=k_ping % sample_count,
            bypass_l1=input_bypass_l1,
        )
        T.abarrier_arrive(A1_READY_PING + ping_slot * 2)
        T.sched_barrier(0)
        T.abarrier_try_wait(A_FREE_PING + pong_slot * 2, pong_phase)
        T.abarrier_seq(A_READY_PING + pong_slot * 2)
        # TLS A/B share the same (sample, channel) K order.
        T.img2col_load(
            A,
            A0_shared[pong_slot, :, :],
            output_coord=(
                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M), 0, 0)
                if dynamic_nhw
                else (
                    (by * block_M) % OW,
                    (by * block_M) // OW % OH,
                    (by * block_M) // (OH * OW),
                )
            ),
            filter_size=kernel_H,
            padding=padding,
            stride=stride,
            dilation=dilation,
            coffset=(k_pong // sample_count) * (block_K // 32),
            sample_idx=k_pong % sample_count,
            bypass_l1=input_bypass_l1,
        )
        T.abarrier_arrive(A_READY_PING + pong_slot * 2)
        T.abarrier_try_wait(B_FREE_PING + pong_slot * 2, pong_phase)
        T.abarrier_seq(B_READY_PING + pong_slot * 2)
        if use_matrix_load_filter:
            T.matrix_load(
                B_filter[bx * block_N, filter_k_pong],
                B_shared[pong_slot, :, :],
                bypass_l1=filter_bypass_l1,
                annotations=mls_annotations,
                boundary=mls_boundary,
            )
        else:
            T.filter_load(
                B_filter,
                B_shared[pong_slot, :, :],
                output_channel=bx * block_N,
                coffset=(k_pong // sample_count) * (block_K // 32),
                sample_idx=k_pong % sample_count,
                bypass_l1=filter_bypass_l1,
            )
        T.abarrier_arrive(B_READY_PING + pong_slot * 2)
        T.abarrier_try_wait(A1_FREE_PING + pong_slot * 2, pong_phase)
        T.abarrier_seq(A1_READY_PING + pong_slot * 2)
        # TLS A/B share the same (sample, channel) K order.
        T.img2col_load(
            A,
            A1_shared[pong_slot, :, :],
            output_coord=(
                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M + half_M), 0, 0)
                if dynamic_nhw
                else (
                    (by * block_M + half_M) % OW,
                    (by * block_M + half_M) // OW % OH,
                    (by * block_M + half_M) // (OH * OW),
                )
            ),
            filter_size=kernel_H,
            padding=padding,
            stride=stride,
            dilation=dilation,
            coffset=(k_pong // sample_count) * (block_K // 32),
            sample_idx=k_pong % sample_count,
            bypass_l1=input_bypass_l1,
        )
        T.abarrier_arrive(A1_READY_PING + pong_slot * 2)

    @T.prim_func
    def _conv_wasp_persistent(
        A: T.Tensor((N, H, W, IC), dtype),
        B: T.Tensor((OC, kernel_H, kernel_W, IC), dtype),
        C: T.Tensor((M, OC), dtype),
    ):
        if use_matrix_load_filter:
            B_matrix = T.view(B, (OC, K))
        T.assume(N > 0)
        T.assume(N <= 65535)
        T.assume(H > 0)
        T.assume(H <= 65535)
        T.assume(W > 0)
        T.assume(W <= 65535)
        T.assume(OH > 0)
        T.assume(OW > 0)
        T.assume(M > 0)
        if max_m_align > 1:
            T.assume(M % max_m_align == 0)
        with T.Kernel(grid_size, threads=threads) as block_id:
            tx = T.get_thread_binding()
            if dynamic_nhw:
                # T.assume guides TIR analysis; preserve its size contract for
                # LLVM as well, including arithmetic hoisted before TLS setup.
                T.evaluate(T.call_extern("handle", f"conv_wasp::assume_nhw<{min_input_hw}>", N, H, W))

            A0_shared = T.alloc_shared((2, half_M, block_K), dtype)
            A1_shared = T.alloc_shared((2, half_M, block_K), dtype)
            B_shared = T.alloc_shared((2, block_N, block_K), dtype)

            A_local_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local = T.alloc_fragment((half_M, block_N), accum_dtype)
            if use_matrix_store and not batched_matrix_store:
                C_store_local = T.alloc_fragment((half_M, block_N), dtype)
            A_local1_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local1_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local1_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local1_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local1 = T.alloc_fragment((half_M, block_N), accum_dtype)
            if use_matrix_store and not batched_matrix_store:
                C_store_local1 = T.alloc_fragment((half_M, block_N), dtype)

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
            # Import beside the prologue sync, leaving the WDRA role ladder
            # directly inside the thread scope.
            with T.attr(0, "pragma_import_c", CONV_WASP_SOURCE if scope_filter_k or dynamic_nhw or batched_matrix_store else ""):
                T.ebarrier_sync_cnt(EBAR_ID, num_producer_waves + num_consumer_waves)

            if tx < producer_tx:
                T.set_max_nreg(producer_max_nreg, 0)
                # When tile_count < requested grid every launched CTA has one
                # tile; otherwise grid_size == requested grid. The constant
                # stride is valid in both cases and avoids runtime division.
                producer_block_count = T.ceildiv(total_blocks - block_id, num_persistent_blocks)
                for block_iter in T.Serial(producer_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * num_persistent_blocks + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Expand remaining pairs separately, so setup can be
                    # shared without crossing a runtime tail condition.
                    for pair_period in T.Serial(
                        producer_periods,
                        annotations={"tl.hcu_loop_unroll_disable": True},
                    ):
                        if stagger_groups > 1:
                            # A CTA keeps its initial M-stripe phase across
                            # persistent output tiles.
                            shifted_period = pair_period + (block_id // n_blocks) % stagger_groups
                            load_period = T.if_then_else(
                                shifted_period >= producer_periods,
                                shifted_period - producer_periods,
                                shifted_period,
                            )
                        else:
                            load_period = pair_period
                        for pair_step in T.unroll(producer_pair_period):
                            k_pair = pair_period * producer_pair_period + pair_step
                            load_pair = load_period * producer_pair_period + pair_step
                            if use_matrix_load_filter:
                                issue_pair(
                                    A, B_matrix, A0_shared, A1_shared, B_shared, bx, by, block_iter, ping_slot, pong_slot, k_pair, load_pair
                                )
                            else:
                                issue_pair(
                                    A, B, A0_shared, A1_shared, B_shared, bx, by, block_iter, ping_slot, pong_slot, k_pair, load_pair
                                )
                    if producer_remaining_pairs:
                        for pair_step_tail in T.unroll(producer_remaining_pairs):
                            k_pair = producer_periods * producer_pair_period + pair_step_tail
                            if use_matrix_load_filter:
                                issue_pair(
                                    A, B_matrix, A0_shared, A1_shared, B_shared, bx, by, block_iter, ping_slot, pong_slot, k_pair, k_pair
                                )
                            else:
                                issue_pair(A, B, A0_shared, A1_shared, B_shared, bx, by, block_iter, ping_slot, pong_slot, k_pair, k_pair)

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        T.abarrier_try_wait(A_FREE_PING + ping_slot * 2, tail_ping_phase)
                        T.abarrier_seq(A_READY_PING + ping_slot * 2)
                        T.img2col_load(
                            A,
                            A0_shared[ping_slot, :, :],
                            output_coord=(
                                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M), 0, 0)
                                if dynamic_nhw
                                else (
                                    (by * block_M) % OW,
                                    (by * block_M) // OW % OH,
                                    (by * block_M) // (OH * OW),
                                )
                            ),
                            filter_size=kernel_H,
                            padding=padding,
                            stride=stride,
                            dilation=dilation,
                            coffset=tail_channel // 32,
                            sample_idx=tail_sample,
                            bypass_l1=input_bypass_l1,
                        )
                        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_FREE_PING + ping_slot * 2, tail_ping_phase)
                        T.abarrier_seq(B_READY_PING + ping_slot * 2)
                        if use_matrix_load_filter:
                            T.matrix_load(
                                B_matrix[bx * block_N, tail_filter_k],
                                B_shared[ping_slot, :, :],
                                bypass_l1=filter_bypass_l1,
                                annotations=mls_annotations,
                                boundary=mls_boundary,
                            )
                        else:
                            T.filter_load(
                                B,
                                B_shared[ping_slot, :, :],
                                output_channel=bx * block_N,
                                coffset=tail_channel // 32,
                                sample_idx=tail_sample,
                                bypass_l1=filter_bypass_l1,
                            )
                        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
                        T.abarrier_try_wait(A1_FREE_PING + ping_slot * 2, tail_ping_phase)
                        T.abarrier_seq(A1_READY_PING + ping_slot * 2)
                        T.img2col_load(
                            A,
                            A1_shared[ping_slot, :, :],
                            output_coord=(
                                (T.call_pure_extern("int32", "conv_wasp::nonnegative_pixel", by * block_M + half_M), 0, 0)
                                if dynamic_nhw
                                else (
                                    (by * block_M + half_M) % OW,
                                    (by * block_M + half_M) // OW % OH,
                                    (by * block_M + half_M) // (OH * OW),
                                )
                            ),
                            filter_size=kernel_H,
                            padding=padding,
                            stride=stride,
                            dilation=dilation,
                            coffset=tail_channel // 32,
                            sample_idx=tail_sample,
                            bypass_l1=input_bypass_l1,
                        )
                        T.abarrier_arrive(A1_READY_PING + ping_slot * 2)
            elif tx < consumer0_tx:
                T.set_max_nreg(consumer_max_nreg, 0)
                T.abarrier_arrive(A_FREE_PING)
                T.abarrier_arrive(A_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer0_block_count = T.ceildiv(total_blocks - block_id, num_persistent_blocks)
                for block_iter in T.Serial(consumer0_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * num_persistent_blocks + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        # A halves and B have independent LDS lifetime handoffs.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.gemm(
                            A_local_ping,
                            B_local_ping,
                            C_local,
                            clear_accum=True,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        T.abarrier_try_wait((A_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A0_shared[pong_slot, :, :], A_local_pong)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<2>", dtype="void")
                        T.gemm(
                            A_local_pong,
                            B_local_pong,
                            C_local,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    for k_pair in T.Serial(1, remaining_pair_end):
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        T.gemm(
                            A_local_ping,
                            B_local_ping,
                            C_local,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        T.abarrier_try_wait((A_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A0_shared[pong_slot, :, :], A_local_pong)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.ebarrier_sync_cnt(CONSUMER_PONG_EBAR_ID, num_consumer_waves)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.gemm(
                            A_local_pong,
                            B_local_pong,
                            C_local,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), tail_ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        # Rendezvous before reusing PING at the next persistent block.
                        # Its first ping uses the other LDS slot and can be ready early.
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        T.gemm(
                            A_local_ping,
                            B_local_ping,
                            C_local,
                            clear_accum=tail_clear_accum,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    if use_matrix_store:
                        # Prioritize output conversion/store over the next tile's clear.
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        if batched_matrix_store:
                            T.call_extern(
                                "void", store_function, C_local.data, C.data, OC, M, by * block_M, bx * block_N, num_producer_waves
                            )
                        else:
                            T.copy(C_local, C_store_local)
                            T.matrix_store(C_store_local, C[by * block_M, bx * block_N])
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local, C[by * block_M, bx * block_N])
            else:
                T.set_max_nreg(consumer_max_nreg, 0)
                T.abarrier_arrive(A1_FREE_PING)
                T.abarrier_arrive(A1_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer1_block_count = T.ceildiv(total_blocks - block_id, num_persistent_blocks)
                for block_iter in T.Serial(consumer1_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * num_persistent_blocks + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        # A halves and B have independent LDS lifetime handoffs.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait((A1_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.sched_barrier(0)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.gemm(
                            A_local1_ping,
                            B_local1_ping,
                            C_local1,
                            clear_accum=True,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        T.sched_barrier(0)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.abarrier_try_wait((A1_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A1_shared[pong_slot, :, :], A_local1_pong)
                        T.abarrier_arrive(A1_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<2>", dtype="void")
                        T.gemm(
                            A_local1_pong,
                            B_local1_pong,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    for k_pair in T.Serial(1, remaining_pair_end):
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait((A1_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.sched_barrier(0)
                        T.gemm(
                            A_local1_ping,
                            B_local1_ping,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.sched_barrier(0)
                        T.ebarrier_arrive(CONSUMER_PONG_EBAR_ID, num_consumer_waves)
                        # Notify C0 before preparing the next B LDS address.
                        T.sched_barrier(0)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.abarrier_try_wait((A1_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A1_shared[pong_slot, :, :], A_local1_pong)
                        T.abarrier_arrive(A1_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<2>", dtype="void")
                        T.gemm(
                            A_local1_pong,
                            B_local1_pong,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait((A1_READY_PING + ping_slot * 2), tail_ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.sched_barrier(0)
                        T.gemm(
                            A_local1_ping,
                            B_local1_ping,
                            C_local1,
                            clear_accum=tail_clear_accum,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.sched_barrier(0)
                    if use_matrix_store:
                        # Use the same output priority for both consumer groups.
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        if batched_matrix_store:
                            T.call_extern(
                                "void",
                                store_function,
                                C_local1.data,
                                C.data,
                                OC,
                                M,
                                by * block_M + half_M,
                                bx * block_N,
                                num_producer_waves + num_consumer_waves_per_group,
                            )
                        else:
                            T.copy(C_local1, C_store_local1)
                            T.matrix_store(C_store_local1, C[by * block_M + half_M, bx * block_N])
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local1, C[by * block_M + half_M, bx * block_N])

    return _conv_wasp_persistent
