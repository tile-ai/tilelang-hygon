# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""HCU INT8 WASP convolution with FP32 bias/ReLU and optional requantization."""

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

TL_DEVICE int32_t requant_to_int(float rounded) {
  // Keep this conversion in a full VGPR. gfx946 PMD mis-simulates the
  // SDWA byte destination that the compiler can pick for an INT8 cast.
  int32_t result;
  asm("v_cvt_i32_f32 %0, %1" : "=v"(result) : "v"(rounded));
  return result;
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void dequant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             ::tl::half_t *dst, int stride, int rows, int m_base,
                             int n_base, int wave_base) {
  constexpr int AtomCols = BlockN / 2 / 32;
  static_assert(AtomCols == 2 || AtomCols == 4);
  float scales[AtomCols * 2];
  ::tl::static_for<0, AtomCols * 2, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  // Use the shared B16 matrix-store writer after FP32 dequantization and ReLU.
  conv_wasp::pack_store_converted<BlockM, BlockN, 2, CheckM, CheckN, true>(
      dst, stride, rows, m_base, n_base, wave_base, [&](auto source, auto packed) {
        constexpr int col = ((packed.value / 16) % AtomCols) * 2 + packed.value % 2;
        const float value = fmaf(static_cast<float>(src[source.value]),
                                 scales[col], bias[col]);
        return static_cast<::tl::half_t>(max(value, 0.0f));
      });
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void requant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             float output_inv_scale, int8_t *dst, int stride,
                             int rows, int m_base, int n_base, int wave_base) {
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomCols = WaveN / 64;
  const int wave = ::tl::get_warp_id() - wave_base;
  float scales[AtomCols * 4];
  ::tl::static_for<0, AtomCols * 4, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  ::tl::static_for<0, (WaveM / 32) * AtomCols, 1>{}([&](auto atom) {
    constexpr int row_atom = atom.value / AtomCols;
    constexpr int col_atom = atom.value % AtomCols;
    ::tl::int32x8_t packed;
    ::tl::static_for<0, 8, 1>{}([&](auto row) {
      auto convert = [&](auto col) {
        constexpr int source = ((row_atom * 2 + row.value / 4) * AtomCols + col_atom) * 16
                               + col.value * 4 + row.value % 4;
        constexpr int scale_col = col_atom * 4 + col.value;
        const float value = fmaf(static_cast<float>(src[source]),
                                 scales[scale_col], bias[scale_col]);
        float clamped;
        asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped)
            : "v"(value * output_inv_scale), "s"(127.0f));
        // The packed conversion truncates, so round before packing.
        return nearbyintf(clamped);
      };
      unsigned bytes;
      asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
          : "v"(convert(::tl::number<0>{})), "v"(convert(::tl::number<1>{})));
      asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
          : "v"(convert(::tl::number<2>{})), "v"(convert(::tl::number<3>{})), "v"(bytes));
      packed[row.value] = bytes;
    });
    const int m = m_base + wave % 2 * WaveM + row_atom * 32;
    const int n = n_base + wave / 2 * WaveN + col_atom * 64;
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
    use_s_barrier: bool = True,
    dual_producer: bool = False,
    use_matrix_load_input: bool | None = None,
):
    """Compile NHWC x OC/KH/KW/IC convolution with a flattened output.

    Use symmetric INT8 inputs with zero point 0, a scalar FP32 activation
    scale, and one FP32 weight scale and bias per output channel. Accumulate
    all filter taps and input channels in INT32, then apply scale, bias and
    ReLU in FP32 before converting to FP16. For requantize=True an additional
    scalar FP32 inverse output scale after bias selects symmetric INT8 output
    with nearest-even rounding and saturation.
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
    n_blocks = tl.cdiv(OC, block_N)
    total_blocks = tl.cdiv(M, block_M) * n_blocks
    grid_size = min(num_persistent_blocks, total_blocks)
    fixed_n_tile = total_blocks == grid_size or grid_size % n_blocks == 0
    group_oc_tiles_on_die = group_oc_tiles_on_die and n_blocks > 1 and grid_size % (2 * n_blocks) == 0

    half_M = block_M // 2
    check_m, check_n, check_k = M % block_M != 0, OC % block_N != 0, IC % block_K != 0
    store_args = f"{half_M}, {block_N}, {int(check_m)}, {int(check_n)}"
    dequant_store = f"int8_conv::dequant_store<{store_args}>"
    requant_store = f"int8_conv::requant_store<{store_args}>"
    channels_per_wave = block_N // 2
    # A flattened MLS window must stay within the selected filter tap.
    use_matrix_load_filter = use_matrix_load_filter and not check_k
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
        n_wave = n_start + tx // 128 * channels_per_wave
        for j in T.unroll(parameters_per_lane):
            oc = n_wave + j // b_read_alt * (16 * b_read_alt) + tx % 16 * b_read_alt + j % b_read_alt
            scale_shard[j] = T.if_then_else(oc < OC, WeightScale[oc], T.float32(0))
            bias_shard[j] = T.if_then_else(oc < OC, Bias[oc], T.float32(0))
        T.sched_barrier(0)

    @T.macro
    def requantize_value(value, scale_shard, bias_shard, activation_scale, output_inv_scale, j):
        # The Alt4 accumulator and these parameter shards own the same OC.
        parameter_index = j % channels_per_wave // 64 * 4 + j % 4
        scale = activation_scale * scale_shard[parameter_index]
        value = T.call_pure_extern("float32", "fmaf", T.cast(value, "float32"), scale, bias_shard[parameter_index])
        scaled = T.min(T.max(value, T.float32(0)) * output_inv_scale, T.float32(127))
        rounded = T.call_pure_extern("float32", "nearbyintf", scaled)
        return T.cast(T.call_pure_extern("int32", "int8_conv::requant_to_int", rounded), "int8")

    @T.macro
    def write_epilogue(accum, ActivationScale, OutputInvScale, scale_shard, bias_shard, O, m_start, n_start, wave_base):
        T.s_waitcnt(0, "vmcnt")
        activation_scale = ActivationScale[0]
        if use_dsl_matrix_store:
            quantized = T.alloc_fragment((half_M, block_N), "int8")
            store_fragment = T.alloc_fragment((half_M, block_N), "int8")
            T.annotate_layout({store_fragment: store_layout})
            for i, j in T.Parallel(half_M, block_N):
                quantized[i, j] = requantize_value(accum[i, j], scale_shard, bias_shard, activation_scale, OutputInvScale[0], j)
            T.copy(quantized, store_fragment)
            T.matrix_store(store_fragment, O[m_start, n_start], boundary=(check_m, check_n))
        elif requantize:
            T.call_extern(
                requant_store,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
                OutputInvScale[0],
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
                dequant_store,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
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
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot)
        if use_matrix_load_input:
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
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot)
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
            load_input(A, a1_shared, m_start + half_M, channel, sample, slot, phase, A1_FREE_PING, A1_READY_PING, False)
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
            m_start = tile_id // n_blocks * block_M
            n_start = tile_id % n_blocks * block_N
            k_base = (block_iter * (steps & 3)) & 3
            produce_s_barrier(
                A,
                B_filter,
                a0_shared,
                a1_shared,
                b_shared,
                m_start,
                n_start,
                block_id,
                k_base,
                issue_a,
                issue_b,
            )

    @T.macro
    def read_input(shared, fragment, slot, phase, free, ready):
        wait_slot(ready + 2 * slot, phase)
        T.ds_read_format(shared[slot, :, :], fragment)
        T.abarrier_arrive(free + 2 * slot)

    @T.macro
    def read_weight(shared, fragment, slot, phase):
        wait_slot(B_READY_PING + 2 * slot, phase)
        T.ds_read_format(shared[slot, :, :], fragment, alt=b_read_alt)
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
        WeightScale,
        Bias,
        ActivationScale,
        OutputInvScale,
        O,
        block_id,
        block_count,
        free,
        ready,
        second_consumer,
        wave_base,
    ):
        a = T.alloc_fragment((half_M, block_K), "int8")
        b = T.alloc_fragment((block_N, block_K), "int8")
        if use_s_barrier:
            a_pong = T.alloc_fragment((half_M, block_K), "int8")
            b_pong = T.alloc_fragment((block_N, block_K), "int8")
        accum = T.alloc_fragment((half_M, block_N), "int32")
        scale_shard = T.alloc_local((parameters_per_lane,), "float32")
        bias_shard = T.alloc_local((parameters_per_lane,), "float32")
        release_slots(free)
        if fixed_n_tile:
            prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, block_id % n_blocks * block_N)
        for block_iter in T.Serial(block_count):
            tile_id = block_id + block_iter * grid_size
            m_start = tile_id // n_blocks * block_M + (half_M if second_consumer else 0)
            n_start = tile_id % n_blocks * block_N
            if not fixed_n_tile:
                prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start)
            # Carry both the LDS slot and its phase across output tiles.
            k_base = (block_iter * (steps & 3)) & 3
            if use_s_barrier:
                consume_s_barrier(a_shared, b_shared, accum, a, b, a_pong, b_pong, free, ready, second_consumer, k_base)
            else:
                consume(a_shared, b_shared, accum, a, b, free, ready, second_consumer, k_base)
            T.call_extern("tl::set_prio<1>", dtype="void")
            write_epilogue(accum, ActivationScale, OutputInvScale, scale_shard, bias_shard, O, m_start, n_start, wave_base)
            T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, O):
        if use_matrix_load_filter:
            B_filter = T.view(B, (OC, samples * IC))
        else:
            B_filter = B
        with T.Kernel(grid_size, threads=threads) as raw_block_id:
            # Raw ID parity selects the die. Give each die's consecutive
            # groups of n_blocks CTAs all OC tiles of one M tile.
            block_id = (
                (raw_block_id // (2 * n_blocks) * 2 + raw_block_id % 2) * n_blocks + raw_block_id // 2 % n_blocks
                if group_oc_tiles_on_die
                else raw_block_id
            )
            a0_shared = T.alloc_shared((2, half_M, block_K), "int8")
            a1_shared = T.alloc_shared((2, half_M, block_K), "int8")
            b_shared = T.alloc_shared((2, block_N, block_K), "int8")
            block_count = 1 if total_blocks == grid_size else T.ceildiv(total_blocks - block_id, grid_size)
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
                for block_iter in T.Serial(block_count):
                    tile_id = block_id + block_iter * grid_size
                    m_start = tile_id // n_blocks * block_M
                    n_start = tile_id % n_blocks * block_N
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
                            block_id,
                            k_base,
                            True,
                            not dual_producer,
                        )
                    elif stagger_groups > 1 and channel_tiles % 2 == 0:
                        k_offset = block_id // n_blocks % stagger_groups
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
                                shifted = channel // 2 + block_id // n_blocks % stagger_groups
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
            elif dual_producer and tx < producer_threads:
                T.set_max_nreg(producer_regs, 0)
                produce_s_barrier_tiles(A, B_filter, a0_shared, a1_shared, b_shared, block_id, block_count, False, True)
            elif tx < producer_threads + 256:
                T.set_max_nreg(consumer_regs, 0)
                consume_tiles(
                    a0_shared,
                    b_shared,
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    O,
                    block_id,
                    block_count,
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
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    O,
                    block_id,
                    block_count,
                    A1_FREE_PING,
                    A1_READY_PING,
                    True,
                    producer_threads // 64 + 4,
                )

    if requantize:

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
            run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, O)

        return kernel_wasp_int8.with_attr("global_symbol", "kernel_wasp_int8_requant_s_barrier") if use_s_barrier else kernel_wasp_int8

    @T.prim_func
    def kernel_wasp(
        A: T.Tensor((N, H, W, IC), "int8"),
        B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
        ActivationScale: T.Tensor((1,), "float32"),
        WeightScale: T.Tensor((OC,), "float32"),
        Bias: T.Tensor((OC,), "float32"),
        O: T.Tensor((M, OC), "float16"),
    ):
        run_wasp(A, B, ActivationScale, WeightScale, Bias, ActivationScale, O)

    return kernel_wasp.with_attr("global_symbol", "kernel_wasp_int8_dequant_s_barrier") if use_s_barrier else kernel_wasp


def conv2d_int8_bias_relu(*args, **kwargs):
    """Compatibility entry point for the cached PyTorch INT8 API."""
    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu as run

    return run(*args, **kwargs)
