"""gfx946 implicit convolution for prepacked FP4, INT4 and UINT4 tensors."""

import tilelang as tl
import tilelang.hcu.language as T

from perf.convolution.conv_wasp import _conv_geometry


_MANUAL_ASYNC = {"no_implicit_async_commit_wait": 1}

_FP4_STORE_SOURCE = r"""
#include <tl_templates/hcu/core.hpp>
namespace conv_fp4_epi {

struct alignas(16) u32x4 {
  unsigned int x, y, z, w;
};

struct alignas(8) u32x2 {
  unsigned int x, y;
};

TL_DEVICE unsigned int perm_u32(unsigned int hi, unsigned int lo, unsigned int sel) {
  return __builtin_amdgcn_perm(hi, lo, sel);
}

TL_DEVICE unsigned int bperm_lane(int src_lane, unsigned int val) {
  return static_cast<unsigned int>(__builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(val)));
}

template <int WaveM, int WaveN>
TL_DEVICE void store_fp4_tile(
    const float* __restrict__ accum,
    void* __restrict__ dst_raw,
    int oc_bytes,
    int m_base,
    int n_base,
    int wave_base,
    int scale_e8m0) {
  static_assert(WaveM % 16 == 0 && (WaveN == 64 || WaveN == 128), "WaveN must be 64 or 128");
  signed char* __restrict__ dst_bytes = reinterpret_cast<signed char*>(dst_raw);
  constexpr int MT = WaveM / 16;
  constexpr int NT = WaveN / 16;
  constexpr int MT_STRIDE = NT * 4;
  const int wave = ::tl::get_warp_id() - wave_base;
  const int wm = wave & 1;
  const int wn = wave >> 1;
  const int lane = ::tl::get_lane_id();
  const int row_in_16 = lane & 15;
  const int col_grp = lane >> 4;  // 0..3
  const int peer1 = lane ^ 16;
  const int peer2 = lane ^ 32;
  const int n_byte_base = (n_base + wn * WaveN) >> 1;

  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    unsigned int p[4];
    if constexpr (WaveN == 128) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int idx0 = mt * MT_STRIDE + (2 * k) * 4;
        int idx1 = mt * MT_STRIDE + (2 * k + 1) * 4;
        unsigned int b0 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx0 + 0], accum[idx0 + 1], scale_e8m0, 0, 4, 0)) & 0xFFu;
        unsigned int b1 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx0 + 2], accum[idx0 + 3], scale_e8m0, 0, 4, 0)) & 0xFFu;
        unsigned int b2 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx1 + 0], accum[idx1 + 1], scale_e8m0, 0, 4, 0)) & 0xFFu;
        unsigned int b3 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx1 + 2], accum[idx1 + 3], scale_e8m0, 0, 4, 0)) & 0xFFu;
        p[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int idx = mt * MT_STRIDE + k * 4;
        unsigned int b0 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx + 0], accum[idx + 1], scale_e8m0, 0, 4, 0)) & 0xFFu;
        unsigned int b1 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx + 2], accum[idx + 3], scale_e8m0, 0, 4, 0)) & 0xFFu;
        p[k] = b0 | (b1 << 8);
      }
    }

    // 4x4 register transpose across col_grp (0..3)
    const bool odd1 = (col_grp & 1) != 0;
    unsigned int s0 = odd1 ? p[0] : p[1];
    unsigned int s2 = odd1 ? p[2] : p[3];
    unsigned int r0 = bperm_lane(peer1, s0);
    unsigned int r2 = bperm_lane(peer1, s2);
    unsigned int a0 = odd1 ? r0 : p[0];
    unsigned int a1 = odd1 ? p[1] : r0;
    unsigned int a2 = odd1 ? r2 : p[2];
    unsigned int a3 = odd1 ? p[3] : r2;

    const bool hi2 = (col_grp & 2) != 0;
    unsigned int t0 = hi2 ? a0 : a2;
    unsigned int t1 = hi2 ? a1 : a3;
    unsigned int b0 = bperm_lane(peer2, t0);
    unsigned int b1 = bperm_lane(peer2, t1);
    unsigned int w0 = hi2 ? b0 : a0;
    unsigned int w1 = hi2 ? b1 : a1;
    unsigned int w2 = hi2 ? a2 : b0;
    unsigned int w3 = hi2 ? a3 : b1;

    const int m = m_base + wm * WaveM + mt * 16 + row_in_16;
    if constexpr (WaveN == 128) {
      u32x4 out;
      out.x = perm_u32(w1, w0, 0x05040100u);
      out.y = perm_u32(w3, w2, 0x05040100u);
      out.z = perm_u32(w1, w0, 0x07060302u);
      out.w = perm_u32(w3, w2, 0x07060302u);
      u32x4* dst_ptr = reinterpret_cast<u32x4*>(dst_bytes + static_cast<long long>(m) * oc_bytes + n_byte_base + col_grp * 16);
      *dst_ptr = out;
    } else {
      u32x2 out;
      out.x = perm_u32(w1, w0, 0x05040100u);
      out.y = perm_u32(w3, w2, 0x05040100u);
      u32x2* dst_ptr = reinterpret_cast<u32x2*>(dst_bytes + static_cast<long long>(m) * oc_bytes + n_byte_base + col_grp * 8);
      *dst_ptr = out;
    }
  }
}

}  // namespace conv_fp4_epi
"""


def _packed4_compute(packed_int4_signed):
    if packed_int4_signed is None:
        return T.float32, None
    return T.int32, {"tl.hcu.packed_int4_signed": int(packed_int4_signed)}


def _conv_fp4_kernel(batch, height, width, ic, oc, kernel_size, stride, dilation, padding, use_matrix_load_filter, packed_int4_signed):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n, block_k = 32, 32, 128
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor((pixels, oc), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(oc, block_n), T.ceildiv(pixels, block_m), threads=64) as (tile_n, tile_m):
            a_lds = T.alloc_shared((block_m, block_k), fp4)
            b_lds = T.alloc_shared((block_n, block_k), fp4)
            accum = T.alloc_fragment((block_m, block_n), accum_dtype)
            pixel_start = tile_m * block_m
            channel_start = tile_n * block_n
            T.clear(accum)
            for channel_block in T.serial(T.ceildiv(ic, block_k)):
                for sample_idx in T.unroll(sample_count):
                    T.img2col_load(
                        A,
                        a_lds,
                        output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
                        filter_size=kernel_size,
                        stride=stride,
                        dilation=dilation,
                        padding=padding,
                        coffset=channel_block,
                        sample_idx=sample_idx,
                    )
                    if use_matrix_load_filter:
                        filter_k_start = sample_idx * ic + channel_block * block_k
                        T.matrix_load(
                            B[channel_start : channel_start + block_n, filter_k_start : filter_k_start + block_k],
                            b_lds,
                            bypass_l1=True,
                        )
                    else:
                        T.filter_load(B, b_lds, output_channel=channel_start, coffset=channel_block, sample_idx=sample_idx)
                    T.s_waitcnt(0, "vmcnt")
                    T.sync_threads()
                    T.gemm(a_lds, b_lds, accum, transpose_B=True, annotations=gemm_annotations)
                    T.s_waitcnt(0, "lgkmcnt")
                    T.sync_threads()
            T.copy(accum, O[pixel_start : pixel_start + block_m, channel_start : channel_start + block_n])

    return main


def _conv_fp4_wasp_kernel(batch, height, width, ic, oc, kernel_size, stride, dilation, padding, use_matrix_load_filter, packed_int4_signed):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n, block_k = 32, 32, 128
    channel_tiles = (ic + block_k - 1) // block_k
    steps = sample_count * channel_tiles
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor((pixels, oc), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(oc, block_n), T.ceildiv(pixels, block_m), threads=128) as (tile_n, tile_m):
            a_lds = T.alloc_shared((2, block_m, block_k), fp4)
            b_lds = T.alloc_shared((2, block_n, block_k), fp4)
            accum = T.alloc_fragment((block_m, block_n), accum_dtype)
            thread = T.get_thread_binding()
            pixel_start = tile_m * block_m
            channel_start = tile_n * block_n
            T.abarrier_init(0, 1)
            T.abarrier_init(1, 1)
            T.abarrier_init(2, 1)
            T.abarrier_init(3, 1)
            T.ebarrier_sync_cnt(0, 2)

            if thread < 64:
                for channel_block in T.serial(channel_tiles):
                    for sample_idx in T.unroll(sample_count):
                        step = channel_block * sample_count + sample_idx
                        slot = step % 2
                        phase = step // 2 % 2
                        T.abarrier_wait(slot, phase)
                        T.abarrier_seq(2 + slot)
                        T.img2col_load(
                            A,
                            a_lds[slot, :, :],
                            output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
                            filter_size=kernel_size,
                            stride=stride,
                            dilation=dilation,
                            padding=padding,
                            coffset=channel_block,
                            sample_idx=sample_idx,
                            annotations=_MANUAL_ASYNC,
                        )
                        if use_matrix_load_filter:
                            filter_k_start = sample_idx * ic + channel_block * block_k
                            T.matrix_load(
                                B[channel_start : channel_start + block_n, filter_k_start : filter_k_start + block_k],
                                b_lds[slot, :, :],
                                bypass_l1=True,
                                annotations=_MANUAL_ASYNC,
                            )
                        else:
                            T.filter_load(
                                B,
                                b_lds[slot, :, :],
                                output_channel=channel_start,
                                coffset=channel_block,
                                sample_idx=sample_idx,
                                annotations=_MANUAL_ASYNC,
                            )
                        T.abarrier_arrive(2 + slot)
            else:
                a_frag = T.alloc_fragment((block_m, block_k), fp4)
                b_frag = T.alloc_fragment((block_n, block_k), fp4)
                T.abarrier_arrive(0)
                T.abarrier_arrive(1)
                T.clear(accum)
                for step in T.serial(steps):
                    slot = step % 2
                    phase = step // 2 % 2
                    T.abarrier_wait(2 + slot, phase)
                    T.ds_read_format(a_lds[slot, :, :], a_frag)
                    T.ds_read_format(b_lds[slot, :, :], b_frag)
                    T.abarrier_arrive(slot)
                    T.sched_barrier(0)
                    T.gemm(a_frag, b_frag, accum, transpose_B=True, annotations=gemm_annotations)
                T.copy(accum, O[pixel_start : pixel_start + block_m, channel_start : channel_start + block_n])

    return main


def _conv_fp4_wasp_dual_kernel(
    batch,
    height,
    width,
    ic,
    oc,
    kernel_size,
    stride,
    dilation,
    padding,
    use_matrix_load_filter,
    consumer_waves,
    tile_shape,
    use_wdra,
    num_persistent_blocks,
    packed_int4_signed,
    output_fp4=False,
    output_scale_e8m0=127,
):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n = tile_shape
    block_k = 256 if (use_wdra and ic % 256 == 0) else 128
    group_waves = consumer_waves // 2
    group_threads = 64 * group_waves
    channel_tiles = (ic + block_k - 1) // block_k
    steps = sample_count * channel_tiles
    n_tiles = (oc + block_n - 1) // block_n
    m_tiles = (pixels + 2 * block_m - 1) // (2 * block_m)
    total_tiles = m_tiles * n_tiles
    persistent = num_persistent_blocks is not None
    grid_x = min(num_persistent_blocks, total_tiles) if persistent else n_tiles
    grid_y = 1 if persistent else m_tiles
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    out_dtype = T.int8 if output_fp4 else accum_dtype
    out_shape = (m_tiles * 2 * block_m, n_tiles * block_n // 2) if output_fp4 else (pixels, oc)
    fp4_store_fn = f"conv_fp4_epi::store_fp4_tile<{block_m // 2}, {block_n // 2}>"
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)
    a0_free, a1_free, b_free = 0, 2, 4
    a0_ready, a1_ready, b_ready = 6, 8, 10
    consumer_ping_ebar, consumer_pong_ebar = 1, 2

    @T.macro
    def load_input(A, a_lds, slot, pixel_start, channel_block, sample_idx):
        T.img2col_load(
            A,
            a_lds[slot, :, :],
            output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
            filter_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            coffset=channel_block * (block_k // 128),
            sample_idx=sample_idx,
            annotations=_MANUAL_ASYNC,
        )

    @T.macro
    def produce(A, B, a0_lds, a1_lds, b_lds, pixel_start, channel_start, step_base):
        for channel_block in T.serial(channel_tiles):
            for sample_idx in T.unroll(sample_count):
                step = step_base + channel_block * sample_count + sample_idx
                slot = step % 2
                phase = step // 2 % 2
                # Issue A0 -> B -> A1 using hardware abarrier_seq tracking (no vmcnt(0) stall).
                T.abarrier_wait(a0_free + slot, phase)
                T.abarrier_seq(a0_ready + slot)
                load_input(A, a0_lds, slot, pixel_start, channel_block, sample_idx)
                T.abarrier_arrive(a0_ready + slot)

                T.abarrier_wait(b_free + slot, phase)
                T.abarrier_seq(b_ready + slot)
                if use_matrix_load_filter:
                    filter_k_start = sample_idx * ic + channel_block * block_k
                    T.matrix_load(
                        B[channel_start : channel_start + block_n, filter_k_start : filter_k_start + block_k],
                        b_lds[slot, :, :],
                        bypass_l1=True,
                        annotations=_MANUAL_ASYNC,
                    )
                else:
                    T.filter_load(
                        B,
                        b_lds[slot, :, :],
                        output_channel=channel_start,
                        coffset=channel_block * (block_k // 128),
                        sample_idx=sample_idx,
                        annotations=_MANUAL_ASYNC,
                    )
                T.abarrier_arrive(b_ready + slot)

                T.abarrier_wait(a1_free + slot, phase)
                T.abarrier_seq(a1_ready + slot)
                load_input(A, a1_lds, slot, pixel_start + block_m, channel_block, sample_idx)
                T.abarrier_arrive(a1_ready + slot)
                T.sched_barrier(0)

    @T.macro
    def read_and_release(lds, fragment, slot, phase, ready, free):
        T.abarrier_wait(ready + slot, phase)
        T.ds_read_format(lds[slot, :, :], fragment)
        T.abarrier_arrive(free + slot)

    @T.macro
    def consume(a_lds, b_lds, accum, O, block_x, block_y, pixel_offset, a_free, a_ready, is_c0):
        a_frag = T.alloc_fragment((block_m, block_k), fp4)
        b_frag = T.alloc_fragment((block_n, block_k), fp4)
        T.abarrier_arrive(a_free)
        T.abarrier_arrive(a_free + 1)
        T.abarrier_arrive(b_free)
        T.abarrier_arrive(b_free + 1)
        tile_count = (total_tiles - 1 - block_x) // grid_x + 1 if persistent else 1
        for tile_iter in T.serial(tile_count):
            tile_id = block_x + tile_iter * grid_x
            tile_m = tile_id // n_tiles if persistent else block_y
            tile_n = tile_id % n_tiles if persistent else block_x
            pixel_start = tile_m * (2 * block_m) + pixel_offset
            channel_start = tile_n * block_n
            step_base = (tile_iter % 4) * (steps % 4)
            T.clear(accum)
            for local_step in T.serial(steps):
                step = step_base + local_step
                slot = step % 2
                phase = step // 2 % 2
                if is_c0:
                    read_and_release(a_lds, a_frag, slot, phase, a_ready, a_free)
                    read_and_release(b_lds, b_frag, slot, phase, b_ready, b_free)
                    if slot == 0:
                        T.ebarrier_arrive(consumer_ping_ebar, consumer_waves)
                        T.call_extern("tl::set_prio<1>", dtype="void")
                    else:
                        T.ebarrier_sync_cnt(consumer_pong_ebar, consumer_waves)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                    T.gemm(a_frag, b_frag, accum, transpose_B=True, annotations=gemm_annotations)
                    T.call_extern("tl::set_prio<0>", dtype="void")
                else:
                    read_and_release(b_lds, b_frag, slot, phase, b_ready, b_free)
                    read_and_release(a_lds, a_frag, slot, phase, a_ready, a_free)
                    if slot == 0:
                        T.ebarrier_sync_cnt(consumer_ping_ebar, consumer_waves)
                        T.sched_barrier(0)
                    else:
                        T.call_extern("tl::set_prio<2>", dtype="void")
                    T.gemm(a_frag, b_frag, accum, transpose_B=True, annotations=gemm_annotations)
                    if slot == 0:
                        T.sched_barrier(0)
                        if (tile_iter + 1 < tile_count) or (local_step + 1 < steps):
                            T.ebarrier_arrive(consumer_pong_ebar, consumer_waves)
                        T.sched_barrier(0)
                    else:
                        T.call_extern("tl::set_prio<0>", dtype="void")
            if output_fp4:
                T.call_extern(
                    fp4_store_fn,
                    accum.data,
                    O.data,
                    n_tiles * block_n // 2,
                    pixel_start,
                    channel_start,
                    group_waves if is_c0 else 2 * group_waves,
                    T.int32(output_scale_e8m0),
                    dtype="void",
                )
            else:
                T.copy(accum, O[pixel_start : pixel_start + block_m, channel_start : channel_start + block_n])

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor(out_shape, out_dtype),
    ):
        with T.Kernel(grid_x, grid_y, threads=3 * group_threads) as (block_x, block_y):
            a0_lds = T.alloc_shared((2, block_m, block_k), fp4)
            a1_lds = T.alloc_shared((2, block_m, block_k), fp4)
            b_lds = T.alloc_shared((2, block_n, block_k), fp4)
            accum0 = T.alloc_fragment((block_m, block_n), accum_dtype)
            accum1 = T.alloc_fragment((block_m, block_n), accum_dtype)
            thread = T.get_thread_binding()
            T.abarrier_init(a0_free, group_waves)
            T.abarrier_init(a0_free + 1, group_waves)
            T.abarrier_init(a1_free, group_waves)
            T.abarrier_init(a1_free + 1, group_waves)
            T.abarrier_init(b_free, consumer_waves)
            T.abarrier_init(b_free + 1, consumer_waves)
            T.abarrier_init(a0_ready, group_waves)
            T.abarrier_init(a0_ready + 1, group_waves)
            T.abarrier_init(a1_ready, group_waves)
            T.abarrier_init(a1_ready + 1, group_waves)
            T.abarrier_init(b_ready, group_waves)
            T.abarrier_init(b_ready + 1, group_waves)
            with T.attr(0, "pragma_import_c", _FP4_STORE_SOURCE if output_fp4 else ""):
                T.ebarrier_sync_cnt(0, 3 * group_waves)

            if thread < group_threads:
                if use_wdra:
                    T.set_max_nreg(16, 0)
                for tile_iter in T.serial((total_tiles - 1 - block_x) // grid_x + 1 if persistent else 1):
                    tile_id = block_x + tile_iter * grid_x
                    tile_m = tile_id // n_tiles if persistent else block_y
                    tile_n = tile_id % n_tiles if persistent else block_x
                    step_base = (tile_iter % 4) * (steps % 4)
                    produce(A, B, a0_lds, a1_lds, b_lds, tile_m * (2 * block_m), tile_n * block_n, step_base)
            elif thread < 2 * group_threads:
                if use_wdra:
                    T.set_max_nreg(244, 0)
                consume(a0_lds, b_lds, accum0, O, block_x, block_y, 0, a0_free, a0_ready, True)
            else:
                if use_wdra:
                    T.set_max_nreg(244, 0)
                consume(a1_lds, b_lds, accum1, O, block_x, block_y, block_m, a1_free, a1_ready, False)

    return main


def compile_packed4_kernel(arch, kernel_args, *, use_wasp, tile_shape, consumer_waves, use_wdra, grid, signed, output_fp4, scale):
    program = _conv_fp4_kernel
    args = (*kernel_args, signed)
    configs = {}
    flags = None
    if use_wasp:
        configs[tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC] = True
        program = _conv_fp4_wasp_kernel
    if tile_shape is not None:
        program = _conv_fp4_wasp_dual_kernel
        args = (*kernel_args, consumer_waves, tile_shape, use_wdra, grid, signed, output_fp4, scale)
    if use_wdra:
        configs[tl.PassConfigKey.TL_ENABLE_HCU_WDRA] = True
        flags = ["-mllvm=-turn-off-wdra-trap-handler=true"]
    return tl.jit(program, out_idx=[-1], target={"kind": "hcu", "mcpu": arch}, pass_configs=configs, compile_flags=flags)(*args)
