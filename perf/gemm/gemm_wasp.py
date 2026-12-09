"""
HCU gfx94x WASP GEMM POC: warp-specialized producer/consumer handoff via ABarrier.

Kernels (gfx946/gfx948 + WDRA): MLS 4p4c4c one-shot and persistent variants,
with an optional native-B16 MatrixStore output path.

The CLI uses dynamic M/N/K by default; --static-shape provides a baseline.
Use --variant mls_4p4c4c_persistent --matrix-store for native B16 output.
Use --variant mls_4p4c4c_persistent_s_barrier for the dual-producer
CTA s_barrier baseline with native B16 output.
The demo interface independently infers the largest power-of-two divisor
of the actual M/N/K, capped at twice each axis's block size, and passes
those constraints to the JIT kernel. K retains ping/pong-pair alignment.
No additional alignment cache or shape bucketing is used.
Direct kernel-factory callers must honor any supplied alignment preconditions.
"""

import argparse
import sys

import torch
import tilelang as tl
import tilelang.language as T
from tilelang.contrib.rocm import get_rocm_arch
from tilelang.language.builtin import get_wave_id

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
WARP_SIZE = 64

FREE_PING = 0
READY_PING = 1
FREE_PONG = 2
READY_PONG = 3
EBAR_ID = 0
CONSUMER_PING_EBAR_ID = 1
CONSUMER_PONG_EBAR_ID = 2

# 4+244+244 is four-VGPR aligned and its sum is divisible by three branches.
MLS_PRODUCER_MAX_NREG_3BR = 4
MLS_CONSUMER_MAX_NREG_3BR = 244

GFX94X_ARCHES = {"gfx946", "gfx948"}

WASP_PASS_CONFIGS = {
    # tl.PassConfigKey.TL_ENABLE_DUMP_IR: True,
    # tl.PassConfigKey.TL_DUMP_IR_DIR: "./dump_ir_gemm_wasp",
    tl.PassConfigKey.TL_ENABLE_HCU_WDRA: True,
    tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    # Prove dynamic persistent tile bounds without expression-specific rules.
    tl.PassConfigKey.TL_Z3_RLIMIT: 2_000_000,
    # PMD does not implement the WDRA trap handler used by hardware.
    tl.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: [
        "-mllvm=-turn-off-wdra-trap-handler=true",
    ],
}


def require_gfx94x():
    arch = get_rocm_arch()
    if arch not in GFX94X_ARCHES:
        raise RuntimeError(f"gemm_wasp requires HCU target in {sorted(GFX94X_ARCHES)}, got {arch!r}.")


def _validate_alignment(alignment, axis):
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"{axis} alignment must be a positive power of two, got {alignment}")


def _max_power_of_two_alignment(size):
    if size <= 0:
        raise ValueError(f"dimension must be positive, got {size}")
    return size & -size


@tl.jit(
    out_idx=[-1],
    pass_configs=WASP_PASS_CONFIGS,
)
def gemm_wasp_mls_4p4c4c(
    M,
    N,
    K,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 64,
    dtype: str = "float16",
    accum_dtype: str = "float",
    max_m_align: int = 1,
    max_n_align: int = 1,
    max_k_align: int = 1,
):
    """4p4c4c MLS; each dimension must satisfy its power-of-two alignment."""
    for alignment, axis in ((max_m_align, "M"), (max_n_align, "N"), (max_k_align, "K")):
        _validate_alignment(alignment, axis)
    num_producer_waves = 4
    num_consumer_waves_per_group = 4
    num_consumer_groups = 2
    num_consumer_waves = num_consumer_waves_per_group * num_consumer_groups
    threads = (num_producer_waves + num_consumer_waves) * WARP_SIZE
    producer_tx = num_producer_waves * WARP_SIZE
    consumer0_tx = (num_producer_waves + num_consumer_waves_per_group) * WARP_SIZE
    m_blocks = M // block_M if max_m_align % block_M == 0 else T.ceildiv(M, block_M)
    n_blocks = N // block_N if max_n_align % block_N == 0 else T.ceildiv(N, block_N)
    k_tiles = K // block_K if max_k_align % block_K == 0 else T.ceildiv(K, block_K)
    full_k_pairs = k_tiles // 2
    half_N = block_N // 2
    mls_annotations = {"no_implicit_async_commit_wait": T.int32(1)}

    @T.prim_func
    def _gemm_wasp_mls_4p4c4c(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        if max_m_align > 1:
            T.assume(M > 0)
            T.assume(M % max_m_align == 0)
        if max_n_align > 1:
            T.assume(N > 0)
            T.assume(N % max_n_align == 0)
        if max_k_align > 1:
            T.assume(K > 0)
            T.assume(K % max_k_align == 0)
        with T.Kernel(n_blocks, m_blocks, threads=threads) as (bx, by):
            tx = T.get_thread_binding()

            A_shared_ping = T.alloc_shared((block_M, block_K), dtype)
            A_shared_pong = T.alloc_shared((block_M, block_K), dtype)
            B_shared_ping = T.alloc_shared((block_N, block_K), dtype)
            B_shared_pong = T.alloc_shared((block_N, block_K), dtype)

            A_local_ping = T.alloc_fragment((block_M, block_K), dtype)
            A_local_pong = T.alloc_fragment((block_M, block_K), dtype)
            B_local_ping = T.alloc_fragment((half_N, block_K), dtype)
            B_local_pong = T.alloc_fragment((half_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, half_N), accum_dtype)
            A_local1_ping = T.alloc_fragment((block_M, block_K), dtype)
            A_local1_pong = T.alloc_fragment((block_M, block_K), dtype)
            B_local1_ping = T.alloc_fragment((half_N, block_K), dtype)
            B_local1_pong = T.alloc_fragment((half_N, block_K), dtype)
            C_local1 = T.alloc_fragment((block_M, half_N), accum_dtype)

            T.abarrier_init(FREE_PING, num_consumer_waves)
            T.abarrier_init(READY_PING, num_producer_waves)
            T.abarrier_init(FREE_PONG, num_consumer_waves)
            T.abarrier_init(READY_PONG, num_producer_waves)
            T.ebarrier_sync_cnt(EBAR_ID, num_producer_waves + num_consumer_waves)

            if tx < producer_tx:
                T.set_max_nreg(MLS_PRODUCER_MAX_NREG_3BR, 0)
                for k_pair in T.Serial(full_k_pairs):
                    k_ping = k_pair * 2
                    phase = k_pair & 1
                    T.abarrier_try_wait(FREE_PING, phase)
                    # Bind following async matrix_load(s) to READY_PING for arrive tracking.
                    T.abarrier_seq(READY_PING)
                    T.matrix_load(
                        A[by * block_M, k_ping * block_K],
                        A_shared_ping,
                        boundary=(None, False),
                        annotations=mls_annotations,
                    )
                    T.matrix_load(
                        B[bx * block_N, k_ping * block_K],
                        B_shared_ping,
                        boundary=(None, False),
                        annotations=mls_annotations,
                    )
                    T.abarrier_arrive(READY_PING)

                    k_pong = k_ping + 1
                    T.sched_barrier(0)
                    T.abarrier_try_wait(FREE_PONG, phase)
                    T.abarrier_seq(READY_PONG)
                    # An even ceildiv(K, block_K) can still leave a partial pong.
                    # Keep automatic K filtering here; only ping is guaranteed full.
                    T.matrix_load(
                        A[by * block_M, k_pong * block_K],
                        A_shared_pong,
                        annotations=mls_annotations,
                    )
                    T.matrix_load(
                        B[bx * block_N, k_pong * block_K],
                        B_shared_pong,
                        annotations=mls_annotations,
                    )
                    T.abarrier_arrive(READY_PONG)

                # Only an odd number of K tiles leaves a single ping tail.
                if k_tiles % 2 != 0:
                    tail_k_ping = full_k_pairs * 2
                    tail_phase = full_k_pairs & 1
                    T.abarrier_try_wait(FREE_PING, tail_phase)
                    T.abarrier_seq(READY_PING)
                    T.matrix_load(
                        A[by * block_M, tail_k_ping * block_K],
                        A_shared_ping,
                        annotations=mls_annotations,
                    )
                    T.matrix_load(
                        B[bx * block_N, tail_k_ping * block_K],
                        B_shared_ping,
                        annotations=mls_annotations,
                    )
                    T.abarrier_arrive(READY_PING)
            elif tx < consumer0_tx:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(FREE_PING)
                T.abarrier_arrive(FREE_PONG)
                T.clear(C_local)
                for k_pair in T.Serial(full_k_pairs):
                    phase = k_pair & 1
                    T.abarrier_try_wait(READY_PING, phase)
                    T.ds_read_format(A_shared_ping, A_local_ping)
                    T.ds_read_format(B_shared_ping[0:half_N, :], B_local_ping)
                    T.abarrier_arrive(FREE_PING)
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                    T.call_extern("tl::promote_prio", dtype="void")
                    T.gemm(
                        A_local_ping,
                        B_local_ping,
                        C_local,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.call_extern("tl::restore_prio", dtype="void")
                    T.abarrier_try_wait(READY_PONG, phase)
                    T.ds_read_format(A_shared_pong, A_local_pong)
                    T.ds_read_format(B_shared_pong[0:half_N, :], B_local_pong)
                    T.abarrier_arrive(FREE_PONG)
                    T.ebarrier_sync_cnt(CONSUMER_PONG_EBAR_ID, num_consumer_waves)
                    T.call_extern("tl::promote_prio", dtype="void")
                    T.gemm(
                        A_local_pong,
                        B_local_pong,
                        C_local,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.call_extern("tl::restore_prio", dtype="void")

                if k_tiles % 2 != 0:
                    tail_phase0 = full_k_pairs & 1
                    T.abarrier_try_wait(READY_PING, tail_phase0)
                    T.ds_read_format(A_shared_ping, A_local_ping)
                    T.ds_read_format(B_shared_ping[0:half_N, :], B_local_ping)
                    T.abarrier_arrive(FREE_PING)
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                    T.call_extern("tl::promote_prio", dtype="void")
                    T.gemm(
                        A_local_ping,
                        B_local_ping,
                        C_local,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.call_extern("tl::restore_prio", dtype="void")
                T.copy(C_local, C[by * block_M, bx * block_N])
            else:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(FREE_PING)
                T.abarrier_arrive(FREE_PONG)
                T.clear(C_local1)
                for k_pair in T.Serial(full_k_pairs):
                    phase = k_pair & 1
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                    T.abarrier_try_wait(READY_PING, phase)
                    T.ds_read_format(A_shared_ping, A_local1_ping)
                    T.ds_read_format(B_shared_ping[half_N:block_N, :], B_local1_ping)
                    T.abarrier_arrive(FREE_PING)
                    T.sched_barrier(0)
                    T.gemm(
                        A_local1_ping,
                        B_local1_ping,
                        C_local1,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.sched_barrier(0)
                    T.ebarrier_sync_cnt(CONSUMER_PONG_EBAR_ID, num_consumer_waves)
                    T.abarrier_try_wait(READY_PONG, phase)
                    T.ds_read_format(A_shared_pong, A_local1_pong)
                    T.ds_read_format(B_shared_pong[half_N:block_N, :], B_local1_pong)
                    T.abarrier_arrive(FREE_PONG)
                    T.sched_barrier(0)
                    T.gemm(
                        A_local1_pong,
                        B_local1_pong,
                        C_local1,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.sched_barrier(0)

                if k_tiles % 2 != 0:
                    tail_phase1 = full_k_pairs & 1
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                    T.abarrier_try_wait(READY_PING, tail_phase1)
                    T.ds_read_format(A_shared_ping, A_local1_ping)
                    T.ds_read_format(B_shared_ping[half_N:block_N, :], B_local1_ping)
                    T.abarrier_arrive(FREE_PING)
                    T.sched_barrier(0)
                    T.gemm(
                        A_local1_ping,
                        B_local1_ping,
                        C_local1,
                        transpose_B=True,
                        k_pack=1,
                        annotations={"trans_c": True},
                    )
                    T.sched_barrier(0)
                T.copy(C_local1, C[by * block_M, bx * block_N + half_N])

    return _gemm_wasp_mls_4p4c4c


# IDs name physical slots; logical ping/pong rotate when a block has a tail.
A_FREE_PING = 0
A_READY_PING = 1
A_FREE_PONG = 2
A_READY_PONG = 3
B_FREE_PING = 4
B_READY_PING = 5
B_FREE_PONG = 6
B_READY_PONG = 7
A1_FREE_PING = 8
A1_READY_PING = 9
A1_FREE_PONG = 10
A1_READY_PONG = 11


@tl.jit(
    out_idx=[-1],
    pass_configs=WASP_PASS_CONFIGS,
)
def gemm_wasp_mls_4p4c4c_persistent(
    M,
    N,
    K,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 64,
    num_persistent_blocks: int = 48,
    dtype: str = "float16",
    accum_dtype: str = "float",
    use_matrix_store: bool = True,
    max_m_align: int = 1,
    max_n_align: int = 1,
    max_k_align: int = 1,
    min_full_k_pairs: int = 0,
    has_tail: bool | None = None,
):
    """Persistent MLS kernel with optional native B16 MatrixStore output.

    max_m/n/k_align independently specifies each power-of-two divisor.
    A value of 1 adds no alignment assumption for that dimension.
    min_full_k_pairs is a static lower bound on ceildiv(K, block_K) // 2.
    has_tail optionally fixes whether ceildiv(K, block_K) is odd.
    These are caller preconditions, not runtime bounds checks. M/N/K may
    remain dynamic; use min_full_k_pairs=1, has_tail=False for paired K tiles.
    """
    for alignment, axis in ((max_m_align, "M"), (max_n_align, "N"), (max_k_align, "K")):
        _validate_alignment(alignment, axis)
    if use_matrix_store and dtype != "float16":
        raise ValueError("MatrixStore output currently requires dtype=float16")

    if not isinstance(min_full_k_pairs, int) or isinstance(min_full_k_pairs, bool) or min_full_k_pairs < 0:
        raise ValueError("min_full_k_pairs must be a nonnegative static integer")
    if has_tail is not None and not isinstance(has_tail, bool):
        raise ValueError("has_tail must be a static bool or None")
    if isinstance(K, int):
        actual_tiles = (K + block_K - 1) // block_K
        if actual_tiles // 2 < min_full_k_pairs:
            raise ValueError("K violates min_full_k_pairs")
        if has_tail is not None and bool(actual_tiles % 2) != has_tail:
            raise ValueError("K violates has_tail")

    k_pair_boundary = (None, False)
    num_producer_waves = 4
    num_consumer_waves_per_group = 4
    num_consumer_waves = num_consumer_waves_per_group * 2
    threads = (num_producer_waves + num_consumer_waves) * WARP_SIZE
    producer_tx = num_producer_waves * WARP_SIZE
    consumer0_tx = (num_producer_waves + num_consumer_waves_per_group) * WARP_SIZE
    m_blocks = M // block_M if max_m_align % block_M == 0 else T.ceildiv(M, block_M)
    n_blocks = N // block_N if max_n_align % block_N == 0 else T.ceildiv(N, block_N)
    total_blocks = m_blocks * n_blocks
    # Do not launch idle blocks.  T.Serial(ceildiv) is compiled with the max
    # trip count, so extra blocks would still issue MLS at OOB tile_id.
    grid_size = T.min(num_persistent_blocks, total_blocks)
    k_tiles = K // block_K if max_k_align % block_K == 0 else T.ceildiv(K, block_K)
    full_k_pairs = k_tiles // 2
    tail_tiles = k_tiles % 2 if has_tail is None else int(has_tail)
    has_first_pair = True if min_full_k_pairs >= 1 else full_k_pairs > 0
    remaining_pair_end = full_k_pairs if min_full_k_pairs >= 1 else T.max(1, full_k_pairs)
    tail_clear_accum = False if min_full_k_pairs >= 1 else full_k_pairs == 0
    if block_M % 2 != 0:
        raise ValueError("M-partitioned consumers require an even block_M")
    half_M = block_M // 2
    mls_annotations = {"no_implicit_async_commit_wait": T.int32(1)}
    b_ds_read_alt = 2 if use_matrix_store else 1
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1} if use_matrix_store else {"trans_c": True}

    @T.prim_func
    def _gemm_wasp_mls_4p4c4c_persistent(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        if min_full_k_pairs > 0:
            T.assume(full_k_pairs >= min_full_k_pairs)
        if has_tail is not None:
            T.assume(k_tiles % 2 == tail_tiles)
        if max_m_align > 1:
            T.assume(M > 0)
            T.assume(M % max_m_align == 0)
        if max_n_align > 1:
            T.assume(N > 0)
            T.assume(N % max_n_align == 0)
        if max_k_align > 1:
            T.assume(K > 0)
            T.assume(K % max_k_align == 0)
        with T.Kernel(grid_size, threads=threads) as block_id:
            tx = T.get_thread_binding()

            A_shared = T.alloc_shared((2, block_M, block_K), dtype)
            B_shared = T.alloc_shared((2, block_N, block_K), dtype)

            A_local_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local = T.alloc_fragment((half_M, block_N), accum_dtype)
            C_store_local = T.alloc_fragment((half_M, block_N), dtype)
            A_local1_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local1_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local1_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local1_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local1 = T.alloc_fragment((half_M, block_N), accum_dtype)
            C_store_local1 = T.alloc_fragment((half_M, block_N), dtype)

            T.abarrier_init(A_FREE_PING, num_consumer_waves)
            T.abarrier_init(A_READY_PING, num_producer_waves)
            T.abarrier_init(A_FREE_PONG, num_consumer_waves)
            T.abarrier_init(A_READY_PONG, num_producer_waves)
            T.abarrier_init(B_FREE_PING, num_consumer_waves)
            T.abarrier_init(B_READY_PING, num_producer_waves)
            T.abarrier_init(B_FREE_PONG, num_consumer_waves)
            T.abarrier_init(B_READY_PONG, num_producer_waves)
            T.ebarrier_sync_cnt(EBAR_ID, num_producer_waves + num_consumer_waves)

            if tx < producer_tx:
                T.set_max_nreg(MLS_PRODUCER_MAX_NREG_3BR, 0)
                producer_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                for block_iter in T.Serial(producer_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Keeping this loop rolled prevents LLVM from hoisting
                    # every K tile's MLS descriptors at once.  That greatly
                    # shortens producer SGPR live ranges in the persistent
                    # kernel and avoids SGPR-to-VGPR-lane spills.
                    for k_pair in T.Serial(
                        full_k_pairs,
                        annotations={"tl.hcu_loop_unroll_disable": True},
                    ):
                        # Compute both phases before the first synchronization point.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
                        k_ping = k_pair * 2
                        k_pong = k_ping + 1
                        T.abarrier_try_wait(A_FREE_PING + ping_slot * 2, ping_phase)
                        T.abarrier_seq(A_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            A[by * block_M, k_ping * block_K],
                            A_shared[ping_slot, :, :],
                            boundary=k_pair_boundary,
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_FREE_PING + ping_slot * 2, ping_phase)
                        T.abarrier_seq(B_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            B[bx * block_N, k_ping * block_K],
                            B_shared[ping_slot, :, :],
                            boundary=k_pair_boundary,
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
                        T.sched_barrier(0)
                        T.abarrier_try_wait(A_FREE_PING + pong_slot * 2, pong_phase)
                        T.abarrier_seq(A_READY_PING + pong_slot * 2)
                        # Keep default boundary inference for pong: the last
                        # tile may be partial even when ceildiv(K, block_K)
                        # is even. Only ping is guaranteed full in a pair.
                        T.matrix_load(
                            A[by * block_M, k_pong * block_K],
                            A_shared[pong_slot, :, :],
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(A_READY_PING + pong_slot * 2)
                        T.abarrier_try_wait(B_FREE_PING + pong_slot * 2, pong_phase)
                        T.abarrier_seq(B_READY_PING + pong_slot * 2)
                        T.matrix_load(
                            B[bx * block_N, k_pong * block_K],
                            B_shared[pong_slot, :, :],
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(B_READY_PING + pong_slot * 2)

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        tail_k_ping = full_k_pairs * 2
                        T.abarrier_try_wait(A_FREE_PING + ping_slot * 2, tail_ping_phase)
                        T.abarrier_seq(A_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            A[by * block_M, tail_k_ping * block_K],
                            A_shared[ping_slot, :, :],
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_FREE_PING + ping_slot * 2, tail_ping_phase)
                        T.abarrier_seq(B_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            B[bx * block_N, tail_k_ping * block_K],
                            B_shared[ping_slot, :, :],
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
            elif tx < consumer0_tx:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(A_FREE_PING)
                T.abarrier_arrive(A_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer0_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                for block_iter in T.Serial(consumer0_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        # Keep the first A/B reads together before releasing either slot.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A_shared[ping_slot, 0:half_M, :], A_local_ping)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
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
                        T.ds_read_format(A_shared[pong_slot, 0:half_M, :], A_local_pong)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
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
                        T.ds_read_format(A_shared[ping_slot, 0:half_M, :], A_local_ping)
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
                        T.ds_read_format(A_shared[pong_slot, 0:half_M, :], A_local_pong)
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
                        T.ds_read_format(A_shared[ping_slot, 0:half_M, :], A_local_ping)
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
                        T.copy(C_local, C_store_local)
                        T.matrix_store(
                            C_store_local,
                            C[by * block_M, bx * block_N],
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local, C[by * block_M, bx * block_N])
            else:
                T.set_max_nreg(MLS_CONSUMER_MAX_NREG_3BR, 0)
                T.abarrier_arrive(A_FREE_PING)
                T.abarrier_arrive(A_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer1_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                for block_iter in T.Serial(consumer1_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    bx = tile_id % n_blocks
                    by = tile_id // n_blocks
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        # Keep the first A/B reads together before releasing either slot.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A_shared[ping_slot, half_M:block_M, :], A_local1_ping)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        T.abarrier_try_wait((A_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A_shared[pong_slot, half_M:block_M, :], A_local1_pong)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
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
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), ping_phase)
                        T.ds_read_format(A_shared[ping_slot, half_M:block_M, :], A_local1_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        T.abarrier_try_wait((A_READY_PING + pong_slot * 2), pong_phase)
                        T.ds_read_format(A_shared[pong_slot, half_M:block_M, :], A_local1_pong)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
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
                        T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, num_consumer_waves)
                        T.abarrier_try_wait((A_READY_PING + ping_slot * 2), tail_ping_phase)
                        T.ds_read_format(A_shared[ping_slot, half_M:block_M, :], A_local1_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_try_wait(B_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        T.copy(C_local1, C_store_local1)
                        T.matrix_store(
                            C_store_local1,
                            C[by * block_M + half_M, bx * block_N],
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local1, C[by * block_M + half_M, bx * block_N])

    return _gemm_wasp_mls_4p4c4c_persistent


SPLIT_PRODUCER_NREG = 8
SPLIT_CONSUMER_NREG = 248

WASP_PAGE_WARMUP = r"""
#include <cstdint>
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/common.h>

namespace wasp {
constexpr unsigned page_bytes = 2u * 1024u * 1024u;

__device__ __forceinline__ void probe_page(tl::int32x4_t resource, unsigned head,
                                          unsigned span, unsigned page, unsigned pages) {
  constexpr unsigned sample_delta = 512;
  if (page < pages) {
    unsigned offset = page == 0 ? 0 : page * page_bytes - head;
    const unsigned in_page = page_bytes - ((head + offset) & (page_bytes - 1));
    if (in_page >= sample_delta + sizeof(unsigned) && span - offset >= sample_delta + sizeof(unsigned))
      offset += sample_delta;
    if (span - offset >= sizeof(unsigned)) {
      // Producer roles leave v7 unused by MLS and address arithmetic.
      asm volatile("buffer_load_dword v7, %0, %1, 0 offen"
                   :: "v"(offset), "s"(resource) : "v7", "memory");
    }
  }
}

template <bool Fast = false, typename T>
__device__ __forceinline__ void warmup_pages(const T* src, unsigned row,
                                            unsigned rows, unsigned columns) {
  // Rebase at page boundaries when a region exceeds a 32-bit buffer offset.
  constexpr unsigned window_bytes = 1u << 31;
  auto* base = reinterpret_cast<const unsigned char*>(
      src + static_cast<uint64_t>(row) * columns);
  uint64_t bytes = static_cast<uint64_t>(rows) * columns * sizeof(T);
  const unsigned alignment_skip = -reinterpret_cast<uintptr_t>(base) & 3;
  if (bytes < alignment_skip + sizeof(unsigned))
    return;
  base += alignment_skip;
  bytes -= alignment_skip;
  const unsigned lane = threadIdx.x & 63;
  if constexpr (Fast) {
    const unsigned head = reinterpret_cast<uintptr_t>(base) & (page_bytes - 1);
    // One wave can cover up to 64 pages without a batch or window loop.
    if (bytes <= 64u * page_bytes - head) {
      const unsigned span = static_cast<unsigned>(bytes);
      const unsigned pages = (head + span - 1) / page_bytes + 1;
      auto resource = tl::make_wave_buffer_resource(base, span);
      resource.w = (7 << 12) | (4 << 15);
      probe_page(resource, head, span, lane, pages);
      return;
    }
  }
  while (bytes >= sizeof(unsigned)) {
    const unsigned head = reinterpret_cast<uintptr_t>(base) & (page_bytes - 1);
    const unsigned limit = window_bytes - head;
    const unsigned span = bytes < limit ? static_cast<unsigned>(bytes) : limit;
    const unsigned pages = (head + span - 1) / page_bytes + 1;
    auto resource = tl::make_wave_buffer_resource(base, span);
    resource.w = (7 << 12) | (4 << 15);
    for (unsigned batch = 0; batch < pages; batch += 64) {
      probe_page(resource, head, span, batch + lane, pages);
    }
    base += span;
    bytes -= span;
  }
}

template <unsigned TileRows, bool FullTile, typename T>
__device__ __forceinline__ void warmup_tile(const T* src, unsigned tile,
                                           unsigned rows, unsigned columns) {
  const unsigned row = tile * TileRows;
  const unsigned valid_rows = FullTile ? TileRows : min(TileRows, rows - row);
  warmup_pages<true>(src, row, valid_rows, columns);
}

template <unsigned TileRows, bool FullTile, typename T>
__device__ __forceinline__ void warmup_a_row_major(
    const T* src, unsigned rows, unsigned columns, unsigned block,
    unsigned count, unsigned grid, unsigned n_tiles, unsigned wave) {
  if (wave >= count)
    return;
  const unsigned first = block + wave * grid;
  unsigned by = first / n_tiles;
  unsigned bx = first % n_tiles;
  // The two A waves handle alternating persistent tiles.
  const unsigned step = 2 * grid;
  const bool multiple = count - wave > 2;
  const unsigned step_y = multiple ? step / n_tiles : 0;
  const unsigned step_x = multiple ? step % n_tiles : 0;
  for (unsigned i = wave; i < count; i += 2) {
    // Subtracting grid crosses an M tile boundary exactly when bx < grid.
    if (i == 0 || bx < grid)
      warmup_tile<TileRows, FullTile>(src, by, rows, columns);
    const unsigned next_x = bx + step_x;
    const bool carry = next_x >= n_tiles;
    by += step_y + carry;
    bx = carry ? next_x - n_tiles : next_x;
  }
}

template <unsigned TileRows, bool FullTile, typename T>
__device__ __forceinline__ void warmup_b_row_major(
    const T* src, unsigned rows, unsigned columns, unsigned block,
    unsigned count, unsigned grid, unsigned n_tiles) {
  unsigned bx = block % n_tiles;
  const unsigned step_x = count > 1 ? grid % n_tiles : 0;
  // A zero remainder means every persistent tile uses the same N range.
  const unsigned probes = step_x == 0 ? 1 : count;
  for (unsigned i = 0; i < probes; ++i) {
    warmup_tile<TileRows, FullTile>(src, bx, rows, columns);
    const unsigned next_x = bx + step_x;
    bx = next_x >= n_tiles ? next_x - n_tiles : next_x;
  }
}
} // namespace wasp
"""


@tl.jit(
    out_idx=[-1],
    pass_configs=WASP_PASS_CONFIGS,
)
def gemm_wasp_mls_4p4c4c_persistent_s_barrier(
    M,
    N,
    K,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 64,
    num_persistent_blocks: int = 48,
    dtype: str = "float16",
    accum_dtype: str = "float",
    use_matrix_store: bool = True,
    max_m_align: int = 1,
    max_n_align: int = 1,
    max_k_align: int = 1,
    min_full_k_pairs: int = 0,
    has_tail: bool | None = None,
    bypass_l1: bool = True,
    block_swizzle_group_m: int = 1,
    warmup_pages: bool = True,
):
    """Persistent MLS kernel with separate A/B producers and CTA s_barrier.

    Each tile starts with high-priority ping loads and skips the first CTA
    rendezvous. Subsequent complete K pairs retain the steady-state barrier.
    A/B matrix loads bypass L1 by default. Set bypass_l1=False to use L1.
    With block_swizzle_group_m > 1, visit M tiles within a group before
    advancing the N pair, keeping each pair on adjacent CTA IDs.
    Producers warm their persistent tiles at 2 MiB intervals before the
    startup barrier. Set warmup_pages=False to disable the probes.

    max_m/n/k_align independently specifies each power-of-two divisor.
    A value of 1 adds no alignment assumption for that dimension.
    min_full_k_pairs is a static lower bound on ceildiv(K, block_K) // 2.
    has_tail optionally fixes whether ceildiv(K, block_K) is odd.
    These are caller preconditions, not runtime bounds checks. M/N/K may
    remain dynamic; use min_full_k_pairs=1, has_tail=False for paired K tiles.
    """
    for alignment, axis in ((max_m_align, "M"), (max_n_align, "N"), (max_k_align, "K")):
        _validate_alignment(alignment, axis)
    if use_matrix_store and dtype != "float16":
        raise ValueError("MatrixStore output currently requires dtype=float16")

    if not isinstance(min_full_k_pairs, int) or isinstance(min_full_k_pairs, bool) or min_full_k_pairs < 0:
        raise ValueError("min_full_k_pairs must be a nonnegative static integer")
    if has_tail is not None and not isinstance(has_tail, bool):
        raise ValueError("has_tail must be a static bool or None")
    if type(block_swizzle_group_m) is not int or block_swizzle_group_m < 1:
        raise ValueError("block_swizzle_group_m must be a positive integer")
    if isinstance(K, int):
        actual_tiles = (K + block_K - 1) // block_K
        if actual_tiles // 2 < min_full_k_pairs:
            raise ValueError("K violates min_full_k_pairs")
        if has_tail is not None and bool(actual_tiles % 2) != has_tail:
            raise ValueError("K violates has_tail")

    k_pair_boundary = (None, False)
    num_producer_waves_per_operand = 4
    num_consumer_waves_per_group = 4
    num_consumer_waves = num_consumer_waves_per_group * 2
    threads = (2 * num_producer_waves_per_operand + num_consumer_waves) * WARP_SIZE
    a_producer_end = num_producer_waves_per_operand * WARP_SIZE
    b_producer_end = 2 * a_producer_end
    first_consumer_end = b_producer_end + num_consumer_waves_per_group * WARP_SIZE
    m_blocks = M // block_M if max_m_align % block_M == 0 else T.ceildiv(M, block_M)
    n_blocks = N // block_N if max_n_align % block_N == 0 else T.ceildiv(N, block_N)
    total_blocks = m_blocks * n_blocks
    # Do not launch idle blocks.  T.Serial(ceildiv) is compiled with the max
    # trip count, so extra blocks would still issue MLS at OOB tile_id.
    grid_size = T.min(num_persistent_blocks, total_blocks)
    k_tiles = K // block_K if max_k_align % block_K == 0 else T.ceildiv(K, block_K)
    full_k_pairs = k_tiles // 2
    tail_tiles = k_tiles % 2 if has_tail is None else int(has_tail)
    has_first_pair = True if min_full_k_pairs >= 1 else full_k_pairs > 0
    remaining_pair_end = full_k_pairs if min_full_k_pairs >= 1 else T.max(1, full_k_pairs)
    tail_clear_accum = False if min_full_k_pairs >= 1 else full_k_pairs == 0
    if block_M % 2 != 0:
        raise ValueError("M-partitioned consumers require an even block_M")
    half_M = block_M // 2
    mls_annotations = {"no_implicit_async_commit_wait": T.int32(1)}
    b_ds_read_alt = 2 if use_matrix_store else 1
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1} if use_matrix_store else {"trans_c": True}
    dynamic_shape = not all(isinstance(dim, int) for dim in (M, N, K))
    probe_pages = "wasp::warmup_pages<true>" if dynamic_shape else "wasp::warmup_pages"
    probe_a_rows = f"wasp::warmup_a_row_major<{block_M}, {str(max_m_align % block_M == 0).lower()}>"
    probe_b_rows = f"wasp::warmup_b_row_major<{block_N}, {str(max_n_align % block_N == 0).lower()}>"

    @T.macro
    def output_tile_coords(tile_id):
        if block_swizzle_group_m == 1:
            return tile_id // n_blocks, tile_id % n_blocks
        else:
            group_tiles = block_swizzle_group_m * n_blocks
            group_m = tile_id // group_tiles * block_swizzle_group_m
            in_group = tile_id % group_tiles
            group_rows = T.min(block_swizzle_group_m, m_blocks - group_m)
            # Keep the low CTA ID bit on the N coordinate for adjacent N pairs.
            pair = in_group // 2
            pair_m = group_m + pair % group_rows
            pair_n = 2 * (pair // group_rows) + in_group % 2
            if isinstance(n_blocks, int) and n_blocks % 2 == 0:
                return pair_m, pair_n
            else:
                paired_tiles = (n_blocks // 2) * 2 * group_rows
                unpaired = in_group >= paired_tiles
                return (T.Select(unpaired, group_m + in_group - paired_tiles, pair_m), T.Select(unpaired, n_blocks - 1, pair_n))

    @T.macro
    def warmup_a(A, block_id, block_count):
        wave = get_wave_id()
        if wave < 2:
            T.call_extern("tl::set_prio<2>", dtype="void")
            if dynamic_shape and block_swizzle_group_m == 1:
                T.call_extern(probe_a_rows, A.data, M, K, block_id, block_count, grid_size, n_blocks, wave, dtype="void")
            else:
                for i in T.Serial(T.ceildiv(block_count - wave, 2)):
                    tile = block_id + (2 * i + wave) * grid_size
                    by, _ = output_tile_coords(tile)
                    if block_swizzle_group_m == 1:
                        # Stepping back across the N range means this M tile is new.
                        new_row = tile % n_blocks < grid_size
                    else:
                        prev_y, _ = output_tile_coords(T.max(block_id, tile - grid_size))
                        new_row = by != prev_y
                    if (tile == block_id) | new_row:
                        row = by * block_M
                        rows = block_M if max_m_align % block_M == 0 else T.min(block_M, M - row)
                        T.call_extern(probe_pages, A.data, row, rows, K, dtype="void")
            T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def warmup_b(B, block_id, block_count):
        if get_wave_id() == num_producer_waves_per_operand:
            T.call_extern("tl::set_prio<2>", dtype="void")
            if dynamic_shape and block_swizzle_group_m == 1:
                T.call_extern(probe_b_rows, B.data, N, K, block_id, block_count, grid_size, n_blocks, dtype="void")
            else:
                # Row-major dispatch keeps N fixed if the grid is a multiple of n_blocks.
                count = T.Select(grid_size % n_blocks == 0, 1, block_count) if block_swizzle_group_m == 1 else block_count
                for i in T.Serial(count):
                    tile = block_id + i * grid_size
                    _, bx = output_tile_coords(tile)
                    if block_swizzle_group_m == 1:
                        new_col = True
                    else:
                        _, prev_x = output_tile_coords(T.max(block_id, tile - grid_size))
                        new_col = (i == 0) | (bx != prev_x)
                    if new_col:
                        row = bx * block_N
                        rows = block_N if max_n_align % block_N == 0 else T.min(block_N, N - row)
                        T.call_extern(probe_pages, B.data, row, rows, K, dtype="void")
            T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def poll_ready(barrier_id, phase):
        T.call_extern("tl::abarrier_wait_poll", barrier_id, phase, dtype="void")

    @T.macro
    def producer_wait_free(barrier_id, phase, first_ping):
        T.call_extern("tl::set_prio<1>", dtype="void")
        poll_ready(barrier_id, phase)
        if first_ping:
            T.call_extern("tl::set_prio<2>", dtype="void")
        else:
            T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def produce_a_pair(A, A0_shared, A1_shared, by, block_iter, ping_slot, pong_slot, k_pair, first_pair):
        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
        k_ping = k_pair * 2
        k_pong = k_ping + 1
        producer_wait_free(A_FREE_PING + ping_slot * 2, ping_phase, first_pair)
        T.abarrier_seq(A_READY_PING + ping_slot * 2)
        T.matrix_load(
            A[by * block_M, k_ping * block_K],
            A0_shared[ping_slot, :, :],
            boundary=k_pair_boundary,
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
        producer_wait_free(A1_FREE_PING + ping_slot * 2, ping_phase, first_pair)
        T.abarrier_seq(A1_READY_PING + ping_slot * 2)
        T.matrix_load(
            A[by * block_M + half_M, k_ping * block_K],
            A1_shared[ping_slot, :, :],
            boundary=k_pair_boundary,
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(A1_READY_PING + ping_slot * 2)
        producer_wait_free(A_FREE_PING + pong_slot * 2, pong_phase, False)
        T.abarrier_seq(A_READY_PING + pong_slot * 2)
        T.matrix_load(
            A[by * block_M, k_pong * block_K],
            A0_shared[pong_slot, :, :],
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(A_READY_PING + pong_slot * 2)
        if not first_pair:
            # B_pong and A0_pong issue before the rendezvous, A1_pong after it.
            T.sync_warp()
        producer_wait_free(A1_FREE_PING + pong_slot * 2, pong_phase, False)
        T.abarrier_seq(A1_READY_PING + pong_slot * 2)
        T.matrix_load(
            A[by * block_M + half_M, k_pong * block_K],
            A1_shared[pong_slot, :, :],
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(A1_READY_PING + pong_slot * 2)

    @T.macro
    def produce_b_pair(B, B_shared, bx, block_iter, ping_slot, pong_slot, k_pair, first_pair):
        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
        k_ping = k_pair * 2
        k_pong = k_ping + 1
        producer_wait_free(B_FREE_PING + ping_slot * 2, ping_phase, first_pair)
        T.abarrier_seq(B_READY_PING + ping_slot * 2)
        T.matrix_load(
            B[bx * block_N, k_ping * block_K],
            B_shared[ping_slot, :, :],
            boundary=k_pair_boundary,
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
        producer_wait_free(B_FREE_PING + pong_slot * 2, pong_phase, False)
        T.abarrier_seq(B_READY_PING + pong_slot * 2)
        T.matrix_load(
            B[bx * block_N, k_pong * block_K],
            B_shared[pong_slot, :, :],
            bypass_l1=bypass_l1,
            annotations=mls_annotations,
        )
        T.abarrier_arrive(B_READY_PING + pong_slot * 2)
        if not first_pair:
            T.sync_warp()

    # On HCU, T.sync_warp() emits s_barrier without an implicit memory wait.
    # For each pair after the first, both producers and C0 rendezvous with C1
    # at the previous pair's latch. The last C1 pair can proceed to stores.
    @T.prim_func
    def _gemm_wasp_mls_4p4c4c_persistent_s_barrier(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        if min_full_k_pairs > 0:
            T.assume(full_k_pairs >= min_full_k_pairs)
        if has_tail is not None:
            T.assume(k_tiles % 2 == tail_tiles)
        if max_m_align > 1:
            T.assume(M > 0)
            T.assume(M % max_m_align == 0)
        if max_n_align > 1:
            T.assume(N > 0)
            T.assume(N % max_n_align == 0)
        if max_k_align > 1:
            T.assume(K > 0)
            T.assume(K % max_k_align == 0)
        with T.Kernel(grid_size, threads=threads) as block_id:
            tx = T.get_thread_binding()

            A0_shared = T.alloc_shared((2, half_M, block_K), dtype)
            A1_shared = T.alloc_shared((2, half_M, block_K), dtype)
            B_shared = T.alloc_shared((2, block_N, block_K), dtype)

            A_local_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local = T.alloc_fragment((half_M, block_N), accum_dtype)
            C_store_local = T.alloc_fragment((half_M, block_N), dtype)
            A_local1_ping = T.alloc_fragment((half_M, block_K), dtype)
            A_local1_pong = T.alloc_fragment((half_M, block_K), dtype)
            B_local1_ping = T.alloc_fragment((block_N, block_K), dtype)
            B_local1_pong = T.alloc_fragment((block_N, block_K), dtype)
            C_local1 = T.alloc_fragment((half_M, block_N), accum_dtype)
            C_store_local1 = T.alloc_fragment((half_M, block_N), dtype)

            if warmup_pages:
                with T.attr(0, "pragma_import_c", WASP_PAGE_WARMUP):
                    T.abarrier_init(A_FREE_PING, num_consumer_waves_per_group)
            else:
                T.abarrier_init(A_FREE_PING, num_consumer_waves_per_group)
            T.abarrier_init(A_READY_PING, num_producer_waves_per_operand)
            T.abarrier_init(A_FREE_PONG, num_consumer_waves_per_group)
            T.abarrier_init(A_READY_PONG, num_producer_waves_per_operand)
            T.abarrier_init(B_FREE_PING, num_consumer_waves)
            T.abarrier_init(B_READY_PING, num_producer_waves_per_operand)
            T.abarrier_init(B_FREE_PONG, num_consumer_waves)
            T.abarrier_init(B_READY_PONG, num_producer_waves_per_operand)
            T.abarrier_init(A1_FREE_PING, num_consumer_waves_per_group)
            T.abarrier_init(A1_READY_PING, num_producer_waves_per_operand)
            T.abarrier_init(A1_FREE_PONG, num_consumer_waves_per_group)
            T.abarrier_init(A1_READY_PONG, num_producer_waves_per_operand)
            if not warmup_pages:
                T.sync_warp()

            if tx < a_producer_end:
                T.set_max_nreg(SPLIT_PRODUCER_NREG, 0)
                producer_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                if warmup_pages:
                    warmup_a(A, block_id, producer_block_count)
                    T.sync_warp()
                for block_iter in T.Serial(producer_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    by, _ = output_tile_coords(tile_id)
                    if has_first_pair:
                        produce_a_pair(A, A0_shared, A1_shared, by, block_iter, ping_slot, pong_slot, 0, True)
                    for k_pair in T.Serial(
                        1,
                        remaining_pair_end,
                        annotations={"tl.hcu_loop_unroll_disable": True},
                    ):
                        produce_a_pair(A, A0_shared, A1_shared, by, block_iter, ping_slot, pong_slot, k_pair, False)

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        tail_k_ping = full_k_pairs * 2
                        producer_wait_free(A_FREE_PING + ping_slot * 2, tail_ping_phase, False)
                        T.abarrier_seq(A_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            A[by * block_M, tail_k_ping * block_K],
                            A0_shared[ping_slot, :, :],
                            bypass_l1=bypass_l1,
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(A_READY_PING + ping_slot * 2)
                        producer_wait_free(A1_FREE_PING + ping_slot * 2, tail_ping_phase, False)
                        T.abarrier_seq(A1_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            A[by * block_M + half_M, tail_k_ping * block_K],
                            A1_shared[ping_slot, :, :],
                            bypass_l1=bypass_l1,
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(A1_READY_PING + ping_slot * 2)
            elif tx < b_producer_end:
                T.set_max_nreg(SPLIT_PRODUCER_NREG, 0)
                producer_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                if warmup_pages:
                    warmup_b(B, block_id, producer_block_count)
                    T.sync_warp()
                for block_iter in T.Serial(producer_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    _, bx = output_tile_coords(tile_id)
                    if has_first_pair:
                        produce_b_pair(B, B_shared, bx, block_iter, ping_slot, pong_slot, 0, True)
                    for k_pair in T.Serial(
                        1,
                        remaining_pair_end,
                        annotations={"tl.hcu_loop_unroll_disable": True},
                    ):
                        produce_b_pair(B, B_shared, bx, block_iter, ping_slot, pong_slot, k_pair, False)

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        tail_k_ping = full_k_pairs * 2
                        producer_wait_free(B_FREE_PING + ping_slot * 2, tail_ping_phase, False)
                        T.abarrier_seq(B_READY_PING + ping_slot * 2)
                        T.matrix_load(
                            B[bx * block_N, tail_k_ping * block_K],
                            B_shared[ping_slot, :, :],
                            bypass_l1=bypass_l1,
                            annotations=mls_annotations,
                        )
                        T.abarrier_arrive(B_READY_PING + ping_slot * 2)
            # C0 has the lower wave IDs and wins when both ping GEMMs use priority 3.
            elif tx < first_consumer_end:
                T.set_max_nreg(SPLIT_CONSUMER_NREG, 0)
                if warmup_pages:
                    T.sync_warp()
                T.abarrier_arrive(A_FREE_PING)
                T.abarrier_arrive(A_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer0_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                for block_iter in T.Serial(consumer0_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    by, bx = output_tile_coords(tile_id)
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        # Keep the first A/B reads together before releasing either slot.
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        poll_ready(A_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        poll_ready(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        poll_ready(A_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(A0_shared[pong_slot, :, :], A_local_pong)
                        poll_ready(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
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
                        poll_ready(A_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        poll_ready(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        # Have priority 3 in place when the CTA barrier releases ping.
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.sync_warp()
                        # Keep the first ping MMAC after the CTA barrier.
                        T.sched_barrier(0)
                        T.gemm(
                            A_local_ping,
                            B_local_ping,
                            C_local,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        poll_ready(A_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(A0_shared[pong_slot, :, :], A_local_pong)
                        T.abarrier_arrive(A_FREE_PING + pong_slot * 2)
                        poll_ready(B_READY_PING + pong_slot * 2, pong_phase)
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

                    if tail_tiles != 0:
                        tail_ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + full_k_pairs) & 1
                        poll_ready(A_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(A0_shared[ping_slot, :, :], A_local_ping)
                        T.abarrier_arrive(A_FREE_PING + ping_slot * 2)
                        poll_ready(B_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        T.copy(C_local, C_store_local)
                        T.matrix_store(
                            C_store_local,
                            C[by * block_M, bx * block_N],
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local, C[by * block_M, bx * block_N])

            else:
                T.set_max_nreg(SPLIT_CONSUMER_NREG, 0)
                if warmup_pages:
                    T.sync_warp()
                T.abarrier_arrive(A1_FREE_PING)
                T.abarrier_arrive(A1_FREE_PONG)
                T.abarrier_arrive(B_FREE_PING)
                T.abarrier_arrive(B_FREE_PONG)
                consumer1_block_count = T.ceildiv(total_blocks - block_id, grid_size)
                for block_iter in T.Serial(consumer1_block_count):
                    ping_slot = (block_iter * tail_tiles) & 1
                    pong_slot = ping_slot ^ 1
                    tile_id = block_iter * grid_size + block_id
                    by, bx = output_tile_coords(tile_id)
                    # Peel the first ping/pong pair: only its ping starts from zero.
                    if has_first_pair:
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + 0) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + 0) & 1
                        poll_ready(A1_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        poll_ready(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        # Release both slots after issuing the two reads.
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        poll_ready(A1_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(A1_shared[pong_slot, :, :], A_local1_pong)
                        poll_ready(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(A1_FREE_PING + pong_slot * 2)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        T.gemm(
                            A_local1_pong,
                            B_local1_pong,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        if full_k_pairs > 1:
                            T.sched_barrier(0)
                            T.sync_warp()
                            T.sched_barrier(0)
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    for k_pair in T.Serial(1, T.max(1, full_k_pairs - 1)):
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + k_pair) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + k_pair) & 1
                        poll_ready(A1_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        poll_ready(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.sched_barrier(0)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.gemm(
                            A_local1_ping,
                            B_local1_ping,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        T.sched_barrier(0)
                        poll_ready(A1_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(A1_shared[pong_slot, :, :], A_local1_pong)
                        T.abarrier_arrive(A1_FREE_PING + pong_slot * 2)
                        poll_ready(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<1>", dtype="void")
                        T.gemm(
                            A_local1_pong,
                            B_local1_pong,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        # Finish pong MMACs at priority 1 before entering the CTA barrier.
                        T.sched_barrier(0)
                        T.sync_warp()
                        T.sched_barrier(0)
                        T.call_extern("tl::set_prio<0>", dtype="void")

                    if full_k_pairs > 1:
                        last_k_pair = full_k_pairs - 1
                        ping_phase = ((block_iter * (2 * full_k_pairs + tail_tiles)) // 2 + last_k_pair) & 1
                        pong_phase = ((block_iter * (2 * full_k_pairs + tail_tiles) + 1) // 2 + last_k_pair) & 1
                        poll_ready(A1_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        poll_ready(B_READY_PING + ping_slot * 2, ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
                        T.sched_barrier(0)
                        T.call_extern("tl::set_prio<3>", dtype="void")
                        T.gemm(
                            A_local1_ping,
                            B_local1_ping,
                            C_local1,
                            transpose_B=True,
                            k_pack=1,
                            annotations=mmac_annotations,
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                        T.sched_barrier(0)
                        poll_ready(A1_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(A1_shared[pong_slot, :, :], A_local1_pong)
                        T.abarrier_arrive(A1_FREE_PING + pong_slot * 2)
                        poll_ready(B_READY_PING + pong_slot * 2, pong_phase)
                        T.ds_read_format(B_shared[pong_slot, :, :], B_local1_pong, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + pong_slot * 2)
                        T.call_extern("tl::set_prio<1>", dtype="void")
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
                        poll_ready(A1_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(A1_shared[ping_slot, :, :], A_local1_ping)
                        T.abarrier_arrive(A1_FREE_PING + ping_slot * 2)
                        poll_ready(B_READY_PING + ping_slot * 2, tail_ping_phase)
                        T.ds_read_format(B_shared[ping_slot, :, :], B_local1_ping, alt=b_ds_read_alt)
                        T.abarrier_arrive(B_FREE_PING + ping_slot * 2)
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
                        T.copy(C_local1, C_store_local1)
                        T.matrix_store(
                            C_store_local1,
                            C[by * block_M + half_M, bx * block_N],
                        )
                        T.call_extern("tl::set_prio<0>", dtype="void")
                    else:
                        T.copy(C_local1, C[by * block_M + half_M, bx * block_N])

    return _gemm_wasp_mls_4p4c4c_persistent_s_barrier


KERNELS = {
    "mls_4p4c4c": gemm_wasp_mls_4p4c4c,
    "mls_4p4c4c_persistent": gemm_wasp_mls_4p4c4c_persistent,
    "mls_4p4c4c_persistent_s_barrier": gemm_wasp_mls_4p4c4c_persistent_s_barrier,
}


def cpu_ref_program(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.cpu().float() @ b.cpu().float().T).to(a.dtype)


def run_check(
    variant: str,
    m: int = BLOCK_M,
    n: int = BLOCK_N,
    k: int = BLOCK_K,
    device: int = 0,
    dtype: str = "float16",
    dynamic: bool = True,
    matrix_store: bool = False,
    dump_source: bool = False,
    num_persistent_blocks: int = 48,
    block_swizzle_group_m: int = 1,
    warmup_pages: bool = True,
):
    require_gfx94x()
    torch.cuda.set_device(device)
    kernel_fn = KERNELS[variant]
    if min(m, n, k) <= 0:
        raise ValueError("M/N/K must be positive")
    max_m_align = min(_max_power_of_two_alignment(m), 2 * BLOCK_M)
    max_n_align = min(_max_power_of_two_alignment(n), 2 * BLOCK_N)
    max_k_align = min(_max_power_of_two_alignment(k), 2 * BLOCK_K)
    persistent = variant != "mls_4p4c4c"
    if matrix_store and not persistent:
        raise ValueError("--matrix-store requires a persistent variant")
    if num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be positive")
    if block_swizzle_group_m != 1 and variant != "mls_4p4c4c_persistent_s_barrier":
        raise ValueError("Block swizzling requires the s_barrier variant")
    matrix_store = matrix_store or variant == "mls_4p4c4c_persistent_s_barrier"
    shape = (T.dynamic("M"), T.dynamic("N"), T.dynamic("K")) if dynamic else (m, n, k)
    options = {
        "dtype": dtype,
        "max_m_align": max_m_align,
        "max_n_align": max_n_align,
        "max_k_align": max_k_align,
    }
    if persistent:
        options["use_matrix_store"] = matrix_store
        options["num_persistent_blocks"] = num_persistent_blocks
    if variant == "mls_4p4c4c_persistent_s_barrier":
        options["block_swizzle_group_m"] = block_swizzle_group_m
        options["warmup_pages"] = warmup_pages
    kernel = kernel_fn(*shape, **options)
    if dump_source:
        print(kernel.get_kernel_source())
        return
    generator = torch.Generator().manual_seed(321)
    a = torch.randn(m, k, generator=generator, dtype=getattr(torch, dtype))
    b = torch.randn(n, k, generator=generator, dtype=getattr(torch, dtype))
    expected = cpu_ref_program(a, b)
    a, b = a.to(device=f"cuda:{device}"), b.to(device=f"cuda:{device}")
    c = kernel(a, b)
    torch.testing.assert_close(c.cpu(), expected, rtol=1e-2, atol=1e-2)
    print(
        f"OK: gemm_wasp_{variant} M={m} N={n} K={k} dynamic={dynamic} matrix_store={matrix_store} alignment={(max_m_align, max_n_align, max_k_align)} on device {device}"
    )


def main():
    parser = argparse.ArgumentParser(description="gfx94x WASP ABarrier GEMM smoke tests")
    parser.add_argument(
        "--variant",
        choices=[*KERNELS, "all"],
        default="all",
        help="kernel variant; all runs the existing one-shot and persistent checks",
    )
    parser.add_argument("--m", type=int, default=512)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--dump-source", action="store_true")
    parser.add_argument("--static-shape", action="store_true", help="use static dimensions instead of the default dynamic M/N/K")
    parser.add_argument("--matrix-store", action="store_true", help="use native B16 MatrixStore for the persistent variant")
    parser.add_argument("--num-persistent-blocks", type=int, default=48, help="maximum number of persistent CTAs")
    parser.add_argument("--block-swizzle-group-m", type=int, default=1, help="number of M tiles in an N-paired swizzle group")
    parser.add_argument("--no-page-warmup", action="store_true", help="disable the s_barrier variant's 2 MiB page probes")
    args = parser.parse_args()
    if args.matrix_store and args.variant in ("mls_4p4c4c", "all"):
        parser.error("--matrix-store requires a specific persistent variant")
    if args.num_persistent_blocks <= 0:
        parser.error("--num-persistent-blocks must be positive")
    if args.block_swizzle_group_m != 1 and args.variant != "mls_4p4c4c_persistent_s_barrier":
        parser.error("Block swizzling requires --variant mls_4p4c4c_persistent_s_barrier")
    if args.no_page_warmup and args.variant != "mls_4p4c4c_persistent_s_barrier":
        parser.error("--no-page-warmup requires --variant mls_4p4c4c_persistent_s_barrier")

    require_gfx94x()
    torch.cuda.set_device(args.device)

    variants = ["mls_4p4c4c", "mls_4p4c4c_persistent"] if args.variant == "all" else [args.variant]
    for variant in variants:
        run_check(
            variant,
            args.m,
            args.n,
            args.k,
            device=args.device,
            dtype=args.dtype,
            dynamic=not args.static_shape,
            matrix_store=args.matrix_store,
            dump_source=args.dump_source,
            num_persistent_blocks=args.num_persistent_blocks,
            block_swizzle_group_m=args.block_swizzle_group_m,
            warmup_pages=not args.no_page_warmup,
        )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
