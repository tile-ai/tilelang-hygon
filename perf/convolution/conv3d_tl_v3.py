#!/usr/bin/env python3
"""General BF16 Conv3d with register prefetch and full K reduction."""

from functools import lru_cache
from typing import Optional, Tuple, Union

import tilelang
import tilelang.language as T


def _triple(v: Union[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    assert len(v) == 3
    return (int(v[0]), int(v[1]), int(v[2]))


def conv3d_out_shape(
    D: int,
    H: int,
    W: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    od = (D + 2 * pd - dd * (kd - 1) - 1) // sd + 1
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return od, oh, ow


def _make_conv3d_v3_prim_func(
    N: int,
    IC: int,
    D: int,
    H: int,
    W: int,
    OC: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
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

    @T.macro
    def load_a_tile(X, dst, by, k_tile_idx):
        for i, j in T.Parallel(block_M, block_K):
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
                (m < M)
                and (k < K)
                and (id_idx >= 0)
                and (id_idx < D)
                and (ih_idx >= 0)
                and (ih_idx < H)
                and (iw_idx >= 0)
                and (iw_idx < W)
            )
            dst[i, j] = T.if_then_else(
                in_bounds,
                X[n_idx, ci_idx, id_idx, ih_idx, iw_idx],
                T.cast(0, dtype),
            )

    @T.macro
    def load_b_tile(W_flat, dst, bx, k_tile_idx):
        T.copy(W_flat[bx * block_N, k_tile_idx * block_K], dst, coalesced_width=8)

    @T.macro
    def run_k_loop_double_lds(X, W_flat, C_local, bx, by, k_start, k_len):
        A_s0 = T.alloc_shared((block_M, block_K), dtype)
        A_s1 = T.alloc_shared((block_M, block_K), dtype)
        B_s0 = T.alloc_shared((block_N, block_K), dtype)
        B_s1 = T.alloc_shared((block_N, block_K), dtype)
        A_reg = T.alloc_fragment((block_M, block_K), dtype)
        B_reg = T.alloc_fragment((block_N, block_K), dtype)

        if k_len > 0:
            # Prologue: load k_start into stage 0
            load_a_tile(X, A_s0, by, k_start)
            load_b_tile(W_flat, B_s0, bx, k_start)
            T.sync_threads()

            # Main loop: Global->Reg(ko+1) overlapped with v_mmac(ko), then Reg->LDS(nxt)
            for ko in T.serial(k_len - 1):
                load_a_tile(X, A_reg, by, k_start + ko + 1)
                load_b_tile(W_flat, B_reg, bx, k_start + ko + 1)
                T.sched_barrier()
                if (ko & 1) == 0:
                    T.gemm(A_s0, B_s0, C_local, k_pack=k_pack, transpose_B=True)
                    T.sched_barrier()
                    T.copy(A_reg, A_s1)
                    T.copy(B_reg, B_s1)
                else:
                    T.gemm(A_s1, B_s1, C_local, k_pack=k_pack, transpose_B=True)
                    T.sched_barrier()
                    T.copy(A_reg, A_s0)
                    T.copy(B_reg, B_s0)
                T.sync_threads()

            # Epilogue GEMM for last k_tile
            if ((k_len - 1) & 1) == 0:
                T.gemm(A_s0, B_s0, C_local, k_pack=k_pack, transpose_B=True)
            else:
                T.gemm(A_s1, B_s1, C_local, k_pack=k_pack, transpose_B=True)

    @T.macro
    def run_k_loop_single_lds(X, W_flat, C_local, bx, by, k_start, k_len):
        # Single LDS buffer (half LDS -> 2x CTA occupancy on 64 KiB gfx938!) + register prefetch
        A_s = T.alloc_shared((block_M, block_K), dtype)
        B_s = T.alloc_shared((block_N, block_K), dtype)
        A_reg = T.alloc_fragment((block_M, block_K), dtype)
        B_reg = T.alloc_fragment((block_N, block_K), dtype)

        if k_len > 0:
            load_a_tile(X, A_s, by, k_start)
            load_b_tile(W_flat, B_s, bx, k_start)
            T.sync_threads()

            for ko in T.serial(k_len - 1):
                load_a_tile(X, A_reg, by, k_start + ko + 1)
                load_b_tile(W_flat, B_reg, bx, k_start + ko + 1)
                T.sched_barrier()
                T.gemm(A_s, B_s, C_local, k_pack=k_pack, transpose_B=True)
                T.sync_threads()
                T.copy(A_reg, A_s)
                T.copy(B_reg, B_s)
                T.sync_threads()

            T.gemm(A_s, B_s, C_local, k_pack=k_pack, transpose_B=True)

    if has_bias:
        @T.prim_func
        def v3_sk1_bias(
            X: T.Tensor((N, IC, D, H, W), dtype),
            Weight: T.Tensor((OC, IC, KD, KH, KW), dtype),
            Bias: T.Tensor((OC,), dtype),
            Y: T.Tensor((N, OC, OD, OH, OW), dtype),
        ):
            with T.Kernel(T.ceildiv(OC, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                if swizzle_panel > 0:
                    T.use_swizzle(panel_size=swizzle_panel)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                W_flat = T.Tensor((OC, K), dtype, Weight.data)
                T.clear(C_local)
                if double_lds:
                    run_k_loop_double_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)
                else:
                    run_k_loop_single_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)

                for i, j in T.Parallel(block_M, block_N):
                    m = by * block_M + i
                    oc_idx = bx * block_N + j
                    if m < M and oc_idx < OC:
                        n_idx = m // OD_OH_OW
                        m_rem = m % OD_OH_OW
                        od_idx = m_rem // OH_OW
                        m_rem2 = m_rem % OH_OW
                        oh_idx = m_rem2 // OW
                        ow_idx = m_rem2 % OW
                        val = C_local[i, j] + T.cast(Bias[oc_idx], accum_dtype)
                        Y[n_idx, oc_idx, od_idx, oh_idx, ow_idx] = T.cast(val, dtype)

        return v3_sk1_bias
    else:
        @T.prim_func
        def v3_sk1_nobias(
            X: T.Tensor((N, IC, D, H, W), dtype),
            Weight: T.Tensor((OC, IC, KD, KH, KW), dtype),
            Y: T.Tensor((N, OC, OD, OH, OW), dtype),
        ):
            with T.Kernel(T.ceildiv(OC, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                if swizzle_panel > 0:
                    T.use_swizzle(panel_size=swizzle_panel)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                W_flat = T.Tensor((OC, K), dtype, Weight.data)
                T.clear(C_local)
                if double_lds:
                    run_k_loop_double_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)
                else:
                    run_k_loop_single_lds(X, W_flat, C_local, bx, by, 0, total_k_tiles)

                for i, j in T.Parallel(block_M, block_N):
                    m = by * block_M + i
                    oc_idx = bx * block_N + j
                    if m < M and oc_idx < OC:
                        n_idx = m // OD_OH_OW
                        m_rem = m % OD_OH_OW
                        od_idx = m_rem // OH_OW
                        m_rem2 = m_rem % OH_OW
                        oh_idx = m_rem2 // OW
                        ow_idx = m_rem2 % OW
                        Y[n_idx, oc_idx, od_idx, oh_idx, ow_idx] = T.cast(C_local[i, j], dtype)

        return v3_sk1_nobias


@lru_cache(maxsize=128)
def get_conv3d_v3_runner(
    N: int,
    IC: int,
    D: int,
    H: int,
    W: int,
    OC: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int] = (1, 1, 1),
    padding: Tuple[int, int, int] = (0, 0, 0),
    dilation: Tuple[int, int, int] = (1, 1, 1),
    has_bias: bool = True,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 512,
    split_k: int = 1,
    k_pack: int = 2,
    swizzle_panel: int = 8,
    double_lds: bool = True,
):
    if split_k != 1:
        raise ValueError("BF16 Conv3d requires split_k=1")

    main_func = _make_conv3d_v3_prim_func(
        N=N, IC=IC, D=D, H=H, W=W, OC=OC,
        kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
        has_bias=has_bias, block_M=block_M, block_N=block_N, block_K=block_K,
        threads=threads, k_pack=k_pack,
        swizzle_panel=swizzle_panel, double_lds=double_lds,
    )
    out_idx = [3] if has_bias else [2]
    kernel = tilelang.compile(main_func, out_idx=out_idx)

    def run_sk1(x, weight, bias=None):
        return kernel(x, weight, bias) if has_bias else kernel(x, weight)

    run_sk1.main_kernel = kernel
    return run_sk1
