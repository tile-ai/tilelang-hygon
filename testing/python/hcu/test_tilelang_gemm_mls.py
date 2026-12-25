"""GEMM with MLS (Matrix Load Store) - both A and B from MLS LDS."""

import re
from functools import partial

import pytest
import tilelang as tl
import tilelang.language as T
import tilelang.testing
import torch
from tilelang import tvm
from tilelang.hcu.transform import HoistMlsResource
from hcu_test_utils import (
    current_hcu_arch_string,
    target_supports_fp8_mmac,
    target_supports_mls,
    target_supports_mls_b4,
    target_supports_mls_b32,
    target_supports_mls_fp4_pad,
)


pytestmark = [
    pytest.mark.skipif(
        not target_supports_mls(),
        reason="matrix_load tests require an MLS-supported HCU target",
    ),
]

_ASYNC_COMMIT_RE = r"tl::cp_async_commit\(\);"
_ASYNC_WAIT_RE = r"tl::cp_async_wait<(\d+)>\(\);"


def _compile_with_fp8_launch(program, out_idx, *input_dtypes):
    compile_kwargs = {}
    if any("float8" in str(dtype) for dtype in input_dtypes):
        compile_kwargs["execution_backend"] = "cython"
    return tl.compile(program, out_idx=out_idx, **compile_kwargs)


def _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2):
    ins = profiler._get_inputs()
    ref_out = ref_program(*ins)
    torch.cuda.synchronize()
    lib_out = profiler.func(*ins)
    torch.cuda.synchronize()
    torch.testing.assert_close(lib_out.cpu(), ref_out.cpu(), atol=atol, rtol=rtol)


def _mls_dst_dtype(src_dtype):
    """gfx92a MLS expands packed FP4 into an explicitly unpacked LDS view."""
    if current_hcu_arch_string() == "gfx92a" and str(src_dtype) == "float4_e2m1fn":
        return T.float4_e2m1_unpacked
    return src_dtype


def _assert_mls_async_group_pipeline(
    source: str,
    expected_waits: list[int],
    expected_loads: int,
    expected_commits: int,
) -> None:
    """Check the exact MatrixLoad producer groups and consumer waits."""
    waits = [int(value) for value in re.findall(_ASYNC_WAIT_RE, source)]
    mls_loads = source.count("async_mls_load_asm<")
    commits = len(re.findall(_ASYNC_COMMIT_RE, source))
    assert mls_loads == expected_loads, f"expected {expected_loads} MatrixLoads, got {mls_loads}"
    assert commits == expected_commits, f"expected {expected_commits} commits, got {commits}"
    assert waits == expected_waits, f"expected async waits {expected_waits}, got {waits}"
    sync_after_waits = len(
        re.findall(
            r"tl::cp_async_wait<\d+>\(\);\s*\n\s*(?:__syncthreads|tl::sync_warp)\(\);",
            source,
        )
    )
    assert sync_after_waits == len(waits), "every async wait must be followed by LDS synchronization"


def _assert_mls_direct_stage1_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [0, 0], expected_loads=4, expected_commits=2)
    assert source.count("ds_read_format_tensor_a") >= 2
    assert source.count("ds_read_format_tensor_b") >= 2
    assert "__builtin_hcu_mmac" in source


def _assert_mls_direct_stage2_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [1, 0], expected_loads=4, expected_commits=2)
    assert source.count("ds_read_format_tensor_a") >= 2
    assert source.count("ds_read_format_tensor_b") >= 2
    assert "__builtin_hcu_mmac" in source


def _assert_mls_ds_stage1_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [1, 1, 1, 0], expected_loads=4, expected_commits=4)
    assert source.count("ds_read_format_tensor_a") >= 2
    assert source.count("ds_read_format_tensor_b") >= 2


def _assert_mls_ds_stage2_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [3, 3, 3, 2, 1, 0], expected_loads=6, expected_commits=6)
    assert source.count("ds_read_format_tensor_a") >= 3
    assert source.count("ds_read_format_tensor_b") >= 3


def _assert_mls_copy_a_mls_b_ds_stage1_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [1, 1, 1, 0], expected_loads=2, expected_commits=4)
    assert "ds_read_format_tensor_b" in source
    assert "ds_read_format_tensor_a" not in source
    assert "__builtin_hcu_mmac" in source


def _assert_mls_copy_a_mls_b_ds_stage2_async_groups(source: str) -> None:
    _assert_mls_async_group_pipeline(source, [3, 3, 3, 2, 1, 0], expected_loads=3, expected_commits=6)
    assert "ds_read_format_tensor_b" in source
    assert "ds_read_format_tensor_a" not in source
    assert "__builtin_hcu_mmac" in source


def _assert_copy_selected_mls_stage0(source: str) -> None:
    """Stage 0 commits each selected MatrixLoad and drains before GEMM."""
    _assert_mls_async_group_pipeline(source, [0], expected_loads=2, expected_commits=2)
    assert "__builtin_hcu_mmac" in source


def _assert_explicit_mls_stage0(source: str, grouped: bool) -> None:
    """Explicit MatrixLoads either commit separately or share one group."""
    expected_commits = 1 if grouped else 2
    _assert_mls_async_group_pipeline(source, [0], expected_loads=2, expected_commits=expected_commits)


def matmul_mls(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
    num_stages=0,
    use_tf32=False,
    copy_selects_mls=False,
    group_explicit_mls=False,
):
    """GEMM with both A and B loaded via matrix_load (MLS)."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)
    mls_dtype = _mls_dst_dtype(in_dtype)
    mls_annotations = {"no_implicit_async_commit_wait": T.int32(1)} if group_explicit_mls else None

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, mls_dtype)
            B_shared = T.alloc_shared(B_shared_shape, mls_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                if copy_selects_mls:
                    if trans_A:
                        T.copy(
                            A[k * block_K, by * block_M],
                            A_shared,
                            prefer_instruction="matrix_load",
                        )
                    else:
                        T.copy(
                            A[by * block_M, k * block_K],
                            A_shared,
                            prefer_instruction="matrix_load",
                        )
                    if trans_B:
                        T.copy(
                            B[bx * block_N, k * block_K],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                    else:
                        T.copy(
                            B[k * block_K, bx * block_N],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                else:
                    if trans_A:
                        T.matrix_load(
                            A[k * block_K, by * block_M],
                            A_shared,
                            annotations=mls_annotations,
                        )
                    else:
                        T.matrix_load(
                            A[by * block_M, k * block_K],
                            A_shared,
                            annotations=mls_annotations,
                        )
                    if trans_B:
                        T.matrix_load(
                            B[bx * block_N, k * block_K],
                            B_shared,
                            annotations=mls_annotations,
                        )
                    else:
                        T.matrix_load(
                            B[k * block_K, bx * block_N],
                            B_shared,
                            annotations=mls_annotations,
                        )
                    if group_explicit_mls:
                        T.ptx_commit_group()
                if num_stages == 0:
                    T.ptx_wait_group(0)
                    T.sync_warp()
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B, k_pack=k_pack, use_tf32=use_tf32)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_ds_read_format(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    num_stages=0,
    k_pack=1,
    mls_dtype=None,
    use_tf32=False,
    copy_selects_mls=False,
):
    """GEMM with both A and B: matrix_load -> ds_read_format -> gemm."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)
    mls_dtype = _mls_dst_dtype(in_dtype) if mls_dtype is None else mls_dtype

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, mls_dtype)
            B_shared = T.alloc_shared(B_shared_shape, mls_dtype)
            A_fragment = T.alloc_fragment(A_shared_shape, mls_dtype)
            B_fragment = T.alloc_fragment(B_shared_shape, mls_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                if copy_selects_mls:
                    if trans_A:
                        T.copy(
                            A[k * block_K, by * block_M],
                            A_shared,
                            prefer_instruction="matrix_load",
                        )
                    else:
                        T.copy(
                            A[by * block_M, k * block_K],
                            A_shared,
                            prefer_instruction="matrix_load",
                        )
                    if trans_B:
                        T.copy(
                            B[bx * block_N, k * block_K],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                    else:
                        T.copy(
                            B[k * block_K, bx * block_N],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                else:
                    if trans_A:
                        T.matrix_load(A[k * block_K, by * block_M], A_shared)
                    else:
                        T.matrix_load(A[by * block_M, k * block_K], A_shared)
                    if trans_B:
                        T.matrix_load(B[bx * block_N, k * block_K], B_shared)
                    else:
                        T.matrix_load(B[k * block_K, bx * block_N], B_shared)
                    T.ptx_wait_group(0)
                    T.sync_warp()
                T.ds_read_format(A_shared, A_fragment)
                T.ds_read_format(B_shared, B_fragment)
                T.gemm(A_fragment, B_fragment, C_local, trans_A, trans_B, k_pack=k_pack, use_tf32=use_tf32)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_ds_read_format_mixed(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    a_dtype,
    b_dtype,
    out_dtype,
    accum_dtype,
    threads,
):
    """GEMM with mixed A/B dtypes: matrix_load -> T.gemm Python lowering."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)
    a_mls_dtype = _mls_dst_dtype(a_dtype)
    b_mls_dtype = _mls_dst_dtype(b_dtype)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, a_dtype),
        B: T.Tensor(B_shape, b_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, a_mls_dtype)
            B_shared = T.alloc_shared(B_shared_shape, b_mls_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                if trans_A:
                    T.matrix_load(A[k * block_K, by * block_M], A_shared)
                else:
                    T.matrix_load(A[by * block_M, k * block_K], A_shared)
                if trans_B:
                    T.matrix_load(B[bx * block_N, k * block_K], B_shared)
                else:
                    T.matrix_load(B[k * block_K, bx * block_N], B_shared)
                T.ptx_wait_group(0)
                T.sync_warp()
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_ds_read_format_mul_scale(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    scale_a,
    scale_b,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    num_stages=0,
    k_pack=1,
):
    """GEMM with both A and B: matrix_load -> ds_read_format -> mul scale -> gemm."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            A_fragment = T.alloc_fragment(A_shared_shape, in_dtype)
            B_fragment = T.alloc_fragment(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                if trans_A:
                    T.matrix_load(A[k * block_K, by * block_M], A_shared)
                else:
                    T.matrix_load(A[by * block_M, k * block_K], A_shared)
                if trans_B:
                    T.matrix_load(B[bx * block_N, k * block_K], B_shared)
                else:
                    T.matrix_load(B[k * block_K, bx * block_N], B_shared)
                T.ptx_wait_group(0)
                T.sync_warp()
                T.ds_read_format(A_shared, A_fragment)
                T.ds_read_format(B_shared, B_fragment)
                for i, j in T.Parallel(A_shared_shape[0], A_shared_shape[1]):
                    A_fragment[i, j] = A_fragment[i, j] * scale_a
                for i, j in T.Parallel(B_shared_shape[0], B_shared_shape[1]):
                    B_fragment[i, j] = B_fragment[i, j] * scale_b
                T.gemm(A_fragment, B_fragment, C_local, trans_A, trans_B, k_pack=k_pack)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_copy_a_mls_b_ds(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    num_stages=0,
    k_pack=1,
    copy_selects_mls=False,
):
    """GEMM with A via T.copy -> shared -> fragment, B via matrix_load -> ds_read_format -> gemm."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)
    vec_size = (2 if in_dtype == "float32" else 4) * k_pack

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype)
            A_fragment = T.alloc_fragment(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            B_fragment = T.alloc_fragment(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                if trans_A:
                    T.copy(A[k * block_K, by * block_M], A_shared, coalesced_width=vec_size)
                else:
                    T.copy(A[by * block_M, k * block_K], A_shared, coalesced_width=vec_size)
                T.copy(A_shared, A_fragment)
                if copy_selects_mls:
                    if trans_B:
                        T.copy(
                            B[bx * block_N, k * block_K],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                    else:
                        T.copy(
                            B[k * block_K, bx * block_N],
                            B_shared,
                            prefer_instruction="matrix_load",
                        )
                else:
                    if trans_B:
                        T.matrix_load(B[bx * block_N, k * block_K], B_shared)
                    else:
                        T.matrix_load(B[k * block_K, bx * block_N], B_shared)
                    T.ptx_wait_group(0)
                    T.sync_warp()
                T.ds_read_format(B_shared, B_fragment)
                T.gemm(A_fragment, B_fragment, C_local, trans_A, trans_B, k_pack=k_pack)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_b_shared_a(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
    num_stages=0,
):
    """GEMM with A shared and B loaded via matrix_load (MLS)."""
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                if trans_A:
                    # T.matrix_load(A[k * block_K, by * block_M], A_shared)
                    T.copy(A[k * block_K, by * block_M], A_shared, coalesced_width=4)
                else:
                    # T.matrix_load(A[by * block_M, k * block_K], A_shared)
                    T.copy(A[by * block_M, k * block_K], A_shared, coalesced_width=4)
                if trans_B:
                    T.matrix_load(B[bx * block_N, k * block_K], B_shared)
                else:
                    T.matrix_load(B[k * block_K, bx * block_N], B_shared)
                if num_stages == 0:
                    T.ptx_wait_group(0)
                    T.sync_warp()
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B, k_pack=k_pack)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def run_gemm_mls_b_only(
    M,
    N,
    K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    num_stages=0,
    k_pack=1,
):
    program = matmul_mls_b_shared_a(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        num_stages=num_stages,
        k_pack=k_pack,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()

        if trans_A:
            A = A.T
        if trans_B:
            B = B.T
        if "float8" in in_dtype:
            A = A.to(torch.float32)
            B = B.to(torch.float32)
        return (A @ B).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


def run_gemm_mls(
    M,
    N,
    K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    k_pack=1,
    num_stages=0,
    verify_source=None,
    use_tf32=False,
    atol=1e-2,
    rtol=1e-2,
    copy_selects_mls=False,
    group_explicit_mls=False,
):
    program = matmul_mls(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        k_pack=k_pack,
        num_stages=num_stages,
        use_tf32=use_tf32,
        copy_selects_mls=copy_selects_mls,
        group_explicit_mls=group_explicit_mls,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    if verify_source is not None:
        verify_source(kernel.get_kernel_source())
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()

        if trans_A:
            A = A.T
        if trans_B:
            B = B.T
        if "float8" in in_dtype:
            A = A.to(torch.float32)
            B = B.to(torch.float32)
        return (A @ B).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=atol, rtol=rtol)


def run_gemm_mls_ds_read_format(
    M,
    N,
    K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    num_stages=0,
    k_pack=1,
    verify_source=None,
    use_tf32=False,
    atol=1e-2,
    rtol=1e-2,
    copy_selects_mls=False,
):
    """Run GEMM with matrix_load + ds_read_format for both A and B."""
    program = matmul_mls_ds_read_format(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        num_stages=num_stages,
        k_pack=k_pack,
        use_tf32=use_tf32,
        copy_selects_mls=copy_selects_mls,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    if verify_source is not None:
        verify_source(kernel.get_kernel_source())
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()

        if trans_A:
            A = A.T
        if trans_B:
            B = B.T
        if "float8" in in_dtype:
            A = A.to(torch.float32)
            B = B.to(torch.float32)
        return (A @ B).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=atol, rtol=rtol)


def run_gemm_mls_copy_a_mls_b_ds(
    M,
    N,
    K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    num_stages=0,
    k_pack=1,
    verify_source=None,
    copy_selects_mls=False,
):
    """Run GEMM with A via T.copy->fragment, B via matrix_load->ds_read_format->gemm."""
    program = matmul_mls_copy_a_mls_b_ds(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        num_stages=num_stages,
        k_pack=k_pack,
        copy_selects_mls=copy_selects_mls,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    if verify_source is not None:
        verify_source(kernel.get_kernel_source())
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()

        if trans_A:
            A = A.T
        if trans_B:
            B = B.T
        if "float8" in in_dtype:
            A = A.to(torch.float32)
            B = B.to(torch.float32)
        return (A @ B).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


def run_gemm_mls_ds_read_format_mul_scale(
    M,
    N,
    K,
    trans_A,
    trans_B,
    scale_a,
    scale_b,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    k_pack=1,
):
    """Run GEMM with matrix_load + ds_read_format + mul scale for both A and B."""
    program = matmul_mls_ds_read_format_mul_scale(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        scale_a,
        scale_b,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        k_pack=k_pack,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()

        if trans_A:
            A = A.T
        if trans_B:
            B = B.T
        return (scale_a * scale_b * (A @ B)).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(32, 32, 64, False, True, 32, 32, 64, 128, id="at_bn_m32_n32_k64_bm32_bn32_bk64_t128_b16"),
    ],
)
def test_gemm_mls_b_only(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """GEMM with A via shared copy and B via MLS."""
    run_gemm_mls_b_only(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(16, 16, 32, False, True, 16, 16, 32, 64, id="at_bn_m16_n16_k32_bm16_bn16_bk32_t64_b16"),
        pytest.param(16, 16, 64, False, True, 16, 16, 64, 128, id="at_bn_m16_n16_k64_bm16_bn16_bk64_t128_b16"),
        pytest.param(16, 16, 64, False, True, 16, 16, 64, 64, id="at_bn_m16_n16_k64_bm16_bn16_bk64_t64_b16"),
        pytest.param(16, 16, 128, False, True, 16, 16, 128, 64, id="at_bn_m16_n16_k128_bm16_bn16_bk128_t64_b16"),
        pytest.param(32, 32, 64, False, True, 32, 32, 64, 128, id="at_bn_m32_n32_k64_bm32_bn32_bk64_t128_b16"),
        pytest.param(64, 64, 16, True, False, 64, 64, 16, 64, id="an_bt_m64_n64_k16_bm64_bn64_bk16_t64_b16"),
        pytest.param(64, 64, 64, True, False, 64, 64, 64, 128, id="an_bt_m64_n64_k64_bm64_bn64_bk64_t128_b16"),
    ],
)
def test_gemm_mls_b16(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """B16 GEMM cases covering gfx946 MLS LDS layouts without duplicate legacy cases."""
    run_gemm_mls(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(64, 64, 64, False, True, 32, 32, 64, 128, id="at_bn_multi_block"),
        pytest.param(96, 96, 198, False, True, 64, 64, 128, 128, id="at_bn_non_power_of_two"),
        # The second warp starts at row 48 and crosses the slot group at row 64.
        pytest.param(96, 32, 192, False, True, 96, 32, 192, 128, id="at_bn_96x32x192_cross_group"),
        pytest.param(64, 64, 32, True, False, 64, 64, 32, 128, id="an_bt_single_block"),
        pytest.param(64, 64, 64, True, False, 32, 32, 64, 128, id="an_bt_multi_block"),
        pytest.param(96, 96, 241, True, False, 64, 64, 128, 128, id="an_bt_non_power_of_two"),
        pytest.param(32, 32, 64, False, False, 32, 32, 64, 128, id="an_bn_single_block"),
        pytest.param(64, 64, 64, False, False, 32, 32, 64, 128, id="an_bn_multi_block"),
        pytest.param(96, 96, 242, False, False, 64, 64, 128, 128, id="an_bn_non_power_of_two"),
        pytest.param(32, 32, 64, True, True, 32, 32, 64, 128, id="at_bt_single_block"),
        pytest.param(64, 64, 64, True, True, 32, 32, 64, 128, id="at_bt_multi_block"),
        pytest.param(96, 96, 242, True, True, 64, 64, 128, 128, id="at_bt_non_power_of_two"),
    ],
)
def test_gemm_mls_f16(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Legacy float16 MLS GEMM coverage across transpose modes and grid shapes."""
    run_gemm_mls(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.parametrize(
    "num_stages, verify_source",
    [
        pytest.param(0, _assert_copy_selected_mls_stage0, id="stage0"),
        pytest.param(1, _assert_mls_direct_stage1_async_groups, id="stage1"),
        pytest.param(2, _assert_mls_direct_stage2_async_groups, id="stage2"),
    ],
)
def test_gemm_mls_f16_pipeline(num_stages, verify_source):
    """T.copy-selected MatrixLoad with stage-specific async-group checks."""
    run_gemm_mls(
        M=64,
        N=64,
        K=256,
        trans_A=False,
        trans_B=True,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=32,
        block_K=32,
        num_threads=128,
        num_stages=num_stages,
        verify_source=verify_source,
        copy_selects_mls=True,
    )


@pytest.mark.parametrize("grouped", [False, True], ids=["per-op-commit", "grouped-commit"])
def test_gemm_mls_f16_explicit_stage0(grouped):
    """Explicit MatrixLoad follows the same user-managed wait semantics as async copy."""
    run_gemm_mls(
        M=64,
        N=64,
        K=256,
        trans_A=False,
        trans_B=True,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=32,
        block_K=32,
        num_threads=128,
        num_stages=0,
        verify_source=partial(_assert_explicit_mls_stage0, grouped=grouped),
        group_explicit_mls=grouped,
    )


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(64, 64, 32, True, False, 64, 64, 32, 64, id="an_bt_64x32_single"),
        pytest.param(64, 64, 41, True, False, 64, 64, 32, 64, id="an_bt_64x32_kmask"),
        pytest.param(128, 128, 32, True, False, 64, 64, 32, 64, id="an_bt_64x32_multi_block"),
        pytest.param(128, 128, 32, True, False, 128, 128, 32, 64, id="an_bt_128x16_single"),
        pytest.param(256, 256, 32, True, False, 128, 128, 32, 64, id="an_bt_128x16_multi_block"),
        pytest.param(256, 256, 32, True, False, 256, 256, 32, 128, id="an_bt_128x16_multi_tile"),
        pytest.param(16, 16, 64, False, True, 16, 16, 64, 64, id="at_bn_16x64_single"),
        pytest.param(32, 32, 64, False, True, 16, 16, 64, 64, id="at_bn_16x64_multi_block"),
        pytest.param(32, 32, 64, False, True, 32, 32, 64, 64, id="at_bn_32x64_single"),
        pytest.param(64, 64, 64, False, True, 64, 64, 64, 128, id="at_bn_32x64_multi_block"),
        pytest.param(16, 16, 128, False, True, 16, 16, 128, 64, id="at_bn_16x128_single"),
        pytest.param(32, 32, 256, False, True, 16, 16, 128, 64, id="at_bn_16x128_multi_block"),
        pytest.param(32, 32, 256, False, True, 32, 32, 128, 64, id="at_bn_16x128_multi_tile"),
        pytest.param(64, 64, 128, False, True, 64, 64, 128, 64, id="at_bn_64x128_multi_block"),
        pytest.param(64, 64, 256, False, True, 64, 64, 256, 64, id="at_bn_64x128_multi_k"),
        pytest.param(48, 48, 256, False, True, 48, 48, 256, 64, id="at_bn_48x256_mn3_k2"),
        pytest.param(16, 16, 384, False, True, 16, 16, 384, 64, id="at_bn_16x384_k3"),
        pytest.param(32, 32, 512, False, True, 32, 32, 512, 256, id="at_bn_32x512_k4"),
        pytest.param(64, 32, 512, False, True, 64, 32, 512, 256, id="at_bn_64x32x512_k4"),
    ],
)
def test_gemm_mls_fp8(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Float8 MLS GEMM coverage for AN/BT and AT/BN tile shapes."""
    run_gemm_mls(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float8_e4m3fn",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(32, 32, 64, True, True, 32, 32, 64, 128, id="at_bt_single_block"),
        pytest.param(64, 64, 64, True, True, 32, 32, 64, 128, id="at_bt_multi_block"),
        pytest.param(64, 64, 32, True, False, 64, 64, 32, 128, id="an_bt_single_block"),
        pytest.param(128, 32, 64, True, False, 128, 32, 64, 128, id="an_bt_64x16_slot_fallback"),
        pytest.param(128, 64, 128, True, False, 128, 64, 128, 128, id="an_bt_64x16_multi_k"),
        pytest.param(32, 32, 64, False, True, 32, 32, 64, 128, id="at_bn_single_block"),
        pytest.param(32, 32, 128, False, True, 32, 32, 128, 128, id="at_bn_16x64_compact_multi_k"),
        pytest.param(32, 64, 128, False, True, 32, 64, 128, 128, id="at_bn_16x64_slot_multi_k"),
        pytest.param(96, 64, 64, True, True, 96, 64, 64, 128, id="an_bn_32x32_integral_warp_atoms"),
        pytest.param(16, 96, 96, False, True, 16, 96, 96, 128, id="at_bn_16x32_k_remainder"),
    ],
)
def test_gemm_mls_ds_read_format_f16(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Float16 matrix_load -> ds_read_format -> GEMM coverage."""
    run_gemm_mls_ds_read_format(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


def _assert_mls_b32_tf32_source(source: str) -> None:
    assert "tilelang_mls_base<" in source
    assert "tl::sequence<16, 16>" in source
    assert "ds_read_format_tensor_a" in source
    assert "ds_read_format_tensor_b" in source
    assert "tl::hcu_target_enum::gfx" in source
    assert "int>" in source or "int," in source
    assert "_tf32" in source


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(16, 16, 16, False, True, 16, 16, 16, 64, id="at_bn_m16_n16_k16_t64"),
        pytest.param(32, 32, 16, False, True, 32, 32, 16, 128, id="at_bn_m32_n32_k16_t128"),
        pytest.param(64, 32, 16, False, True, 32, 32, 16, 128, id="at_bn_m64_n32_k16_t128"),
        pytest.param(32, 32, 16, True, False, 32, 32, 16, 64, id="an_bt_m32_n32_k16_t64"),
        pytest.param(64, 64, 16, True, False, 64, 64, 16, 128, id="an_bt_m64_n64_k16_t128"),
        pytest.param(64, 64, 32, True, False, 64, 64, 16, 256, id="an_bt_m64_n64_k32_t256"),
    ],
)
@pytest.mark.skipif(
    not target_supports_mls_b32(),
    reason="b32 MLS matrix_load + ds_read_format is only supported on gfx92a/gfx946",
)
def test_gemm_mls_b32_tf32(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Float32 matrix_load/ds_read_format -> TF32 GEMM coverage."""
    run_gemm_mls(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float32",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
        verify_source=_assert_mls_b32_tf32_source,
        use_tf32=True,
        atol=1e-1,
        rtol=1e-1,
    )


def _assert_mls_b32_native_fp32_kpack2_source(source: str) -> None:
    assert "ds_read_format_tensor_a" in source
    assert "ds_read_format_tensor_b" in source
    assert "__builtin_hcu_mmac_16x16x4_f32" in source


@pytest.mark.skipif(
    not target_supports_mls_b32(),
    reason="b32 MLS matrix_load + ds_read_format is only supported on gfx92a/gfx946",
)
@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(16, 16, 16, False, True, 16, 16, 16, 64, id="at_bn_single_atom"),
        pytest.param(32, 32, 16, False, True, 32, 32, 16, 128, id="at_bn_multi_warp"),
        pytest.param(64, 32, 64, False, True, 64, 32, 64, 256, id="at_bn_multi_k"),
        pytest.param(32, 32, 16, True, False, 32, 32, 16, 64, id="an_bt_single_atom"),
    ],
)
def test_gemm_mls_b32_native_fp32_kpack2(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """One b32 K8 ds-read atom feeds two native FP32 K4 MMACs."""
    run_gemm_mls_ds_read_format(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float32",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
        k_pack=2,
        verify_source=_assert_mls_b32_native_fp32_kpack2_source,
        use_tf32=False,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(
    not target_supports_mls_b32(),
    reason="b32 MLS matrix_load + ds_read_format is only supported on gfx92a/gfx946",
)
@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(16, 16, 16, False, True, 16, 16, 16, 64, id="at_bn_single_atom"),
        pytest.param(32, 32, 16, False, True, 32, 32, 16, 128, id="at_bn_multi_warp"),
        pytest.param(64, 32, 64, False, True, 64, 32, 64, 256, id="at_bn_multi_k"),
        pytest.param(32, 32, 16, True, False, 32, 32, 16, 64, id="an_bt_single_atom"),
    ],
)
def test_gemm_mls_ds_read_format_b32_tf32(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Explicit b32 F32 ds-read feeds a TF32 GEMM."""
    run_gemm_mls_ds_read_format(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float32",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
        k_pack=1,
        use_tf32=True,
        atol=1e-1,
        rtol=1e-1,
    )


@pytest.mark.parametrize(
    "num_stages, verify_source",
    [
        pytest.param(1, _assert_mls_ds_stage1_async_groups, id="stage1"),
        pytest.param(2, _assert_mls_ds_stage2_async_groups, id="stage2"),
    ],
)
def test_gemm_mls_ds_read_format_f16_pipeline(num_stages, verify_source):
    """Compiler-selected MatrixLoad -> ds_read_format pipeline."""
    run_gemm_mls_ds_read_format(
        M=32,
        N=32,
        K=256,
        trans_A=False,
        trans_B=True,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=32,
        block_K=64,
        num_threads=128,
        num_stages=num_stages,
        verify_source=verify_source,
        copy_selects_mls=True,
    )


@pytest.mark.parametrize(
    "num_stages, verify_source",
    [
        pytest.param(1, _assert_mls_copy_a_mls_b_ds_stage1_async_groups, id="stage1"),
        pytest.param(2, _assert_mls_copy_a_mls_b_ds_stage2_async_groups, id="stage2"),
    ],
)
def test_gemm_mls_copy_a_mls_b_ds_f16_pipeline(num_stages, verify_source):
    """A copy and compiler-selected MatrixLoad B pipeline."""
    run_gemm_mls_copy_a_mls_b_ds(
        M=32,
        N=32,
        K=256,
        trans_A=False,
        trans_B=True,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=32,
        block_K=64,
        num_threads=128,
        num_stages=num_stages,
        verify_source=verify_source,
        copy_selects_mls=True,
    )


@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(64, 64, 32, True, False, 64, 64, 32, 64, id="an_bt_64x32_single"),
        pytest.param(128, 128, 32, True, False, 128, 128, 32, 64, id="an_bt_128x16_single"),
        pytest.param(256, 128, 64, True, False, 256, 128, 64, 128, id="an_bt_128x16_slot_fallback"),
        pytest.param(256, 64, 128, True, False, 256, 64, 128, 128, id="an_bt_128x16_multi_k"),
        pytest.param(384, 64, 128, True, False, 384, 64, 128, 128, id="an_bt_128x16_partial_warp"),
        pytest.param(16, 16, 64, False, True, 16, 16, 64, 64, id="at_bn_16x64_single"),
        pytest.param(32, 32, 64, False, True, 32, 32, 64, 64, id="at_bn_32x64_single"),
        pytest.param(16, 16, 128, False, True, 16, 16, 128, 64, id="at_bn_16x128_single"),
    ],
)
def test_gemm_mls_ds_read_format_fp8(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """Float8 matrix_load -> ds_read_format -> GEMM coverage."""
    run_gemm_mls_ds_read_format(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        in_dtype="float8_e4m3fn",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx92a", "gfx946", "gfx948"},
    reason="requires matrix_load with 4 KiB slot groups",
)
@pytest.mark.parametrize(
    "in_dtype, N, K",
    [
        pytest.param("float16", 128, 48, id="b16_k3"),
        pytest.param("float16", 128, 80, id="b16_k5"),
        pytest.param("float8_e4m3fn", 256, 96, id="b8_k6"),
    ],
)
def test_gemm_mls_nontrans_partial_k_slot_group(in_dtype, N, K):
    """Cover a non-trans b16/b8 K slot group that is not a multiple of four."""
    run_gemm_mls_copy_a_mls_b_ds(
        M=32,
        N=N,
        K=K,
        trans_A=False,
        trans_B=False,
        in_dtype=in_dtype,
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=N,
        block_K=K,
        num_threads=64,
    )


def test_mls_nontrans_partial_k_plane_size():
    """Two MN issues with three K slots each leave one trailing KiB unused."""
    buf = tvm.tirx.decl_buffer((2, 48, 256), "float8_e4m3fn", scope="shared")
    region = [tvm.ir.Range(1, 2), tvm.ir.Range(0, 48), tvm.ir.Range(0, 256)]
    target = tvm.target.Target({"kind": "hcu", "mcpu": current_hcu_arch_string()})
    packed = tvm.get_global_func("tl.GetMlsPackedLeadingAccess")(buf, region, 128, 16, False, target, 8)
    assert tuple(map(int, packed)) == (15 * 1024, 15 * 1024)


@pytest.mark.parametrize(
    "scale_a, scale_b",
    [
        pytest.param(0.5, 0.2, id="scale_a_0_5_b_0_2"),
    ],
)
def test_gemm_mls_ds_read_format_mul_scale(scale_a, scale_b):
    """matrix_load -> ds_read_format -> scaling -> GEMM."""
    run_gemm_mls_ds_read_format_mul_scale(
        M=32,
        N=32,
        K=64,
        trans_A=False,
        trans_B=True,
        scale_a=scale_a,
        scale_b=scale_b,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=32,
        block_N=32,
        block_K=64,
        num_threads=128,
    )


def mls_ds_read_format_copy_to_global(
    M,
    K,
    block_M,
    block_K,
    in_dtype,
    out_dtype,
    threads,
):
    """matrix_load -> ds_read_format -> copy(fragment to global). No gemm, consumer is copy. No trans."""
    A_shape = (M, K)
    shared_shape = (block_M, block_K)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        C: T.Tensor(A_shape, out_dtype),
    ):
        with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=threads) as (bk, bm):
            A_shared = T.alloc_shared(shared_shape, in_dtype)
            A_fragment = T.alloc_fragment(shared_shape, in_dtype)
            T.matrix_load(A[bm * block_M, bk * block_K], A_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.ds_read_format(A_shared, A_fragment)
            T.copy(A_fragment, C[bm * block_M, bk * block_K])

    return main


def run_mls_ds_read_format_copy_to_global(
    M,
    K,
    block_M,
    block_K,
    in_dtype,
    out_dtype,
    num_threads=128,
):
    """Run mls + ds_read_format + copy(global), no gemm."""
    program = mls_ds_read_format_copy_to_global(
        M,
        K,
        block_M,
        block_K,
        in_dtype,
        out_dtype,
        num_threads,
    )
    kernel = _compile_with_fp8_launch(program, [1], in_dtype)
    profiler = kernel.get_profiler()

    def ref_program(A):
        A = A.cpu()
        return A.to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


def mls_ds_read_format_b4_copy_to_global(
    M,
    K,
    block_M,
    block_K,
    threads,
):
    """b4 matrix_load -> ds_read_format -> copy(fragment to global). No gemm."""
    in_dtype = "float4_e2m1fn"
    out_dtype = in_dtype
    A_shape = (M, K)
    shared_shape = (block_M, block_K)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        C: T.Tensor(A_shape, out_dtype),
    ):
        with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=threads) as (bk, bm):
            A_shared = T.alloc_shared(shared_shape, in_dtype)
            A_fragment = T.alloc_fragment(shared_shape, in_dtype)
            T.matrix_load(A[bm * block_M, bk * block_K], A_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.ds_read_format(A_shared, A_fragment)
            T.copy(A_fragment, C[bm * block_M, bk * block_K])

    return main


def _assert_b4_mls_ds_source(source: str, tile_mn: int, tile_k: int, trans: bool) -> None:
    expected_tile = f"tl::sequence<{tile_mn}, {tile_k}>"
    assert expected_tile in source, f"expected MLS tile {expected_tile} in generated source"
    assert "tl::pk_fp4_t" in source
    assert "tl::mls::ds_read_format" in source
    assert "padbyte" not in source
    assert "tl::hcu_target_enum::gfx946" in source
    if trans:
        assert "true, tl::hcu_target_enum::gfx946" in source
    else:
        assert "false, tl::hcu_target_enum::gfx946" in source


def run_mls_ds_read_format_b4_copy_to_global(
    M,
    K,
    block_M,
    block_K,
    num_threads=128,
):
    program = mls_ds_read_format_b4_copy_to_global(
        M,
        K,
        block_M,
        block_K,
        num_threads,
    )
    kernel = tl.compile(program, out_idx=[1])
    _assert_b4_mls_ds_source(
        kernel.get_kernel_source(),
        block_M,
        block_K,
        True,
    )
    profiler = kernel.get_profiler()

    rows = torch.arange(M, device="cuda", dtype=torch.uint8)[:, None]
    cols = torch.arange(K, device="cuda", dtype=torch.uint8)[None, :]
    logical = (rows * 3 + cols * 5 + rows // 7 + cols // 11) & 0x0F
    A_storage = (logical[:, 0::2] | (logical[:, 1::2] << 4)).to(torch.uint8)
    A = A_storage.view(torch.int8)
    torch.cuda.synchronize()
    lib_out = profiler.func(A)
    torch.cuda.synchronize()
    lib_storage = lib_out.view(torch.uint8).cpu()
    torch.testing.assert_close(lib_storage, A_storage.cpu(), rtol=0, atol=0)


def _fp4_e2m1fn_decode(logical: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=logical.device,
        dtype=torch.float32,
    )
    return table[(logical & 0x0F).long()]


def _pack_fp4_last_dim(logical: torch.Tensor) -> torch.Tensor:
    logical = logical.to(torch.uint8)
    return (logical[..., 0::2] | (logical[..., 1::2] << 4)).contiguous().view(T.float4_e2m1fn.as_torch())


def _torch_dtype(dtype: str):
    if dtype == "float8_e4m3fn":
        return torch.float8_e4m3fn
    if dtype == "float8_e5m2":
        return torch.float8_e5m2
    return getattr(torch, dtype)


def _make_mixed_mls_input(shape, dtype: str, row_mul: int, col_mul: int):
    rows = torch.arange(shape[0], device="cpu", dtype=torch.float32)[:, None]
    cols = torch.arange(shape[1], device="cpu", dtype=torch.float32)[None, :]
    value = ((rows * row_mul + cols * col_mul) % 13 - 6) / 8.0
    if dtype == "float4_e2m1fn":
        logical = ((rows.to(torch.uint8) * row_mul + cols.to(torch.uint8) * col_mul) & 0x0F).to(torch.uint8)
        return _pack_fp4_last_dim(logical).cuda(), _fp4_e2m1fn_decode(logical)
    tensor = value.to(_torch_dtype(dtype))
    return tensor.cuda(), tensor.to(torch.float32)


def run_gemm_mls_ds_read_format_b4(
    M=32,
    N=32,
    K=128,
    trans_A=False,
    trans_B=True,
    block_M=32,
    block_N=32,
    block_K=128,
    num_threads=64,
    direct_shared=False,
):
    builder = matmul_mls if direct_shared else matmul_mls_ds_read_format
    program = builder(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        "float4_e2m1fn",
        "float32",
        "float32",
        num_threads,
    )
    kernel = tl.compile(program, out_idx=[2])
    profiler = kernel.get_profiler()

    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    # Keep indices wide so successive 256-element FP4 tiles have distinct inputs.
    a_rows = torch.arange(A_shape[0], device="cpu")[:, None]
    a_cols = torch.arange(A_shape[1], device="cpu")[None, :]
    b_rows = torch.arange(B_shape[0], device="cpu")[:, None]
    b_cols = torch.arange(B_shape[1], device="cpu")[None, :]
    A_logical = (a_rows * 3 + a_cols * 5 + a_rows // 7 + a_cols // 11) & 0x0F
    B_logical = (b_rows * 7 + b_cols * 2 + b_rows // 5 + b_cols // 13) & 0x0F
    A = _pack_fp4_last_dim(A_logical).cuda()
    B = _pack_fp4_last_dim(B_logical).cuda()

    torch.cuda.synchronize()
    lib_out = profiler.func(A, B)
    torch.cuda.synchronize()

    A_ref = _fp4_e2m1fn_decode(A_logical)
    B_ref = _fp4_e2m1fn_decode(B_logical)
    if trans_A:
        A_ref = A_ref.T
    if trans_B:
        B_ref = B_ref.T
    ref = A_ref @ B_ref
    torch.testing.assert_close(lib_out.cpu(), ref, rtol=1e-2, atol=1e-1)


def run_gemm_mls_b4_partial_k_slot_group():
    """Check that a partial K slot group does not overlap the next MN issue."""
    M, N, read_n = 128, 512, 256
    gemm_k, load_k, n_offset = 64, 80, 256
    in_dtype = "float4_e2m1fn"

    @T.prim_func
    def main(
        A: T.Tensor((gemm_k, M), in_dtype),
        B: T.Tensor((load_k, N), in_dtype),
        C: T.Tensor((M, read_n), "float32"),
    ):
        with T.Kernel(1, threads=64):
            A_shared = T.alloc_shared((gemm_k, M), in_dtype)
            B_shared = T.alloc_shared((load_k, N), in_dtype)
            A_fragment = T.alloc_fragment((gemm_k, M), in_dtype)
            B_fragment = T.alloc_fragment((gemm_k, read_n), in_dtype)
            C_local = T.alloc_fragment((M, read_n), "float32")
            T.clear(C_local)
            T.matrix_load(A, A_shared)
            T.matrix_load(B, B_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.ds_read_format(A_shared, A_fragment)
            T.ds_read_format(B_shared[0:gemm_k, n_offset:N], B_fragment)
            T.gemm(A_fragment, B_fragment, C_local, True, False)
            T.copy(C_local, C)

    kernel = tl.compile(main, out_idx=[2])
    profiler = kernel.get_profiler()
    a_rows = torch.arange(gemm_k, device="cuda", dtype=torch.uint8)[:, None]
    a_cols = torch.arange(M, device="cuda", dtype=torch.uint8)[None, :]
    b_rows = torch.arange(load_k, device="cuda", dtype=torch.uint8)[:, None]
    b_cols = torch.arange(N, device="cuda", dtype=torch.uint8)[None, :]
    A_logical = (a_rows * 3 + a_cols * 5 + a_rows // 7 + a_cols // 11) & 0x0F
    B_logical = (b_rows * 7 + b_cols * 2 + b_rows // 5 + b_cols // 13) & 0x0F
    A = _pack_fp4_last_dim(A_logical)
    B = _pack_fp4_last_dim(B_logical)

    torch.cuda.synchronize()
    lib_out = profiler.func(A, B)
    torch.cuda.synchronize()

    A_ref = _fp4_e2m1fn_decode(A_logical.cpu()).T
    B_ref = _fp4_e2m1fn_decode(B_logical.cpu())[0:gemm_k, n_offset:N]
    torch.testing.assert_close(lib_out.cpu(), A_ref @ B_ref, rtol=1e-2, atol=1e-1)


def run_gemm_mls_ds_read_format_b4_pad(
    M=16,
    N=16,
    K=128,
    trans_A=False,
    trans_B=True,
    block_M=16,
    block_N=16,
    block_K=128,
    num_threads=64,
):
    program = matmul_mls_ds_read_format(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        "float4_e2m1fn",
        "float32",
        "float32",
        num_threads,
        mls_dtype=T.float4_e2m1_unpacked,
    )
    kernel = tl.compile(program, out_idx=[2])
    profiler = kernel.get_profiler()

    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    a_rows = torch.arange(A_shape[0], device="cuda", dtype=torch.uint8)[:, None]
    a_cols = torch.arange(A_shape[1], device="cuda", dtype=torch.uint8)[None, :]
    b_rows = torch.arange(B_shape[0], device="cuda", dtype=torch.uint8)[:, None]
    b_cols = torch.arange(B_shape[1], device="cuda", dtype=torch.uint8)[None, :]
    A_logical = (a_rows * 3 + a_cols * 5 + a_rows // 7 + a_cols // 11) & 0x0F
    B_logical = (b_rows * 7 + b_cols * 2 + b_rows // 5 + b_cols // 13) & 0x0F
    A = _pack_fp4_last_dim(A_logical)
    B = _pack_fp4_last_dim(B_logical)

    torch.cuda.synchronize()
    lib_out = profiler.func(A, B)
    torch.cuda.synchronize()

    A_ref = _fp4_e2m1fn_decode(A_logical.cpu())
    B_ref = _fp4_e2m1fn_decode(B_logical.cpu())
    if trans_A:
        A_ref = A_ref.T
    if trans_B:
        B_ref = B_ref.T
    ref = A_ref @ B_ref
    torch.testing.assert_close(lib_out.cpu(), ref, rtol=1e-2, atol=1e-1)


def run_gemm_mls_mix_f4f6f8(
    M=32,
    N=32,
    K=128,
    trans_A=False,
    trans_B=True,
    block_M=32,
    block_N=32,
    block_K=128,
    a_dtype="float8_e4m3fn",
    b_dtype="float4_e2m1fn",
    num_threads=64,
):
    program = matmul_mls_ds_read_format_mixed(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        trans_A,
        trans_B,
        a_dtype,
        b_dtype,
        "float32",
        "float32",
        num_threads,
    )
    kernel = _compile_with_fp8_launch(program, [2], a_dtype, b_dtype)
    source = kernel.get_kernel_source()
    arch = current_hcu_arch_string()
    assert "ds_read_format_tensor_a" in source
    assert "ds_read_format_tensor_b" in source
    assert "__builtin_hcu_mmac_f32_16x16x32_f8f6f4" in source
    assert "__builtin_hcu_mmac_f32_16x16x64_fp4" not in source
    if arch in {"gfx946", "gfx948"}:
        assert "uint8_t, 4, 8" in source
        assert "__builtin_hcu_mmac_f32_16x16x32_f8f6f4_lit_lts" in source
    else:
        assert "uint8_t, 8, 8>" in source
        assert "__builtin_hcu_mmac_f32_16x16x32_f8f6f4(" in source

    profiler = kernel.get_profiler()
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A, A_ref = _make_mixed_mls_input(A_shape, a_dtype, 3, 5)
    B, B_ref = _make_mixed_mls_input(B_shape, b_dtype, 7, 2)

    torch.cuda.synchronize()
    lib_out = profiler.func(A, B)
    torch.cuda.synchronize()

    if trans_A:
        A_ref = A_ref.T
    if trans_B:
        B_ref = B_ref.T
    ref = A_ref @ B_ref
    torch.testing.assert_close(lib_out.cpu(), ref, rtol=2e-2, atol=2e-1)


def matmul_mls_n_loop(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
):
    """GEMM that serially walks N tiles inside one CTA, exercising MN-window MLS reuse."""
    A_shape = (M, K)
    B_shape = (K, N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as by:
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_K, block_N), in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            for n in T.serial(T.ceildiv(N, block_N)):
                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                    T.matrix_load(A[by * block_M, k * block_K], A_shared)
                    T.matrix_load(B[k * block_K, n * block_N], B_shared)
                    T.ptx_wait_group(0)
                    T.sync_warp()
                    T.gemm(A_shared, B_shared, C_local, False, False, k_pack=k_pack)
                T.copy(C_local, C[by * block_M, n * block_N])

    return main


def run_gemm_mls_n_loop(
    M,
    N,
    K,
    in_dtype,
    out_dtype,
    dtypeAccum,
    block_M,
    block_N,
    block_K,
    num_threads=128,
    k_pack=1,
    verify_source=None,
):
    program = matmul_mls_n_loop(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        in_dtype,
        out_dtype,
        dtypeAccum,
        num_threads,
        k_pack=k_pack,
    )
    kernel = _compile_with_fp8_launch(program, [2], in_dtype)
    if verify_source is not None:
        verify_source(kernel.get_kernel_source())
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        A = A.cpu()
        B = B.cpu()
        return (A @ B).to(torch.__getattribute__(out_dtype))

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "M, K, block_M, block_K, num_threads",
    [
        pytest.param(16, 64, 16, 64, 128, id="16x32_B1_W2K_b16"),
        pytest.param(16, 64, 16, 64, 64, id="16x64_B1_W1_b16"),
        pytest.param(64, 64, 64, 64, 128, id="16x64_B1_W4M_b16"),
        pytest.param(16, 128, 16, 128, 64, id="16x64_B1_W1_4KB_b16"),
        pytest.param(16, 128, 16, 128, 128, id="16x64_B1_W2_4KB_b16"),
        pytest.param(32, 128, 32, 128, 128, id="16x64_B1_W2_8KB_b16"),
        pytest.param(32, 128, 32, 128, 256, id="16x64_B1_W4_8KB_b16"),
        pytest.param(32, 32, 32, 32, 64, id="32x32"),
    ],
)
def test_mls_ds_read_format_copy_to_global(M, K, block_M, block_K, num_threads):
    """matrix_load -> ds_read_format -> copy(fragment to global). No gemm."""
    run_mls_ds_read_format_copy_to_global(
        M=M,
        K=K,
        block_M=block_M,
        block_K=block_K,
        in_dtype="float16",
        out_dtype="float16",
        num_threads=num_threads,
    )


@pytest.mark.skipif(
    not target_supports_mls_b32(),
    reason="b32 MLS matrix_load + ds_read_format is only supported on gfx92a/gfx946",
)
def test_mls_ds_read_format_b32_copy_to_global():
    """b32 matrix_load -> ds_read_format -> copy(fragment to global). No gemm."""
    run_mls_ds_read_format_copy_to_global(
        M=16,
        K=16,
        block_M=16,
        block_K=16,
        in_dtype="float32",
        out_dtype="float32",
        num_threads=64,
    )


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="packed b4 ds_read_format copy-to-global no-pad test is only supported on gfx946",
)
@pytest.mark.parametrize(
    "M, K, block_M, block_K, num_threads",
    [
        pytest.param(32, 128, 32, 128, 64, id="b4_format_32x128_t64"),
        pytest.param(32, 128, 32, 128, 128, id="b4_format_32x128_t128"),
        pytest.param(64, 256, 32, 128, 128, id="b4_format_64x256_mktiles_t128"),
        pytest.param(32, 256, 32, 256, 64, id="b4_format_32x256_trans_t64"),
        pytest.param(64, 256, 64, 256, 128, id="b4_format_64x256_trans_slot_boundary"),
        pytest.param(64, 512, 64, 512, 128, id="b4_format_64x512_trans_multi_k"),
    ],
)
def test_mls_ds_read_format_b4_copy_to_global(M, K, block_M, block_K, num_threads):
    """b4 matrix_load -> ds_read_format -> copy(fragment to global). No gemm."""
    run_mls_ds_read_format_b4_copy_to_global(
        M=M,
        K=K,
        block_M=block_M,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.skipif(
    not target_supports_mls_b4(),
    reason="packed FP4 matrix_load source is only supported on gfx92a/gfx946",
)
@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(32, 32, 128, False, True, 32, 32, 128, 64, id="at_bn_m32_n32_k128_t64"),
        pytest.param(32, 32, 256, False, True, 32, 32, 256, 64, id="at_bn_m32_n32_k256_t64"),
        pytest.param(32, 32, 256, False, True, 32, 32, 256, 128, id="at_bn_m32_n32_k256_t128"),
        pytest.param(64, 32, 256, False, True, 32, 32, 256, 64, id="at_bn_m64_n32_k256_t64"),
        pytest.param(128, 128, 64, True, False, 128, 128, 64, 64, id="an_bt_m128_n128_k64_t64"),
        pytest.param(128, 128, 64, True, False, 128, 128, 64, 128, id="an_bt_m128_n128_k64_t128"),
        pytest.param(256, 128, 64, True, False, 256, 128, 64, 64, id="an_bt_m256_n128_k64_t64"),
        pytest.param(256, 128, 128, True, False, 256, 128, 128, 128, id="an_bt_256x16_single_mn_multi_k"),
        pytest.param(512, 128, 64, True, False, 512, 128, 64, 128, id="an_bt_256x16_slot_fallback"),
        pytest.param(384, 128, 128, True, False, 384, 128, 128, 128, id="an_bt_256x16_multi_k"),
        pytest.param(256, 256, 128, True, False, 128, 128, 64, 128, id="an_bt_m256_n256_k128_t128"),
        pytest.param(16, 32, 256, False, True, 16, 32, 256, 64, id="at_bn_a_16x256_single"),
        pytest.param(32, 64, 256, False, True, 32, 64, 256, 128, id="at_bn_16x256_slot_fallback"),
        pytest.param(32, 64, 512, False, True, 32, 64, 512, 128, id="at_bn_16x256_multi_k"),
        pytest.param(16, 32, 768, False, True, 16, 32, 768, 64, id="at_bn_16x256_k3"),
    ],
)
def test_gemm_mls_b4_nopad(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """FP4-source GEMM; gfx92a explicitly expands the matrix_load destination to b8."""
    run_gemm_mls_ds_read_format_b4(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.skipif(
    not target_supports_mls_b4(),
    reason="packed FP4 matrix_load source is only supported on gfx92a/gfx946",
)
def test_gemm_mls_b4_shared_k32_auto_expand():
    """Packed FP4 LDS is expanded by the implicit ds_read when native K64 cannot fit."""
    run_gemm_mls_ds_read_format_b4(
        M=128,
        N=128,
        K=32,
        trans_A=True,
        trans_B=False,
        block_M=128,
        block_N=128,
        block_K=32,
        num_threads=64,
        direct_shared=True,
    )


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="partial 4K-slot K groups are specific to gfx946 matrix_load",
)
def test_gemm_mls_b4_nontrans_partial_k_slot_group():
    run_gemm_mls_b4_partial_k_slot_group()


@pytest.mark.skipif(
    not target_supports_mls_fp4_pad(),
    reason="fp4 b8-LDS MLS/MMAC path is only supported on gfx92a/gfx946",
)
@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(16, 16, 128, False, True, 16, 16, 128, 64, id="at_bn_m16_n16_k128_t64"),
        pytest.param(16, 16, 128, False, True, 16, 16, 128, 128, id="at_bn_m16_n16_k128_t128"),
        pytest.param(56, 64, 32, True, False, 64, 64, 32, 64, id="an_bt_m56_n64_k32_t64"),
        pytest.param(64, 64, 64, True, False, 64, 64, 64, 64, id="an_bt_m64_n64_k64_t64"),
    ],
)
def test_gemm_mls_b4_pad(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads):
    """fp4 fallback path: matrix_load pads b4 to b8 LDS, ds_read outputs b8, MMAC uses f8f6f4."""
    run_gemm_mls_ds_read_format_b4_pad(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_threads=num_threads,
    )


@pytest.mark.skipif(
    not (target_supports_fp8_mmac() and target_supports_mls_fp4_pad()),
    reason="mixed f8/fp4 MLS f8f6f4 path requires fp8 MMAC and fp4 MLS support",
)
@pytest.mark.parametrize(
    "a_dtype, b_dtype",
    [
        pytest.param("float8_e4m3fn", "float4_e2m1fn", id="fp8_fp4"),
        pytest.param("float4_e2m1fn", "float8_e4m3fn", id="fp4_fp8"),
    ],
)
@pytest.mark.parametrize(
    "M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads",
    [
        pytest.param(32, 32, 128, False, True, 32, 32, 128, 64, id="at_bn_m32_n32_k128_t64"),
        pytest.param(64, 64, 256, False, True, 32, 32, 128, 64, id="at_bn_m64_n64_k256_t64"),
        pytest.param(128, 128, 64, True, False, 128, 128, 64, 64, id="an_bt_m128_n128_k64_t64"),
        pytest.param(256, 256, 128, True, False, 128, 128, 64, 128, id="an_bt_m256_n256_k128_t128"),
    ],
)
def test_gemm_mls_mix_f4f6f8(M, N, K, trans_A, trans_B, block_M, block_N, block_K, num_threads, a_dtype, b_dtype):
    """Mixed f8/fp4 MLS GEMM: fp4 operand is read as b8 for f8f6f4 MMAC."""
    run_gemm_mls_mix_f4f6f8(
        M=M,
        N=N,
        K=K,
        trans_A=trans_A,
        trans_B=trans_B,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        num_threads=num_threads,
    )


def _assert_mls_boundary_filter_live(source: str) -> None:
    has_k_filter = "async_mls_load_asm<half_t, true" in source
    has_mn_filter = (
        "update_mn_base<true" in source
        or "async_mls_load_asm<half_t, false, true" in source
        or "async_mls_load_asm<half_t, true, true" in source
    )
    assert has_k_filter or has_mn_filter, source


def _assert_mls_reverse_k_rebase(source: str) -> None:
    assert "update_k_base" in source
    _assert_mls_boundary_filter_live(source)


def _assert_mls_k_outer_update_mn(source: str) -> None:
    assert "update_mn_base" in source
    _assert_mls_boundary_filter_live(source)


def test_gemm_mls_n_loop_resource_hoist():
    """N-outer / K-inner GEMM with a partial tail; MLS reuses the MN window."""
    run_gemm_mls_n_loop(
        M=96,
        N=96,
        K=184,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=64,
        block_N=64,
        block_K=64,
        num_threads=128,
        verify_source=_assert_mls_boundary_filter_live,
    )


def test_gemm_mls_n_loop_resource_hoist_fixed_k():
    """N-outer GEMM with a single K tile; only the MN window updates in the loop."""
    run_gemm_mls_n_loop(
        M=96,
        N=96,
        K=64,
        in_dtype="float16",
        out_dtype="float32",
        dtypeAccum="float32",
        block_M=64,
        block_N=64,
        block_K=64,
        num_threads=128,
        verify_source=_assert_mls_boundary_filter_live,
    )


def matmul_mls_reverse_k(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
):
    """GEMM that walks K tiles high-to-low so hoist cannot use forward_delta."""
    num_k = T.ceildiv(K, block_K)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), in_dtype),
        B: T.Tensor((K, N), in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_K, block_N), in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            # The gfx946 performance model mishandles the negative immediate
            # in the rolled loop's s_cmpk_eq_i32 termination check. Keep this
            # regression unrolled until the model fixes sign extension.
            for k in T.unroll(num_k):
                k_tile = (num_k - 1 - k) * block_K
                T.matrix_load(A[by * block_M, k_tile], A_shared)
                T.matrix_load(B[k_tile, bx * block_N], B_shared)
                T.ptx_wait_group(0)
                T.sync_warp()
                T.gemm(A_shared, B_shared, C_local, False, False, k_pack=k_pack)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_mls_k_outer_n_inner(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
):
    """GEMM that walks N tiles inside a stable K tile."""
    n_tiles = T.ceildiv(N, block_N)
    k_tiles = T.ceildiv(K, block_K)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), in_dtype),
        B: T.Tensor((K, N), in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as by:
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_K, block_N), in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            for k in T.serial(k_tiles):
                T.matrix_load(A[by * block_M, k * block_K], A_shared)
                for n in T.serial(n_tiles):
                    if k == 0:
                        T.clear(C_local)
                    else:
                        T.copy(C[by * block_M, n * block_N], C_local)
                    T.matrix_load(B[k * block_K, n * block_N], B_shared)
                    T.ptx_wait_group(0)
                    T.sync_warp()
                    T.gemm(A_shared, B_shared, C_local, False, False, k_pack=k_pack)
                    T.copy(C_local, C[by * block_M, n * block_N])

    return main


def _run_gemm_mls_program(program, verify_source=None):
    kernel = tl.compile(program, out_idx=[2])
    if verify_source is not None:
        verify_source(kernel.get_kernel_source())
    profiler = kernel.get_profiler()

    def ref_program(A, B):
        return (A.cpu() @ B.cpu()).to(torch.float32)

    _assert_allclose_on_cpu(profiler, ref_program, atol=1e-2, rtol=1e-2)


def test_gemm_mls_reverse_k_absolute_rebase():
    """Non-monotonic K uses update_k_base."""
    _run_gemm_mls_program(
        matmul_mls_reverse_k(
            M=96,
            N=96,
            K=184,
            block_M=64,
            block_N=64,
            block_K=64,
            in_dtype="float16",
            out_dtype="float32",
            accum_dtype="float32",
            threads=128,
        ),
        verify_source=_assert_mls_reverse_k_rebase,
    )


def matmul_mls_k_prefetch_then_loop(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    k_pack=1,
):
    """Prefetch K=0 then Serial(k); hoist must still treat K as the inner axis."""
    num_k = T.ceildiv(K, block_K)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), in_dtype),
        B: T.Tensor((K, N), in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_K, block_N), in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            T.matrix_load(A[by * block_M, 0], A_shared)
            T.matrix_load(B[0, bx * block_N], B_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.gemm(A_shared, B_shared, C_local, False, False, k_pack=k_pack)
            for k in T.serial(num_k - 1):
                T.matrix_load(A[by * block_M, (k + 1) * block_K], A_shared)
                T.matrix_load(B[(k + 1) * block_K, bx * block_N], B_shared)
                T.ptx_wait_group(0)
                T.sync_warp()
                T.gemm(A_shared, B_shared, C_local, False, False, k_pack=k_pack)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _assert_mls_k_inner_despite_prefetch(source: str) -> None:
    # Prefetch K=0 must not flip the inner axis to MN.
    assert "update_k_base" in source, source
    assert "mls_resource_axis::k" not in source, source


def test_gemm_mls_k_prefetch_then_loop_k_inner():
    _run_gemm_mls_program(
        matmul_mls_k_prefetch_then_loop(
            M=96,
            N=96,
            K=184,
            block_M=64,
            block_N=64,
            block_K=64,
            in_dtype="float16",
            out_dtype="float32",
            accum_dtype="float32",
            threads=128,
        ),
        verify_source=_assert_mls_k_inner_despite_prefetch,
    )


def test_gemm_mls_k_outer_n_inner_update_mn():
    """K-outer / N-inner B loads use update_mn_base."""
    _run_gemm_mls_program(
        matmul_mls_k_outer_n_inner(
            M=96,
            N=96,
            K=184,
            block_M=64,
            block_N=64,
            block_K=64,
            in_dtype="float16",
            out_dtype="float32",
            accum_dtype="float32",
            threads=128,
        ),
        verify_source=_assert_mls_k_outer_update_mn,
    )


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="matrix_store VGPR path is supported only on gfx946",
)
@pytest.mark.parametrize(
    "m, n, k, block_m, block_n, block_k, threads",
    [
        pytest.param(64, 64, 32, 64, 64, 32, 256, id="large_single_block"),
        pytest.param(128, 128, 32, 64, 64, 32, 256, id="large_multi_block"),
    ],
)
def test_gemm_mls_ds_read_matrix_store_b32(m, n, k, block_m, block_n, block_k, threads):
    """matrix_load_b16 -> ds_read_b16 -> MMAC f32 -> matrix_store_b32."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), "float16"),
        B: T.Tensor((n, k), "float16"),
        C: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_m, block_k), "float16")
            B_shared = T.alloc_shared((block_n, block_k), "float16")
            A_fragment = T.alloc_fragment((block_m, block_k), "float16")
            B_fragment = T.alloc_fragment((block_n, block_k), "float16")
            C_local = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(k, block_k), num_stages=0):
                T.matrix_load(A[by * block_m, ko * block_k], A_shared)
                T.matrix_load(B[bx * block_n, ko * block_k], B_shared)
                T.ptx_wait_group(0)
                T.ds_read_format(A_shared, A_fragment)
                T.ds_read_format(B_shared, B_fragment)
                T.gemm(
                    A_fragment,
                    B_fragment,
                    C_local,
                    False,
                    True,
                    annotations={"tl.hcu_mmac_lit": 0, "trans_c": 1},
                )
            T.matrix_store(C_local, C[by * block_m, bx * block_n])

    rt_mod = tl.compile(kernel, target="auto")
    torch.manual_seed(0)
    a = torch.randn((m, k), dtype=torch.float16)
    b = torch.randn((n, k), dtype=torch.float16)
    output = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    rt_mod(a.cuda(), b.cuda(), output)
    actual = output.cpu()
    expected = a.float() @ b.float().T
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype, k, load_n, start_n",
    [
        pytest.param("float16", 192, 32, 0, id="b16_k3"),
        pytest.param("float8_e4m3fn", 128, 80, 48, id="b8_cross_group"),
    ],
)
def test_gemm_mls_ds_read_alt2_b_subview(dtype, k, load_n, start_n):
    """Select an MLS writer compatible with the entire Alt2 read window."""

    @T.prim_func
    def main(A: T.Tensor((32, k), dtype), B: T.Tensor((load_n, k), dtype), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, k), dtype)
            b_shared = T.alloc_shared((load_n, k), dtype)
            a = T.alloc_fragment((32, k), dtype)
            b = T.alloc_fragment((32, k), dtype)
            c = T.alloc_fragment((32, 32), "float32")
            T.clear(c)
            T.matrix_load(A, a_shared)
            T.matrix_load(B, b_shared)
            T.ptx_wait_group(0)
            T.ds_read_format(a_shared, a)
            T.ds_read_format(b_shared[start_n : start_n + 32, :], b, alt=2)
            T.gemm(a, b, c, False, True, annotations={"tl.hcu_mmac_lit": 0})
            T.copy(c, C)

    kernel = _compile_with_fp8_launch(main, [2], dtype)

    def ref_program(a, b):
        return a.cpu().float() @ b.cpu()[start_n : start_n + 32].float().T

    _assert_allclose_on_cpu(kernel.get_profiler(), ref_program)


def test_mls_reject_mixed_alt_readers():
    @T.prim_func
    def main(A: T.Tensor((32, 64), "float16"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 64), "float16")
            a = T.alloc_fragment((32, 64), "float16")
            b = T.alloc_fragment((32, 64), "float16")
            c = T.alloc_fragment((32, 32), "float32")
            T.clear(c)
            T.matrix_load(A, shared)
            T.ptx_wait_group(0)
            T.ds_read_format(shared, a)
            T.ds_read_format(shared, b, alt=2)
            T.gemm(a, b, c, False, True, annotations={"tl.hcu_mmac_lit": 0})
            T.copy(c, C)

    with pytest.raises(tvm.error.InternalError, match="cannot mix Alt1 and Alt2 readers"):
        tl.lower(main, target="auto", enable_device_compile=False)


def test_gemm_an_bt_linear_ds_read_b_subview():
    """Read the second half of a compact B LDS tile with its full row stride."""
    block_m, block_n, block_k, read_n, threads = 64, 128, 32, 64, 128

    @T.prim_func
    def kernel(
        A: T.Tensor((block_k, block_m), "float16"),
        B: T.Tensor((block_k, block_n), "float16"),
        C: T.Tensor((block_m, read_n), "float32"),
    ):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((block_k, block_m), "float16")
            B_shared = T.alloc_shared((block_k, block_n), "float16")
            A_fragment = T.alloc_fragment((block_k, block_m), "float16")
            B_fragment = T.alloc_fragment((block_k, read_n), "float16")
            C_local = T.alloc_fragment((block_m, read_n), "float32")
            T.clear(C_local)
            T.matrix_load(A, A_shared)
            for k, n in T.Parallel(block_k, block_n):
                B_shared[k, n] = B[k, n]
            T.ptx_wait_group(0)
            T.sync_threads()
            T.ds_read_format(A_shared, A_fragment)
            T.copy(B_shared[:, block_n - read_n : block_n], B_fragment)
            T.gemm(A_fragment, B_fragment, C_local, True, False)
            T.copy(C_local, C)

    rt_mod = tl.compile(kernel, target="auto")
    source = rt_mod.get_kernel_source()
    assert "ds_read_format_tensor_b_linear<tl::sequence<64, 32>" in source

    torch.manual_seed(0)
    a = torch.randn((block_k, block_m), dtype=torch.float16)
    b = torch.randn((block_k, block_n), dtype=torch.float16)
    output = torch.empty((block_m, read_n), device="cuda", dtype=torch.float32)
    rt_mod(a.cuda(), b.cuda(), output)
    actual = output.cpu()
    expected = a.float().T @ b[:, block_n - read_n :].float()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="matrix_store VGPR path is supported only on gfx946",
)
@pytest.mark.parametrize(
    "out_m, out_n, mn_boundary, k_boundary",
    [
        pytest.param(53, 64, True, False, id="mn_tail"),
        pytest.param(64, 47, False, True, id="k_tail"),
        pytest.param(53, 47, True, True, id="mn_k_tail"),
    ],
)
def test_gemm_mls_ds_read_matrix_store_b32_boundary(
    out_m,
    out_n,
    mn_boundary,
    k_boundary,
):
    """Store a full MMAC fragment into an M/N-tail global tensor."""
    block_m, block_n, block_k, threads = 64, 64, 32, 256

    @T.prim_func
    def kernel(
        A: T.Tensor((block_m, block_k), "float16"),
        B: T.Tensor((block_n, block_k), "float16"),
        C: T.Tensor((out_m, out_n), "float32"),
    ):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((block_m, block_k), "float16")
            B_shared = T.alloc_shared((block_n, block_k), "float16")
            A_fragment = T.alloc_fragment((block_m, block_k), "float16")
            B_fragment = T.alloc_fragment((block_n, block_k), "float16")
            C_local = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(C_local)
            T.matrix_load(A, A_shared)
            T.matrix_load(B, B_shared)
            T.ptx_wait_group(0)
            T.ds_read_format(A_shared, A_fragment)
            T.ds_read_format(B_shared, B_fragment)
            T.gemm(
                A_fragment,
                B_fragment,
                C_local,
                False,
                True,
                annotations={"tl.hcu_mmac_lit": 0, "trans_c": 1},
            )
            T.matrix_store(
                C_local,
                C,
                boundary=(mn_boundary, k_boundary),
            )

    rt_mod = tl.compile(kernel, target="auto")
    torch.manual_seed(0)
    a = torch.randn((block_m, block_k), dtype=torch.float16)
    b = torch.randn((block_n, block_k), dtype=torch.float16)
    output = torch.full((out_m, out_n), float("nan"), device="cuda", dtype=torch.float32)
    rt_mod(a.cuda(), b.cuda(), output)
    actual = output.cpu()
    expected = (a.float() @ b.float().T)[:out_m, :out_n]
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="matrix_store VGPR path is supported only on gfx946",
)
@pytest.mark.parametrize(
    "dtype,torch_dtype,block_m,block_n,k,threads,num_n_tiles",
    [
        pytest.param("float16", torch.float16, 32, 32, 32, 64, 1, id="f16_single_atom"),
        pytest.param("bfloat16", torch.bfloat16, 32, 32, 32, 64, 1, id="bf16_single_atom"),
        pytest.param("float16", torch.float16, 32, 32, 64, 64, 1, id="f16_two_k_tiles"),
        pytest.param("float16", torch.float16, 64, 64, 64, 256, 1, id="f16_multi_warp"),
        pytest.param("float16", torch.float16, 64, 64, 64, 256, 2, id="f16_two_output_tiles"),
    ],
)
def test_gemm_mls_ds_read_alt2_matrix_store_b16(
    dtype,
    torch_dtype,
    block_m,
    block_n,
    k,
    threads,
    num_n_tiles,
):
    """MLS b16 -> ds_read Alt2 -> MMAC f32 -> FP16/BF16 -> B16 store."""
    block_k = 32
    n = block_n * num_n_tiles

    @T.prim_func
    def kernel(
        A: T.Tensor((block_m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor((block_m, n), dtype),
    ):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((block_m, block_k), dtype)
            B_shared = T.alloc_shared((block_n, block_k), dtype)
            A_fragment = T.alloc_fragment((block_m, block_k), dtype)
            B_fragment = T.alloc_fragment((block_n, block_k), dtype)
            C_local = T.alloc_fragment((block_m, block_n), "float32")
            C_local_b16 = T.alloc_fragment((block_m, block_n), dtype)
            for tile_n in T.serial(num_n_tiles):
                T.clear(C_local)
                for ko in T.serial(T.ceildiv(k, block_k)):
                    T.matrix_load(A[0, ko * block_k], A_shared)
                    T.matrix_load(B[tile_n * block_n, ko * block_k], B_shared)
                    T.ptx_wait_group(0)
                    T.ds_read_format(A_shared, A_fragment)
                    T.ds_read_format(B_shared, B_fragment, alt=2)
                    T.gemm(
                        A_fragment,
                        B_fragment,
                        C_local,
                        False,
                        True,
                        annotations={"tl.hcu_mmac_lit": 0, "trans_c": 1},
                    )
                T.copy(C_local, C_local_b16)
                T.matrix_store(C_local_b16, C[0, tile_n * block_n])

    rt_mod = tl.compile(kernel, target="auto")
    torch.manual_seed(0)
    a = torch.randn((block_m, k), dtype=torch_dtype)
    b = torch.randn((n, k), dtype=torch_dtype)
    output = torch.empty((block_m, n), device="cuda", dtype=torch_dtype)
    rt_mod(a.cuda(), b.cuda(), output)
    actual = output.cpu()
    expected = (a.float() @ b.float().T).to(torch_dtype)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    current_hcu_arch_string() not in {"gfx946", "gfx948"},
    reason="matrix_store VGPR path is supported only on gfx946",
)
@pytest.mark.parametrize(
    "dtype,torch_dtype,block_m,block_n,k,threads,num_n_tiles",
    [
        pytest.param("float16", torch.float16, 32, 32, 32, 64, 1, id="f16_single_atom"),
        pytest.param("bfloat16", torch.bfloat16, 32, 32, 32, 64, 1, id="bf16_single_atom"),
        pytest.param("float16", torch.float16, 32, 32, 64, 64, 1, id="f16_two_k_tiles"),
        pytest.param("float16", torch.float16, 64, 64, 64, 256, 1, id="f16_multi_warp"),
        pytest.param("float16", torch.float16, 64, 64, 64, 256, 2, id="f16_two_output_tiles"),
    ],
)
def test_gemm_mls_n_major_b_ds_read_alt2_matrix_store_b16(
    dtype,
    torch_dtype,
    block_m,
    block_n,
    k,
    threads,
    num_n_tiles,
):
    """N-major B: MLS b16 -> ds_read Alt2 -> MMAC f32 -> packed-f16 MatrixStore."""
    block_k = 32
    n = block_n * num_n_tiles

    @T.prim_func
    def kernel(
        A: T.Tensor((block_m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((block_m, n), dtype),
    ):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((block_m, block_k), dtype)
            B_shared = T.alloc_shared((block_k, block_n), dtype)
            A_fragment = T.alloc_fragment((block_m, block_k), dtype)
            B_fragment = T.alloc_fragment((block_k, block_n), dtype)
            C_local = T.alloc_fragment((block_m, block_n), "float32")
            C_local_b16 = T.alloc_fragment((block_m, block_n), dtype)
            for tile_n in T.serial(num_n_tiles):
                T.clear(C_local)
                for ko in T.serial(T.ceildiv(k, block_k)):
                    T.matrix_load(A[0, ko * block_k], A_shared)
                    T.matrix_load(B[ko * block_k, tile_n * block_n], B_shared)
                    T.ptx_wait_group(0)
                    T.ds_read_format(A_shared, A_fragment)
                    T.ds_read_format(B_shared, B_fragment, alt=2)
                    T.gemm(
                        A_fragment,
                        B_fragment,
                        C_local,
                        False,
                        False,
                        annotations={"tl.hcu_mmac_lit": 0, "trans_c": 1},
                    )
                T.copy(C_local, C_local_b16)
                T.matrix_store(C_local_b16, C[0, tile_n * block_n])

    rt_mod = tl.compile(kernel, target="auto")
    torch.manual_seed(0)
    a = torch.randn((block_m, k), dtype=torch_dtype)
    b = torch.randn((k, n), dtype=torch_dtype)
    output = torch.empty((block_m, n), device="cuda", dtype=torch_dtype)
    rt_mod(a.cuda(), b.cuda(), output)
    actual = output.cpu()
    expected = (a.float() @ b.float()).to(torch_dtype)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "symbol,arg_count,let_positions,call_marker",
    [
        ("resource_init<TestResource>", 4, (1, 2, 3), "resource_t resource("),
        ("resource_init<TestResource>", 5, (1, 2, 3, 4), "resource_t resource("),
        ("set_window_origin", 2, (0, 1), ".set_window_origin("),
        ("update_k_base<true>", 1, (0,), ".template update_k_base<"),
        ("update_mn_base<true>", 1, (0,), ".template update_mn_base<"),
        ("move_k_base<true, true>", 2, (0, 1), ".template move_k_base<"),
        ("move_mn_base<true, true>", 2, (0, 1), ".template move_mn_base<"),
        ("async_load<half_t, true, true>", 2, (1,), ".template async_mls_load_asm<"),
        ("async_load<half_t, true, true>", 3, (1, 2), ".template async_mls_load_asm<"),
    ],
)
def test_mls_codegen_let_arguments(symbol, arg_count, let_positions, call_marker):
    """Let declarations must precede the MLS call, never split its arguments."""
    tir = tvm.tirx
    value = tir.Var("value", "int32")
    args = [tir.IntImm("int32", 0) for _ in range(arg_count)]
    for position in let_positions:
        outer = tir.Var(f"outer_{position}", "int32")
        inner = tir.Var(f"inner_{position}", "int32")
        args[position] = tir.Let(outer, value + position, tir.Let(inner, outer + 1, inner * 64))
    call = tir.call_extern("handle", f"tl::mls::{symbol}", "resource", *args)
    func = tir.PrimFunc([value], tir.Evaluate(call)).with_attr({"global_symbol": "test_mls_let", "calling_conv": 2})
    build = tvm.get_global_func("target.build.tilelang_hcu_without_compile")
    source = build(tvm.IRModule({"main": func}), tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})).inspect_source()
    call_start = source.index(call_marker)
    call_end = source.index(";", call_start)
    for position in let_positions:
        for name in (f"outer_{position}", f"inner_{position}"):
            declaration = re.search(rf"\bint\s+{name}\s*=", source)
            assert declaration is not None, source
            assert declaration.start() < call_start, source
        assert f"inner_{position}" in source[call_start:call_end], source


@pytest.mark.skipif(current_hcu_arch_string() != "gfx946", reason="gfx946 B16 store")
@pytest.mark.parametrize("dtype,torch_dtype", [("float16", torch.float16), ("bfloat16", torch.bfloat16)])
def test_matrix_store_b16_standalone_odd_filter(dtype, torch_dtype):
    @T.prim_func
    def kernel(C: T.Tensor((33, 35), dtype)):
        with T.Kernel(2, 2, threads=64) as (bx, by):
            local = T.alloc_fragment((32, 32), dtype)
            for i, j in T.Parallel(32, 32):
                local[i, j] = T.cast((by * 32 + i) % 7 + (bx * 32 + j) % 5, dtype)
            T.matrix_store(local, C[by * 32, bx * 32])

    module = tl.compile(kernel, out_idx=[0], execution_backend="cython")
    expected = ((torch.arange(33)[:, None] % 7) + (torch.arange(35)[None, :] % 5)).to(torch_dtype)
    torch.testing.assert_close(module().cpu(), expected, atol=0, rtol=0)


@pytest.mark.skipif(current_hcu_arch_string() != "gfx946", reason="gfx946 B8 store")
@pytest.mark.parametrize("dtype,torch_dtype,bias", [("int8", torch.int8, 128), ("uint8", torch.uint8, 0)])
@pytest.mark.parametrize("rows,cols,tile_m,tile_n", [(64, 128, 64, 128), (35, 67, 32, 64)])
def test_matrix_store_b8_standalone(dtype, torch_dtype, bias, rows, cols, tile_m, tile_n):
    grid_x, grid_y = tl.cdiv(cols, tile_n), tl.cdiv(rows, tile_m)
    padded_rows, padded_cols = grid_y * tile_m, grid_x * tile_n

    @T.prim_func
    def kernel(A: T.Tensor((padded_rows, padded_cols), dtype), C: T.Tensor((rows, cols), dtype)):
        with T.Kernel(grid_x, grid_y, threads=64) as (bx, by):
            local = T.alloc_fragment((tile_m, tile_n), dtype)
            T.copy(A[by * tile_m, bx * tile_n], local)
            T.matrix_store(local, C[by * tile_m, bx * tile_n])

    module = tl.compile(kernel, out_idx=[], execution_backend="cython")
    guard_size = 128
    guard_value = 125
    backing = torch.full((rows * cols + guard_size,), guard_value, dtype=torch_dtype)
    device_backing = backing.cuda()
    data = ((torch.arange(padded_rows)[:, None] * 17 + torch.arange(padded_cols)[None, :] * 13) % 251 - bias).to(torch_dtype)
    module(data.cuda(), device_backing[: rows * cols].view(rows, cols))
    actual = device_backing.cpu()
    torch.testing.assert_close(actual[: rows * cols].view(rows, cols), data[:rows, :cols], atol=0, rtol=0)
    torch.testing.assert_close(actual[rows * cols :], backing[rows * cols :], atol=0, rtol=0)


@pytest.mark.skipif(current_hcu_arch_string() != "gfx946", reason="gfx946 Alt4 B8 store")
def test_matrix_store_b8_from_alt4_gemm():
    block_m, block_n, block_k = 64, 128, 64
    descriptor = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(32, 64, True, 1, 8)
    mls_annotations = {"tl.mls_lds_descriptor": descriptor}
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1}

    @T.prim_func
    def kernel(
        A: T.Tensor((block_m, block_k), "int8"),
        B: T.Tensor((block_n, block_k), "int8"),
        C: T.Tensor((block_m, block_n), "int8"),
    ):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((block_n, block_k), "int8")
            a = T.alloc_fragment((block_m, block_k), "int8")
            b = T.alloc_fragment((block_n, block_k), "int8")
            c = T.alloc_fragment((block_m, block_n), "int32")
            quantized = T.alloc_fragment((block_m, block_n), "int8")
            store = T.alloc_fragment((block_m, block_n), "int8")
            T.matrix_load(B, shared, annotations=mls_annotations)
            T.ptx_wait_group(0)
            T.copy(A, a)
            T.ds_read_format(shared, b, alt=4)
            T.gemm(a, b, c, transpose_B=True, clear_accum=True, annotations=mmac_annotations)
            for i, j in T.Parallel(block_m, block_n):
                biased = T.cast(c[i, j], "float32") * 0.125 + T.cast(j % 13 - 6, "float32")
                scaled = T.min(T.max(biased, 0.0) * 2.0, 127.0)
                quantized[i, j] = T.cast(T.call_pure_extern("float32", "nearbyintf", scaled), "int8")
            T.copy(quantized, store)
            T.matrix_store(store, C)

    # gfx946 PMD mis-simulates the byte-selected SDWA float-to-int conversion.
    # Keep the conversion in a full VGPR to exercise the store on PMD.
    module = tl.compile(
        kernel,
        out_idx=[2],
        execution_backend="cython",
        pass_configs={tl.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-mllvm=-amdgpu-sdwa-peephole=false"]},
    )
    source = module.get_kernel_source()
    assert "mls_store_tile<tl::sequence<64, 128>, tl::sequence<32, 64>, 2, 2, int8_t, 4, true" in source
    rng = torch.Generator().manual_seed(321)
    a = torch.randint(-7, 8, (block_m, block_k), dtype=torch.int8, generator=rng)
    b = torch.randint(-7, 8, (block_n, block_k), dtype=torch.int8, generator=rng)
    biased = (a.int() @ b.int().T).float() * 0.125 + (torch.arange(block_n) % 13 - 6)
    expected = (biased.relu() * 2.0).round().clamp(0, 127).to(torch.int8)
    torch.testing.assert_close(module(a.cuda(), b.cuda()).cpu(), expected, atol=0, rtol=0)


def test_matrix_store_reject_non_trans_annotation():
    def store(src, dst):
        call = T.matrix_store(src, dst)
        return tvm.tirx.Call(call.dtype, call.op, call.args, annotations={"tl.mls_trans": tvm.tirx.IntImm("int32", 0)})

    @T.prim_func
    def kernel(C: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            local = T.alloc_fragment((32, 32), "float16")
            T.clear(local)
            T.evaluate(store(local, C))

    with pytest.raises(Exception, match="matrix_store only supports trans=True"):
        tl.compile(kernel, target={"kind": "hcu", "mcpu": "gfx946"}, execution_backend="cython")


@pytest.mark.parametrize("lit,b_interleave", [(False, 1), (True, 1), (False, 2)])
def test_matrix_store_reject_mmac_lts_fragment(lit, b_interleave):
    from tilelang.hcu.intrinsics.hcu_mmac_layout import make_gemm_fragment_hcu

    layout = make_gemm_fragment_hcu(32, 32, 1, 1, 1, 16, 16, lit=lit, lts=True, b_interleave=b_interleave)

    @T.prim_func
    def kernel(C: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            local = T.alloc_fragment((32, 32), "float16")
            T.annotate_layout({local: layout})
            T.clear(local)
            T.matrix_store(local, C)

    with pytest.raises(Exception, match="matrix_store source layout does not match"):
        tl.compile(kernel, target={"kind": "hcu", "mcpu": "gfx946"}, execution_backend="cython")


@pytest.mark.skipif(current_hcu_arch_string() != "gfx946", reason="gfx946 store validation")
def test_matrix_store_reject_packed_b16_to_b32():
    @T.prim_func
    def kernel(C: T.Tensor((32, 16), "uint32")):
        with T.Kernel(1, threads=64):
            local = T.alloc_fragment((32, 32), "float16")
            T.clear(local)
            T.matrix_store(local, C)

    with pytest.raises(Exception, match="matrix_store requires matching src/dst dtype"):
        tl.compile(kernel, execution_backend="cython")


# MLS hoisting regressions: constant origins and WDRA forward-delta paths.
MLS_LOAD = (
    "tl::mls::mls_load_tile<tl::sequence<256, 64>, tl::sequence<16, 64>, 4, 1, half_t, 1, true, tl::hcu_target_enum::gfx946, 16, 0, -1>"
)


def _hoist(func):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    # Exercise the absolute rebase path independently of forward-delta policy.
    with tvm.transform.PassContext(config={"tl.enable_hcu_wdra": False}):
        return HoistMlsResource()(mod)["main"].script()


def test_moving_mn_preserves_distinct_constant_k_origins():
    @T.prim_func
    def before(A: T.Tensor((1024, 128), "float16"), S: T.Tensor((256, 64), "float16")):
        for block_iter in T.serial(4):
            T.call_extern("handle", MLS_LOAD, A.data, 128, 1024, 128, block_iter * 256, 0, S.data)
            T.call_extern("handle", MLS_LOAD, A.data, 128, 1024, 128, block_iter * 256, 64, S.data)

    script = _hoist(before)
    assert script.count('"tl::mls::set_window_origin"') == 2
    assert '"tl::mls::update_mn_base<' not in script
    assert script.index('"tl::mls::set_window_origin"') > script.index("for block_iter")
    assert "block_iter * 256, 64" in script


@pytest.mark.parametrize("mn_tiles", [2, 3, 4])
def test_k_outer_unrolled_mn_keeps_each_origin(mn_tiles):
    @T.prim_func
    def before(A: T.Tensor((mn_tiles * 256, 512), "float16"), S: T.Tensor((256, 64), "float16")):
        for k_iter in T.serial(8):
            for mn_iter in T.unroll(mn_tiles):
                T.call_extern("handle", MLS_LOAD, A.data, 512, mn_tiles * 256, 512, mn_iter * 256, k_iter * 64, S.data)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.UnrollLoop()(mod)
    mod = tvm.tirx.transform.Simplify()(mod)
    script = _hoist(mod["main"])
    assert "for mn_iter" not in script
    assert script.count('"tl::mls::resource_init<') == mn_tiles
    assert script.count('"tl::mls::set_window_origin"') == mn_tiles
    assert script.count('"tl::mls::update_k_base<') == mn_tiles
    assert '"tl::mls::update_mn_base<' not in script


@pytest.mark.parametrize("pairs", [2, 3, 4])
def test_shared_mn_keeps_k_only_rebase(pairs):
    k = pairs * 128

    @T.prim_func
    def before(A: T.Tensor((1024, k), "float16"), S: T.Tensor((256, 64), "float16")):
        for block_iter in T.serial(4):
            for k_pair in T.serial(pairs):
                T.call_extern("handle", MLS_LOAD, A.data, k, 1024, k, block_iter * 256, k_pair * 128, S.data)
                T.call_extern("handle", MLS_LOAD, A.data, k, 1024, k, block_iter * 256, k_pair * 128 + 64, S.data)

    script = _hoist(before)
    assert script.count('"tl::mls::set_window_origin"') == 1
    assert script.count('"tl::mls::update_k_base<') == 2
    assert script.index('"tl::mls::set_window_origin"') < script.index("for k_pair")


def test_shared_constant_k_keeps_mn_only_rebase():
    @T.prim_func
    def before(A: T.Tensor((1024, 128), "float16"), S: T.Tensor((256, 64), "float16")):
        for block_iter in T.serial(4):
            T.call_extern("handle", MLS_LOAD, A.data, 128, 1024, 128, block_iter * 256, 64, S.data)

    script = _hoist(before)
    assert script.count('"tl::mls::set_window_origin"') == 1
    assert '"tl::mls::update_mn_base<' in script


def _forward_ir(func, unroll=False):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    if unroll:
        mod = tvm.tirx.transform.UnrollLoop()(mod)
        mod = tvm.tirx.transform.Simplify()(mod)
    with tvm.transform.PassContext(config={"tl.enable_hcu_wdra": True}):
        return HoistMlsResource()(mod)["main"].script()


@pytest.mark.parametrize("pairs", [2, 3, 4, 7])
@pytest.mark.parametrize("origin", [0, 64])
def test_forward_k_pingpong_two_sources(pairs, origin):
    extent = pairs * 128 + origin

    @T.prim_func
    def before(
        A: T.Tensor((1024, extent), "float16"),
        B: T.Tensor((1024, extent), "float16"),
        P: T.Tensor((256, 64), "float16"),
        Q: T.Tensor((256, 64), "float16"),
    ):
        for mn in T.serial(4):
            for k in T.serial(pairs):
                T.call_extern("handle", MLS_LOAD, A.data, extent, 1024, extent, mn * 256, origin + k * 128, P.data)
                T.call_extern("handle", MLS_LOAD, B.data, extent, 1024, extent, mn * 256, origin + k * 128, P.data)
                T.call_extern("handle", MLS_LOAD, A.data, extent, 1024, extent, mn * 256, origin + k * 128 + 64, Q.data)
                T.call_extern("handle", MLS_LOAD, B.data, extent, 1024, extent, mn * 256, origin + k * 128 + 64, Q.data)

    script = _forward_ir(before)
    assert script.count('"tl::mls::resource_init<') == 2
    assert script.count('"tl::mls::move_k_base<') == 4
    assert '"tl::mls::update_k_base<' not in script
    assert script.count('"tl::mls::set_window_origin"') == 2


@pytest.mark.parametrize("tiles", [2, 3, 5])
@pytest.mark.parametrize("unroll", [False, True])
def test_forward_mn_or_unrolled_separate_resources(tiles, unroll):
    @T.prim_func
    def before(A: T.Tensor((tiles * 256, 512), "float16"), P: T.Tensor((256, 64), "float16")):
        for k in T.serial(8):
            for mn in T.unroll(tiles) if unroll else T.serial(tiles):
                T.call_extern("handle", MLS_LOAD, A.data, 512, tiles * 256, 512, mn * 256, k * 64, P.data)

    script = _forward_ir(before, unroll=unroll)
    if unroll:
        assert script.count('"tl::mls::resource_init<') == tiles
        assert script.count('"tl::mls::move_k_base<') == tiles
    else:
        assert script.count('"tl::mls::resource_init<') == 1
        assert script.count('"tl::mls::move_mn_base<') == 1


@pytest.mark.parametrize("pairs", [1, 2, 3, 4])
def test_fully_unrolled_k_uses_complete_windows(pairs):
    extent = pairs * 128

    @T.prim_func
    def before(A: T.Tensor((1024, extent), "float16"), P: T.Tensor((256, 64), "float16")):
        for mn in T.serial(4):
            for k in T.unroll(pairs * 2):
                T.call_extern("handle", MLS_LOAD, A.data, extent, 1024, extent, mn * 256, k * 64, P.data)

    script = _forward_ir(before, unroll=True)
    assert '"tl::mls::move_k_base<' not in script
    assert '"tl::mls::move_mn_base<' not in script, script
    assert script.count('"tl::mls::set_window_origin"') == pairs * 2


def _check_exact(actual, expected, label):
    actual = actual.cpu().float()
    diff = (actual - expected).abs()
    bad = (diff != 0) | ~torch.isfinite(actual)
    print(f"{label} max_abs={diff.max().item()} atol=0 rtol=0 mismatches={bad.sum().item()}/{bad.numel()}", flush=True)
    if bad.any():
        index = tuple(bad.nonzero()[0].tolist())
        print(f"first_mismatch={index} actual={actual[index].item()} expected={expected[index].item()}", flush=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(current_hcu_arch_string() != "gfx946", reason="gfx946 model regression")
@pytest.mark.parametrize(
    "kind", ["k_inner", "mn_inner", "prefetch", "reverse", "unroll_k", "unroll_mn", "early_unroll_k", "early_unroll_mn"]
)
@pytest.mark.parametrize("tiles", [2, 3, 5])
def test_forward_delta_copy(kind, tiles):
    m, k = 768, tiles * 64

    @T.prim_func
    def program(A: T.Tensor((m, k), "float16"), C: T.Tensor((m, k), "float16")):
        with T.Kernel(1, threads=512):
            tx = T.get_thread_binding()
            S = T.alloc_shared((256, 64), "float16")
            F = T.alloc_fragment((256, 64), "float16")
            if tx < 256:
                T.set_max_nreg(124, 0)
                if kind in ("mn_inner", "unroll_mn", "early_unroll_mn"):
                    for ki in T.serial(tiles):
                        for mi in T.unroll(3) if kind in ("unroll_mn", "early_unroll_mn") else T.serial(3):
                            T.matrix_load(A[mi * 256, ki * 64], S)
                            T.ptx_wait_group(0)
                            T.ebarrier_sync_cnt(0, 4)
                            T.ds_read_format(S, F)
                            T.copy(F, C[mi * 256, ki * 64])
                            T.ebarrier_sync_cnt(0, 4)
                else:
                    for mi in T.serial(3):
                        if kind == "prefetch":
                            T.matrix_load(A[mi * 256, 0], S)
                            T.ptx_wait_group(0)
                            T.ebarrier_sync_cnt(0, 4)
                            T.ds_read_format(S, F)
                            T.copy(F, C[mi * 256, 0])
                            T.ebarrier_sync_cnt(0, 4)
                        for ki in (
                            T.unroll(tiles)
                            if kind in ("unroll_k", "early_unroll_k")
                            else T.serial(tiles - (1 if kind == "prefetch" else 0))
                        ):
                            kk = (tiles - 1 - ki) if kind == "reverse" else ki + (1 if kind == "prefetch" else 0)
                            T.matrix_load(A[mi * 256, kk * 64], S)
                            T.ptx_wait_group(0)
                            T.ebarrier_sync_cnt(0, 4)
                            T.ds_read_format(S, F)
                            T.copy(F, C[mi * 256, kk * 64])
                            T.ebarrier_sync_cnt(0, 4)
            else:
                T.set_max_nreg(4, 0)

    if kind.startswith("early_unroll"):
        mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
        program = tvm.tirx.transform.Simplify()(tvm.tirx.transform.UnrollLoop()(mod))["main"]
    kernel = tl.compile(
        program,
        out_idx=[1],
        pass_configs={
            tl.PassConfigKey.TL_ENABLE_HCU_WDRA: True,
            tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tl.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-mllvm=-turn-off-wdra-trap-handler=true"],
        },
    )
    source = kernel.get_kernel_source()
    print(
        f"COPY {kind} tiles={tiles} move_k={source.count('move_k_base')} move_mn={source.count('move_mn_base')} set_window={source.count('set_window_origin')}",
        flush=True,
    )
    if kind == "reverse":
        assert "move_k_base" not in source
        assert "update_k_base" in source
    elif kind == "mn_inner":
        assert "move_mn_base" in source
    elif kind == "k_inner" or (kind == "prefetch" and tiles > 2):
        assert "move_k_base" in source
    a = ((torch.arange(m * k).reshape(m, k) * 13 + 7) % 1999 - 999).half()
    actual = kernel(a.cuda()).cpu()
    if not torch.equal(actual, a):
        print(f"repeats_first_k_tile={torch.equal(actual, a[:, :64].repeat(1, tiles))}", flush=True)
    _check_exact(actual, a.float(), f"{kind} {m, k}")


if __name__ == "__main__":
    tilelang.testing.main()
