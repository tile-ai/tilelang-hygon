# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Automatic waits for HCU async copies outside managed software pipelines."""

import re

import pytest
import torch
import tilelang as tl
import tilelang.hcu.language as T
from tilelang import tvm


def _program(kind, loop="none", explicit_wait=False, threads=64):
    @T.macro
    def transfer(X, A, W, O, shared, fragment):
        if kind == "img2col":
            T.img2col_load(X, shared, filter_size=1, padding=0)
        elif kind == "filter":
            T.filter_load(W, shared)
        elif kind == "mls":
            T.matrix_load(A, shared)
        elif kind == "parallel_async":
            for i, j in T.Parallel(32, 32, prefer_async=True):
                shared[i, j] = A[i, j]
        else:
            T.async_copy(A, shared)
        if explicit_wait:
            T.ptx_wait_group(0)
            T.sync_threads()
        if kind in {"async_copy", "parallel_async"}:
            T.copy(shared, fragment)
        else:
            T.ds_read_format(shared, fragment)
        T.copy(fragment, O)

    @T.prim_func
    def main(
        X: T.Tensor((1, 4, 8, 32), "float16"),
        A: T.Tensor((32, 32), "float16"),
        W: T.Tensor((32, 1, 1, 32), "float16"),
        O: T.Tensor((32, 32), "float16"),
    ):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            if loop == "none":
                transfer(X, A, W, O, shared, fragment)
            elif loop == "serial":
                for _ in T.serial(3):
                    transfer(X, A, W, O, shared, fragment)
            elif loop == "stage0":
                for _ in T.Pipelined(3, num_stages=0):
                    transfer(X, A, W, O, shared, fragment)
            else:
                for _ in T.unroll(3):
                    transfer(X, A, W, O, shared, fragment)

    return main


@pytest.mark.parametrize("kind", ["img2col", "filter", "mls", "async_copy", "parallel_async"])
@pytest.mark.parametrize("loop", ["none", "serial", "stage0", "unroll"])
@pytest.mark.parametrize("explicit_wait", [False, True])
def test_standalone_wait_and_barrier(kind, loop, explicit_wait):
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        source = tl.lower(_program(kind, loop, explicit_wait), target=target, enable_device_compile=False).kernel_source
    # T.unroll is retained as a C++ pragma here, so each body has one site.
    expected = 1
    assert source.count("tl::cp_async_commit()") == expected
    assert source.count("tl::cp_async_wait<0>()") == expected
    # Explicit wait+barrier and inferred wait+barrier must have identical edges.
    assert len(re.findall(r"tl::cp_async_wait<0>\(\);\s*__syncthreads\(\);", source)) == expected
    assert not re.search(r"__syncthreads\(\);\s*__syncthreads\(\);", source)


def test_same_stage_pipeline_fallback_wait():
    @T.prim_func
    def main(A: T.Tensor((3, 32, 32), "float16"), O: T.Tensor((3, 32, 32), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            for i in T.Pipelined(3, order=[0, 1, 2], stage=[0, 0, 0]):
                T.matrix_load(A[i, :, :], shared)
                T.ds_read_format(shared, fragment)
                T.copy(fragment, O[i, :, :])

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        source = tl.lower(main, target=target, enable_device_compile=False).kernel_source
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1
    assert re.search(r"cp_async_commit\(\);\s*tl::cp_async_wait<0>\(\);\s*__syncthreads\(\);\s*tl::mls::ds_read_format", source)


@pytest.mark.parametrize("access", ["r", "w"])
def test_parallel_async_wait_before_shared_access_ptr(access):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((256,), "float16")
            other = T.alloc_shared((256,), "float16")
            for i in T.Parallel(256, prefer_async=True):
                shared[i] = A[i]
            T.evaluate(T.call_extern("int32", "write_other_lds", other.access_ptr("w")))
            T.evaluate(T.call_extern("int32", "access_copied_lds", shared.access_ptr(access)))

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        source = tl.lower(main, target=target, enable_device_compile=False).kernel_source
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1
    assert source.index("tl::cp_async_commit()") < source.index("write_other_lds(")
    assert source.index("write_other_lds(") < source.index("tl::cp_async_wait<0>()") < source.index("access_copied_lds(")


@pytest.mark.parametrize("kind", ["img2col", "filter", "mls", "async_copy"])
def test_standalone_wait_disabled_with_threadsync(kind):
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": True}):
        source = tl.lower(_program(kind), target=target, enable_device_compile=False).kernel_source
    assert source.count("tl::cp_async_commit()") == 1
    assert "tl::cp_async_wait<" not in source
    assert "__syncthreads()" not in source


@pytest.mark.parametrize("kind", ["img2col", "filter", "mls", "async_copy"])
@pytest.mark.parametrize("threads", [64, 128])
def test_standalone_wait_runtime(kind, threads):
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    kernel = tl.compile(_program(kind, "stage0", threads=threads), target=target, out_idx=[3])
    # CPU-generated values keep random-number kernels out of the model trace.
    value = (torch.arange(1024).reshape(32, 32) % 251 / 8 + 1).half()
    output = kernel(value.reshape(1, 4, 8, 32).cuda(), value.cuda(), value.reshape(32, 1, 1, 32).cuda()).cpu()
    torch.testing.assert_close(output, value, atol=0, rtol=0)


@pytest.mark.parametrize(
    "mode,expected_waits",
    [("batch", 1), ("disjoint", 1), ("branch", 1), ("backedge", 2), ("while_backedge", 2), ("partial_wait", 2)],
)
def test_async_wait_dependencies(mode, expected_waits):
    @T.prim_func
    def main(A: T.Tensor((32, 32), "float16"), O: T.Tensor((32, 32), "float16"), flag: T.int32):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            second = T.alloc_shared((32, 32), "float16")
            if mode == "disjoint":
                T.async_copy(A[0:16, :], shared[0:16, :])
                T.async_copy(A[16:32, :], shared[16:32, :])
                T.copy(shared, O)
            elif mode == "branch":
                if flag > 0:
                    T.async_copy(A, shared)
                T.copy(shared, O)
            else:
                T.async_copy(A, shared)
                if mode == "batch":
                    T.async_copy(A, second)
                    T.copy(shared, O)
                    T.copy(second, O)
                elif mode == "backedge":
                    for _ in T.serial(3):
                        T.copy(shared, O)
                        T.async_copy(A, shared)
                elif mode == "while_backedge":
                    while flag > 0:
                        T.copy(shared, O)
                        T.async_copy(A, shared)
                else:
                    T.ptx_wait_group(1)
                    T.copy(shared, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    mod = tvm.IRModule({"main": main.with_attr("target", target)})
    inject = tl.hcu.transform.InjectAsyncCopyWait()
    result = inject(mod)
    calls = []
    tvm.tirx.stmt_functor.post_order_visit(
        result["main"].body,
        lambda node: (
            calls.append(node) if isinstance(node, tvm.tirx.Call) and node.op.same_as(tvm.ir.Op.get("tirx.ptx_wait_group")) else None
        ),
    )
    assert len(calls) == expected_waits
    tvm.ir.assert_structural_equal(result, inject(result))
    with tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": True}):
        tvm.ir.assert_structural_equal(mod, inject(mod))


@pytest.mark.parametrize("manual_groups", [False, True])
def test_async_copy_group_policy_does_not_allow_invalid_transfer(manual_groups):
    @T.prim_func
    def main(A: T.Tensor((32, 70), "uint8")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 64), "uint8")
            T.async_copy(A[:, 0:64], shared, annotations={"no_implicit_async_commit_wait": int(manual_groups)})

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(tvm.error.InternalError, match="access width is 2 bytes"):
        tl.lower(main, target=target, enable_device_compile=False)
