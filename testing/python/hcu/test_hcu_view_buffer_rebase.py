# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Check HCU buffer-op rebase for views that change the element width."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang import tvm


SWIZZLE = "tl.hcu_buffer_cache_swizzle_stride"
LOAD_CASES = [
    ("int8", "int32", 2, 256, True, False),
    ("bfloat16", "int32", 2, 256, True, False),
    # Padding keeps even the pre-fix widened stride inside the test allocation.
    ("int32", "int8", 8, 256, True, False),
    ("int8", "int32", 2, 256, True, True),
    ("int8", "int32", 2, 256, False, False),
    ("int8", "int32", 2, 64, True, False),
]


def make_load(raw_dtype, view_dtype, rows, width, rebase, swizzle):
    raw_width = width * torch.empty((), dtype=getattr(torch, view_dtype)).element_size()
    raw_width //= torch.empty((), dtype=getattr(torch, raw_dtype)).element_size()

    @T.prim_func
    def main(A: T.Tensor((rows, raw_width), raw_dtype), B: T.Tensor((2, width), view_dtype)):
        with T.Kernel(2, threads=64) as bx:
            view = T.view(A, shape=(rows, width), dtype=view_dtype)
            if rebase:
                T.annotate_buffer_ops_rebase([view])
            if swizzle:
                with T.attr(0, SWIZZLE, 16):
                    for i in T.Parallel(width):
                        B[bx, i] = view[bx, i]
            else:
                for i in T.Parallel(width):
                    B[bx, i] = view[bx, i]

    return main


def make_store(width, swizzle, rows=2):
    @T.prim_func
    def main(A: T.Tensor((2, width), "int32"), B: T.Tensor((rows, width * 4), "int8")):
        with T.Kernel(2, threads=64) as bx:
            view = T.view(B, shape=(rows, width), dtype="int32")
            T.annotate_buffer_ops_rebase([view])
            # Only write row 1 so regressions give deterministic errors in row 0.
            if bx == 1 and bx < rows:
                if swizzle:
                    with T.attr(0, SWIZZLE, 16):
                        for i in T.Parallel(width):
                            view[bx, i] = A[bx, i]
                else:
                    for i in T.Parallel(width):
                        view[bx, i] = A[bx, i]

    return main


def make_inplace():
    @T.prim_func
    def main(A: T.Tensor((2, 1024), "int8")):
        with T.Kernel(2, threads=64) as bx:
            view = T.view(A, shape=(2, 256), dtype="int32")
            T.annotate_buffer_ops_rebase([view])
            for i in T.Parallel(256):
                view[bx, i] = view[bx, i] + 1

    return main


def make_async_load():
    @T.prim_func
    def main(A: T.Tensor((2, 1024), "int8"), B: T.Tensor((2, 256), "int32")):
        with T.Kernel(2, threads=64) as bx:
            view = T.view(A, shape=(2, 256), dtype="int32")
            shared = T.alloc_shared((256,), "int32")
            T.annotate_buffer_ops_rebase([view])
            T.async_copy(view[bx, :], shared)
            T.ptx_wait_group(0)
            T.sync_threads()
            for i in T.Parallel(256):
                B[bx, i] = shared[i]

    return main


def hcu_target(arch):
    return tvm.target.Target({"kind": "hcu", "mcpu": arch})


@pytest.fixture
def target():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an HCU runtime")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch not in {"gfx936", "gfx938", "gfx946"}:
        pytest.skip(f"unsupported HCU target {arch}")
    return hcu_target(arch)


def load_input(raw_dtype, rows, width, device):
    if raw_dtype == "int32":
        values = torch.arange(1, rows + 1, dtype=torch.int8, device=device) * 10
        return values[:, None].expand(rows, width).contiguous().view(torch.int32)
    raw_width = width * (2 if raw_dtype == "bfloat16" else 4)
    values = torch.arange(rows * raw_width, dtype=torch.float32, device=device)
    if raw_dtype == "int8":
        values = values.remainder(127) + 1
    return values.to(getattr(torch, raw_dtype)).reshape(rows, raw_width)


@pytest.mark.parametrize("raw_dtype,view_dtype,rows,width,rebase,swizzle", LOAD_CASES)
def test_view_rebase_load(target, raw_dtype, view_dtype, rows, width, rebase, swizzle):
    data = load_input(raw_dtype, rows, width, "cuda")
    out = torch.zeros((2, width), dtype=getattr(torch, view_dtype), device="cuda")
    with target:
        program = make_load(raw_dtype, view_dtype, rows, width, rebase, swizzle)
    kernel = tilelang.compile(program, target=target)
    kernel(data, out)
    torch.testing.assert_close(out, data.view(out.dtype).reshape(rows, width)[:2], rtol=0, atol=0)


@pytest.mark.parametrize("width,swizzle", [(64, False), (256, False), (256, True)])
def test_view_rebase_store(target, width, swizzle):
    data = torch.full((2, width), 0x22222222, dtype=torch.int32, device="cuda")
    out = torch.zeros((2, width * 4), dtype=torch.int8, device="cuda")
    with target:
        program = make_store(width, swizzle)
    kernel = tilelang.compile(program, target=target)
    kernel(data, out)
    expected = data.clone()
    expected[0].zero_()
    torch.testing.assert_close(out.view(torch.int32), expected, rtol=0, atol=0)


def test_view_rebase_inplace(target):
    data = torch.arange(512, dtype=torch.int32, device="cuda").reshape(2, 256)
    expected = data + 1
    with target:
        program = make_inplace()
    tilelang.compile(program, target=target)(data.view(torch.int8))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


def test_view_rebase_async_load(target):
    data = load_input("int8", 2, 256, "cuda")
    out = torch.zeros((2, 256), dtype=torch.int32, device="cuda")
    with target:
        program = make_async_load()
    tilelang.compile(program, target=target)(data, out)
    torch.testing.assert_close(out, data.view(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize("is_store", [False, True])
def test_view_rebase_swizzle_codegen(is_store):
    # In-bounds execution cannot distinguish a correct SRD range from one that
    # is too long. Check the range in the generated device code.
    target = hcu_target("gfx938")
    with target:
        program = make_store(256, True) if is_store else make_load("int8", "int32", 2, 256, True, True)
        source = tilelang.lower(program, target=target).kernel_source
    operation = "store" if is_store else "load"
    line = next(line for line in source.splitlines() if f"hcu_buffer_{operation}_cache_swizzle" in line)
    assert "reinterpret_cast<float*>(view) +" in line
    assert re.search(r"\b512\)?\s*-", line) and line.count("blockIdx.x") >= 2
    assert "max(" not in line


@pytest.mark.parametrize("is_store", [False, True])
def test_view_rebase_swizzle_dynamic_range(is_store):
    # The grid alone cannot prove that a runtime-sized view covers every block.
    target = hcu_target("gfx938")
    with target:
        rows = T.dynamic("rows")
        program = make_store(256, True, rows) if is_store else make_load("int8", "int32", rows, 256, True, True)
        source = tilelang.lower(program, target=target).kernel_source
    operation = "store" if is_store else "load"
    line = next(line for line in source.splitlines() if f"hcu_buffer_{operation}_cache_swizzle" in line)
    assert "reinterpret_cast<float*>(view) +" in line
    assert "max(" in line and "blockIdx.x" in line


@pytest.mark.parametrize("rebase", [False, True])
def test_view_rebase_load_codegen(rebase):
    # Both paths read the same values. Check that only annotated loads rebase.
    target = hcu_target("gfx938")
    with target:
        program = make_load("int8", "int32", 2, 256, rebase, False)
        source = tilelang.lower(program, target=target).kernel_source
    line = next(line for line in source.splitlines() if "hcu_buffer_load<" in line)
    assert ("reinterpret_cast<float*>(view) +" in line) == rebase


def test_view_rebase_swizzle_dynamic_load(target):
    with target:
        program = make_load("int8", "int32", T.dynamic("rows"), 256, True, True)
    kernel = tilelang.compile(program, target=target)
    for rows in (1, 2, 3):
        data = load_input("int8", rows, 256, "cuda")
        out = torch.full((2, 256), -1, dtype=torch.int32, device="cuda")
        kernel(data, out)
        expected = torch.zeros_like(out)
        expected[:rows] = data.view(torch.int32)[:2]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_view_rebase_swizzle_dynamic_store(target):
    with target:
        program = make_store(256, True, T.dynamic("rows"))
    kernel = tilelang.compile(program, target=target)
    data = torch.full((2, 256), 0x22222222, dtype=torch.int32, device="cuda")
    for rows in (1, 2, 3):
        out = torch.zeros((rows, 1024), dtype=torch.int8, device="cuda")
        kernel(data, out)
        expected = torch.zeros((rows, 256), dtype=torch.int32, device="cuda")
        if rows > 1:
            expected[1] = data[1]
        torch.testing.assert_close(out.view(torch.int32), expected, rtol=0, atol=0)
