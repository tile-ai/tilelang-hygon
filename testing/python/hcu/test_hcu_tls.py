# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""TLS instruction, descriptor, pipeline, codegen and convolution regressions."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import tilelang as tl
import tilelang.hcu.language as T
import tilelang.hcu.transform as transform
from tilelang import tvm
from tilelang.contrib.hcu import get_hcu_compile_flags, get_hcu_compiler

from examples.convolution.example_tls_img2col import run_case
from perf.convolution.conv_int8 import conv2d_int8_bias_relu, conv_int8_bias_relu


# Reader and LDS descriptor contract


@pytest.mark.parametrize(
    "arch,b8_plain,b8_trans,b16",
    [
        ("gfx928", set(), set(), set()),
        ("gfx936", set(), set(), set()),
        ("gfx938", {2, 4}, {2}, {2}),
        ("gfx92a", {2, 4}, {2, 4}, {2}),
        ("gfx946", {2, 4}, {2, 4}, {2}),
        ("gfx948", {2, 4}, {2, 4}, {2}),
    ],
)
def test_mls_ds_read_interleave_capabilities(arch, b8_plain, b8_trans, b16):
    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    supports = tvm.get_global_func("tl.TargetSupportsHcuMlsDsReadInterleave")
    for bits, trans, expected in ((8, False, b8_plain), (8, True, b8_trans), (16, False, b16), (16, True, b16)):
        assert {alt for alt in (2, 4) if supports(target, bits, trans, alt)} == expected
    for trans, expected in ((False, b8_plain), (True, b8_trans)):
        assert tvm.get_global_func("tl.TargetSupportsHcuDsReadB8Alt4")(target, trans) == (4 in expected)


def test_gfx938_mls_b16_alt2_descriptor():
    descriptor = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(32, 32, True, 1, 16)

    @T.prim_func
    def main(A: T.Tensor((16, 32), "float16"), B: T.Tensor((32, 32), "float16"), C: T.Tensor((16, 32), "float32")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            a = T.alloc_fragment((16, 32), "float16")
            b = T.alloc_fragment((32, 32), "float16")
            c = T.alloc_fragment((16, 32), "float32")
            T.matrix_load(B, shared, annotations={"tl.mls_lds_descriptor": descriptor})
            T.ds_read_format(shared, b, alt=2)
            T.copy(A, a)
            T.gemm(a, b, c, transpose_B=True, clear_accum=True, annotations={"tl.hcu_mmac_lit": 0})
            T.copy(c, C)

    kernel = tl.compile(main, out_idx=[2], target={"kind": "hcu", "mcpu": "gfx938"}, execution_backend="cython")
    assert "half_t, 2, true, tl::hcu_target_enum::gfx938" in kernel.get_kernel_source()


@pytest.mark.parametrize("pixels", [16, 32])
@pytest.mark.parametrize("channels", [32, 64])
@pytest.mark.parametrize("threads", [64, 128, 256, 512])
@pytest.mark.parametrize("alt", [1, 2])
def test_tls_reader_contract_without_gemm(pixels, channels, threads, alt):
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, channels), "float16"), O: T.Tensor((pixels, channels), "float16")):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((pixels, channels), "float16")
            fragment = T.alloc_fragment((pixels, channels), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment, alt=alt)
            T.copy(fragment, O)

    captured = []

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.MaterializeHcuGemmLdsStrategy":
                captured.append(mod)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    assert captured
    calls = []

    def visit(node):
        if (
            isinstance(node, tvm.tirx.Call)
            and isinstance(node.op, tvm.ir.Op)
            and node.op.name in {"tl.tileop.hcu_img2col_load", "tl.tileop.ds_read_format"}
        ):
            calls.append(node)

    for func in captured[-1].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    assert len(calls) == 2
    assert all(int(call.annotations["tl.mls_trans"]) == 1 for call in calls)
    descriptors = [call.annotations["tl.mls_lds_descriptor"] for call in calls]
    if alt == 1:
        assert descriptors[0].same_as(descriptors[1])
    else:
        assert descriptors[0].alt == 1 and descriptors[1].alt == 2
        assert descriptors[0].tile_mn == descriptors[1].tile_mn
        assert descriptors[0].tile_k == descriptors[1].tile_k
        assert descriptors[0].trans == descriptors[1].trans
        assert descriptors[0].physical_bits == descriptors[1].physical_bits
    # A native 32x32 request halves TLS issues relative to filling a 16x64
    # MLS atom. More waves than 32x32 tiles use the repeat-capable 16x32 atom.
    large_atom_fits = pixels == 32 and threads // 64 <= pixels * channels // 1024
    expected_atom = (32, 32) if large_atom_fits else (16, 32)
    assert (descriptors[0].tile_mn, descriptors[0].tile_k) == expected_atom
    assert descriptors[0].trans and descriptors[0].alt == 1
    assert descriptors[0].physical_bits == 16
    assert f"tl::tls::img2col_load_state_b16<1, 4, 8, {channels}" in artifact.kernel_source
    assert "ds_read_format" in artifact.kernel_source


def _with_tls_descriptors(program, atoms):
    """Simulate a producer planner choosing atoms before annotation/lowering."""
    index = 0

    def rewrite(node):
        nonlocal index
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.hcu_img2col_load":
            mn, k = atoms[index]
            index += 1
            annotations = dict(node.annotations)
            annotations["tl.mls_lds_descriptor"] = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(mn, k, True, 1, 16)
            return tvm.tirx.Call(node.dtype, node.op, node.args, annotations, node.span)

    body = tvm.tirx.stmt_functor.ir_transform(program.body, None, rewrite)
    assert index == len(atoms)
    return program.with_body(body)


def _direct_shared_tls_gemm_program(stages, b_mode, explicit_reader=False, filter_size=1):
    weight_shape = (32, filter_size, filter_size, 128) if b_mode == "tls" else (32, filter_size * filter_size * 128)
    gemm_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1}

    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 128), "float16"), B: T.Tensor(weight_shape, "float16"), O: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((32, 64), "float16")
            b_shared = T.alloc_shared((32, 64), "float16")
            a_fragment = T.alloc_fragment((32, 64), "float16")
            b_fragment = T.alloc_fragment((32, 64), "float16")
            accum = T.alloc_fragment((32, 32), "float32")
            T.clear(accum)
            for channel in T.Pipelined(2 * filter_size * filter_size, num_stages=stages):
                T.img2col_load(
                    A,
                    a_shared,
                    filter_size=filter_size,
                    padding=filter_size // 2,
                    coffset=channel % 2 * 2,
                    sample_idx=channel // 2,
                )
                if b_mode == "tls":
                    T.filter_load(B, b_shared, coffset=channel % 2 * 2, sample_idx=channel // 2)
                elif b_mode == "mls":
                    T.matrix_load(B[:, channel * 64 : channel * 64 + 64], b_shared)
                elif b_mode == "shared":
                    T.copy(B[:, channel * 64 : channel * 64 + 64], b_shared)
                else:
                    T.copy(B[:, channel * 64 : channel * 64 + 64], b_fragment)
                if explicit_reader:
                    T.ds_read_format(a_shared, a_fragment)
                    if b_mode == "fragment":
                        T.gemm(a_fragment, b_fragment, accum, transpose_B=True, annotations=gemm_annotations)
                    else:
                        T.gemm(a_fragment, b_shared, accum, transpose_B=True, annotations=gemm_annotations)
                elif b_mode == "fragment":
                    T.gemm(a_shared, b_fragment, accum, transpose_B=True, annotations=gemm_annotations)
                else:
                    T.gemm(a_shared, b_shared, accum, transpose_B=True, annotations=gemm_annotations)
            T.matrix_store(accum, O)

    return main


@pytest.mark.parametrize("stages", [0, 1, 2])
@pytest.mark.parametrize("b_mode", ["mls", "tls", "shared", "fragment"])
@pytest.mark.parametrize("explicit_reader", [False, True])
def test_tls_shared_gemm_descriptor_contract(stages, b_mode, explicit_reader):
    captured = []

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.MaterializeHcuGemmLdsStrategy":
                captured.append(mod)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tl.lower(
            _direct_shared_tls_gemm_program(stages, b_mode, explicit_reader),
            target=target,
            enable_device_compile=False,
        )
    gemms, producers, readers, stores = [], [], [], []

    def visit(node):
        if not isinstance(node, tvm.tirx.Call) or not isinstance(node.op, tvm.ir.Op):
            return
        name = node.op.name
        if name == "tl.tileop.gemm":
            gemms.append(node)
        elif name == "tl.tileop.hcu_img2col_load":
            producers.append(node)
        elif name == "tl.tileop.ds_read_format":
            readers.append(node)
        elif name == "tl.tileop.matrix_store":
            stores.append(node)

    for func in captured[-1].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    assert gemms and producers
    a_descriptor = gemms[0].annotations["tl.hcu_a_lds_descriptor"]
    assert (a_descriptor.tile_mn, a_descriptor.tile_k) == (32, 32)
    assert a_descriptor.same_as(producers[0].annotations["tl.mls_lds_descriptor"]) or explicit_reader
    if b_mode in {"mls", "tls"}:
        b_descriptor = gemms[0].annotations["tl.hcu_b_lds_descriptor"]
        assert (b_descriptor.tile_mn, b_descriptor.tile_k) == ((16, 64) if b_mode == "mls" else (32, 32))
    if explicit_reader:
        assert readers
        meta = readers[0].annotations["tl.mls_gemm_dep"]
        assert (meta.a_lds_descriptor.tile_mn, meta.a_lds_descriptor.tile_k) == (32, 32)
    assert stores
    meta = stores[0].annotations["tl.mls_gemm_dep"]
    assert (meta.a_lds_descriptor.tile_mn, meta.a_lds_descriptor.tile_k) == (32, 32)
    a_readers = [line for line in artifact.kernel_source.splitlines() if "ds_read_format_tensor_a<" in line]
    assert a_readers and all("tl::sequence<32, 32>" in line for line in a_readers)


def _scoped_shared_tls_gemm_program():
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 64), "float16"), B: T.Tensor((32, 64), "float16"), O: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=320):
            tx = T.get_thread_binding()
            a_shared = T.alloc_shared((32, 64), "float16")
            b_shared = T.alloc_shared((32, 64), "float16")
            accum = T.alloc_fragment((32, 32), "float32")
            if tx < 256:
                T.img2col_load(A, a_shared, filter_size=1, padding=0)
                T.matrix_load(B, b_shared)
                # Isolate the LDS protocol from backend completion tracking
                # across disjoint producer/consumer thread branches.
                T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            if tx >= 256:
                T.clear(accum)
                T.gemm(
                    a_shared,
                    b_shared,
                    accum,
                    transpose_B=True,
                    annotations={"tl.hcu_mmac_lit": 0, "trans_c": 1},
                )
                T.matrix_store(accum, O)

    return main


def test_tls_shared_gemm_keeps_producer_atom_with_different_thread_domains():
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(_scoped_shared_tls_gemm_program(), target=target, enable_device_compile=False)
    readers = [line for line in artifact.kernel_source.splitlines() if "ds_read_format_tensor_" in line]
    assert len(readers) == 2
    # Four producer waves select 16x32; one consumer wave must keep it.
    # A fresh MLS auto-selection with one wave would instead choose 16x64.
    assert all("tl::sequence<16, 32>" in line for line in readers)
    assert all(re.search(r", 4, 0, 0\);$", line) for line in readers)


def test_tls_convolution_scoped_shared_gemm():
    _require_gfx946()
    source = (torch.arange(32 * 64).reshape(1, 4, 8, 64) % 5 - 2).half()
    weights = (torch.arange(32 * 64).reshape(32, 64) % 3 - 1).half()
    kernel = tl.compile(_scoped_shared_tls_gemm_program(), out_idx=-1, target={"kind": "hcu", "mcpu": "gfx946"})
    actual = kernel(source.cuda(), weights.cuda()).cpu()
    reference = source.reshape(32, 64).float() @ weights.T.float()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    "filter_size,stages,b_mode",
    [(1, stage, mode) for stage in (0, 1, 2) for mode in ("mls", "tls")]
    + [(1, 0, "shared"), (1, 0, "fragment"), (3, 0, "mls"), (3, 2, "tls")],
)
def test_tls_convolution_direct_shared_gemm(filter_size, stages, b_mode):
    _require_gfx946()
    source = (torch.arange(32 * 128).reshape(1, 4, 8, 128) % 5 - 2).half()
    weights = (torch.arange(32 * filter_size * filter_size * 128).reshape(32, filter_size, filter_size, 128) % 3 - 1).half()
    reference = (
        torch.nn.functional.conv2d(
            source.permute(0, 3, 1, 2).float(),
            weights.permute(0, 3, 1, 2).float(),
            padding=filter_size // 2,
        )
        .permute(0, 2, 3, 1)
        .reshape(32, 32)
    )
    kernel = tl.compile(
        # Stage0 waits are inferred; stage1/2 keep pipeline-owned groups.
        _direct_shared_tls_gemm_program(stages, b_mode, filter_size=filter_size),
        out_idx=-1,
        target={"kind": "hcu", "mcpu": "gfx946"},
    )
    weight_arg = weights if b_mode == "tls" else weights.reshape(32, -1)
    actual = kernel(source.cuda(), weight_arg.cuda()).cpu()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def _pinned_tls_copy_program(stages, atom=(32, 32)):
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 64), "float16"), O: T.Tensor((32, 64), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((stages, 32, 64), "float16")
            fragment = T.alloc_fragment((32, 64), "float16")
            for stage in T.serial(stages):
                T.img2col_load(A, shared[stage, :, :], filter_size=1, padding=0)
                T.s_waitcnt(0, "vmcnt")
                T.ds_read_format(shared[stage, :, :], fragment)
                T.s_waitcnt(0, "lgkmcnt")
                T.copy(fragment, O)

    # Retain explicit descriptor overrides, including the 16x64 MLS atom
    # filled by two TLS 16x32 requests at non-contiguous LDS offsets.
    return _with_tls_descriptors(main, [atom])


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("atom,plane_bytes", [((32, 32), 4096), ((16, 64), 6144)])
def test_tls_pinned_descriptor_controls_reader_and_allocation(stages, atom, plane_bytes):
    allocation_sizes = []

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.MergeSharedMemoryAllocations":

                def visit(node):
                    if isinstance(node, tvm.tirx.AllocBuffer) and node.buffer.scope() in {"shared", "shared.dyn"}:
                        size = tvm.DataType(node.buffer.dtype).bits // 8
                        for extent in node.buffer.shape:
                            size *= int(extent)
                        allocation_sizes.append(size)

                for func in mod.functions.values():
                    tvm.tirx.stmt_functor.post_order_visit(func.body, visit)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tl.lower(_pinned_tls_copy_program(stages, atom), target=target, enable_device_compile=False)
    assert allocation_sizes == [stages * plane_bytes]
    calls = [line for line in artifact.kernel_source.splitlines() if "img2col_load_state_b16<" in line or "ds_read_format_tensor_" in line]
    assert len(calls) == 2
    assert all(f"tl::sequence<{atom[0]}, {atom[1]}>" in line for line in calls)


def test_tls_rejects_conflicting_producer_descriptors():
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 64), "float16"), O: T.Tensor((32, 64), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 64), "float16")
            fragment = T.alloc_fragment((32, 64), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment)
            T.copy(fragment, O)

    program = _with_tls_descriptors(main, [(32, 32), (16, 64)])
    with pytest.raises(Exception, match="conflicting descriptors"):
        tl.lower(program, target={"kind": "hcu", "mcpu": "gfx946"}, enable_device_compile=False)


@pytest.mark.parametrize("prefer_copy", [False, True])
def test_tls_rejects_conflicting_matrix_load_descriptor(prefer_copy):
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 64), "float16"), B: T.Tensor((32, 64), "float16"), O: T.Tensor((32, 64), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 64), "float16")
            fragment = T.alloc_fragment((32, 64), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            if prefer_copy:
                T.copy(B, shared, prefer_instruction="matrix_load")
            else:
                T.matrix_load(B, shared)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment)
            T.copy(fragment, O)

    program = _with_tls_descriptors(main, [(32, 32)])
    with pytest.raises(Exception, match="conflicting LDS descriptors"):
        tl.lower(program, target={"kind": "hcu", "mcpu": "gfx946"}, enable_device_compile=False)


def test_tls_rejects_conflicting_gemm_reader():
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 32), "float16"), B: T.Tensor((32, 32), "float16"), O: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            af = T.alloc_fragment((32, 32), "float16")
            bf = T.alloc_fragment((32, 32), "float16")
            cf = T.alloc_fragment((32, 32), "float32")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, af)
            T.copy(B, bf)
            T.gemm(af, bf, cf, transpose_A=True, clear_accum=True)
            T.copy(cf, O)

    with pytest.raises(Exception, match="img2col_load requires|TLS img2col.*trans"):
        tl.lower(main, target={"kind": "hcu", "mcpu": "gfx946"}, enable_device_compile=False)


@pytest.mark.parametrize("filter_size", [(1, 7), (7, 1), (3, 5)])
def test_tls_rejects_rectangular_filters(filter_size):
    source = tvm.tirx.decl_buffer((1, 8, 8, 32), "float16")
    destination = tvm.tirx.decl_buffer((32, 32), "float16", scope="shared")
    with pytest.raises(ValueError, match="filter_size"):
        T.img2col_load(source, destination, filter_size=filter_size)


@pytest.mark.parametrize("sample_num", [0, -1, True, 1.5])
def test_tls_rejects_invalid_sample_counts(sample_num):
    source = tvm.tirx.decl_buffer((1, 8, 8, 16), "float16")
    destination = tvm.tirx.decl_buffer((32, 64), "float16", scope="shared")
    with pytest.raises(ValueError, match="positive compile-time integer"):
        T.img2col_load(source, destination, sample_num=sample_num)


def test_tls_small_ic_requires_padded_k_per_sample():
    source = tvm.tirx.decl_buffer((1, 8, 8, 16), "float16")
    destination = tvm.tirx.decl_buffer((32, 32), "float16", scope="shared")
    with pytest.raises(ValueError, match="IC=16.*sample_num=2.*destination K=32") as error:
        T.img2col_load(source, destination, sample_num=2)
    assert "=64" in str(error.value) and "fragment and GEMM K" in str(error.value)


@pytest.mark.parametrize("threads", [32, 96])
def test_tls_requires_complete_producer_waves(threads):
    @T.prim_func
    def main(A: T.Tensor((1, 4, 8, 32), "float16")):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((16, 32), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, pytest.raises(Exception, match="TLS producer thread extent must be a positive multiple of 64"):
        tl.lower(main, target=target, enable_device_compile=False)


@pytest.mark.parametrize("filter_mode", [False, True])
def test_tls_sample_window_cannot_cross_filter_end(filter_mode):
    shape = (32, 3, 3, 32) if filter_mode else (1, 8, 8, 32)
    source = tvm.tirx.decl_buffer(shape, "float16")
    destination = tvm.tirx.decl_buffer((32, 64), "float16", scope="shared")
    load = T.filter_load if filter_mode else T.img2col_load
    with pytest.raises(ValueError, match="sample_idx.*sample_num.*filter window"):
        load(source, destination, sample_idx=8, sample_num=2)


@pytest.mark.parametrize("kh,kw", [(1, 7), (7, 1), (3, 5)])
def test_tls_filter_load_rejects_rectangular_weights(kh, kw):
    source = tvm.tirx.decl_buffer((32, kh, kw, 32), "float16")
    destination = tvm.tirx.decl_buffer((32, 32), "float16", scope="shared")
    with pytest.raises(ValueError, match="square"):
        T.filter_load(source, destination)


@pytest.mark.parametrize("stages", [0, 1, 2])
def test_tls_pipeline_owns_async_groups_and_waits(stages):
    @T.prim_func
    def main(X: T.Tensor((1, 8, 8, 16), "float16"), W: T.Tensor((32, 3, 3, 16), "float16"), O: T.Tensor((16, 32), "float32")):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((16, 64), "float16")
            b_shared = T.alloc_shared((32, 64), "float16")
            a = T.alloc_fragment((16, 64), "float16")
            b = T.alloc_fragment((32, 64), "float16")
            c = T.alloc_fragment((16, 32), "float32")
            T.clear(c)
            for group in T.Pipelined(4, num_stages=stages):
                T.img2col_load(X, a_shared, sample_idx=group * 2, sample_num=2)
                T.filter_load(W, b_shared, sample_idx=group * 2, sample_num=2)
                T.ds_read_format(a_shared, a)
                T.ds_read_format(b_shared, b)
                T.gemm(a, b, c, transpose_B=True)
            T.copy(c, O)

    captured = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.PipelinePlanning", "tl.InjectSoftwarePipeline"):
                captured[info.name] = mod

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tl.lower(main, target=target, enable_device_compile=False)

    loops, producers = [], []

    def collect_plan(node):
        if isinstance(node, tvm.tirx.For) and "software_pipeline_async_producers" in node.annotations:
            loops.append(node)

    def collect_producer(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.hcu_img2col_load":
            producers.append(node)

    for func in captured["tl.PipelinePlanning"].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, collect_plan)
    for func in captured["tl.InjectSoftwarePipeline"].functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, collect_producer)
    source = artifact.kernel_source
    if stages:
        assert len(loops) == 1
        flags = [int(value) for value in loops[0].annotations["software_pipeline_async_producers"]]
        assert flags == [1, 1, 0, 0, 0]
        assert producers and all(int(call.annotations["no_implicit_async_commit_wait"]) == 1 for call in producers)
        assert "tl::cp_async_commit()" in source
        assert "tl::cp_async_wait<" in source
    else:
        assert not loops
        assert all("no_implicit_async_commit_wait" not in call.annotations for call in producers)
        assert source.count("tl::cp_async_commit();") == 2
        assert source.count("tl::cp_async_wait<") == 1
        wait = source.index("tl::cp_async_wait<0>();")
        assert source.rindex("tl::cp_async_commit();") < wait < source.index("ds_read_format_tensor_a")
    assert "tl::async_gld_fence(" not in source
    assert "__syncthreads()" in source


# Compile-time bounds and cache policy


def _state_parameters(source):
    parameters = source.split("tl::tls::img2col_load_state_b16<", 1)[1]
    result, depth, start = [], 0, 0
    for index, char in enumerate(parameters):
        if char == "<":
            depth += 1
        elif char == ">":
            if depth == 0:
                result.append(parameters[start:index].strip())
                return result
            depth -= 1
        elif char == "," and depth == 0:
            result.append(parameters[start:index].strip())
            start = index + 1
    raise AssertionError("unterminated TLS state parameters")


@pytest.mark.parametrize(
    "mode,channels,padding,check_bounds,zero_fill,sample_guard",
    [
        ("loop", 32, 0, None, 0, 0),
        ("unknown", 32, 0, None, 0, 1),
        ("partial", 32, 0, None, 0, 1),
        ("loop", 32, 0, True, 1, 0),
        ("unknown", 32, 0, False, 0, 1),
        ("loop", 16, 0, False, 1, 0),
        ("loop", 32, 1, None, 1, 0),
        ("center", 32, 1, None, 0, 0),
    ],
)
def test_img2col_compile_time_bounds(mode, channels, padding, check_bounds, zero_fill, sample_guard):
    # Full windows are samples [0,2), [2,4), [4,6), [6,8). The partial
    # case only proves sample_idx>=0: its final window [8,10) is invalid.
    samples = 1 if mode == "center" else 2
    height = 8 if padding else 10
    count = 5 if mode == "partial" else 4
    loop_factor = 2 if mode in {"loop", "partial"} else 0
    unknown_factor = int(mode == "unknown")
    constant = 4 if mode == "center" else 0

    @T.prim_func
    def main(A: T.Tensor((1, height, height, channels), "float16"), O: T.Tensor((32, 32 * samples), "float16"), sample: T.int32):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32 * samples), "float16")
            fragment = T.alloc_fragment((32, 32 * samples), "float16")
            for index in T.serial(count):
                T.img2col_load(
                    A,
                    shared,
                    filter_size=3,
                    padding=padding,
                    sample_idx=index * loop_factor + sample * unknown_factor + constant,
                    sample_num=samples,
                    check_bounds=check_bounds,
                )
                T.s_waitcnt(0, "vmcnt")
                T.ds_read_format(shared, fragment)
                T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    parameters = _state_parameters(artifact.kernel_source)
    assert int(parameters[13]) == zero_fill
    assert int(parameters[16]) == sample_guard


@pytest.mark.parametrize("unknown", [False, True])
def test_filter_compile_time_sample_bounds(unknown):
    @T.prim_func
    def main(A: T.Tensor((32, 3, 3, 32), "float16"), O: T.Tensor((32, 64), "float16"), sample: T.int32):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 64), "float16")
            fragment = T.alloc_fragment((32, 64), "float16")
            for index in T.serial(4):
                T.filter_load(A, shared, sample_idx=sample * int(unknown) + 2 * index, sample_num=2)
                T.s_waitcnt(0, "vmcnt")
                T.ds_read_format(shared, fragment)
                T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    parameters = _state_parameters(artifact.kernel_source)
    assert int(parameters[13]) == 0
    assert int(parameters[16]) == int(unknown)


# L1 bypass target restrictions


@pytest.mark.parametrize("is_filter", [False, True])
@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("arch", ["gfx946", "gfx948"])
def test_bypass_reaches_tls_state(is_filter, bypass, arch):
    shape = (32, 3, 3, 32) if is_filter else (1, 4, 8, 32)

    @T.prim_func
    def main(A: T.Tensor(shape, "float16"), O: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            if is_filter:
                T.filter_load(A, shared, bypass_l1=bypass)
            else:
                T.img2col_load(A, shared, filter_size=1, padding=0, bypass_l1=bypass)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment)
            T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    if bypass and arch == "gfx946":
        with target, pytest.raises(Exception, match="gfx946 does not support BPS"):
            tl.lower(main, target=target, enable_device_compile=False)
        return
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    state = next(line for line in artifact.kernel_source.splitlines() if "img2col_load_state_b16<" in line)
    assert f", {int(bypass)}>" in state
    assert "ds_read_format" in artifact.kernel_source


@pytest.mark.parametrize("loader", [T.img2col_load, T.filter_load])
@pytest.mark.parametrize("invalid", [1, None, "true"])
def test_bypass_requires_compile_time_bool(loader, invalid):
    # Validate policy before consulting the buffer arguments.
    with pytest.raises(TypeError, match="bypass_l1 must be a compile-time bool"):
        loader(None, None, bypass_l1=invalid)


# Dynamic NHW descriptors


@pytest.mark.parametrize("dynamic_axes", [(0,), (1, 2), (0, 1, 2)])
def test_dynamic_nhw_constructor_and_shared_reduction_setup(dynamic_axes):
    dimensions = [
        tvm.tirx.Var(name, "int32") if index in dynamic_axes else extent
        for index, (name, extent) in enumerate(zip(("n", "h", "w"), (1, 8, 32)))
    ]
    n, h, w = dimensions

    @T.prim_func
    def main(A: T.Tensor((n, h, w, 64), "float16"), O: T.Tensor((32, 32), "float16")):
        T.assume(n > 0)
        T.assume(h > 0)
        T.assume(w > 0)
        with T.Kernel(4, threads=64) as block:
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            for channel in T.serial(2):
                T.img2col_load(
                    A,
                    shared,
                    filter_size=1,
                    padding=0,
                    coffset=channel,
                    output_coord=(block * 32 % w, block * 32 // w % h, block * 32 // (h * w)),
                )
                T.s_waitcnt(0, "vmcnt")
                T.ds_read_format(shared, fragment)
                T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    expected_dims = [0 if axis in dynamic_axes else int(extent) for axis, extent in enumerate(dimensions)]
    assert "img2col_load_state_b16<" + ", ".join(map(str, expected_dims + [64])) in source
    constructors = re.findall(r"_tl_tls_resource_\d+_t _tl_tls_resource_\d+\([^;]+;", source)
    assert len(constructors) == 1
    assert source.index(constructors[0]) < source.index("for (int channel")
    assert re.search(r", " + ", ".join(map(str, dimensions)) + r"\);$", constructors[0])
    assert "%" not in constructors[0] and "/" not in constructors[0]


def test_effectful_origin_keeps_runtime_dimensions_on_unhoisted_fallback():
    n, h, w = (tvm.tirx.Var(name, "int32") for name in ("n", "h", "w"))

    @T.prim_func
    def main(A: T.Tensor((n, h, w, 32), "float16"), O: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0, output_coord=(T.call_extern("int32", "mutable_origin"), 0, 0))
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment)
            T.copy(fragment, O)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target:
        artifact = tl.lower(main, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    assert "tl::tls::img2col_load_b16<0, 0, 0, 32" in source
    assert "mutable_origin()" in source and ", n, h, w);" in source
    assert "img2col_load_state_b16<" not in source


def test_dynamic_ic_is_rejected():
    channels = tvm.tirx.Var("channels", "int32")

    @T.prim_func
    def main(A: T.Tensor((1, 8, 32, channels), "float16"), O: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            T.img2col_load(A, shared, filter_size=1, padding=0)
            T.s_waitcnt(0, "vmcnt")
            T.ds_read_format(shared, fragment)
            T.copy(fragment, O)

    with pytest.raises(Exception, match="IC and filter dimensions must be static"):
        tl.lower(main, target={"kind": "hcu", "mcpu": "gfx946"}, enable_device_compile=False)


# TLS resource hoisting

tir = tvm.tirx
LOAD = "tl::tls::img2col_load_b16<test>"


def load(src, dst, ox=0, channel=0, sample=0, warp_offset=0, nhw=()):
    return tir.Evaluate(
        tir.Call(
            "handle",
            tvm.ir.Op.get("tirx.call_extern"),
            [LOAD, src, dst, ox, 0, 0, channel, sample, warp_offset, *nhw],
            {"tl.async_shared_write": tir.IntImm("int32", 1)},
        )
    )


def hoist(body, *params):
    module = tvm.IRModule({"main": tir.PrimFunc(list(params), body)})
    return transform.HoistTlsResource()(module)["main"].body


def externs(body, prefix):
    calls = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op.name == "tirx.call_extern" and node.args[0].value.startswith(prefix):
            calls.append(node)

    tir.stmt_functor.post_order_visit(body, visit)
    return calls


def loop(var, body):
    return tir.For(var, 0, 4, tir.ForKind.SERIAL, body)


def test_hoists_invariant_setup_but_keeps_dynamic_channel_sample_and_plane():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    m, k = tir.Var("m", "int32"), tir.Var("k", "int32")
    destination = tir.call_extern("handle", "stage_pointer", dst, k % 2)
    body = hoist(loop(m, loop(k, load(src, destination, m * 32, k, k // 2))), src, dst)
    assert isinstance(body, tir.For) and body.loop_var.same_as(m)
    assert isinstance(body.body, tir.SeqStmt)
    setup, reduction = body.body.seq
    assert setup.value.args[0].value.startswith("tl::tls::resource_init<")
    assert isinstance(reduction, tir.For) and reduction.loop_var.same_as(k)
    issue = externs(reduction, "tl::tls::async_load")[0]
    tvm.ir.assert_structural_equal(issue.args[2], destination)
    assert issue.args[3].same_as(k)
    tvm.ir.assert_structural_equal(issue.args[4], k // 2)
    assert int(issue.annotations["tl.async_shared_write"]) == 1
    assert not externs(reduction, "tl::tls::resource_init<")


def test_pipeline_calls_share_setup_and_pass_is_idempotent():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    k = tir.Var("k", "int32")
    body = hoist(tir.SeqStmt([load(src, dst), loop(k, load(src, dst, channel=k)), load(src, dst, sample=8)]), src, dst)
    setups = externs(body, "tl::tls::resource_init<")
    issues = externs(body, "tl::tls::async_load")
    assert len(setups) == 1 and len(issues) == 3
    assert all(str(issue.args[1]) == str(setups[0].args[1]) for issue in issues)
    tvm.ir.assert_structural_equal(hoist(body, src, dst), body)


def test_runtime_dimensions_are_cached_once_and_remain_setup_dependencies():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    n, h, w, k = (tir.Var(name, "int32") for name in ("n", "h", "w", "k"))
    # H depends on the outer loop, so setup may cross K but must stay in H.
    body = hoist(loop(h, loop(k, load(src, dst, channel=k, nhw=(n, h + 8, w)))), src, dst, n, w)
    assert isinstance(body, tir.For) and body.loop_var.same_as(h)
    setup, reduction = body.body.seq
    assert len(setup.value.args) == 10
    tvm.ir.assert_structural_equal(list(setup.value.args[-3:]), [n, h + 8, w])
    assert isinstance(reduction, tir.For) and reduction.loop_var.same_as(k)
    assert len(externs(reduction, "tl::tls::async_load")[0].args) == 5


def test_distinct_runtime_dimensions_do_not_share_setup():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    h, w = tir.Var("h", "int32"), tir.Var("w", "int32")
    body = hoist(
        tir.SeqStmt(
            [
                load(src, dst, nhw=(1, h, w)),
                load(src, dst, nhw=(1, w, h)),
                load(src, dst, nhw=(1, h, w)),
            ]
        ),
        src,
        dst,
        h,
        w,
    )
    assert len(externs(body, "tl::tls::resource_init<")) == 2


@pytest.mark.parametrize("scope", ["if", "while", "thread"])
def test_keeps_setup_inside_active_wave_scopes(scope):
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    tx, k = tir.Var("tx", "int32"), tir.Var("k", "int32")
    body = loop(k, load(src, dst, channel=k, warp_offset=1))
    if scope == "if":
        original = tir.IfThenElse(tx >= 64, body, None)
    elif scope == "while":
        original = tir.While(tx < 64, body)
    else:
        original = tir.AttrStmt(tir.IterVar(tvm.ir.Range(0, 128), tx, tir.IterVar.ThreadIndex, "threadIdx.x"), "thread_extent", 128, body)
    result = hoist(original, src, dst, tx)
    assert isinstance(result, type(original))
    inner = result.then_case if scope == "if" else result.body
    assert len(externs(inner, "tl::tls::resource_init<")) == 1
    assert isinstance(inner, tir.SeqStmt)
    assert isinstance(inner.seq[1], tir.For)


def test_setup_cannot_cross_flat_binding_of_source_or_origin():
    src, dst, alias = (tir.Var(name, "handle") for name in ("src", "dst", "alias"))
    k = tir.Var("k", "int32")
    body = hoist(tir.SeqStmt([tir.Bind(alias, src), loop(k, load(alias, dst, channel=k))]), src, dst)
    assert isinstance(body.seq[0], tir.Bind)
    assert len(externs(body.seq[1], "tl::tls::resource_init<")) == 1
    assert isinstance(body.seq[2], tir.For)


def test_distinct_vars_with_same_name_are_not_merged():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    a, b = tir.Var("origin", "int32"), tir.Var("origin", "int32")
    body = hoist(tir.SeqStmt([load(src, dst, a), load(src, dst, b)]), src, dst, a, b)
    assert len(externs(body, "tl::tls::resource_init<")) == 2


def test_effectful_origin_is_not_cached():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    k = tir.Var("k", "int32")
    body = loop(k, load(src, dst, tir.call_extern("int32", "mutable_origin")))
    tvm.ir.assert_structural_equal(hoist(body, src, dst), body)


def test_access_pointer_is_a_view_and_can_be_cached():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    k = tir.Var("k", "int32")
    pointer = tir.call_intrin("handle", "tirx.tvm_access_ptr", tir.type_annotation("float16"), src, 0, 256, 1)
    body = hoist(loop(k, load(pointer, dst, channel=k)), src, dst)
    assert isinstance(body, tir.SeqStmt)
    assert len(externs(body.seq[0], "tl::tls::resource_init<")) == 1
    assert isinstance(body.seq[1], tir.For)


def test_memory_loaded_origin_is_not_cached():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    origin = tir.decl_buffer((1,), "int32", name="origin")
    k = tir.Var("k", "int32")
    body = loop(k, load(src, dst, origin[0]))
    tvm.ir.assert_structural_equal(hoist(body, src, dst, origin.data), body)


def test_persistent_window_break_keeps_setup_after_guard():
    src, dst = tir.Var("src", "handle"), tir.Var("dst", "handle")
    k = tir.Var("k", "int32")
    stop = tir.Evaluate(tir.Call("handle", tvm.ir.Op.get("tl.loop_break"), []))
    guard = tir.IfThenElse(k >= 3, stop, None)
    body = hoist(loop(k, tir.SeqStmt([guard, load(src, dst, channel=k)])), src, dst)
    assert isinstance(body, tir.For)
    assert isinstance(body.body.seq[0], tir.IfThenElse)
    assert len(externs(body.body.seq[1], "tl::tls::resource_init<")) == 1


def test_mls_is_untouched():
    src = tir.Var("src", "handle")
    body = tir.Evaluate(tir.call_extern("handle", "tl::mls::mls_load_tile<test>", src))
    tvm.ir.assert_structural_equal(hoist(body, src), body)


# TLS commit/wait ownership


def _tls_async_program(kind, stages=0, annotations=None):
    @T.prim_func
    def main(X: T.Tensor((1, 4, 8, 32), "float16"), W: T.Tensor((32, 1, 1, 32), "float16"), O: T.Tensor((32, 32), "float16")):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((32, 32), "float16")
            fragment = T.alloc_fragment((32, 32), "float16")
            for _ in T.Pipelined(3, num_stages=stages):
                if kind == "img2col":
                    T.img2col_load(X, shared, filter_size=1, padding=0, annotations=annotations)
                else:
                    T.filter_load(W, shared, annotations=annotations)
                T.ds_read_format(shared, fragment)
                T.copy(fragment, O)

    return main


@pytest.mark.parametrize("kind", ["img2col", "filter"])
@pytest.mark.parametrize("disable_sync", [False, True])
@pytest.mark.parametrize("annotation", [None, 0, 1])
def test_tls_standalone_groups_and_waits(kind, disable_sync, annotation):
    # Construct outside PassContext: compilation config decides the default.
    annotations = None if annotation is None else {"no_implicit_async_commit_wait": annotation}
    program = _tls_async_program(kind, annotations=annotations)
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    with target, tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": disable_sync}):
        source = tl.lower(program, target=target, enable_device_compile=False).kernel_source
    expected_commit = annotation != 1
    assert source.count("tl::cp_async_commit()") == int(expected_commit)
    assert source.count("tl::cp_async_wait<0>()") == int(expected_commit and not disable_sync)
    assert "tl::async_gld_fence(" not in source
    assert ("__syncthreads()" in source) == (not disable_sync)


@pytest.mark.parametrize("kind", ["img2col", "filter"])
@pytest.mark.parametrize("stages", [1, 2])
def test_tls_pipeline_groups_follow_threadsync_setting(kind, stages):
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    program = _tls_async_program(kind, stages)
    counts = []
    for disable_sync in (False, True):
        with target, tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": disable_sync}):
            source = tl.lower(program, target=target, enable_device_compile=False).kernel_source
        counts.append((source.count("tl::cp_async_commit()"), source.count("tl::cp_async_wait<")))
    assert counts[0] == counts[1]
    assert all(count > 0 for count in counts[0])


# Native template code generation


@pytest.mark.parametrize(
    "arch,kind",
    [(arch, "none") for arch in ("gfx938", "gfx946", "gfx948")]
    + [(arch, kind) for arch in ("gfx946", "gfx948") for kind in ("direct", "resource_init", "async_load")],
)
def test_tls_header_is_included_only_when_used(arch, kind):
    """Plain kernels avoid TLS dependencies; both TLS lowering paths include them."""
    if kind == "none":
        body = tir.Evaluate(0)
    elif kind == "direct":
        body = tir.Evaluate(tir.call_extern("handle", "tl::tls::img2col_load_b16<TestState>"))
    elif kind == "resource_init":
        body = tir.Evaluate(tir.call_extern("handle", "tl::tls::resource_init<TestState>", "state", 0, 0, 0, 0, 0))
    else:
        body = tir.Evaluate(tir.call_extern("handle", "tl::tls::async_load", "state", 0, 0, 0))
    func = tir.PrimFunc([], body).with_attr({"global_symbol": "test_tls_include", "calling_conv": 2})
    build = tvm.get_global_func("target.build.tilelang_hcu_without_compile")
    source = build(tvm.IRModule({"main": func}), tvm.target.Target({"kind": "hcu", "mcpu": arch})).inspect_source()
    assert ("#include <tl_templates/hcu/tls/tls_img2col.hpp>" in source) == (kind != "none")


def _compile_assembly(source, arch="gfx946", expected_error=None):
    compiler = shutil.which(get_hcu_compiler())
    if compiler is None:
        pytest.skip("HCU offload compiler is required")
    template_path = Path(__file__).resolve().parents[3] / "src"
    output = source.with_suffix(".s")
    result = subprocess.run(
        [
            compiler,
            f"--offload-arch={arch}",
            "-O3",
            "-std=c++17",
            "--cuda-device-only",
            "-S",
            f"-I{template_path}",
            *get_hcu_compile_flags(arch),
            str(source),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if expected_error is not None:
        assert result.returncode != 0
        assert expected_error in result.stderr
        return ""
    assert result.returncode == 0, result.stderr
    return output.read_text()


@pytest.mark.parametrize("arch", ["gfx946", "gfx948"])
@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("samples", [1, 2])
def test_tls_bypass_constant_branch(tmp_path, arch, bypass, samples):
    source = tmp_path / "tls_bypass.cpp"
    source.write_text(
        f"""#include <hip/hip_runtime.h>
#include <tl_templates/hcu/common.h>
#include <tl_templates/hcu/tls/tls_img2col.hpp>
extern "C" __global__ void bypass_probe(const half_t* src) {{
  extern __shared__ __align__(1024) unsigned char smem[];
  using State = tl::tls::img2col_load_state_b16<32, 3, 3, 32,
      tl::sequence<32, {32 * samples}>, tl::sequence<32, 32>, 1, 1,
      tl::hcu_target_enum::{arch}, 3, 0, 1, 1, true, {samples}, true, false, {str(bypass).lower()}>;
  State state(src, 0, 0, 0, 0);
  state.issue(smem, 0, 4);
}}
"""
    )
    if bypass and arch == "gfx946":
        _compile_assembly(source, arch, expected_error="gfx946 does not support BPS")
        return
    assembly = _compile_assembly(source, arch)
    loads = re.findall(r"^\s*tensor_load\s+[^\n]+", assembly, re.MULTILINE)
    assert len(loads) == samples
    assert all(("bps" in load) == bypass for load in loads)
    assert not re.search(r"^\s*s_(cbranch|branch)", assembly, re.MULTILINE)
    # Kernel argument loads need lgkmcnt waits in the prologue. The TLS
    # template itself must not add a VMEM wait, commit or group wait.
    assert not re.search(r"^\s*s_waitcnt\s+vmcnt", assembly, re.MULTILINE)
    if bypass:
        # HIP also instantiates device templates while parsing the host pass,
        # where __gfx948__ is absent. Target guards must not reject that pass.
        result = subprocess.run(
            [
                shutil.which(get_hcu_compiler()),
                f"--offload-arch={arch}",
                "-O3",
                "-std=c++17",
                f"-I{Path(__file__).resolve().parents[3] / 'src'}",
                *get_hcu_compile_flags(arch),
                str(source),
                "-c",
                "-o",
                str(source.with_suffix(".o")),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("operands", ["cta", "wave_origin", "wave_issue"])
@pytest.mark.parametrize("sample_num", [1, 2])
def test_tls_template_keeps_descriptor_math_scalar(tmp_path, operands, sample_num):
    # Non-power-of-two H/W expose division/remainder math. threadIdx/64 is
    # wave-uniform but LLVM initially treats it as divergent. S# must still
    # use SGPRs, and scalarizing before packing avoids unnecessary vector ALU work.
    pixel = "static_cast<int>(blockIdx.y) * 32"
    if operands == "wave_origin":
        pixel += " + static_cast<int>(threadIdx.x / 64) * 64"
    channel, sample = "iteration & 3", "(iteration / 4) * 2"
    if operands == "wave_issue":
        channel = "(iteration + static_cast<int>(threadIdx.x / 64)) & 3"
        sample += " + static_cast<int>(threadIdx.x / 64)"
    source = tmp_path / "tls.cpp"
    source.write_text(
        f"""#include <hip/hip_runtime.h>
#include <tl_templates/hcu/common.h>
#include <tl_templates/hcu/tls/tls_img2col.hpp>
extern "C" __global__ void __launch_bounds__(128) tls_probe(const half_t* src) {{
  extern __shared__ __align__(1024) unsigned char smem[];
  const int pixel = {pixel};
  using State = tl::tls::img2col_load_state_b16<2, 7, 11, 128,
      tl::sequence<32, 64>, tl::sequence<32, 32>, 1, 2,
      tl::hcu_target_enum::gfx946, 3, 1, 1, 1, true, {sample_num}>;
  State state(src, pixel % 11, (pixel / 11) % 7, pixel / 77, 0);
  #pragma unroll 1
  for (int iteration = 0; iteration < 16; ++iteration) {{
    state.issue(smem + (iteration & 1) * 4096, {channel}, {sample});
  }}
}}
"""
    )
    assembly = _compile_assembly(source)
    loads = re.findall(r"^\s*tensor_load\s+([^\n]+)", assembly, re.MULTILINE)
    assert loads and all(re.match(r"s\[\d+:\d+\]\s+s\[\d+:\d+\]\s+s\d+", args) for args in loads)
    vector_ops = re.findall(r"^\s+(v_\w+)\s", assembly, re.MULTILINE)
    if operands == "cta":
        # The isolated producer has no lane-dependent math. Reading a lane
        # into an SGPR remains necessary; wave-id division should use SALU.
        assert not [op for op in vector_ops if not op.startswith(("v_read", "v_mov"))]
    elif operands == "wave_origin":
        # Recompose the linear pixel before readfirstlane so coordinate
        # div/rem pairs fold. Remaining /11 and /77 decoding must use SALU.
        assert not any("mul" in op or "rcp" in op or "div" in op for op in vector_ops)


@pytest.mark.parametrize(
    "mode,filter_size",
    [("checked", 3), ("proven", 3), ("constant", 1), ("constant", 3), ("constant", 5), ("constant", 7)],
)
@pytest.mark.parametrize("requests", [1, 4])
@pytest.mark.parametrize("is_filter", [False, True])
def test_tls_sample_guard_is_independent_of_immediate_dispatch(tmp_path, mode, filter_size, requests, is_filter):
    source = tmp_path / "tls_sample.cpp"
    constant_tap = filter_size * filter_size // 2
    sample = str(constant_tap) if mode == "constant" else "sample"
    check = "true" if mode == "checked" else "false"
    source.write_text(
        f"""#include <hip/hip_runtime.h>
#include <tl_templates/hcu/common.h>
#include <tl_templates/hcu/tls/tls_img2col.hpp>
extern "C" __global__ void __launch_bounds__(64)
tls_sample(const half_t* src, int sample) {{
  extern __shared__ __align__(1024) unsigned char smem[];
  using State = tl::tls::img2col_load_state_b16<1, 8, 8, 32,
      tl::sequence<{32 * requests}, 32>, tl::sequence<32, 32>, 1, 1,
      tl::hcu_target_enum::gfx946, {filter_size}, 1, 1, 1, true, 1, {str(is_filter).lower()}, {check}>;
  State state(src, 0, 0, 0, 0);
  state.issue(smem, 0, {sample});
}}
"""
    )
    assembly = _compile_assembly(source)
    loads = re.findall(r"^\s*tensor_load\s+[^\n]+", assembly, re.MULTILINE)
    compares = re.findall(r"^\s*s_cmp_\w+\s+([^\n]+)", assembly, re.MULTILINE)
    if mode == "constant":
        assert len(loads) == requests
        if constant_tap:
            assert all(f"samp_idx:{constant_tap}" in load for load in loads)
        else:
            assert not any(re.search(r"samp_idx:[1-9]", load) for load in loads)
        # The builtin may retain an LDS-pointer select. There must be no
        # sample-dependent control flow or extra tensor-load cases.
        assert not re.search(r"^\s*s_cbranch_", assembly, re.MULTILINE)
    else:
        assert len(loads) == 9 * requests
        # Range checks canonicalize to unsigned sample>8 / sample<9;
        # the immediate selection only compares interior tap IDs.
        guards = [args for args in compares if re.search(r",\s*(8|9)\s*$", args)]
        assert bool(guards) == (mode == "checked"), compares


# Convolution correctness and known model failures


def _known_tls_model_failure(reason):
    """Known model failures are opt-in reproductions, disabled by default."""
    return (
        pytest.mark.skipif(
            os.environ.get("TL_RUN_KNOWN_TLS_FAILURES") != "1",
            reason="Known gfx946 model failure (disabled by default): " + reason + "; set TL_RUN_KNOWN_TLS_FAILURES=1 to reproduce",
        ),
        pytest.mark.xfail(
            condition=bool(os.environ.get("PMD_PATH")),
            strict=True,
            raises=AssertionError,
            reason=reason,
        ),
    )


def _require_gfx946():
    if not torch.cuda.is_available():
        pytest.skip("requires a gfx946 device or model")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if arch != "gfx946":
        pytest.skip("requires gfx946")


def _assert_tls_b8_matches(actual, expected):
    try:
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    except AssertionError:
        maps = Path("/proc/self/maps")
        if os.environ.get("TL_RUN_KNOWN_TLS_FAILURES") != "1" and maps.is_file() and "/libgem5" in maps.read_text():
            pytest.xfail("gfx946 PMD can leave LDS untouched after native B8 tensor_load")
        raise


@pytest.mark.parametrize(
    "dtype,channels,coffset,samples,threads,atom_m,read_start",
    [
        ("int8", 64, 0, 1, 64, 32, 0),
        ("int8", 64, 0, 1, 128, 16, 0),
        ("int8", 96, 1, 2, 128, 32, 0),
        ("int8", 64, 0, 1, 64, 32, 16),
        ("uint8", 96, 1, 2, 128, 32, 0),
        ("bfloat16", 48, 1, 2, 128, 32, 0),
    ],
)
def test_tls_input_and_filter_readback(dtype, channels, coffset, samples, threads, atom_m, read_start):
    _require_gfx946()
    h, w, pixels, features = 4, 8, 32, 24
    bits = tvm.DataType(dtype).bits
    channels_per_request = 64 * 8 // bits
    block_k = channels_per_request * samples
    read_pixels = pixels - read_start
    first_tap, first_feature = 3, 8

    @T.prim_func
    def main(
        A: T.Tensor((1, h, w, channels), dtype),
        B: T.Tensor((features, 3, 3, channels), dtype),
        AO: T.Tensor((read_pixels, block_k), dtype),
        BO: T.Tensor((read_pixels, block_k), dtype),
    ):
        with T.Kernel(1, threads=threads):
            a_shared = T.alloc_shared((pixels, block_k), dtype)
            b_shared = T.alloc_shared((pixels, block_k), dtype)
            a_fragment = T.alloc_fragment((read_pixels, block_k), dtype)
            b_fragment = T.alloc_fragment((read_pixels, block_k), dtype)
            T.img2col_load(A, a_shared, coffset=coffset, sample_idx=first_tap, sample_num=samples)
            T.filter_load(B, b_shared, output_channel=first_feature, coffset=coffset, sample_idx=first_tap, sample_num=samples)
            T.ds_read_format(a_shared[read_start:pixels, :], a_fragment)
            T.ds_read_format(b_shared[read_start:pixels, :], b_fragment)
            T.copy(a_fragment, AO)
            T.copy(b_fragment, BO)

    # Generate data on the CPU to keep random-number kernels out of the PMD.
    torch_dtype = getattr(torch, dtype)
    a = ((torch.arange(h * w * channels) * 43 + 19) % 251 - 125).to(torch_dtype).reshape(1, h, w, channels)
    b = ((torch.arange(features * 9 * channels) * 29 + 71) % 253 - 126).to(torch_dtype).reshape(features, 3, 3, channels)
    a_ref = torch.zeros((pixels, block_k), dtype=torch_dtype)
    b_ref = torch.zeros_like(a_ref)
    channel = coffset * channels_per_request
    valid = min(channels - channel, channels_per_request)
    for sample in range(samples):
        fy, fx = divmod(first_tap + sample, 3)
        start_k = sample * channels_per_request
        ks = slice(start_k, start_k + valid)
        for pixel in range(pixels):
            y, x = divmod(pixel, w)
            iy, ix = y + fy - 1, x + fx - 1
            if 0 <= iy < h and 0 <= ix < w:
                a_ref[pixel, ks] = a[0, iy, ix, channel : channel + valid]
        b_ref[: features - first_feature, ks] = b[first_feature:, fy, fx, channel : channel + valid]
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    kernel = tl.compile(main, target=target, out_idx=[2, 3])
    source = kernel.get_kernel_source()
    assert f"tl::tls::img2col_load_state_b{bits}<" in source
    assert f"tl::sequence<{pixels}, {block_k}>, tl::sequence<{atom_m}, {channels_per_request}>" in source
    a_out, b_out = kernel(a.cuda(), b.cuda())
    if bits == 8:
        _assert_tls_b8_matches(a_out, a_ref[read_start:])
        _assert_tls_b8_matches(b_out, b_ref[read_start:])
    else:
        torch.testing.assert_close(a_out.cpu(), a_ref[read_start:], atol=0, rtol=0)
        torch.testing.assert_close(b_out.cpu(), b_ref[read_start:], atol=0, rtol=0)


@pytest.mark.parametrize("stages", [0, 2])
def test_tls_b8_int32_convolution(stages):
    _require_gfx946()
    h, w, channels, features = 4, 8, 64, 32

    @T.prim_func
    def main(
        A: T.Tensor((1, h, w, channels), "int8"),
        B: T.Tensor((features, 3, 3, channels), "int8"),
        O: T.Tensor((h * w, features), "int32"),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((h * w, channels), "int8")
            b_shared = T.alloc_shared((features, channels), "int8")
            accum = T.alloc_fragment((h * w, features), "int32")
            T.clear(accum)
            for tap in T.Pipelined(9, num_stages=stages):
                T.img2col_load(A, a_shared, sample_idx=tap)
                T.filter_load(B, b_shared, sample_idx=tap)
                T.gemm(a_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, O)

    a = ((torch.arange(h * w * channels) * 17 + 5) % 41 - 20).to(torch.int8).reshape(1, h, w, channels)
    b = ((torch.arange(features * 9 * channels) * 7 + 11) % 29 - 14).to(torch.int8).reshape(features, 3, 3, channels)
    padded = torch.nn.functional.pad(a.to(torch.int32), (0, 0, 1, 1, 1, 1))
    reference = torch.zeros((h * w, features), dtype=torch.int32)
    for fy in range(3):
        for fx in range(3):
            activations = padded[:, fy : fy + h, fx : fx + w].reshape(h * w, channels)
            reference += activations @ b[:, fy, fx].to(torch.int32).T
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    kernel = tl.compile(main, target=target, out_idx=[2])
    assert "tl::tls::img2col_load_state_b8<" in kernel.get_kernel_source()
    _assert_tls_b8_matches(kernel(a.cuda(), b.cuda()), reference)


@pytest.mark.parametrize("block_n", [128, 256])
@pytest.mark.parametrize(
    "batch,filter_size,channels,block_k,features,persistent_blocks,k_stagger_groups",
    [
        (1, 1, 64, 128, 272, 48, 0),
        (9, 3, 192, 128, 272, 48, 0),
        (9, 3, 128, 128, 273, 48, 0),
        (9, 3, 128, 64, 273, 48, 0),
        (13, 1, 64, 128, 272, 1, 0),
        (13, 3, 128, 128, 273, 2, 0),
        (13, 3, 256, 128, 273, 2, 0),
        (25, 1, 640, 128, 272, 5, 4),
    ],
)
def test_tls_b8_fused_conv_bias_relu(batch, filter_size, channels, block_k, features, persistent_blocks, k_stagger_groups, block_n):
    _require_gfx946()
    h, w = 3, 8
    padding = filter_size // 2
    rng = torch.Generator().manual_seed(321)
    a = torch.randint(-19, 20, (batch, h, w, channels), dtype=torch.int8, generator=rng)
    b = torch.randint(-13, 14, (features, filter_size, filter_size, channels), dtype=torch.int8, generator=rng)
    activation_scale = torch.tensor(1 / 32, dtype=torch.float32)
    weight_scale = torch.arange(1, features + 1, dtype=torch.float32) / 128
    bias = (torch.arange(features, dtype=torch.float32) - features // 2) / 4

    # Integer products and sums are exactly representable by FP32 at this size.
    accum = torch.nn.functional.conv2d(a.permute(0, 3, 1, 2).float(), b.permute(0, 3, 1, 2).float(), padding=padding)
    expected = torch.relu(accum.permute(0, 2, 3, 1) * (activation_scale * weight_scale) + bias).half()
    assert 0 < torch.count_nonzero(expected) < expected.numel()
    actual = conv2d_int8_bias_relu(
        a.cuda(),
        b.cuda(),
        activation_scale.cuda(),
        weight_scale.cuda(),
        bias.cuda(),
        block_N=block_n,
        block_K=block_k,
        num_persistent_blocks=persistent_blocks,
        k_stagger_groups=k_stagger_groups,
    )
    _assert_tls_b8_matches(actual, expected)


@pytest.mark.parametrize(
    "batch,filter_size,channels,features,block_n,persistent_blocks,use_dsl_matrix_store",
    [
        (4, 1, 256, 256, 256, 48, False),
        (4, 3, 128, 128, 128, 48, False),
        pytest.param(4, 3, 96, 128, 128, 48, False, id="tls-inline-3x3"),
        pytest.param(5, 1, 128, 128, 128, 1, False, id="inline-m-tail"),
        pytest.param(4, 1, 128, 135, 128, 1, False, id="inline-oc-tail"),
        pytest.param(5, 1, 160, 135, 128, 1, False, id="mls-input-ic-tail"),
        (5, 1, 128, 273, 256, 1, False),
        (1, 3, 64, 135, 128, 1, False),
        (8, 3, 128, 384, 128, 2, False),
        pytest.param(4, 1, 256, 256, 256, 48, True, id="dsl-1x1"),
        pytest.param(8, 3, 128, 384, 128, 2, True, id="dsl-3x3-changing-oc"),
        pytest.param(5, 1, 128, 273, 256, 1, True, id="dsl-tails"),
        pytest.param(5, 3, 96, 135, 128, 1, True, id="tls-dsl-tails"),
    ],
)
def test_tls_b8_fused_conv_requant(batch, filter_size, channels, features, block_n, persistent_blocks, use_dsl_matrix_store):
    _require_gfx946()
    rng = torch.Generator().manual_seed(321)
    a = torch.randint(-7, 8, (batch, 8, 8, channels), dtype=torch.int8, generator=rng)
    b = torch.randint(-7, 8, (features, filter_size, filter_size, channels), dtype=torch.int8, generator=rng)
    scale = torch.tensor([1 / 32], dtype=torch.float32)
    weight_scale = torch.arange(1, features + 1, dtype=torch.float32) / 256
    bias = torch.arange(features, dtype=torch.float32) / 16 - 4
    output_inv_scale = torch.tensor(8.0)
    # These channels cover ReLU, nearest-even ties and the upper saturation bound.
    b[:8].zero_()
    bias[:8] = torch.tensor([-1.0, 0.5, 1.5, 2.5, 3.5, 126.5, 127.5, 200.0]) / output_inv_scale
    accum = torch.nn.functional.conv2d(
        a.permute(0, 3, 1, 2).float(),
        b.permute(0, 3, 1, 2).float(),
        padding=filter_size // 2,
    ).permute(0, 2, 3, 1)
    expected = ((accum * (scale * weight_scale) + bias).relu() * output_inv_scale).round().clamp_(0, 127).to(torch.int8)
    assert expected[0, 0, 0, :8].tolist() == [0, 0, 2, 2, 4, 126, 127, 127]
    actual = conv2d_int8_bias_relu(
        a.cuda(),
        b.cuda(),
        scale.cuda(),
        weight_scale.cuda(),
        bias.cuda(),
        output_inv_scale=output_inv_scale.cuda(),
        block_N=block_n,
        num_persistent_blocks=persistent_blocks,
        use_dsl_matrix_store=use_dsl_matrix_store,
    )
    _assert_tls_b8_matches(actual, expected)


def test_tls_b8_inline_store_bounds():
    _require_gfx946()
    rows, channels, features = 37, 64, 67
    kernel = tl.compile(
        conv_int8_bias_relu.get_tir(1, 1, rows, channels, features, kernel_size=1, block_N=128, num_persistent_blocks=1, requantize=True),
        out_idx=[],
        target={"kind": "hcu", "mcpu": "gfx946"},
        execution_backend="cython",
        pass_configs=conv_int8_bias_relu.pass_configs,
    )
    assert "int8_conv::requant_store<128, 128, 1, 1>" in kernel.get_kernel_source()
    a = torch.zeros((1, 1, rows, channels), dtype=torch.int8)
    b = torch.zeros((features, 1, 1, channels), dtype=torch.int8)
    scales = torch.ones(features, dtype=torch.float32)
    scale = torch.ones(1, dtype=torch.float32)
    bias = torch.arange(1, features + 1, dtype=torch.float32)
    expected = bias.to(torch.int8).expand(rows, features)
    # Reserve space for the whole unmasked tile to detect writes past O.
    backing = torch.full((256 * features + 128,), -123, dtype=torch.int8)
    device_backing = backing.cuda()
    output = device_backing[: rows * features].view(rows, features)
    kernel(a.cuda(), b.cuda(), scale.cuda(), scales.cuda(), bias.cuda(), scale.cuda(), output)
    _assert_tls_b8_matches(output, expected)
    torch.testing.assert_close(device_backing[rows * features :].cpu(), backing[rows * features :], atol=0, rtol=0)


@pytest.mark.parametrize(
    "relay,dtype,accum_dtype,arch,lts,error",
    [
        (False, "int8", "int32", "gfx946", 1, None),
        (True, "int8", "int32", "gfx946", 1, None),
        (False, "float8_e4m3fn", "float32", "gfx946", 1, None),
        (True, "float8_e4m3fn", "float32", "gfx946", 1, None),
        pytest.param(True, "int8", "int32", "gfx946", 0, None, id="gfx946-int8-lts0"),
        pytest.param(False, "float8_e4m3fn", "float32", "gfx946", 0, None, id="gfx946-fp8-lts0"),
        pytest.param(False, "int8", "int32", "gfx92a", 0, None, id="gfx92a-int8-lts0"),
        pytest.param(False, "float8_e4m3fn", "float32", "gfx92a", 0, None, id="gfx92a-fp8-lts0"),
        pytest.param(False, "float16", "float32", "gfx946", 1, "requires an 8-bit LDS format", id="reject-b16"),
        pytest.param(False, "int8", "int32", "gfx938", 1, "requested transposed B8 Alt4 DS read", id="reject-gfx938-transposed"),
        pytest.param(False, "int8", "int32", "gfx92a", 1, "target with MMAC LTS", id="reject-gfx92a-mmac"),
    ],
)
def test_b8_alt4_gemm_warp_recompute(relay, dtype, accum_dtype, arch, lts, error):
    if error is None and arch == "gfx946":
        _require_gfx946()
    element_bits = 16 if dtype == "float16" else 8
    descriptor = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(32, 512 // element_bits, True, 1, element_bits)
    mls_annotations = {"tl.mls_lds_descriptor": descriptor, "no_implicit_async_commit_wait": 1}
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": lts}

    @T.prim_func
    def main(A: T.Tensor((16, 64), dtype), B: T.Tensor((64, 64), dtype), C: T.Tensor((16, 64), accum_dtype)):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((64, 64), dtype)
            a = T.alloc_fragment((16, 64), dtype)
            b = T.alloc_fragment((64, 64), dtype)
            c = T.alloc_fragment((16, 64), accum_dtype)
            if T.get_thread_binding() < 64:
                T.matrix_load(B, shared, annotations=mls_annotations)
                T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            T.copy(A, a)
            T.ds_read_format(shared, b, alt=4)
            if relay:
                b_copy = T.alloc_fragment((64, 64), dtype)
                T.copy(b, b_copy)
            else:
                b_copy = b
            T.gemm(a, b_copy, c, transpose_B=True, policy=T.GemmWarpPolicy.FullCol, clear_accum=True, annotations=mmac_annotations)
            T.copy(c, C)

    target = tvm.target.Target({"kind": "hcu", "mcpu": arch})
    compile_args = dict(
        out_idx=[2],
        target=target,
        execution_backend="cython",
        pass_configs={tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
    )
    if error is not None:
        error_type = ValueError if arch == "gfx92a" else tvm.error.InternalError
        with pytest.raises(error_type, match=error):
            tl.compile(main, **compile_args)
        return
    kernel = tl.compile(main, **compile_args)
    source = kernel.get_kernel_source()
    cpp_dtype = "int8_t" if dtype == "int8" else "tl::fp8_t"
    assert f"4, 4, 1, {cpp_dtype}, 4, true, tl::hcu_target_enum::{arch}, {cpp_dtype}, 8, 8, 64>" in source
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != arch:
        return
    rng = torch.Generator().manual_seed(321)
    torch_dtype = getattr(torch, dtype)
    a = torch.randint(-7, 8, (16, 64), generator=rng).to(torch_dtype)
    b = torch.randint(-7, 8, (64, 64), generator=rng).to(torch_dtype)
    ref_dtype = getattr(torch, accum_dtype)
    torch.testing.assert_close(kernel(a.cuda(), b.cuda()).cpu(), a.to(ref_dtype) @ b.to(ref_dtype).T, rtol=0, atol=0)


@pytest.mark.parametrize(
    "arch,tile_n,tile_k,lts",
    [
        ("gfx938", 64, 16, 1),
        ("gfx92a", 64, 32, 0),
        ("gfx946", 64, 16, 0),
        ("gfx946", 64, 32, 1),
        ("gfx946", 128, 16, 1),
        ("gfx948", 64, 32, 1),
    ],
)
def test_b8_alt4_gemm_non_transposed(arch, tile_n, tile_k, lts):
    n = max(64, tile_n)
    descriptor = tvm.get_global_func("tl.MakeMlsLdsDescriptor")(tile_n, tile_k, False, 1, 8)
    mls_annotations = {"tl.mls_lds_descriptor": descriptor, "no_implicit_async_commit_wait": 1}
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": lts}

    @T.prim_func
    def main(A: T.Tensor((16, 64), "int8"), B: T.Tensor((64, n), "int8"), C: T.Tensor((16, n), "int32")):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((64, n), "int8")
            a = T.alloc_fragment((16, 64), "int8")
            b = T.alloc_fragment((64, n), "int8")
            c = T.alloc_fragment((16, n), "int32")
            if T.get_thread_binding() < 64:
                T.matrix_load(B, shared, annotations=mls_annotations)
                T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            T.copy(A, a)
            T.ds_read_format(shared, b, alt=4)
            T.gemm(a, b, c, policy=T.GemmWarpPolicy.FullCol, clear_accum=True, annotations=mmac_annotations)
            T.copy(c, C)

    compile_args = dict(
        out_idx=[2],
        target={"kind": "hcu", "mcpu": arch},
        execution_backend="cython",
        pass_configs={tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
    )
    if arch == "gfx938":
        with pytest.raises(tvm.error.InternalError, match="cannot read the default MLS LDS packing"):
            tl.compile(main, **compile_args)
        return
    kernel = tl.compile(main, **compile_args)
    assert f"int8_t, 4, false, tl::hcu_target_enum::{arch}, int8_t, 8, 8," in kernel.get_kernel_source()
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != arch:
        return
    rng = torch.Generator().manual_seed(321)
    a = torch.randint(-7, 8, (16, 64), dtype=torch.int8, generator=rng)
    b = torch.randint(-7, 8, (64, n), dtype=torch.int8, generator=rng)
    torch.testing.assert_close(kernel(a.cuda(), b.cuda()).cpu(), a.int() @ b.int(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "alt,relay,lts",
    [(2, False, 1), (2, True, 1), (4, False, 1), (4, True, 1), (4, False, 0), (4, True, 0)],
)
def test_b8_tls_filter_gemm_interleave(alt, relay, lts):
    _require_gfx946()
    channels, features, block_k, block_n = 96, 57, 128, 64
    tls_annotations = {"no_implicit_async_commit_wait": 1}

    @T.prim_func
    def main(
        A: T.Tensor((16, block_k), "int8"),
        B: T.Tensor((features, 3, 3, channels), "int8"),
        C: T.Tensor((16, block_n), "int32"),
    ):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((block_n, block_k), "int8")
            a = T.alloc_fragment((16, block_k), "int8")
            b = T.alloc_fragment((block_n, block_k), "int8")
            c = T.alloc_fragment((16, block_n), "int32")
            if T.get_thread_binding() < 64:
                T.filter_load(B, shared, sample_idx=1, annotations=tls_annotations)
                T.s_waitcnt(0, "vmcnt")
            T.sync_threads()
            T.copy(A, a)
            T.ds_read_format(shared, b, alt=alt)
            if relay:
                b_copy = T.alloc_fragment((block_n, block_k), "int8")
                T.copy(b, b_copy)
            else:
                b_copy = b
            T.gemm(
                a,
                b_copy,
                c,
                transpose_B=True,
                policy=T.GemmWarpPolicy.FullCol,
                clear_accum=True,
                annotations={"tl.hcu_mmac_lit": 0, "trans_c": lts},
            )
            T.copy(c, C)

    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    compile_args = dict(target=target, out_idx=[2], pass_configs={tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True})
    kernel = tl.compile(main, **compile_args)
    source = kernel.get_kernel_source()
    assert "tl::tls::img2col_load_state_b8<57, 3, 3, 96, tl::sequence<64, 128>, tl::sequence<32, 64>" in source
    assert "ds_read_format_tensor_b<tl::sequence<64, 128>, tl::sequence<64, 128>, tl::sequence<32, 64>" in source
    assert f"int8_t, {alt}, true, tl::hcu_target_enum::gfx946" in source
    rng = torch.Generator().manual_seed(321)
    a = torch.randint(-7, 8, (16, block_k), dtype=torch.int8, generator=rng)
    b = torch.randint(-7, 8, (features, 3, 3, channels), dtype=torch.int8, generator=rng)
    expected = torch.zeros((16, block_n), dtype=torch.int32)
    expected[:, :features] = a[:, :channels].int() @ b[:, 0, 1, :].int().T
    _assert_tls_b8_matches(kernel(a.cuda(), b.cuda()), expected)


def _input_shape(filter_size, stride, dilation, padding, align):
    # Produce OH=4, OW=5, with output M and OC tails. Odd dimensions expose
    # the current PMD stride=2 carry issue; aligned cases preserve OH/OW.
    h = 3 * stride + dilation * (filter_size - 1) + 1 - 2 * padding
    w = 4 * stride + dilation * (filter_size - 1) + 1 - 2 * padding
    h, w = max(h, 3), max(w, 3)
    if align:
        h += (-h) % stride
        w += (-w) % stride
    return h, w


@pytest.mark.parametrize("filter_size", [1, 3, 5, 7])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("dilation", [1, 2, 3])
@pytest.mark.parametrize("stages", [0, 1, 2])
def test_tls_convolution_parameters(filter_size, stride, dilation, stages):
    _require_gfx946()
    padding = filter_size // 2
    h, w = _input_shape(filter_size, stride, dilation, padding, align=True)
    run_case(
        32,
        32,
        128,
        filter_size,
        padding,
        channels=64,
        sample_num=min(2, filter_size**2),
        features=48,
        num_stages=stages,
        stride=stride,
        dilation=dilation,
        h=h,
        w=w,
    )


@pytest.mark.parametrize(
    "filter_size,padding",
    [
        pytest.param(
            f,
            p,
            marks=_known_tls_model_failure(
                "large-padding cases mis-map nonzero output origins; TLS-only readback reproduces",
            )
            # Observed failures for this stride=2/dilation=2 sweep, not an
            # ISA padding restriction. Reproductions require explicit opt-in.
            if p > f - 1
            else (),
        )
        for f in (1, 3, 5, 7)
        for p in (0, 1, 2, 3)
    ],
)
@pytest.mark.parametrize("stages", [0, 1, 2])
def test_tls_convolution_padding_and_ic16(filter_size, padding, stages):
    _require_gfx946()
    h, w = _input_shape(filter_size, 2, 2, padding, align=True)
    run_case(
        16,
        32,
        64,
        filter_size,
        padding,
        channels=16,
        sample_num=min(4, filter_size**2),
        features=48,
        num_stages=stages,
        stride=2,
        dilation=2,
        h=h,
        w=w,
    )


@pytest.mark.parametrize(
    "stages",
    [
        pytest.param(
            stage,
            marks=_known_tls_model_failure(
                "TLS stride=2 carries incorrectly across odd H/W; coordinate probe reproduces without GEMM",
            ),
        )
        for stage in (0, 1, 2)
    ],
)
def test_tls_convolution_stride2_odd_input(stages):
    _require_gfx946()
    # Preserve the failing shape explicitly; do not round it to a passing one.
    run_case(32, 32, 128, 3, 1, channels=64, sample_num=2, features=48, num_stages=stages, stride=2, h=7, w=9)
