import threading
from types import SimpleNamespace

import pytest
import torch

from tilelang import tvm
from tilelang.jit.kernel import JITKernel
from tilelang.jit.abi import prepare_tvm_ffi_callee_allocated_outputs
from tilelang.jit.adapter import tvm_ffi as tvm_ffi_adapter
from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

tirx = tvm.tirx


class _FakeKernelParam:
    shape = [1]
    dtype = SimpleNamespace(bits=32, lanes=1)

    @staticmethod
    def torch_dtype():
        return torch.float32


class _TestAdapter(TVMFFIKernelAdapter):
    @property
    def prim_func(self):
        return self._test_prim_func


def _make_adapter():
    adapter = _TestAdapter.__new__(_TestAdapter)
    tir_param = object()
    adapter.params = [_FakeKernelParam()]
    adapter.result_idx = []
    adapter._test_prim_func = SimpleNamespace(
        params=[tir_param],
        buffer_map={tir_param: SimpleNamespace(dtype="float32")},
    )
    adapter._process_dynamic_symbolic = lambda: {}
    adapter.dynamic_symbolic_map = {}
    adapter._ffi_callee_allocated_output_abi = False
    adapter.executable = None
    adapter._distributed_initializer = None
    adapter._executable_lock = threading.Lock()

    created = []

    def make_executable():
        def executable(*args):
            return None

        created.append(executable)
        return executable

    adapter._make_executable = make_executable
    return adapter, created


@pytest.mark.parametrize("callee_allocated", [False, True])
def test_adapter_initialization_does_not_probe_runtime(monkeypatch, callee_allocated):
    adapter, _ = _make_adapter()
    adapter._ffi_callee_allocated_output_abi = callee_allocated

    def unexpected_runtime_probe(*args):
        pytest.fail("Runtime device resolution must be deferred until kernel invocation.")

    monkeypatch.setattr(adapter, "get_current_device_functor", unexpected_runtime_probe)
    monkeypatch.setattr(tvm_ffi_adapter, "_install_torch_stream_exchange", unexpected_runtime_probe)

    adapter._post_init()
    assert callable(adapter.func)


def test_cold_compiled_dispatch_does_not_probe_cuda(monkeypatch):
    adapter, created = _make_adapter()
    func = adapter._convert_torch_func()
    tensor = torch.empty(1)
    cuda_probe_count = 0

    def counted_is_available():
        nonlocal cuda_probe_count
        cuda_probe_count += 1
        return False

    monkeypatch.setattr(torch.cuda, "is_available", counted_is_available)

    for _ in range(3):
        func(tensor)

    assert cuda_probe_count == 0
    assert len(created) == 1
    assert adapter.executable is created[0]


@pytest.mark.parametrize("output_first", [False, True])
@pytest.mark.parametrize("stride,dilation", [(1, 1), (2, 2)])
@pytest.mark.parametrize("deserialized_shapes", [False, True])
@pytest.mark.parametrize("flatten", [False, True])
def test_output_shape_arithmetic_reuses_runtime_input_dimensions(output_first, stride, dilation, deserialized_shapes, flatten, monkeypatch):
    adapter, created = _make_adapter()
    n, h, w = (tirx.Var(name, "int32") for name in ("n", "h", "w"))
    oh, ow = (h - dilation * 2 + 1) // stride + 1, (w - dilation * 2 + 1) // stride + 1
    output_shape = (n * oh * ow, 16) if flatten else (n, oh, ow, 16)
    output = tirx.decl_buffer(output_shape, "float32", name="output")
    source = tirx.decl_buffer((n, h, w, 32), "float32", name="source")
    buffers = [output, source] if output_first else [source, output]
    adapter.params = [
        SimpleNamespace(shape=list(buf.shape), dtype=SimpleNamespace(bits=32, lanes=1), torch_dtype=lambda: torch.float32)
        for buf in buffers
    ]
    adapter.result_idx = [0 if output_first else 1]
    adapter._test_prim_func = tirx.PrimFunc([buf.data for buf in buffers], tirx.Evaluate(0), buffer_map={buf.data: buf for buf in buffers})
    if deserialized_shapes:
        replacements = {var: tirx.Var(var.name, var.dtype) for var in (n, h, w)}
        for param in adapter.params:
            param.shape = [tirx.stmt_functor.substitute(extent, replacements) for extent in param.shape]
    adapter.dynamic_symbolic_map = TVMFFIKernelAdapter._process_dynamic_symbolic(adapter)
    dispatch = adapter._convert_torch_func()

    def unexpected_substitution(*args, **kwargs):
        pytest.fail("Common output shape arithmetic must not invoke TIR substitution at runtime.")

    monkeypatch.setattr(tirx.stmt_functor, "substitute", unexpected_substitution)
    for batch, height, width in ((1, 8, 32), (2, 16, 24)):
        result = dispatch(torch.empty(batch, height, width, 32))
        expected_h = (height - dilation * 2 + 1) // stride + 1
        expected_w = (width - dilation * 2 + 1) // stride + 1
        expected = (batch * expected_h * expected_w, 16) if flatten else (batch, expected_h, expected_w, 16)
        assert result.shape == expected
    assert len(created) == 1


def test_executable_is_initialized_once_and_reused():
    adapter, created = _make_adapter()

    executable = adapter._get_executable()

    assert adapter._get_executable() is executable
    assert adapter.get_exportable_executable() is executable
    assert adapter.executable is executable
    assert len(created) == 1


@pytest.mark.parametrize("kind", ["floor_mod", "min_max", "widen_cast", "narrow_cast"])
def test_output_shape_integer_semantics_with_stride_and_scalar(kind):
    from tilelang.jit.adapter.output_shape import compile_shape_expression

    n, stride, scalar = (tirx.Var(name, "int32") for name in ("n", "stride", "scalar"))
    expressions = {
        "floor_mod": (n - 10) // scalar + stride % 3 + 5,
        "min_max": tirx.max(1, tirx.min(n, stride) - scalar),
        "widen_cast": tirx.Cast("int64", n) * scalar,
        "narrow_cast": tirx.Cast("uint8", n + 50) + 1,
    }
    evaluate = compile_shape_expression(
        expressions[kind],
        {
            n: (0, 0, 0, 1),
            stride: (1, 0, 0, 1),
            scalar: (2, 1, -1, 1),
        },
    )
    for size in (7, 13):
        tensor = torch.empty_strided((size, 5), (8, 1))
        expected = {
            "floor_mod": (size - 10) // 3 + 8 % 3 + 5,
            "min_max": max(1, min(size, 8) - 3),
            "widen_cast": size * 3,
            "narrow_cast": size + 51,
        }
        assert evaluate([tensor, 3]) == expected[kind]


@pytest.mark.parametrize("dtype,value,expected", [("uint8", 255, 0), ("int8", 127, -64), ("int32", 2147483647, -1073741824)])
def test_output_shape_intermediate_integer_overflow(dtype, value, expected, monkeypatch):
    from tilelang.jit.adapter.output_shape import compile_shape_expression

    n = tirx.Var("n", dtype)
    expression = (n + tirx.IntImm(dtype, 1)) // tirx.IntImm(dtype, 2)
    evaluate = compile_shape_expression(expression, {n: (2, 0, -1, 1)})

    def unexpected_substitution(*args, **kwargs):
        pytest.fail("Integer arithmetic must stay on the prepared host evaluator.")

    monkeypatch.setattr(tirx.stmt_functor, "substitute", unexpected_substitution)
    assert evaluate([value]) == expected


def test_preloaded_executable_is_reused():
    adapter, created = _make_adapter()

    def preloaded_executable(*args):
        return None

    adapter.executable = preloaded_executable

    assert adapter._get_executable() is preloaded_executable
    assert adapter.get_exportable_executable() is preloaded_executable
    assert created == []


def test_disk_cached_library_can_be_exported(tmp_path):
    cached_library = tmp_path / "cache" / "kernel_lib.so"
    cached_library.parent.mkdir()
    cached_library.write_bytes(b"cached-library")

    kernel = JITKernel.__new__(JITKernel)
    kernel.artifact = None
    kernel.adapter = SimpleNamespace(libpath=str(cached_library))
    kernel.execution_backend = "tvm_ffi"

    exported_library = tmp_path / "export" / "kernel.so"
    kernel.export_library(str(exported_library))

    assert exported_library.read_bytes() == cached_library.read_bytes()


def test_exporting_disk_cached_library_to_its_own_path_succeeds(tmp_path):
    cached_library = tmp_path / "kernel_lib.so"
    cached_library.write_bytes(b"cached-library")

    kernel = JITKernel.__new__(JITKernel)
    kernel.artifact = None
    kernel.adapter = SimpleNamespace(libpath=str(cached_library))
    kernel.execution_backend = "tvm_ffi"

    kernel.export_library(str(cached_library))

    assert cached_library.read_bytes() == b"cached-library"


def test_callee_allocated_output_dispatch_uses_single_main_entry(monkeypatch):
    # The executable is mocked; make its capability prerequisite independent
    # of whether the local Torch build installs the allocator exchange API.
    monkeypatch.setattr(torch.Tensor, "__dlpack_c_exchange_api__", object(), raising=False)
    adapter, _ = _make_adapter()
    adapter.params = [_FakeKernelParam(), _FakeKernelParam()]
    adapter.result_idx = [1]
    adapter._ffi_callee_allocated_output_abi = True
    calls = []
    expected = object()

    def main(*args):
        calls.append(args)
        return expected

    adapter.executable = main
    tensor = torch.empty(1)

    def unexpected_device_probe():
        pytest.fail("Tensor inputs must provide the runtime device.")

    monkeypatch.setattr(adapter, "get_current_device_functor", unexpected_device_probe)

    assert adapter._convert_torch_func()(tensor) is expected
    assert calls == [(tensor, tensor)]


def test_subbyte_output_uses_callee_allocated_abi():
    adapter, _ = _make_adapter()
    adapter.params = [SimpleNamespace(dtype=SimpleNamespace(bits=4))]
    adapter.result_idx = [0]
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([output_param], tirx.Evaluate(0))
    adapter._test_prim_func, _ = prepare_tvm_ffi_callee_allocated_outputs(source, 0, supports_callee_allocated_outputs=True)

    assert adapter._uses_ffi_callee_allocated_output_abi()


def test_unsupported_backend_keeps_preallocated_output_abi():
    adapter, _ = _make_adapter()
    adapter.result_idx = [0]
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([output_param], tirx.Evaluate(0))
    adapter._test_prim_func, _ = prepare_tvm_ffi_callee_allocated_outputs(source, 0, supports_callee_allocated_outputs=False)

    assert not adapter._uses_ffi_callee_allocated_output_abi()


def test_capability_flag_gates_callee_allocated_attr():
    input_param = tirx.Var("input", "handle")
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([input_param, output_param], tirx.Evaluate(0))

    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(source, -1)
    assert "tilelang_callee_allocated_outputs" not in prepared.attrs

    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(source, -1, supports_callee_allocated_outputs=True)
    assert int(prepared.attrs["tilelang_callee_allocated_outputs"]) != 0
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]

    # Pre-attributed functions (e.g. eager builder) get the decision stamped
    # without disturbing the declarative out_idx attribute.
    attributed = source.with_attr("tilelang_out_idx", [-1])
    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(attributed, None, supports_callee_allocated_outputs=True)
    assert int(prepared.attrs["tilelang_callee_allocated_outputs"]) != 0
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]


def test_manual_out_idx_is_exposed_to_tvm_ffi_lowering_without_mutating_source():
    input_param = tirx.Var("input", "handle")
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([input_param, output_param], tirx.Evaluate(0))

    prepared, output_indices = prepare_tvm_ffi_callee_allocated_outputs(source, -1)

    assert source.attrs is None or "tilelang_out_idx" not in source.attrs
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]
    assert output_indices == [-1]

    attributed = source.with_attr("tilelang_out_idx", [-1])
    prepared, output_indices = prepare_tvm_ffi_callee_allocated_outputs(attributed, [1])
    assert prepared.same_as(attributed)
    assert output_indices == [-1]

    with pytest.raises(ValueError, match="does not match"):
        prepare_tvm_ffi_callee_allocated_outputs(attributed, [0])
