from tilelang import tvm as tvm
import tilelang.language as T
import tilelang.testing
import tilelang
import torch
import pytest


@pytest.mark.parametrize("output_first", [False, True])
@pytest.mark.parametrize("stride,dilation", [(1, 1), (2, 2)])
@pytest.mark.parametrize("deserialized_shapes", [False, True])
@pytest.mark.parametrize("flatten", [False, True])
def test_cython_output_shape_arithmetic(output_first, stride, dilation, deserialized_shapes, flatten, monkeypatch):
    """The same wrapper allocates derived 2D/4D shapes for multiple NHW inputs."""
    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter, CythonKernelWrapper

    tirx = tvm.tirx
    n, h, w = (tirx.Var(name, "int32") for name in ("n", "h", "w"))
    oh, ow = (h - dilation * 2 + 1) // stride + 1, (w - dilation * 2 + 1) // stride + 1
    output_shape = (n * oh * ow, 16) if flatten else (n, oh, ow, 16)
    source = tirx.decl_buffer((n, h, w, 32), "float32", name="source")
    output = tirx.decl_buffer(output_shape, "float32", name="output")
    buffers = [output, source] if output_first else [source, output]
    func = tirx.PrimFunc([buf.data for buf in buffers], tirx.Evaluate(0), buffer_map={buf.data: buf for buf in buffers})
    adapter = CythonKernelAdapter.__new__(CythonKernelAdapter)
    adapter.ir_module = tvm.IRModule({"main": func})
    adapter.result_idx = [0 if output_first else 1]
    adapter.target = tvm.target.Target("c")
    params = [KernelParam.from_buffer(buf) for buf in buffers]
    if deserialized_shapes:
        replacements = {var: tirx.Var(var.name, var.dtype) for var in (n, h, w)}
        for param in params:
            param.shape = [
                tirx.stmt_functor.substitute(extent, replacements) if isinstance(extent, tirx.PrimExpr) else extent
                for extent in param.shape
            ]

    class CaptureLibrary:
        def call(self, *args):
            self.dimensions = [arg.value for arg in args[2:-1]]
            return 0

    lib = CaptureLibrary()
    wrapper = CythonKernelWrapper(adapter.result_idx, params, lib)
    wrapper.set_dynamic_symbolic_map(adapter._process_dynamic_symbolic())
    wrapper.set_dynamic_symbolic_sources(adapter._process_dynamic_symbolic_sources())
    wrapper.set_ptr_map(adapter._process_ptr_map())
    wrapper.set_buffer_dtype_map(adapter._process_buffer_dtype())
    wrapper.set_buffer_device_map(adapter._process_buffer_device())
    shapes, strides, contiguous = adapter._process_static_buffer_infos()
    wrapper.set_static_shape_map(shapes)
    wrapper.set_static_strides_map(strides)
    wrapper.set_static_contiguous_list(contiguous)

    def unexpected_substitution(*args, **kwargs):
        pytest.fail("Common output shape arithmetic must not invoke TIR substitution at runtime.")

    monkeypatch.setattr(tirx.stmt_functor, "substitute", unexpected_substitution)
    for batch, height, width in ((1, 8, 32), (2, 16, 24)):
        result = wrapper.forward([torch.empty(batch, height, width, 32)], stream=0)
        expected_h = (height - dilation * 2 + 1) // stride + 1
        expected_w = (width - dilation * 2 + 1) // stride + 1
        expected = (batch * expected_h * expected_w, 16) if flatten else (batch, expected_h, expected_w, 16)
        assert result.shape == expected
        assert lib.dimensions == [batch, height, width]


@pytest.mark.parametrize("present", [(True, True), (True, False), (False, True), (False, False)])
def test_cython_dynamic_symbol_shared_by_shape_and_stride(present):
    """Each non-null carrier must retain whether it supplies a shape or stride."""
    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter, CythonKernelWrapper

    size = tvm.tirx.Var("size", "int64")
    a_buffer = tvm.tirx.decl_buffer((2, 3), "float32", name="A", strides=(size, 1))
    b_buffer = tvm.tirx.decl_buffer((size,), "float32", name="B")
    func = tvm.tirx.PrimFunc(
        [a_buffer.data, b_buffer.data], tvm.tirx.Evaluate(0), buffer_map={a_buffer.data: a_buffer, b_buffer.data: b_buffer}
    )
    adapter = CythonKernelAdapter.__new__(CythonKernelAdapter)
    adapter.ir_module = tvm.IRModule({"main": func})
    adapter.result_idx = []
    adapter.target = tvm.target.Target("c")

    class CaptureLibrary:
        def call(self, *args):
            self.symbol = args[2].value
            return 0

    lib = CaptureLibrary()
    params = [KernelParam.from_buffer(buffer) for buffer in (a_buffer, b_buffer)]
    wrapper = CythonKernelWrapper([], params, lib)
    wrapper.set_dynamic_symbolic_map(adapter._process_dynamic_symbolic())
    wrapper.set_dynamic_symbolic_sources(adapter._process_dynamic_symbolic_sources())
    wrapper.set_ptr_map(adapter._process_ptr_map())
    wrapper.set_buffer_dtype_map(adapter._process_buffer_dtype())
    wrapper.set_buffer_device_map(adapter._process_buffer_device())
    shapes, strides, contiguous = adapter._process_static_buffer_infos()
    wrapper.set_static_shape_map(shapes)
    wrapper.set_static_strides_map(strides)
    wrapper.set_static_contiguous_list(contiguous)

    a = torch.empty_strided((2, 3), (4, 1)) if present[0] else None
    b = torch.empty((4,)) if present[1] else None
    wrapper.forward([a, b], stream=0)
    assert lib.symbol == (4 if any(present) else 0)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_cython_pdl():
    """Test pdl."""

    N = 64

    @tilelang.jit(execution_backend="cython")
    def multi_kernels_with_pdl(N, block_size=256, dtype=T.float32):
        @T.prim_func
        def main(
            A: T.Tensor((N,), dtype),
            B: T.Tensor((N,), dtype),
            C: T.Tensor((N,), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_size), threads=block_size) as (bx,):
                for i in T.Parallel(block_size):
                    idx = bx * block_size + i
                    if idx < N:
                        B[idx] = A[idx] + 1.0
                T.pdl_trigger()

            with T.Kernel(T.ceildiv(N, block_size), threads=block_size) as (bx2,):
                T.pdl_sync()
                for i in T.Parallel(block_size):
                    idx = bx2 * block_size + i
                    if idx < N:
                        C[idx] = B[idx] * 2.0

        return main

    # Compile the kernel
    kernel = multi_kernels_with_pdl(N)

    # Create test tensors
    a = torch.randn(N, dtype=torch.float32).cuda()
    b = torch.randn(N, dtype=torch.float32).cuda()
    c = torch.randn(N, dtype=torch.float32).cuda()

    ref_b = a + 1.0
    ref_c = ref_b * 2.0

    kernel(a, b, c)

    # Verify correctness

    tilelang.testing.torch_assert_close(b, ref_b, atol=1e-5, rtol=1e-5)
    tilelang.testing.torch_assert_close(c, ref_c, atol=1e-5, rtol=1e-5)

    print("pdl test passed!")


@tilelang.testing.requires_cuda
def test_cython_dynamic_shape_output_before_input():
    """An output may precede the input that supplies its symbolic dimension.

    The symbolic-dimension map used to be built over every parameter in signature
    order, outputs included, and the caller assembled its tensor list in a single
    pass. When the output came first it was therefore recorded as the owner of its
    own dimension and then read its own not-yet-filled slot.
    """
    N = T.dynamic("N")

    @tilelang.jit(out_idx=[0], execution_backend="cython")
    def kernel():
        @T.prim_func
        def main(
            B: T.Tensor((N,), "float32"),
            A: T.Tensor((N,), "float32"),
        ):
            with T.Kernel(1, threads=128):
                for i in T.Parallel(N):
                    B[i] = A[i] + T.float32(9)

        return main

    a = torch.arange(128, dtype=torch.float32).cuda()
    out = kernel()(a)
    tilelang.testing.torch_assert_close(out, a + 9, atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()
