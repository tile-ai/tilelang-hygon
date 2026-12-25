"""MLS slot layout regressions with CPU-generated inputs and references."""

import pytest
import tilelang.language as T
import torch
from tilelang import tvm
from hcu_test_utils import current_hcu_arch_string, target_supports_mls
import test_tilelang_gemm_mls as gemm

pytestmark = pytest.mark.skipif(not target_supports_mls(), reason="Requires an MLS-supported HCU target")
ARCH = current_hcu_arch_string()
DTYPES = {16: "float16", 8: "float8_e4m3fn", 4: "float4_e2m1fn"}


@pytest.mark.parametrize(
    "bits,trans,mn_issues,k_issues,plane_kib",
    [
        pytest.param(16, True, 1, 3, 6 if ARCH == "gfx938" else 7, id="b16_t_m1_k3"),
        pytest.param(16, True, 5, 2, 20 if ARCH == "gfx938" else 29, id="b16_t_m5_k2"),
        pytest.param(16, False, 2, 5, 20 if ARCH == "gfx938" else 29, id="b16_n_m2_k5"),
        pytest.param(8, True, 1, 3, 6 if ARCH == "gfx938" else 7, id="b8_t_m1_k3"),
        pytest.param(8, False, 1, 2, 4 if ARCH == "gfx938" else 6, id="b8_n_m1_k2"),
        pytest.param(8, False, 2, 3, 15, id="b8_n_m2_k3"),
    ],
)
def test_mls_lds_plane_size(bits, trans, mn_issues, k_issues, plane_kib):
    """The second pipeline stage starts immediately after the last occupied slot."""
    tile_mn, tile_k = (16, 1024 // bits) if trans else (1024 // bits, 16)
    mn, k = tile_mn * mn_issues, tile_k * k_issues
    shape = (mn, k) if trans else (k, mn)
    buf = tvm.tirx.decl_buffer((2, *shape), DTYPES[bits], scope="shared")
    region = [tvm.ir.Range(1, 2), *(tvm.ir.Range(0, extent) for extent in shape)]
    target = tvm.target.Target({"kind": "hcu", "mcpu": ARCH})
    packed = tvm.get_global_func("tl.GetMlsPackedLeadingAccess")(buf, region, tile_mn, tile_k, trans, target, bits)
    expected = plane_kib * 1024 * 8 // bits
    if expected == mn * k:
        assert packed is None
    else:
        assert tuple(map(int, packed)) == (expected, expected)


def _check(main, bits, a_shape, b_shape, trans_a=False, trans_b=False, n_slice=slice(None)):
    # CPU inputs avoid depending on architecture-specific PyTorch GPU kernels.
    kernel = gemm._compile_with_fp8_launch(main, [2], DTYPES[bits])
    rng = torch.Generator().manual_seed(121)

    def operand(shape):
        if bits == 4:
            raw = torch.randint(0, 16, shape, dtype=torch.uint8, generator=rng, device="cpu")
            return gemm._pack_fp4_last_dim(raw), gemm._fp4_e2m1fn_decode(raw)
        raw = torch.randint(-4, 5, shape, generator=rng, device="cpu").to(getattr(torch, DTYPES[bits]))
        return raw, raw.float()

    x, a = operand(a_shape)
    y, b = operand(b_shape)
    a = a.T if trans_a else a
    b = b.T if trans_b else b
    # B may have a larger load window than the MMAC read.
    ref = a @ b[: a.shape[1], n_slice]
    out = kernel.get_profiler().func(x.cuda(), y.cuda()).cpu()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bits,m,n,k,threads",
    [
        pytest.param(16, 16, 16, 192, 64, id="b16_t_m1_k3"),
        pytest.param(16, 48, 16, 128, 64, id="b16_t_m3_k2"),
        pytest.param(16, 80, 16, 128, 64, id="b16_t_m5_k2"),
        # Warp 1 starts at row 48 and crosses the slot group at row 64.
        pytest.param(16, 96, 32, 192, 128, id="b16_t_m6_k3_cross_group"),
        pytest.param(8, 96, 32, 384, 128, id="b8_t_m6_k3_cross_group"),
        pytest.param(4, 96, 32, 256, 128, id="b4_t_m6_k1_cross_group"),
        pytest.param(8, 16, 16, 384, 64, id="b8_t_m1_k3"),
        pytest.param(4, 16, 32, 768, 64, id="b4_t_m1_k3"),
        pytest.param(4, 32, 32, 1024, 256, id="b4_t_m2_k4"),
        pytest.param(4, 48, 32, 256, 64, id="b4_t_m3_k1"),
        pytest.param(16, 32, 32, 192, 64, id="b16_t_m2_k3_tail"),
        pytest.param(16, 32, 32, 256, 256, id="b16_t_m2_k4_control"),
        pytest.param(4, 32, 32, 512, 128, id="b4_t_m2_k2_control"),
    ],
)
def test_mls_trans_slots(bits, m, n, k, threads):
    if bits == 4 and ARCH == "gfx938":
        pytest.skip("gfx938 does not dispatch B4 MLS")
    builder = gemm.matmul_mls_ds_read_format if bits == 4 else gemm.matmul_mls
    main = builder(m, n, k, m, n, k, False, True, DTYPES[bits], "float32", "float32", threads)
    _check(main, bits, (m, k), (n, k), trans_b=True)


@pytest.mark.parametrize(
    "n,k",
    [
        pytest.param(64, 48, id="b16_n_m1_k3"),
        pytest.param(128, 16, id="b16_n_m2_k1"),
        pytest.param(192, 16, id="b16_n_m3_k1"),
        pytest.param(128, 48, id="b16_n_m2_k3"),
        pytest.param(192, 32, id="b16_n_m3_k2_tail"),
        pytest.param(128, 80, id="b16_n_m2_k5_control"),
    ],
)
def test_mls_nontrans_b16(n, k):
    main = gemm.matmul_mls_copy_a_mls_b_ds(32, n, k, 32, n, k, False, False, "float16", "float32", "float32", 64)
    _check(main, 16, (32, k), (k, n))


@pytest.mark.parametrize(
    "n,load_k,alt",
    [
        pytest.param(128, 48, 1, id="b8_n_m1_k3"),
        pytest.param(256, 48, 1, id="b8_n_m2_k3"),
        pytest.param(128, 48, 2, id="b8_n_alt2_m1_k3"),
        pytest.param(256, 48, 2, id="b8_n_alt2_m2_k3"),
        pytest.param(128, 32, 1, id="b8_n_m1_k2_control"),
    ],
)
def test_mls_nontrans_b8(n, load_k, alt):
    # Load all K issues but consume only the first 32, one complete FP8 MMAC.
    dtype = "float8_e4m3fn"

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), B: T.Tensor((load_k, n), dtype), C: T.Tensor((32, n), "float32")):
        with T.Kernel(1, threads=64):
            A_shared = T.alloc_shared((32, 32), dtype)
            B_shared = T.alloc_shared((load_k, n), dtype)
            A_frag = T.alloc_fragment((32, 32), dtype)
            B_frag = T.alloc_fragment((32, n), dtype)
            C_local = T.alloc_fragment((32, n), "float32")
            T.clear(C_local)
            T.copy(A, A_shared)
            T.copy(A_shared, A_frag)
            T.matrix_load(B, B_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.ds_read_format(B_shared[0:32, :], B_frag, alt=alt)
            T.gemm(A_frag, B_frag, C_local, False, False)
            T.copy(C_local, C)

    _check(main, 8, (32, 32), (load_k, n))


@pytest.mark.parametrize("load_k", [pytest.param(48, id="b4_n_m1_k3"), pytest.param(32, id="b4_n_m1_k2_control")])
def test_mls_nontrans_b4(load_k):
    if ARCH == "gfx938":
        pytest.skip("gfx938 does not dispatch B4 MLS")
    # The b4 MMA needs 64 K elements. Request an unpacked fragment to read K=32.
    dtype = "float4_e2m1fn"
    shared_dtype = gemm._mls_dst_dtype(dtype)
    frag_dtype = T.float4_e2m1_unpacked

    @T.prim_func
    def main(A: T.Tensor((32, 128), dtype), B: T.Tensor((load_k, 256), dtype), C: T.Tensor((128, 256), "float32")):
        with T.Kernel(1, threads=64):
            A_shared = T.alloc_shared((32, 128), shared_dtype)
            B_shared = T.alloc_shared((load_k, 256), shared_dtype)
            A_frag = T.alloc_fragment((32, 128), frag_dtype)
            B_frag = T.alloc_fragment((32, 256), frag_dtype)
            C_local = T.alloc_fragment((128, 256), "float32")
            T.clear(C_local)
            T.matrix_load(A, A_shared)
            T.matrix_load(B, B_shared)
            T.ptx_wait_group(0)
            T.sync_warp()
            T.ds_read_format(A_shared, A_frag)
            T.ds_read_format(B_shared[0:32, :], B_frag)
            T.gemm(A_frag, B_frag, C_local, True, False)
            T.copy(C_local, C)

    _check(main, 4, (32, 128), (load_k, 256), trans_a=True)


@pytest.mark.parametrize(
    "bits,trans_b,n,k,load_n,start_n",
    [
        pytest.param(16, True, 32, 64, 32, 0, id="b16_t_alt2_m2_k1"),
        pytest.param(16, True, 32, 192, 32, 0, id="b16_t_alt2_m2_k3"),
        pytest.param(16, True, 64, 192, 64, 0, id="b16_t_alt2_m4_k3"),
        pytest.param(16, False, 64, 64, 64, 0, id="b16_n_alt2_m1_k4"),
        pytest.param(16, True, 32, 128, 48, 0, id="b16_t_alt2_partial_group"),
        pytest.param(16, True, 32, 128, 80, 48, id="b16_t_alt2_cross_group"),
        pytest.param(8, True, 32, 128, 32, 0, id="b8_t_alt2_m2_k1"),
        pytest.param(8, False, 128, 64, 128, 0, id="b8_n_alt2_m1_k4"),
        pytest.param(8, True, 32, 128, 80, 48, id="b8_t_alt2_cross_group"),
    ],
)
def test_mls_alt2(bits, trans_b, n, k, load_n, start_n):
    dtype = DTYPES[bits]
    b_shape = (load_n, k) if trans_b else (k, load_n)
    b_tile = (n, k) if trans_b else (k, n)

    @T.prim_func
    def main(A: T.Tensor((32, k), dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor((32, n), "float32")):
        with T.Kernel(1, threads=64):
            a_shared = T.alloc_shared((32, k), dtype)
            b_shared = T.alloc_shared(b_shape, dtype)
            a = T.alloc_fragment((32, k), dtype)
            b = T.alloc_fragment(b_tile, dtype)
            c = T.alloc_fragment((32, n), "float32")
            T.clear(c)
            T.matrix_load(A, a_shared)
            T.matrix_load(B, b_shared)
            T.ptx_wait_group(0)
            T.ds_read_format(a_shared, a)
            if trans_b:
                T.ds_read_format(b_shared[start_n : start_n + n, :], b, alt=2)
            else:
                T.ds_read_format(b_shared, b, alt=2)
            T.gemm(a, b, c, False, trans_b, annotations={"tl.hcu_mmac_lit": 0})
            T.copy(c, C)

    _check(main, bits, (32, k), b_shape, trans_b=trans_b, n_slice=slice(start_n, start_n + n))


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

    with pytest.raises(Exception, match="cannot mix Alt1 and Alt2 readers"):
        gemm._compile_with_fp8_launch(main, [1], "float16")
