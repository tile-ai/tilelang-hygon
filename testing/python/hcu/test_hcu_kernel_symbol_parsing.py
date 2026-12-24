import pytest

from tilelang.contrib import hcu
from tilelang.jit.adapter.utils import match_declare_kernel, match_global_kernel


_WDRA_KERNEL = """
extern "C" __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) __launch_bounds__(512) main_kernel(
    float* __restrict__ A,
    float* __restrict__ B) {
  A[0] = B[0];
}
"""

_SCALE_BUF_KERNEL = """
extern "C" __global__ void __attribute__((hcu_scale_buffer_size(64))) __launch_bounds__(256) scaled_gemm_kernel(
    float* __restrict__ A) {
  A[0] = 0.0f;
}
"""

_COMBINED_ATTR_KERNEL = """
extern "C" __global__ void
__attribute__((hcu_wdra_waves_per_tg(8)))
__attribute__((hcu_scale_buffer_size(64)))
[[gnu::visibility("default")]]
__launch_bounds__(512, 2)
combined_kernel(float* __restrict__ A) {
  A[0] = 1.0f;
}
"""

_MULTI_WDRA_SOURCE = """
#define TL_GLOBAL __global__
static void not_a_kernel(int x) {}

// extern "C" __global__ void commented_kernel(float* A) {}
/* extern "C" __global__ void block_comment_kernel(float* A) {} */
static const char* kStr = "extern \\"C\\" __global__ void string_kernel(float* A)";

extern "C" __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) __launch_bounds__(512) my_kernel_b(float* __restrict__ X) {
  kernel_b(X);
}

extern "C" __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) __launch_bounds__(512) kernel_a(float* __restrict__ A) {
  A[0] = 0.0f;
}

extern "C" __global__ void __attribute__((hcu_scale_buffer_size(64))) __launch_bounds__(256) kernel_b(
    float* __restrict__ B,
    float* __restrict__ C) {
  B[0] = C[0];
}
"""


def test_extract_device_kernel_symbols_handles_hcu_attributes():
    assert hcu._extract_device_kernel_symbols(_WDRA_KERNEL) == ["main_kernel"]
    assert hcu._extract_device_kernel_symbols(_SCALE_BUF_KERNEL) == ["scaled_gemm_kernel"]
    assert hcu._extract_device_kernel_symbols(_COMBINED_ATTR_KERNEL) == ["combined_kernel"]
    assert hcu._extract_device_kernel_symbols(_MULTI_WDRA_SOURCE) == [
        "my_kernel_b",
        "kernel_a",
        "kernel_b",
    ]


def test_extract_kernel_names_from_code_handles_hcu_attributes():
    assert hcu._extract_kernel_names_from_code(_WDRA_KERNEL) == {"main_kernel"}
    assert hcu._extract_kernel_names_from_code(_SCALE_BUF_KERNEL) == {"scaled_gemm_kernel"}
    assert hcu._extract_kernel_names_from_code(_COMBINED_ATTR_KERNEL) == {"combined_kernel"}
    assert hcu._extract_kernel_names_from_code(_MULTI_WDRA_SOURCE) == {
        "my_kernel_b",
        "kernel_a",
        "kernel_b",
    }

    attr_before_void = 'extern "C" __global__ __attribute__((annotate("foo(bar)"))) void pre_attr_kernel(float* A) {}'
    assert hcu._extract_device_kernel_symbols(attr_before_void) == ["pre_attr_kernel"]
    assert hcu._extract_kernel_names_from_code(attr_before_void) == {"pre_attr_kernel"}

    non_extern_c = "__global__ void __attribute__((hcu_wdra_waves_per_tg(4))) internal_kernel(float* A) {}"
    assert hcu._extract_device_kernel_symbols(non_extern_c) == []
    assert hcu._extract_kernel_names_from_code(non_extern_c) == {"internal_kernel"}


def test_override_declares_symbols_rejects_body_and_comment_false_positives():
    body_call_only = """
    extern "C" __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) wrong_kernel(float* A) {
      main_kernel(A);
    }
    """
    comment_only = """
    extern "C" __global__ void wrong_kernel(float* A) {}
    // __global__ void main_kernel(float* A) {}
    """
    valid_override = """
    __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) main_kernel(float* A) {
      A[0] = 2.0f;
    }
    """
    assert hcu._override_declares_symbols(body_call_only, ["main_kernel"]) is False
    assert hcu._override_declares_symbols(comment_only, ["main_kernel"]) is False
    assert hcu._override_declares_symbols(valid_override, ["main_kernel"]) is True


def test_hcu_override_device_source_single_and_dir_with_wdra_kernel(tmp_path, monkeypatch):
    override_src = 'extern "C" __global__ void main_kernel(float* A, float* B) { A[0] = B[0] + 1.0f; }\n'
    override_file = tmp_path / "main_kernel.cu"
    override_file.write_text(override_src, encoding="utf-8")

    monkeypatch.delenv("TILELANG_OVERRIDE_DEVICE_SOURCE", raising=False)
    monkeypatch.setenv("TILELANG_OVERRIDE_DEVICE_SOURCE_DIR", str(tmp_path))
    assert hcu.hcu_override_device_source(_WDRA_KERNEL, None) == override_src

    bad_file = tmp_path / "bad.cu"
    bad_file.write_text(
        'extern "C" __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) other(float* A) { main_kernel(A); }\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TILELANG_OVERRIDE_DEVICE_SOURCE", str(bad_file))
    with pytest.warns(UserWarning, match="must declare every codegen kernel symbol"):
        assert hcu.hcu_override_device_source(_WDRA_KERNEL, None) == _WDRA_KERNEL


def test_resolve_asm_input_matches_wdra_kernel_name(tmp_path, monkeypatch):
    asm_file = tmp_path / "main_kernel.s"
    asm_file.write_text(".text\n", encoding="utf-8")
    monkeypatch.setenv("TILELANG_HCU_ASM_MAP", f"main_kernel={asm_file}")

    class _DummyTemp:
        def relpath(self, name: str) -> str:
            return str(tmp_path / name)

    resolved = hcu._resolve_asm_input(_WDRA_KERNEL, _DummyTemp())
    assert resolved == str(asm_file)


def test_match_declare_and_global_kernel_with_hcu_attributes():
    idx_first = match_declare_kernel(_WDRA_KERNEL)
    assert _WDRA_KERNEL[idx_first:].startswith("__global__ void __attribute__((hcu_wdra_waves_per_tg(8)))")
    assert match_global_kernel(_WDRA_KERNEL) == idx_first

    idx_my_b = match_declare_kernel(_MULTI_WDRA_SOURCE, "my_kernel_b(")
    idx_a = match_declare_kernel(_MULTI_WDRA_SOURCE, "kernel_a(")
    idx_b = match_declare_kernel(_MULTI_WDRA_SOURCE, "kernel_b(")

    assert idx_my_b < idx_a < idx_b
    assert _MULTI_WDRA_SOURCE[idx_my_b:].split("{", 1)[0].strip().endswith("my_kernel_b(float* __restrict__ X)")
    assert _MULTI_WDRA_SOURCE[idx_a:].split("{", 1)[0].strip().endswith("kernel_a(float* __restrict__ A)")
    decl_b = _MULTI_WDRA_SOURCE[idx_b:].split("{", 1)[0]
    assert "hcu_scale_buffer_size(64)" in decl_b
    assert "kernel_b(" in decl_b
    assert "float* __restrict__ C" in decl_b

    with pytest.raises(ValueError, match="No global kernel found"):
        match_declare_kernel(_MULTI_WDRA_SOURCE, "not_a_kernel(")
    with pytest.raises(ValueError, match="No global kernel found"):
        match_declare_kernel(_MULTI_WDRA_SOURCE, "commented_kernel(")


def test_cpp17_digit_separators_raw_strings_dunder_names_and_linkage_blocks():
    digit_sep_src = """
    constexpr int k = 1'000;
    constexpr unsigned mask = 0xffff'ffffu;
    extern "C" __global__ void __launch_bounds__(1'024) digit_sep_kernel(float* A) {}
    """
    assert hcu._extract_device_kernel_symbols(digit_sep_src) == ["digit_sep_kernel"]
    idx_ds = match_declare_kernel(digit_sep_src, "digit_sep_kernel(")
    assert digit_sep_src[idx_ds:].startswith("__global__ void __launch_bounds__(1'024)")

    dunder_src = """
    extern "C" __global__ void __my_kernel__(float* A) {}
    extern "C" __global__ void __my_fwd_kernel__(float* A);
    extern "C" __global__ void __custom_attr__(4) real_after_custom(float* A) {}
    """
    assert hcu._extract_device_kernel_symbols(dunder_src) == [
        "__my_kernel__",
        "__my_fwd_kernel__",
        "real_after_custom",
    ]
    assert match_declare_kernel(dunder_src, "__my_kernel__(") < match_declare_kernel(dunder_src, "__my_fwd_kernel__(")

    raw_and_define_src = r"""
    const char* s1 = R"(")";
    const char* s2 = u8R"delim(")delim";
    const char* s3 = R"( " extern "C" __global__ void fake_raw_kernel(float* A) {} " )";
    #define LIMIT 1'000
    #define FOO 1'000 /* start
    extern "C" __global__ void fake_define_comment(float* A) {}
    */
    #if 0
    #error This target isn't supported
    #warning don't use this
    #endif
    extern "C" {
      __global__ void __attribute__((hcu_wdra_waves_per_tg(8))) block_kernel(float* A) {}
    }
    extern "C" __attribute__((visibility("default"))) __global__ void attr_first_kernel(float* A) {}
    extern "C" void __global__ void_first_kernel(float* A) {}
    extern "C" __global__ void (*fn_ptr)(float*);
    extern "C" __global__ int bogus_non_void(float* A) {}
    """
    assert hcu._extract_device_kernel_symbols(raw_and_define_src) == [
        "block_kernel",
        "attr_first_kernel",
        "void_first_kernel",
    ]
    assert hcu._extract_kernel_names_from_code(raw_and_define_src) == {
        "block_kernel",
        "attr_first_kernel",
        "void_first_kernel",
    }
    assert match_declare_kernel(raw_and_define_src, "block_kernel(") >= 0
    assert match_declare_kernel(raw_and_define_src, "void_first_kernel(") >= 0
    with pytest.raises(ValueError, match="No global kernel found"):
        match_declare_kernel(raw_and_define_src, "fake_raw_kernel(")
    with pytest.raises(ValueError, match="No global kernel found"):
        match_declare_kernel(raw_and_define_src, "fake_define_comment(")
