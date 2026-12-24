import shutil
import subprocess
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_DIR = _REPO_ROOT / "src"

_MOCK_COMMON_H = r"""#pragma once

#include <cstdint>

#define TL_DEVICE inline

struct int32x4_t {
  std::int32_t x;
  std::int32_t y;
  std::int32_t z;
  std::int32_t w;
};

struct Dim3 {
  unsigned x;
  unsigned y;
  unsigned z;
};

inline Dim3 threadIdx{0, 0, 0};
inline Dim3 blockDim{64, 1, 1};
inline unsigned warpSize = 64;

inline const void *g_last_ptr = nullptr;
inline std::uint32_t g_last_size = 0;

inline int32x4_t make_wave_buffer_resource(const void *ptr, std::uint32_t size = 0xffffffffu) {
  g_last_ptr = ptr;
  g_last_size = size;
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
  int32x4_t r{};
  r.x = static_cast<std::int32_t>(addr & 0xffffffffu);
  r.y = static_cast<std::int32_t>((addr >> 32) & 0xffffffffu);
  r.z = static_cast<std::int32_t>(size);
  r.w = 0;
  return r;
}
"""

_HOST_TEST_CPP = r"""#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include <tl_templates/hcu/cache_warmup.h>

static constexpr std::uint64_t kPageBytes = 2ull * 1024 * 1024;
static constexpr std::int32_t kExpectedRsrcW = (7 << 12) | (4 << 15);

template <typename T>
static void check_suppressed(const T *base, std::int64_t row_offset,
                             std::int64_t num_rows, std::int64_t row_size,
                             std::int64_t num_tile_rows) {
  for (unsigned lane = 0; lane < 64; ++lane) {
    threadIdx = {lane, 0, 0};
    auto req = tl::cache_warmup(base, row_offset, num_rows, row_size, num_tile_rows);
    assert(g_last_ptr == base);
    assert(g_last_size == 0u);
    assert(static_cast<std::uint32_t>(req.resource.z) == 0u);
    assert(req.resource.w == kExpectedRsrcW);
    assert(req.byte_offset == 0xffffffffu);
  }
}

template <typename T>
static void check_valid(const T *base, std::int64_t row_offset,
                        std::int64_t num_rows, std::int64_t row_size,
                        std::int64_t num_tile_rows, std::int64_t exp_start,
                        std::uint32_t exp_span_bytes, unsigned exp_pages) {
  const std::uint64_t total_bytes =
      static_cast<std::uint64_t>(num_rows) * static_cast<std::uint64_t>(row_size) * sizeof(T);
  const T *exp_base = base + static_cast<std::uint64_t>(exp_start) * static_cast<std::uint64_t>(row_size);
  for (unsigned lane = 0; lane < 64; ++lane) {
    threadIdx = {lane, 0, 0};
    auto req = tl::cache_warmup(base, row_offset, num_rows, row_size, num_tile_rows);
    assert(g_last_ptr == exp_base);
    assert(g_last_size == exp_span_bytes);
    assert(static_cast<std::uint32_t>(req.resource.z) == exp_span_bytes);
    assert(req.resource.w == kExpectedRsrcW);
    const unsigned exp_off = lane < exp_pages ? static_cast<unsigned>(lane * kPageBytes) : 0u;
    assert(req.byte_offset == exp_off);
    assert(static_cast<std::uint64_t>(req.byte_offset) + sizeof(unsigned) <= exp_span_bytes);
    const std::uint64_t base_off = static_cast<std::uint64_t>(exp_base - base) * sizeof(T);
    assert(base_off + req.byte_offset + sizeof(unsigned) <= total_bytes);
  }
}

int main() {
  std::vector<std::uint8_t> dummy_bytes(100u * 64u * sizeof(float), 0);
  const std::uint8_t *bptr = dummy_bytes.data();
  const std::uint16_t *u16ptr = reinterpret_cast<const std::uint16_t *>(dummy_bytes.data());
  const float *fptr = reinterpret_cast<const float *>(dummy_bytes.data());

  // 1. Standard in-bounds single page.
  check_valid(fptr, 0, 100, 64, 16, 0, 16u * 64u * 4u, 1u);

  // 2. Partial tail clamp (row_offset=80, num_rows=100, num_tile_rows=64 -> 20 rows).
  check_valid(fptr, 80, 100, 64, 64, 80, 20u * 64u * 4u, 1u);

  // 3. Multi-page (3 pages) and saturation at 16 pages (>32 MiB).
  check_valid(bptr, 0, 5, 1024 * 1024, 5, 0, 5u * 1024u * 1024u, 3u);
  check_valid(bptr, 0, 40, 1024 * 1024, 40, 0, 40u * 1024u * 1024u, 16u);

  // 4. Exact 4-byte dword boundary & page boundary (1B and 2B types).
  check_valid(bptr, 0, 1, 4, 1, 0, 4u, 1u);
  check_suppressed(bptr, 0, 1, 3, 1);
  check_suppressed(u16ptr, 0, 1, 1, 1);
  check_valid(u16ptr, 0, 1, 2, 1, 0, 4u, 1u);
  check_valid(bptr, 0, 1, static_cast<std::int64_t>(kPageBytes + 3), 1, 0,
              static_cast<std::uint32_t>(kPageBytes + 3), 1u);
  check_valid(bptr, 0, 1, static_cast<std::int64_t>(kPageBytes + 4), 1, 0,
              static_cast<std::uint32_t>(kPageBytes + 4), 2u);

  // 4b. 16-byte type (kMaxResourceBytes % 16 != 0) and warpSize=32 / 3D blockDim.
  struct alignas(16) Vec16 {
    std::uint64_t a;
    std::uint64_t b;
  };
  alignas(16) Vec16 v16_buf[4]{};
  check_valid(v16_buf, 0, 2, 2, 2, 0, 64u, 1u);
  {
    constexpr std::uint64_t kMaxBytes = 0xfffffff8ull;
    const std::int64_t exact_max_elems = static_cast<std::int64_t>(kMaxBytes / sizeof(Vec16));
    threadIdx = {0, 0, 0};
    auto r_fit = tl::cache_warmup(v16_buf, 0, exact_max_elems, 1, exact_max_elems);
    assert(static_cast<std::uint32_t>(r_fit.resource.z) ==
           static_cast<std::uint32_t>(static_cast<std::uint64_t>(exact_max_elems) * sizeof(Vec16)));
    auto r_sat = tl::cache_warmup(v16_buf, 0, exact_max_elems + 1, 1, exact_max_elems + 1);
    assert(static_cast<std::uint32_t>(r_sat.resource.z) == 0xfffffff8u);
  }
  {
    warpSize = 32;
    blockDim = {8, 4, 2};
    threadIdx = {3, 2, 1};  // linear tid = 3 + 8 * (2 + 4 * 1) = 51 -> lane = 19
    auto r32 = tl::cache_warmup(bptr, 0, 40, 1024 * 1024, 40);
    assert(r32.byte_offset == 0u);  // lane 19 >= 16 wraps to offset 0
    threadIdx = {5, 1, 0};          // linear tid = 13 -> lane = 13 < 16
    auto r32_in = tl::cache_warmup(bptr, 0, 40, 1024 * 1024, 40);
    assert(r32_in.byte_offset == static_cast<unsigned>(13u * kPageBytes));
    warpSize = 64;
    blockDim = {64, 1, 1};
  }

  // 5. OOB tail row_offset > num_rows and row_offset == num_rows.
  check_suppressed(fptr, 128, 100, 64, 64);
  check_suppressed(fptr, 100, 100, 64, 64);

  // 6. Suppressed requests (num_tile_rows <= 0), including combined with row_offset > num_rows.
  check_suppressed(fptr, 0, 100, 64, 0);
  check_suppressed(fptr, 128, 100, 64, 0);
  check_suppressed(fptr, 0, 100, 64, -16);

  // 7. Invalid dimensions and null pointer.
  check_suppressed(fptr, 0, 0, 64, 16);
  check_suppressed(fptr, 0, -5, 64, 16);
  check_suppressed(fptr, 0, 100, 0, 16);
  check_suppressed(fptr, 0, 100, -8, 16);
  check_suppressed(static_cast<const float *>(nullptr), 0, 100, 64, 16);

  // 8. Negative row_offset: fully before 0, partially overlapping, and spanning all rows.
  check_suppressed(fptr, -100, 100, 64, 64);
  check_suppressed(fptr, -64, 100, 64, 64);
  check_valid(fptr, -10, 100, 64, 30, 0, 20u * 64u * 4u, 1u);
  check_valid(fptr, -10, 100, 64, 200, 0, 100u * 64u * 4u, 1u);

  // 9. Extreme int64 bounds & saturating span_bytes without signed/unsigned overflow UB.
  constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
  constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();
  check_suppressed(fptr, kI64Min, 100, 64, kI64Max);
  check_suppressed(fptr, kI64Min, 100, 64, 64);
  check_suppressed(fptr, kI64Max, 100, 64, 64);

  threadIdx = {15, 0, 0};
  auto sat = tl::cache_warmup(fptr, 0, kI64Max, kI64Max, kI64Max);
  assert(g_last_ptr == fptr);
  assert(g_last_size == 0xfffffff8u);
  assert(static_cast<std::uint32_t>(sat.resource.z) == 0xfffffff8u);
  assert(sat.byte_offset == static_cast<unsigned>(15u * kPageBytes));

  std::printf("ALL_HCU_CACHE_WARMUP_HOST_TESTS_PASSED\n");
  return 0;
}
"""


def _find_cxx_compiler() -> str:
    for candidate in ("c++", "clang++", "g++"):
        path = shutil.which(candidate)
        if path is not None:
            return path
    pytest.skip("No C++17 host compiler found on PATH")
    raise AssertionError("unreachable")


def test_hcu_cache_warmup_bounds_and_suppression(tmp_path: Path):
    cxx = _find_cxx_compiler()
    mock_inc = tmp_path / "mock_inc"
    common_dir = mock_inc / "tl_templates" / "hcu"
    common_dir.mkdir(parents=True)
    (common_dir / "common.h").write_text(_MOCK_COMMON_H, encoding="utf-8")

    test_cpp = tmp_path / "test_cache_warmup.cc"
    test_cpp.write_text(_HOST_TEST_CPP, encoding="utf-8")
    test_bin = tmp_path / "test_cache_warmup"

    cmd = [
        cxx,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        f"-I{mock_inc}",
        f"-I{_SRC_DIR}",
        str(test_cpp),
        "-o",
        str(test_bin),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stderr}"

    run = subprocess.run([str(test_bin)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Host test failed:\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    assert "ALL_HCU_CACHE_WARMUP_HOST_TESTS_PASSED" in run.stdout
