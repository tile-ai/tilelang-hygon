#pragma once

#include <cstdint>
#include <tl_templates/hcu/common.h>

namespace tl {

struct CacheWarmupRequest {
  int32x4_t resource;
  unsigned byte_offset;
};

template <typename T>
TL_DEVICE CacheWarmupRequest cache_warmup(const T *src, std::int64_t row_offset,
                                          std::int64_t num_rows,
                                          std::int64_t row_size,
                                          std::int64_t num_tile_rows) {
  // Sampling interval in bytes and maximum number of sample locations.
  constexpr std::uint64_t kPageBytes = 2ull * 1024 * 1024;
  constexpr unsigned kMaxPages = 16;
  constexpr std::uint64_t kMaxResourceBytes = 0xfffffff8ull;

  // Clamp [row_offset, row_offset + num_tile_rows) to [0, num_rows) without
  // signed overflow or unsigned wraparound.
  std::int64_t valid_start = 0;
  std::int64_t valid_rows = 0;
  if (src != nullptr && num_rows > 0 && row_size > 0 && num_tile_rows > 0 &&
      row_offset < num_rows) {
    if (row_offset < 0) {
      const std::int64_t clamped_end = row_offset + num_tile_rows;
      if (clamped_end > 0) {
        valid_start = 0;
        valid_rows = clamped_end < num_rows ? clamped_end : num_rows;
      }
    } else {
      const std::int64_t remaining_rows = num_rows - row_offset;
      valid_start = row_offset;
      valid_rows =
          num_tile_rows < remaining_rows ? num_tile_rows : remaining_rows;
    }
  }

  std::uint64_t span_bytes = 0;
  if (valid_rows > 0) {
    const std::uint64_t u_rows = static_cast<std::uint64_t>(valid_rows);
    const std::uint64_t u_row_size = static_cast<std::uint64_t>(row_size);
    constexpr std::uint64_t kElemBytes = sizeof(T);
    constexpr std::uint64_t max_elems = kMaxResourceBytes / kElemBytes;
    if (u_rows > max_elems / u_row_size) {
      span_bytes = kMaxResourceBytes;
    } else {
      span_bytes = u_rows * u_row_size * kElemBytes;
    }
  }

  const std::uint64_t page_count =
      span_bytes >= sizeof(unsigned)
          ? 1 + (span_bytes - sizeof(unsigned)) / kPageBytes
          : 0;
  const unsigned pages =
      page_count > kMaxPages ? kMaxPages : static_cast<unsigned>(page_count);
  const unsigned thread =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const unsigned lane = thread % warpSize;

  // When no valid 4-byte sample exists, zero the resource range and set an
  // out-of-range offset so hardware bounds checks suppress the buffer_load.
  unsigned byte_offset = 0xffffffffu;
  std::uint32_t resource_bytes = 0u;
  const T *tile_base = src;
  if (pages > 0) {
    // Each wave samples the same locations; remaining lanes reuse offset zero.
    const unsigned page = lane < pages ? lane : 0;
    byte_offset = static_cast<unsigned>(page * kPageBytes);
    resource_bytes = static_cast<std::uint32_t>(span_bytes);
    tile_base = src + static_cast<std::uint64_t>(valid_start) *
                          static_cast<std::uint64_t>(row_size);
  }

  auto resource = make_wave_buffer_resource(tile_base, resource_bytes);
  resource.w = (7 << 12) | (4 << 15);
  return {resource, byte_offset};
}

} // namespace tl
