// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdint.h>
#include <tl_templates/hcu/mls/tilelang_mls_base.hpp>

namespace tl {
namespace tls {

using tls_int4 = int __attribute__((ext_vector_type(4)));

template <int SampleIdx, bool BypassL1 = false>
TL_DEVICE void issue_img2col(tls_int4 resource, tls_int4 sampler,
                             uint32_t lds) {
  // S# is wave-uniform and the ISA requires SGPRs. Preserve that contract
  // even when setup for several constant-sample requests is vectorized.
  sampler = {__builtin_amdgcn_readfirstlane(sampler[0]),
             __builtin_amdgcn_readfirstlane(sampler[1]),
             __builtin_amdgcn_readfirstlane(sampler[2]),
             __builtin_amdgcn_readfirstlane(sampler[3])};
  // BPS is supported on gfx948/B1, not gfx946. Never force an unassigned
  // encoding bit merely because a performance model happens to accept it.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx948__)
  static_assert(
      !BypassL1,
      "TLS bypass_l1=True requires gfx948/B1; gfx946 does not support BPS");
#endif
  // Retain builtin dependency/completion accounting; the caller owns groups.
  __builtin_hcu_tensor_load(
      resource, sampler,
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(lds)), 0, 0, 0,
      SampleIdx, false, false
#if defined(__gfx948__)
      ,
      BypassL1 // BPS
#endif
  );
}

// An explicit switch lets LLVM retain exact immediate cases and an
// unreachable default when lowering has proved the whole sample window.
// Keeping that default explicit also avoids depending on llvm.assume being
// propagated through the HCU backend's switch lowering.
template <int FilterSize, bool CheckSampleBounds, typename Issue>
TL_DEVICE void dispatch_img2col_sample(int sample, const Issue &issue) {
  static_assert(FilterSize == 1 || FilterSize == 3 || FilterSize == 5 ||
                FilterSize == 7);
#define TL_TLS_SAMPLE_CASE(Index)                                              \
  case Index:                                                                  \
    if constexpr (Index < FilterSize * FilterSize) {                           \
      issue(::tl::number<Index>{});                                            \
      return;                                                                  \
    }                                                                          \
    break;
  switch (sample) {
    TL_TLS_SAMPLE_CASE(0)
    TL_TLS_SAMPLE_CASE(1)
    TL_TLS_SAMPLE_CASE(2)
    TL_TLS_SAMPLE_CASE(3)
    TL_TLS_SAMPLE_CASE(4)
    TL_TLS_SAMPLE_CASE(5)
    TL_TLS_SAMPLE_CASE(6)
    TL_TLS_SAMPLE_CASE(7)
    TL_TLS_SAMPLE_CASE(8)
    TL_TLS_SAMPLE_CASE(9)
    TL_TLS_SAMPLE_CASE(10)
    TL_TLS_SAMPLE_CASE(11)
    TL_TLS_SAMPLE_CASE(12)
    TL_TLS_SAMPLE_CASE(13)
    TL_TLS_SAMPLE_CASE(14)
    TL_TLS_SAMPLE_CASE(15)
    TL_TLS_SAMPLE_CASE(16)
    TL_TLS_SAMPLE_CASE(17)
    TL_TLS_SAMPLE_CASE(18)
    TL_TLS_SAMPLE_CASE(19)
    TL_TLS_SAMPLE_CASE(20)
    TL_TLS_SAMPLE_CASE(21)
    TL_TLS_SAMPLE_CASE(22)
    TL_TLS_SAMPLE_CASE(23)
    TL_TLS_SAMPLE_CASE(24)
    TL_TLS_SAMPLE_CASE(25)
    TL_TLS_SAMPLE_CASE(26)
    TL_TLS_SAMPLE_CASE(27)
    TL_TLS_SAMPLE_CASE(28)
    TL_TLS_SAMPLE_CASE(29)
    TL_TLS_SAMPLE_CASE(30)
    TL_TLS_SAMPLE_CASE(31)
    TL_TLS_SAMPLE_CASE(32)
    TL_TLS_SAMPLE_CASE(33)
    TL_TLS_SAMPLE_CASE(34)
    TL_TLS_SAMPLE_CASE(35)
    TL_TLS_SAMPLE_CASE(36)
    TL_TLS_SAMPLE_CASE(37)
    TL_TLS_SAMPLE_CASE(38)
    TL_TLS_SAMPLE_CASE(39)
    TL_TLS_SAMPLE_CASE(40)
    TL_TLS_SAMPLE_CASE(41)
    TL_TLS_SAMPLE_CASE(42)
    TL_TLS_SAMPLE_CASE(43)
    TL_TLS_SAMPLE_CASE(44)
    TL_TLS_SAMPLE_CASE(45)
    TL_TLS_SAMPLE_CASE(46)
    TL_TLS_SAMPLE_CASE(47)
    TL_TLS_SAMPLE_CASE(48)
  default:
    break;
  }
#undef TL_TLS_SAMPLE_CASE
  // Unproven invalid taps retain the previous no-issue behavior. This does
  // not zero-fill an invalid sample window; the API still requires validity.
  if constexpr (!CheckSampleBounds)
    __builtin_unreachable();
}

template <int FilterSize, bool CheckSampleBounds, bool BypassL1 = false>
TL_DEVICE void dispatch_img2col_sample(int sample, tls_int4 resource,
                                       tls_int4 sampler, uint32_t lds) {
  dispatch_img2col_sample<FilterSize, CheckSampleBounds>(
      sample, [&](auto index) {
        issue_img2col<index.value, BypassL1>(resource, sampler, lds);
      });
}

// Use the transposed MLS LDS descriptor and warp partition. Both element
// widths transfer a 64-byte channel group per pixel.
template <typename Element, int N, int H, int W, int C, typename BlockSize,
          typename MlsTileSize, int WarpM, int WarpK,
          ::tl::hcu_target_enum Arch, int FilterSize, int Padding, int Stride,
          int Dilation, bool OobFill, int SampleNum, bool IsFilter,
          bool CheckSampleBounds, bool BypassL1>
struct img2col_load_state {
  static constexpr int ElementBytes = sizeof(Element);
  static_assert(ElementBytes == 1 || ElementBytes == 2);
  static constexpr int ChannelsPerRequest = 64 / ElementBytes;
  static constexpr int TensorFormat = ElementBytes == 1 ? 3 : 2;
  static constexpr int ChannelEncoding = ElementBytes == 1 ? 2 : 1;
  using MlsBase = ::tl::mls::tilelang_mls_base<BlockSize, MlsTileSize, WarpM,
                                               WarpK, Element, 1, true, Arch>;
  static constexpr int TileM = MlsTileSize::at(::tl::number<0>{});
  static constexpr int TileK = MlsTileSize::at(::tl::number<1>{});
  static constexpr int TotalK = BlockSize::at(::tl::number<1>{});
  static_assert(SampleNum > 0 && TotalK % SampleNum == 0);
  static constexpr int SampleK = TotalK / SampleNum;
  static_assert(SampleK >= ChannelsPerRequest &&
                SampleK % ChannelsPerRequest == 0);
  static_assert((TileM == 16 || TileM == 32) &&
                (TileK == ChannelsPerRequest ||
                 (ElementBytes == 2 && TileM == 16 && TileK == 64)));
  static constexpr int RequestsPerTile = TileK / ChannelsPerRequest;
  static constexpr int Requests = MlsBase::NumWarpAccess * RequestsPerTile;
  static constexpr int OH =
      IsFilter
          ? 1
          : (H + 2 * Padding - Dilation * (FilterSize - 1) - 1) / Stride + 1;
  static constexpr int OW =
      IsFilter
          ? 1
          : (W + 2 * Padding - Dilation * (FilterSize - 1) - 1) / Stride + 1;
  tls_int4 resource_;
  tls_int4 samplers_[Requests];
  uint32_t lds_offsets_[Requests];
  int sample_offsets_[Requests];

  // Setup has no memory accesses or synchronization. Cache only state that
  // does not depend on the reduction channel/sample or pipeline destination.
  TL_DEVICE img2col_load_state(const void *src, int ox, int oy, int on,
                               int warp_id_offset, int runtime_n = N,
                               int runtime_h = H, int runtime_w = W) {
    constexpr auto desc = MlsBase::get_tile_lds_desc();
    // Runtime tensor extents are uniform launch arguments. Scalarizing them
    // again would create unnecessary VGPR copies across the producer fork.
    const int n_length = N ? N : runtime_n;
    const int h_length = H ? H : runtime_h;
    const int w_length = W ? W : runtime_w;
    __builtin_assume(n_length > 0 && n_length <= 65535);
    __builtin_assume(h_length > 0 && h_length <= 65535);
    __builtin_assume(w_length > 0 && w_length <= 65535);
    const int output_h =
        H ? OH
          : (h_length + 2 * Padding - Dilation * (FilterSize - 1) - 1) /
                    Stride +
                1;
    const int output_w =
        W ? OW
          : (w_length + 2 * Padding - Dilation * (FilterSize - 1) - 1) /
                    Stride +
                1;
    __builtin_assume(output_h > 0);
    __builtin_assume(output_w > 0);
    // Recompose the wave-uniform linear pixel before scalarizing. This lets
    // LLVM cancel div/rem pairs in caller-provided output coordinates, then
    // keeps per-request coordinate decoding and S# packing on SALU.
    const int pixel_base = __builtin_amdgcn_readfirstlane(
        on * output_h * output_w + oy * output_w + ox);
    const int output_channel =
        IsFilter ? __builtin_amdgcn_readfirstlane(on) : 0;

    const uintptr_t address = reinterpret_cast<uintptr_t>(src);
    resource_ = {static_cast<int>(address),
                 static_cast<int>((address >> 32) & 0xffffu) | (1 << 25) |
                     (1 << 26) | (TensorFormat << 28) |
                     (IsFilter ? static_cast<int>(0x80000000u) : 0),
                 (w_length << 16) | C, (n_length << 16) | h_length};
    // Reuse the existing coordinate adaptor without constructing a global MLS
    // resource.
    constexpr auto cluster_adaptor = ::tl::make_single_stage_tensor_adaptor(
        ::tl::make_tuple(::tl::make_merge_transform(MlsBase::WarpCluster)),
        ::tl::make_tuple(
            typename ::tl::arithmetic_sequence_gen<0, 2, 1>::type{}),
        ::tl::make_tuple(::tl::sequence<0>{}));
    // Use the uniform workgroup-wave builtin when the compiler provides it.
    // get_warp_id() retains a fallback for compilers without the builtin.
    const int wave = ::tl::get_warp_id() - warp_id_offset;
    const auto cluster =
        cluster_adaptor.calculate_bottom_index(::tl::make_multi_index(wave));
    ::tl::static_for<0, MlsBase::NumWarpAccess, 1>{}([&](auto issue) {
      constexpr auto access = MlsBase::SFC_WarpAccess::get_index(issue);
      const auto coord = MlsBase::calculate_tile_warp_coord(cluster, access);
      const int m = coord[::tl::number<0>{}];
      const int k = coord[::tl::number<1>{}];
      const int pixel = pixel_base + m;
      const int row = pixel / output_w;
      const int x = pixel % output_w;
      const int y = row % output_h;
      // Runtime H/W need only two quotient/remainder pairs. Retain constant
      // division by H*W for the existing static specialization.
      const int n = H && W ? pixel / (output_h * output_w) : row / output_h;
      int spatial = IsFilter ? 0 : (y << 16) | x;
      int batch_or_channel = IsFilter ? output_channel + m : n;
      if constexpr (ElementBytes == 1 && !IsFilter) {
        // Keep cached B8 sampler coordinates in SGPRs even when LLVM uses
        // vector instructions to compute the wave-uniform div/rem.
        spatial = __builtin_amdgcn_readfirstlane(spatial);
        batch_or_channel = __builtin_amdgcn_readfirstlane(batch_or_channel);
        asm volatile("" : "+s"(spatial), "+s"(batch_or_channel));
      }
      ::tl::static_for<0, RequestsPerTile, 1>{}([&](auto channel_group) {
        const int dst_k = k + channel_group * ChannelsPerRequest;
        constexpr int index =
            issue.value * RequestsPerTile + channel_group.value;
        sample_offsets_[index] = dst_k / SampleK;
        const int channel = (dst_k % SampleK) / ChannelsPerRequest;
        samplers_[index] = {spatial,
                            (ChannelEncoding << 27) | (channel << 16) |
                                batch_or_channel,
                            (TileM == 32 ? 1 : 0) | ((Stride - 1) << 3) |
                                ((Dilation - 1) << 6) | (Padding << 8) |
                                (1 << 10) | ((FilterSize / 2) << 13),
                            OobFill ? (1 << 3) : 0};
        int offset = desc.calculate_offset(::tl::make_multi_index(m, dst_k)) *
                     ElementBytes;
        if constexpr (ElementBytes == 1) {
          // The offset depends only on the workgroup wave and the request.
          // Keep it scalar across the K loop without a VGPR round trip.
          asm("" : "+s"(offset));
        } else {
          offset = __builtin_amdgcn_readfirstlane(offset);
        }
        lds_offsets_[index] = offset;
      });
    });
  }

  template <int SampleIdx>
  TL_DEVICE void issue_single_sample(uint32_t base, int coffset) const {
    ::tl::static_for<0, Requests, 1>{}([&](auto request) {
      tls_int4 sampler = samplers_[request.value];
      sampler[1] += coffset << 16;
      const uint32_t lds = (base + lds_offsets_[request.value]) | 0x80000000u;
      issue_img2col<SampleIdx, BypassL1>(resource_, sampler, lds);
    });
  }

  TL_DEVICE void issue(void *dst_lds, int coffset, int sample_idx) const {
    // Keep channel packing and sample dispatch on SALU under the same
    // wave-uniform operand contract as the coordinates.
    coffset = __builtin_amdgcn_readfirstlane(coffset);
    sample_idx = __builtin_amdgcn_readfirstlane(sample_idx);
    const uint32_t base =
        __builtin_amdgcn_readfirstlane(reinterpret_cast<uintptr_t>(dst_lds));
    if constexpr (SampleNum == 1) {
      // Every request shares the same sample. Select its ISA immediate once,
      // then issue the whole tile without repeating the dynamic switch.
      dispatch_img2col_sample<FilterSize, CheckSampleBounds>(
          sample_idx, [&](auto sample) {
            issue_single_sample<sample.value>(base, coffset);
          });
      return;
    }
    // Multiple samples may give each request a different immediate.
    ::tl::static_for<0, Requests, 1>{}([&](auto request) {
      tls_int4 sampler = samplers_[request.value];
      sampler[1] += coffset << 16;
      const int sample = sample_idx + sample_offsets_[request.value];
      auto lds = base + lds_offsets_[request.value];
      // Keep MTRANS=1 for the first implementation. Current gfx946 PMD tests
      // observed identical img2col LDS bytes for MTRANS=0 and 1; this bit alone
      // must not be used to infer the DS reader's register/fragment layout.
      lds |= 0x80000000u;
      // SAMP_IDX is an ISA immediate. A frontend proof removes only the
      // invalid-range path; dynamic legal taps still select a constant case.
      dispatch_img2col_sample<FilterSize, CheckSampleBounds, BypassL1>(
          sample, resource_, sampler, lds);
    });
  }
};

template <int N, int H, int W, int C, typename BlockSize, typename MlsTileSize,
          int WarpM, int WarpK, ::tl::hcu_target_enum Arch, int FilterSize,
          int Padding, int Stride, int Dilation, bool OobFill,
          int SampleNum = 1, bool IsFilter = false,
          bool CheckSampleBounds = true, bool BypassL1 = false>
using img2col_load_state_b16 =
    img2col_load_state<half_t, N, H, W, C, BlockSize, MlsTileSize, WarpM, WarpK,
                       Arch, FilterSize, Padding, Stride, Dilation, OobFill,
                       SampleNum, IsFilter, CheckSampleBounds, BypassL1>;

template <int N, int H, int W, int C, typename BlockSize, typename MlsTileSize,
          int WarpM, int WarpK, ::tl::hcu_target_enum Arch, int FilterSize,
          int Padding, int Stride, int Dilation, bool OobFill,
          int SampleNum = 1, bool IsFilter = false,
          bool CheckSampleBounds = true, bool BypassL1 = false>
using img2col_load_state_b8 =
    img2col_load_state<int8_t, N, H, W, C, BlockSize, MlsTileSize, WarpM, WarpK,
                       Arch, FilterSize, Padding, Stride, Dilation, OobFill,
                       SampleNum, IsFilter, CheckSampleBounds, BypassL1>;

// Unhoisted fallback for effectful origins and direct C++ callers. It uses the
// identical setup/issue protocol and never inserts a wait or commit.
template <int N, int H, int W, int C, typename BlockSize, typename MlsTileSize,
          int WarpM, int WarpK, ::tl::hcu_target_enum Arch, int FilterSize,
          int Padding, int Stride, int Dilation, bool OobFill,
          int SampleNum = 1, bool IsFilter = false,
          bool CheckSampleBounds = true, bool BypassL1 = false>
TL_DEVICE void img2col_load_b16(const void *src, void *dst_lds, int ox, int oy,
                                int on, int coffset, int sample_idx,
                                int warp_id_offset, int runtime_n = N,
                                int runtime_h = H, int runtime_w = W) {
  img2col_load_state_b16<N, H, W, C, BlockSize, MlsTileSize, WarpM, WarpK, Arch,
                         FilterSize, Padding, Stride, Dilation, OobFill,
                         SampleNum, IsFilter, CheckSampleBounds, BypassL1>
      state(src, ox, oy, on, warp_id_offset, runtime_n, runtime_h, runtime_w);
  state.issue(dst_lds, coffset, sample_idx);
}

template <int N, int H, int W, int C, typename BlockSize, typename MlsTileSize,
          int WarpM, int WarpK, ::tl::hcu_target_enum Arch, int FilterSize,
          int Padding, int Stride, int Dilation, bool OobFill,
          int SampleNum = 1, bool IsFilter = false,
          bool CheckSampleBounds = true, bool BypassL1 = false>
TL_DEVICE void img2col_load_b8(const void *src, void *dst_lds, int ox, int oy,
                               int on, int coffset, int sample_idx,
                               int warp_id_offset, int runtime_n = N,
                               int runtime_h = H, int runtime_w = W) {
  img2col_load_state_b8<N, H, W, C, BlockSize, MlsTileSize, WarpM, WarpK, Arch,
                        FilterSize, Padding, Stride, Dilation, OobFill,
                        SampleNum, IsFilter, CheckSampleBounds, BypassL1>
      state(src, ox, oy, on, warp_id_offset, runtime_n, runtime_h, runtime_w);
  state.issue(dst_lds, coffset, sample_idx);
}

} // namespace tls
} // namespace tl
