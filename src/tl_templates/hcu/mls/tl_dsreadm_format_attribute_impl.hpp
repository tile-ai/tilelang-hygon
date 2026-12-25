// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

/*
 * DsreadmFormatAttribute and Impl structs for DsreadmFormatDispatcher.
 * Impl uses __builtin_hcu_ds_read_matrix_format_* instead of inline asm.
 */

#include <tl_templates/hcu/core.hpp>
#include <tl_templates/hcu/mls/mls_param_traits.hpp>

namespace tl {
namespace mls {

template <typename T, typename = void> struct ds_read_format_storage_type {
  using type = T;
};

template <typename T>
struct ds_read_format_storage_type<
    T, std::enable_if_t<(mls_elem_bits_v<::tl::remove_cvref_t<T>> == 4 &&
                         sizeof(::tl::remove_cvref_t<T>) == 1)>> {
  using type = uint8_t;
};

template <typename Impl> struct DsreadmFormatAttribute {
  using ImplType = ::tl::remove_cvref_t<Impl>;

  static constexpr ::tl::index_t kMN = ImplType::kMN;
  static constexpr ::tl::index_t kK = ImplType::kK;

  static constexpr ::tl::index_t kMN0StorePerlane = ImplType::kMN0StorePerLane;
  static constexpr ::tl::index_t kMNStoreLane = ImplType::kMNStoreLane;
  static constexpr ::tl::index_t kMN1StorePerLane = ImplType::kMN1StorePerLane;
  static constexpr ::tl::index_t kKStoreLane = ImplType::kKStoreLane;
  static constexpr ::tl::index_t kKStorePerLane = ImplType::kKStorePerLane;

  static constexpr ::tl::index_t kVectorLength = ImplType::kVectorLength;

  using WarpStoreDstrEncoding = ::tl::tile_distribution_encoding<
      ::tl::sequence<>,
      ::tl::tuple<
          ::tl::sequence<kMN0StorePerlane, kMNStoreLane, kMN1StorePerLane>,
          ::tl::sequence<kKStoreLane, kKStorePerLane>>,
      ::tl::tuple<::tl::sequence<2, 1>>, ::tl::tuple<::tl::sequence<0, 1>>,
      ::tl::sequence<1, 1, 2>, ::tl::sequence<0, 2, 1>>;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE auto operator()(TL_LDS_ADDR T *smem_ptr,
                            ::tl::number<offset>) const {
    using StorageT =
        typename ds_read_format_storage_type<::tl::remove_cvref_t<T>>::type;
    using VectorType = ::tl::ext_vector_t<StorageT, kVectorLength>;
    using RetType = ::tl::thread_buffer<VectorType, 1>;

    RetType ret;
    Impl{}(smem_ptr, ret.template get_as<VectorType>()[::tl::number<0>{}],
           ::tl::number<offset>{});

    return ret;
  }
};

template <typename Impl> struct DsreadmPadByteAttribute {
  using ImplType = ::tl::remove_cvref_t<Impl>;

  static constexpr ::tl::index_t kMN = ImplType::kMN;
  static constexpr ::tl::index_t kK = ImplType::kK;

  static constexpr ::tl::index_t kMN0StorePerlane = ImplType::kMN0StorePerLane;
  static constexpr ::tl::index_t kMNStoreLane = ImplType::kMNStoreLane;
  static constexpr ::tl::index_t kMN1StorePerLane = ImplType::kMN1StorePerLane;
  static constexpr ::tl::index_t kKStoreLane = ImplType::kKStoreLane;
  static constexpr ::tl::index_t kKStorePerLane = ImplType::kKStorePerLane;
  static constexpr ::tl::index_t kVectorLength = ImplType::kVectorLength;

  using WarpStoreDstrEncoding = ::tl::tile_distribution_encoding<
      ::tl::sequence<>,
      ::tl::tuple<
          ::tl::sequence<kMN0StorePerlane, kMNStoreLane, kMN1StorePerLane>,
          ::tl::sequence<kKStoreLane, kKStorePerLane>>,
      ::tl::tuple<::tl::sequence<2, 1>>, ::tl::tuple<::tl::sequence<0, 1>>,
      ::tl::sequence<1, 1, 2>, ::tl::sequence<0, 2, 1>>;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE auto operator()(TL_LDS_ADDR T *smem_ptr,
                            ::tl::number<offset>) const {
    using VectorType = ::tl::ext_vector_t<uint8_t, kVectorLength>;
    using RetType = ::tl::thread_buffer<VectorType, 1>;

    RetType ret;
    Impl{}(smem_ptr, ret.template get_as<VectorType>()[::tl::number<0>{}],
           ::tl::number<offset>{});

    return ret;
  }
};

// ========== Impl structs (builtin-based) ==========

struct DsreadmFormatAttributeImpl_M32x16_B16 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 2;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x2, row:0x2, col:0x1, alt:0x0
    TL_LDS_ADDR short *ptr = reinterpret_cast<TL_LDS_ADDR short *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_u16(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_M32x16_B16_ALT2 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 2;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x2, row:0x2, col:0x1, alt:0x1
    TL_LDS_ADDR short *ptr = reinterpret_cast<TL_LDS_ADDR short *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_u16(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x1),
            static_cast<char>(0x1)));
  }
};

struct DsreadmFormatAttributeImpl_MT32x16_B16 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x2, row:0x2, col:0x1, alt:0x0
#if 0 // TEMP: inline asm when builtin causes compile error on gfx938
        ::tl::hcu_ds_read_matrix_trans_format_asm_impl(
            reinterpret_cast<uintptr_t>(smem), ret, ::tl::number<offset>{},
            ::tl::number<0x2>{}, ::tl::number<0x2>{}, ::tl::number<0x1>{},
            ::tl::number<0x0>{});
#else
    TL_LDS_ADDR short *ptr = reinterpret_cast<TL_LDS_ADDR short *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u16(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x1),
            static_cast<char>(0x0)));
#endif
  }
};

struct DsreadmFormatAttributeImpl_MT16x32_B16_ALT2 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 2;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x2, row:0x1, col:0x2, alt:0x1
    TL_LDS_ADDR short *ptr = reinterpret_cast<TL_LDS_ADDR short *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u16(
            ptr, offset, static_cast<char>(0x1), static_cast<char>(0x2),
            static_cast<char>(0x1)));
  }
};

struct DsreadmFormatAttributeImpl_M16x16_B32_F32 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x4, row:0x1, col:0x1, alt:0x0
    TL_LDS_ADDR float *ptr = reinterpret_cast<TL_LDS_ADDR float *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_f32(
            ptr, offset, static_cast<char>(0x1), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_MT16x16_B32_F32 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x4, row:0x1, col:0x1, alt:0x0
    TL_LDS_ADDR float *ptr = reinterpret_cast<TL_LDS_ADDR float *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_f32(
            ptr, offset, static_cast<char>(0x1), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_M16x16_B32_TF32 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x4, row:0x1, col:0x1, alt:0x0
    TL_LDS_ADDR int *ptr = reinterpret_cast<TL_LDS_ADDR int *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_tf32(
            ptr, offset, static_cast<char>(0x1), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_MT16x16_B32_TF32 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 16;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 4;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x4, row:0x1, col:0x1, alt:0x0
    TL_LDS_ADDR int *ptr = reinterpret_cast<TL_LDS_ADDR int *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_tf32(
            ptr, offset, static_cast<char>(0x1), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

// b8 related

// DS_S_READ_M32X32_B8
struct DsreadmFormatAttributeImpl_M32x32_B8 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 2;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x1, row:2, col:2, alt:0
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_u8(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x2),
            static_cast<char>(0x0)));
  }
};

// DS_S_READ_M32X32_B8_ALT2
struct DsreadmFormatAttributeImpl_M32x32_B8_ALT2 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 2;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x1, row:0x2, col:0x2, alt:0x1
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_u8(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x2),
            static_cast<char>(0x1)));
  }
};

// Two non-transposed Alt4 reads cover a logical 64x32 B8 tile.
template <::tl::index_t PartRows>
struct DsreadmFormatAttributeImpl_M64x32_B8_ALT4 {
  static constexpr ::tl::index_t kMN = 64;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 4;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 4;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    auto *ptr = reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    // The MLS packing determines the distance to the upper four K bytes
    // of each MMAC operand, in 64-byte LDS rows.
    auto low = ::tl::bit_cast<::tl::int32x4_t>(
        __builtin_hcu_ds_read_matrix_format_u8(ptr, offset, 3, 1, 2));
    auto high =
        ::tl::bit_cast<::tl::int32x4_t>(__builtin_hcu_ds_read_matrix_format_u8(
            ptr, offset + PartRows * kMN, 3, 1, 2));
    // Form each MMAC operand as a 64-bit register pair.
    using PairVector = ::tl::ext_vector_t<uint64_t, 4>;
    auto pack = [](int lo, int hi) {
      return uint64_t(uint32_t(lo)) | (uint64_t(uint32_t(hi)) << 32);
    };
    PairVector ordered{pack(low[0], high[0]), pack(low[1], high[1]),
                       pack(low[2], high[2]), pack(low[3], high[3])};
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(ordered);
  }
};

// DS_S_READ_MT64X16_B8
struct DsreadmFormatAttributeImpl_MT16x64_B8 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 64;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 16;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x1, row:0x3, col:0x1, alt:0x0
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u8(
            ptr, offset, static_cast<char>(0x3), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

// DS_S_READ_MT32X32_B8_ALT2
struct DsreadmFormatAttributeImpl_MT32x32_B8_ALT2 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 2;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    // element:0x1, row:0x2, col:0x2, alt:0x1
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u8(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x2),
            static_cast<char>(0x1)));
  }
};

// A pair of transposed Alt4 reads covers a logical 64x32 B8 tile.
// The first instruction reads OC 0/2, the second OC 1/3 in each lane.
struct DsreadmFormatAttributeImpl_MT64x32_B8_ALT4 {
  static constexpr ::tl::index_t kMN = 64;
  static constexpr ::tl::index_t kK = 32;
  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;
  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 4;
  static constexpr ::tl::index_t kKStorePerLane = 8;
  static constexpr ::tl::index_t kMNInterleave = 4;
  static constexpr ::tl::index_t kVectorLength = 32;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    auto *ptr = reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    // The 32x64 transposed B8 MLS atom has a 64-byte stride in N.
    auto even = ::tl::bit_cast<::tl::int32x4_t>(
        __builtin_hcu_ds_read_matrix_trans_format_u8(ptr, offset, 2, 2, 2));
    auto odd = ::tl::bit_cast<::tl::int32x4_t>(
        __builtin_hcu_ds_read_matrix_trans_format_u8(ptr, offset + 64, 2, 2,
                                                     2));
    // The native read orders the two K dwords before the second OC.
    ::tl::int32x8_t ordered;
    ordered[0] = even[0];
    ordered[1] = even[1];
    ordered[2] = odd[0];
    ordered[3] = odd[1];
    ordered[4] = even[2];
    ordered[5] = even[3];
    ordered[6] = odd[2];
    ordered[7] = odd[3];
    ret = ::tl::bit_cast<::tl::ext_vector_t<T, kVectorLength>>(ordered);
  }
};

template <::tl::index_t Alt>
struct DsreadmFormatAttributeImpl_M32x32_B4_PADBYTE {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 2;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<uint8_t, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    TL_LDS_ADDR int *ptr = reinterpret_cast<TL_LDS_ADDR int *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<uint8_t, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_padbyte_b4(ptr, offset,
                                                static_cast<char>(Alt)));
  }
};

template <::tl::index_t Alt>
struct DsreadmFormatAttributeImpl_MT32x32_B4_PADBYTE {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 32;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 2;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 8;

  static constexpr ::tl::index_t kMNInterleave = 1;
  static constexpr ::tl::index_t kVectorLength =
      kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<uint8_t, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    TL_LDS_ADDR int *ptr = reinterpret_cast<TL_LDS_ADDR int *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<uint8_t, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_padbyte_b4(ptr, offset,
                                                      static_cast<char>(Alt)));
  }
};

// b4 format path: input/output stay packed b4.
struct DsreadmFormatAttributeImpl_M32x64_B4 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 64;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 2;
  static constexpr ::tl::index_t kMN1StorePerLane = 1;
  static constexpr ::tl::index_t kKStorePerLane = 16;

  static constexpr ::tl::index_t kMNInterleave = 1;
  // b4 store counts are logical fp4; vector length counts packed bytes.
  static constexpr ::tl::index_t kVectorLength =
      (kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane) / 2;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    using StorageT =
        typename ds_read_format_storage_type<::tl::remove_cvref_t<T>>::type;
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<StorageT, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_format_u4(
            ptr, offset, static_cast<char>(0x2), static_cast<char>(0x3),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_MT32x64_B4 {
  static constexpr ::tl::index_t kMN = 32;
  static constexpr ::tl::index_t kK = 64;

  static constexpr ::tl::index_t kMNStoreLane = 16;
  static constexpr ::tl::index_t kKStoreLane = 4;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 16;

  static constexpr ::tl::index_t kMNInterleave = 1;
  // b4 store counts are logical fp4; vector length counts packed bytes.
  static constexpr ::tl::index_t kVectorLength =
      (kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane) / 2;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    using StorageT =
        typename ds_read_format_storage_type<::tl::remove_cvref_t<T>>::type;
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<StorageT, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u4(
            ptr, offset, static_cast<char>(0x3), static_cast<char>(0x2),
            static_cast<char>(0x0)));
  }
};

struct DsreadmFormatAttributeImpl_MT16x128_B4 {
  static constexpr ::tl::index_t kMN = 16;
  static constexpr ::tl::index_t kK = 128;

  static constexpr ::tl::index_t kMNStoreLane = 8;
  static constexpr ::tl::index_t kKStoreLane = 8;

  static constexpr ::tl::index_t kMN0StorePerLane = 1;
  static constexpr ::tl::index_t kMN1StorePerLane = 2;
  static constexpr ::tl::index_t kKStorePerLane = 16;

  static constexpr ::tl::index_t kMNInterleave = 1;
  // b4 store counts are logical fp4; vector length counts packed bytes.
  static constexpr ::tl::index_t kVectorLength =
      (kMN0StorePerLane * kMN1StorePerLane * kKStorePerLane) / 2;

  template <typename T, ::tl::index_t offset>
  TL_DEVICE void operator()(TL_LDS_ADDR T *smem,
                            ::tl::ext_vector_t<T, kVectorLength> &ret,
                            ::tl::number<offset>) const {
    using StorageT =
        typename ds_read_format_storage_type<::tl::remove_cvref_t<T>>::type;
    TL_LDS_ADDR unsigned char *ptr =
        reinterpret_cast<TL_LDS_ADDR unsigned char *>(smem);
    ret = ::tl::bit_cast<::tl::ext_vector_t<StorageT, kVectorLength>>(
        __builtin_hcu_ds_read_matrix_trans_format_u4(
            ptr, offset, static_cast<char>(0x4), static_cast<char>(0x1),
            static_cast<char>(0x0)));
  }
};

} // namespace mls
} // namespace tl
