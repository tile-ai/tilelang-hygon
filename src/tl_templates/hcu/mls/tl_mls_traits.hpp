// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

/*
 * mls_traits for tilelang MlsAtom types. Ported from ck_tile
 * hcu_mls_traits_gfx938. Used by mls_generic_detail and make_lds_desc_generic.
 */

#include <tl_templates/hcu/core.hpp>

#include <tl_templates/hcu/mls/tl_mls_atom_gfx938.hpp>

namespace tl {
namespace mls {

template <typename MlsAtom, ::tl::index_t Alt> struct mls_traits;

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_32x16_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_16x32_trans_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_32x32_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_32x32_trans_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_64x16_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kMN1 = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN0, kK, kMN1);
};

template <> struct mls_traits<tl::mls::gfx938_mls_16x64_trans_b16, 1> {
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kMN, kK1);
};

template <> struct mls_traits<tl::mls::gfx938_mls_16x64_trans_b16, 2> {
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<32>{};
  static constexpr auto kSlots = ::tl::number<2>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kSlots, kMN, kK1);
};

template <> struct mls_traits<tl::mls::gfx938_mls_64x16_b8, 1> {
  static constexpr auto kMN = ::tl::number<64>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

// Alt2 and Alt4 both split each 64-column strip across two 512B K slots.
template <typename Atom> struct gfx938_b8_interleaved {
  static constexpr auto kMN1 = ::tl::number<64>{};
  static constexpr auto kMN0 =
      ::tl::number<Atom::TileShape.at(::tl::number<0>{}) / kMN1>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<8>{};
  static constexpr auto kSlots = ::tl::number<2>{};
  static constexpr auto PackedShape =
      ::tl::make_tuple(kMN0, kK0, kSlots, kK1, kMN1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_64x16_b8, Alt>
    : gfx938_b8_interleaved<tl::mls::gfx938_mls_64x16_b8> {
  static_assert(Alt == 2 || Alt == 4, "Unsupported interleave config");
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_16x64_trans_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<64>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

// A 64-column strip holds two parts of 32 rows each. Rows 0/1 and
// 2/3 of every group of four go to different parts.
template <typename Atom> struct gfx938_b8_trans_alt4 {
  static constexpr auto kMN = Atom::TileShape.at(::tl::number<0>{});
  static constexpr auto kK1 = ::tl::number<64>{};
  static constexpr auto kK0 =
      ::tl::number<Atom::TileShape.at(::tl::number<1>{}) / kK1>{};
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kMN2 = ::tl::number<2>{};
  static constexpr auto kMN1 = ::tl::number<kMN / (kMN0 * kMN2)>{};
  static constexpr auto kSlots = ::tl::number<64 / kMN>{};
  static constexpr auto PackedShape =
      ::tl::make_tuple(kK0, kMN0, kSlots, kMN1, kMN2, kK1);
};

template <>
struct mls_traits<tl::mls::gfx938_mls_16x64_trans_b8, 4>
    : gfx938_b8_trans_alt4<tl::mls::gfx938_mls_16x64_trans_b8> {};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_64x32_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<64>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_32x64_trans_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<64>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <>
struct mls_traits<tl::mls::gfx938_mls_32x64_trans_b8, 4>
    : gfx938_b8_trans_alt4<tl::mls::gfx938_mls_32x64_trans_b8> {};

template <> struct mls_traits<tl::mls::gfx938_mls_128x16_b8, 1> {
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kMN1 = ::tl::number<64>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto kSlots = ::tl::number<2>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN0, kSlots, kK, kMN1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx938_mls_128x16_b8, Alt>
    : gfx938_b8_interleaved<tl::mls::gfx938_mls_128x16_b8> {
  static_assert(Alt == 2 || Alt == 4, "Unsupported interleave config");
};

template <> struct mls_traits<tl::mls::gfx938_mls_16x128_trans_b8, 1> {
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<64>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kMN, kK1);
};

template <> struct mls_traits<tl::mls::gfx938_mls_16x128_trans_b8, 2> {
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<64>{};
  static constexpr auto kSlots = ::tl::number<2>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kSlots, kMN, kK1);
};

template <>
struct mls_traits<tl::mls::gfx938_mls_16x128_trans_b8, 4>
    : gfx938_b8_trans_alt4<tl::mls::gfx938_mls_16x128_trans_b8> {};

#if !defined(__HIP_DEVICE_COMPILE__) ||                                        \
    (defined(__gfx946__) || defined(__gfx948__) || defined(__gfx92a__))
#include <tl_templates/hcu/mls/tl_mls_atom_gfx946.hpp>

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_32x16_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x32_trans_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_32x32_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_32x32_trans_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

// gfx946 64x16_b16: differs from gfx938 - has kSlots=4, PackedShape=(kMN0,
// kSlots, kK, kMN1)
template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_64x16_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kMN1 = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN0, kSlots, kK, kMN1);
};

// gfx946 16x64_trans_b16: differs from gfx938 - both Alt 1,2 use kSlots=4,
// PackedShape=(kK0, kSlots, kMN, kK1)
template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x64_trans_b16, Alt> {
  static_assert(Alt == 1 || Alt == 2, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<32>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kSlots, kMN, kK1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x16_b32, Alt> {
  static_assert(Alt == 1, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x16_trans_b32, Alt> {
  static_assert(Alt == 1, "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_64x16_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<64>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_64x16_fp4, Alt>
    : mls_traits<tl::mls::gfx946_mls_64x16_b8, Alt> {};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x64_trans_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK = ::tl::number<64>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x64_trans_fp4, Alt>
    : mls_traits<tl::mls::gfx946_mls_16x64_trans_b8, Alt> {};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_64x32_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<64>{};
  static constexpr auto kK = ::tl::number<32>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_32x64_trans_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<32>{};
  static constexpr auto kK = ::tl::number<64>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN, kK);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_128x16_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto kMN1 = ::tl::number<64>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN0, kSlots, kK, kMN1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x128_trans_b8, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<64>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kSlots, kMN, kK1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x128_trans_b4, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<64>{};
  static constexpr auto kSlots = ::tl::number<2>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kSlots, kMN, kK0, kK1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_128x16_b4, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<128>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK, kMN);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_256x16_b4, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  // The two 128-row halves are 4KB apart.  Each half keeps the same layout as
  // matrix_load_128x16_b4, with the slot dimension placed between halves.
  static constexpr auto kMN0 = ::tl::number<2>{};
  static constexpr auto kK = ::tl::number<16>{};
  static constexpr auto kMN1 = ::tl::number<128>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kMN0, kSlots, kK, kMN1);
};

template <::tl::index_t Alt>
struct mls_traits<tl::mls::gfx946_mls_16x256_trans_b4, Alt> {
  static_assert(Alt == 1 || Alt == 2 || Alt == 4,
                "Unsupported interleave config");
  static constexpr auto kMN = ::tl::number<16>{};
  static constexpr auto kK0 = ::tl::number<2>{};
  static constexpr auto kK1 = ::tl::number<128>{};
  static constexpr auto kSlots = ::tl::number<4>{};
  static constexpr auto PackedShape = ::tl::make_tuple(kK0, kSlots, kMN, kK1);
};

#endif

} // namespace mls
} // namespace tl
