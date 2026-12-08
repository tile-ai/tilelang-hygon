#pragma once

#include <cstring>
#include <hip/amd_detail/amd_warp_functions.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/core.hpp>
#include <type_traits>

#define HIPRT_INF_F __int_as_float(0x7f800000)
#define HIPRT_NEGINF_F __int_as_float(0xff800000)
#define HIPRT_NAN_F __int_as_float(0x7fffffff)
#define HIPRT_MIN_DENORM_F __int_as_float(0x00000001)
#define HIPRT_MAX_NORMAL_F __int_as_float(0x7f7fffff)
#define HIPRT_NEG_ZERO_F __int_as_float(0x80000000)
#define HIPRT_ZERO_F 0.0f
#define HIPRT_ONE_F 1.0f

/* double precision constants */
#define HIPRT_INF __hiloint2double(0x7ff00000, 0x00000000)
#define HIPRT_NAN __hiloint2double(0xfff80000, 0x00000000)

#define uint unsigned int
#define uchar unsigned char
#define ushort unsigned short

#define TL_DEVICE_NOINLINE __noinline__ __device__

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    hipError_t __err = (stmt);                                                 \
    if (__err != hipSuccess) {                                                 \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: %s - %s", __FILE__,          \
               __LINE__, hipGetErrorName(__err), hipGetErrorString(__err));    \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    hipError_t __err = hipGetLastError();                                      \
    if (__err != hipSuccess) {                                                 \
      snprintf(error_buf, ERROR_BUF_SIZE, "kernel_name: %s - %s",              \
               hipGetErrorName(__err), hipGetErrorString(__err));              \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define half _Float16
#define __float2half_rn(x) half(x)

#define hpow __ocml_pown_f16
#define hsqrt __ocml_sqrt_f16

using float16_t = _Float16;
using float16x2 =
    __attribute__((__vector_size__(2 * sizeof(float16_t)))) float16_t;
using float16x4 =
    __attribute__((__vector_size__(4 * sizeof(float16_t)))) float16_t;
using float16x8 =
    __attribute__((__vector_size__(8 * sizeof(float16_t)))) float16_t;
using float16x16 =
    __attribute__((__vector_size__(16 * sizeof(float16_t)))) float16_t;

using half_t = float16_t;

using bfloat16_t = __bf16;

struct bfloat16x2 {
  bfloat16_t x, y;
};

struct bfloat16x4 {
  bfloat16_t data[4];
};

struct bfloat16x8 {
  bfloat16_t data[8];
};

struct bfloat16x16 {
  bfloat16_t data[16];
};

typedef
    __attribute__((__vector_size__(4 * sizeof(short)))) short bfloat16x4_vec;
typedef
    __attribute__((__vector_size__(8 * sizeof(short)))) short bfloat16x8_vec;

using int32x2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using int32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using float32x2 = __attribute__((__vector_size__(2 * sizeof(float)))) float;
using float32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using float32x16 = __attribute__((__vector_size__(16 * sizeof(float)))) float;
using float32x32 = __attribute__((__vector_size__(32 * sizeof(float)))) float;

using int8x4 = __attribute__((__vector_size__(4 * sizeof(int8_t)))) int8_t;

TL_DEVICE half_t hcu_habs(half_t a) {
  float v = static_cast<float>(a);
  return static_cast<half_t>(v >= 0.0f ? v : -v);
}

TL_DEVICE bfloat16_t hcu_habs(bfloat16_t a) {
  float v = static_cast<float>(a);
  return static_cast<bfloat16_t>(v >= 0.0f ? v : -v);
}

TL_DEVICE half_t hexp(half_t x) {
  __half hx = static_cast<__half>(x);
  return static_cast<half_t>(::hexp(hx));
}

TL_DEVICE bfloat16_t hexp(bfloat16_t x) {
  __hip_bfloat16 bx = static_cast<__hip_bfloat16>(static_cast<float>(x));
  return static_cast<bfloat16_t>(static_cast<float>(::hexp(bx)));
}

// __shfl overload for _Float16/half_t
// There is no half_t version of __shfl in HIP, so we implement it ourselves
// here.
TL_DEVICE half_t __shfl(half_t var, int src_lane, int width = 64) {
  static_assert(sizeof(half_t) == sizeof(unsigned short), "");
  // Bit-preserving shuffle: use union to preserve exact bit pattern.
  union {
    unsigned short us;
    half_t f;
  } tmp;
  tmp.f = var;
  // Cast to int for __shfl, then cast back to preserve exact bits
  int shuffled = __shfl(static_cast<int>(tmp.us), src_lane, width);
  tmp.us = static_cast<unsigned short>(shuffled);
  return tmp.f;
}

// Shuffle FP8 as its raw byte.  HCU uses either wrapper structs or native
// _BitInt(8) aliases depending on the target; bit_cast handles both without a
// numeric FP8 -> float -> FP8 round trip.
#define TL_DEFINE_HCU_FP8_SHFL_OVERLOADS(TYPE)                                 \
  TL_DEVICE TYPE __shfl(TYPE value, int src_lane, int width = 64) {            \
    uint8_t raw = tl::bit_cast<uint8_t>(value);                                \
    raw = static_cast<uint8_t>(                                                \
        __shfl(static_cast<unsigned int>(raw), src_lane, width));              \
    return tl::bit_cast<TYPE>(raw);                                            \
  }                                                                            \
  TL_DEVICE TYPE __shfl_xor(TYPE value, int lane_mask, int width = 64) {       \
    uint8_t raw = tl::bit_cast<uint8_t>(value);                                \
    raw = static_cast<uint8_t>(                                                \
        __shfl_xor(static_cast<unsigned int>(raw), lane_mask, width));         \
    return tl::bit_cast<TYPE>(raw);                                            \
  }                                                                            \
  TL_DEVICE TYPE __shfl_down(TYPE value, unsigned int delta, int width = 64) { \
    uint8_t raw = tl::bit_cast<uint8_t>(value);                                \
    raw = static_cast<uint8_t>(                                                \
        __shfl_down(static_cast<unsigned int>(raw), delta, width));            \
    return tl::bit_cast<TYPE>(raw);                                            \
  }                                                                            \
  TL_DEVICE TYPE __shfl_up(TYPE value, unsigned int delta, int width = 64) {   \
    uint8_t raw = tl::bit_cast<uint8_t>(value);                                \
    raw = static_cast<uint8_t>(                                                \
        __shfl_up(static_cast<unsigned int>(raw), delta, width));              \
    return tl::bit_cast<TYPE>(raw);                                            \
  }

TL_DEFINE_HCU_FP8_SHFL_OVERLOADS(tl::fp8_t)
TL_DEFINE_HCU_FP8_SHFL_OVERLOADS(tl::bf8_t)

#undef TL_DEFINE_HCU_FP8_SHFL_OVERLOADS

// Pack two half_t values.
TL_DEVICE unsigned __pack_half2(const half_t x, const half_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

// Pack two bfloat16_t values.
TL_DEVICE unsigned __pack_bfloat162(const bfloat16_t x, const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

namespace tl {

// Replicate a small repeating unit across a wider vector type. Works
// for any (V, U) with sizeof(V) % sizeof(U) == 0, so codegen does not
// need a make_<type> constructor for every lane count.
template <typename V, typename U> TL_DEVICE V broadcast(const U unit) {
  static_assert(sizeof(V) % sizeof(U) == 0,
                "tl::broadcast requires the vector size to be a multiple of "
                "the unit size");
  V result;
  U *parts = reinterpret_cast<U *>(&result);
#pragma unroll
  for (int i = 0; i < static_cast<int>(sizeof(V) / sizeof(U)); ++i) {
    parts[i] = unit;
  }
  return result;
}

namespace detail {

TL_DEVICE constexpr int default_warp_size() { return 64; }

TL_DEVICE int linear_thread_idx_in_block() {
  return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

} // namespace detail

TL_DEVICE int get_lane_idx(int warp_size = detail::default_warp_size()) {
  warp_size = warp_size > 0 ? warp_size : detail::default_warp_size();
  return detail::linear_thread_idx_in_block() % warp_size;
}

TL_DEVICE int get_warp_idx_sync(int warp_size = detail::default_warp_size()) {
  warp_size = warp_size > 0 ? warp_size : detail::default_warp_size();
  return detail::linear_thread_idx_in_block() / warp_size;
}

TL_DEVICE int get_warp_idx(int warp_size = detail::default_warp_size()) {
  warp_size = warp_size > 0 ? warp_size : detail::default_warp_size();
  return detail::linear_thread_idx_in_block() / warp_size;
}

TL_DEVICE void sync_warp(unsigned long long mask = ~0ull) {
  (void)mask;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_s_barrier();
#endif
}

TL_DEVICE unsigned long long activemask() {
  return (unsigned long long)__ballot(1);
}

template <typename T>
TL_DEVICE unsigned long long match_any_sync(unsigned long long mask, T value) {
  constexpr int kWaveSize = 64;
  unsigned long long active = activemask() & mask;
  unsigned long long out = 0ull;
#pragma unroll
  for (int src = 0; src < kWaveSize; ++src) {
    if ((active >> src) & 1ull) {
      T src_value = __shfl(value, src, kWaveSize);
      if (src_value == value) {
        out |= (1ull << src);
      }
    }
  }
  return out & active;
}

// Packed x2 element-wise math helpers (scalar float2).
TL_DEVICE float2 add2(float2 a, float2 b) {
  float2 out;
  out.x = a.x + b.x;
  out.y = a.y + b.y;
  return out;
}

TL_DEVICE float2 sub2(float2 a, float2 b) {
  float2 out;
  out.x = a.x - b.x;
  out.y = a.y - b.y;
  return out;
}

TL_DEVICE float2 mul2(float2 a, float2 b) {
  float32x2 va = *reinterpret_cast<const float32x2 *>(&a);
  float32x2 vb = *reinterpret_cast<const float32x2 *>(&b);
  float32x2 vc = va * vb;
  return *reinterpret_cast<const float2 *>(&vc);
}

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
  float2 out;
  out.x = a.x * b.x + c.x;
  out.y = a.y * b.y + c.y;
  return out;
}

TL_DEVICE float2 max2(float2 a, float2 b) {
  float2 out;
  out.x = (a.x > b.x) ? a.x : b.x;
  out.y = (a.y > b.y) ? a.y : b.y;
  return out;
}

TL_DEVICE float2 min2(float2 a, float2 b) {
  float2 out;
  out.x = (a.x < b.x) ? a.x : b.x;
  out.y = (a.y < b.y) ? a.y : b.y;
  return out;
}

TL_DEVICE float2 abs2(float2 a) {
  float2 out;
  out.x = (a.x >= 0.0f) ? a.x : -a.x;
  out.y = (a.y >= 0.0f) ? a.y : -a.y;
  return out;
}

template <typename T> TL_DEVICE T from_uint1(uint1 v) {
  T r;
  memcpy(&r, &v, sizeof(T));
  return r;
}

template <typename T> TL_DEVICE uint1 to_uint1(T v) {
  uint1 r;
  memcpy(&r, &v, sizeof(uint1));
  return r;
}

TL_DEVICE bfloat16x2 add2(bfloat16x2 a, bfloat16x2 b) {
  return bfloat16x2{bfloat16_t(float(a.x) + float(b.x)),
                    bfloat16_t(float(a.y) + float(b.y))};
}

TL_DEVICE bfloat16x2 sub2(bfloat16x2 a, bfloat16x2 b) {
  return bfloat16x2{bfloat16_t(float(a.x) - float(b.x)),
                    bfloat16_t(float(a.y) - float(b.y))};
}

TL_DEVICE bfloat16x2 mul2(bfloat16x2 a, bfloat16x2 b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx946__) &&                  \
    __has_builtin(__builtin_hcu_pk_mul_bf16)
  using pair_type = short __attribute__((ext_vector_type(2)));
  // Each result uses matching halves: low selectors 00, high selectors 11.
  return __builtin_bit_cast(
      bfloat16x2,
      __builtin_hcu_pk_mul_bf16(__builtin_bit_cast(pair_type, a),
                                __builtin_bit_cast(pair_type, b), 0, 3));
#else
  return bfloat16x2{bfloat16_t(float(a.x) * float(b.x)),
                    bfloat16_t(float(a.y) * float(b.y))};
#endif
}

TL_DEVICE bfloat16x2 fma2(bfloat16x2 a, bfloat16x2 b, bfloat16x2 c) {
  return bfloat16x2{bfloat16_t(float(a.x) * float(b.x) + float(c.x)),
                    bfloat16_t(float(a.y) * float(b.y) + float(c.y))};
}

TL_DEVICE bfloat16x2 max2(bfloat16x2 a, bfloat16x2 b) {
  return bfloat16x2{float(a.x) > float(b.x) ? a.x : b.x,
                    float(a.y) > float(b.y) ? a.y : b.y};
}

TL_DEVICE bfloat16x2 min2(bfloat16x2 a, bfloat16x2 b) {
  return bfloat16x2{float(a.x) < float(b.x) ? a.x : b.x,
                    float(a.y) < float(b.y) ? a.y : b.y};
}

TL_DEVICE bfloat16x2 abs2(bfloat16x2 a) {
  return bfloat16x2{hcu_habs(a.x), hcu_habs(a.y)};
}

TL_DEVICE float16x2 add2(float16x2 a, float16x2 b) {
  float16x2 out;
  out[0] = half_t(float(a[0]) + float(b[0]));
  out[1] = half_t(float(a[1]) + float(b[1]));
  return out;
}

TL_DEVICE float16x2 sub2(float16x2 a, float16x2 b) {
  float16x2 out;
  out[0] = half_t(float(a[0]) - float(b[0]));
  out[1] = half_t(float(a[1]) - float(b[1]));
  return out;
}

TL_DEVICE float16x2 mul2(float16x2 a, float16x2 b) {
  float16x2 out;
  out[0] = half_t(float(a[0]) * float(b[0]));
  out[1] = half_t(float(a[1]) * float(b[1]));
  return out;
}

TL_DEVICE float16x2 fma2(float16x2 a, float16x2 b, float16x2 c) {
  float16x2 out;
  out[0] = half_t(float(a[0]) * float(b[0]) + float(c[0]));
  out[1] = half_t(float(a[1]) * float(b[1]) + float(c[1]));
  return out;
}

TL_DEVICE float16x2 max2(float16x2 a, float16x2 b) {
  float16x2 out;
  out[0] = float(a[0]) > float(b[0]) ? a[0] : b[0];
  out[1] = float(a[1]) > float(b[1]) ? a[1] : b[1];
  return out;
}

TL_DEVICE float16x2 min2(float16x2 a, float16x2 b) {
  float16x2 out;
  out[0] = float(a[0]) < float(b[0]) ? a[0] : b[0];
  out[1] = float(a[1]) < float(b[1]) ? a[1] : b[1];
  return out;
}

TL_DEVICE float16x2 abs2(float16x2 a) {
  float16x2 out;
  out[0] = hcu_habs(a[0]);
  out[1] = hcu_habs(a[1]);
  return out;
}

template <typename T> TL_DEVICE bool Any(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (a[i]) {
      return true;
    }
  }
  return false;
}

template <typename T> TL_DEVICE bool All(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (!a[i]) {
      return false;
    }
  }
  return true;
}

template <typename T> TL_DEVICE T shfl_xor(T val, int delta) {
  return __shfl_xor(val, delta);
}

template <typename T> TL_DEVICE T shfl_down(T val, int delta) {
  return __shfl_down(val, delta);
}

template <typename T> TL_DEVICE T shfl_up(T val, int delta) {
  return __shfl_up(val, delta);
}

template <typename T> TL_DEVICE T shfl(T val, int srcLane) {
  return __shfl(val, srcLane);
}

template <> TL_DEVICE half_t shfl_xor(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_xor(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl_down(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_down(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl_up(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_up(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl(half_t val, int srcLane) {
  float f = static_cast<float>(val);
  float r = __shfl(f, srcLane);
  return half_t(r);
}

template <> TL_DEVICE bfloat16_t shfl_xor(bfloat16_t val, int laneMask) {
  float f = static_cast<float>(val);
  float r = __shfl_xor(f, laneMask);
  return static_cast<bfloat16_t>(r);
}

template <> TL_DEVICE bfloat16_t shfl_down(bfloat16_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_down(f, delta);
  return static_cast<bfloat16_t>(r);
}

template <> TL_DEVICE bfloat16_t shfl_up(bfloat16_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_up(f, delta);
  return static_cast<bfloat16_t>(r);
}

template <> TL_DEVICE bfloat16_t shfl(bfloat16_t val, int srcLane) {
  float f = static_cast<float>(val);
  float r = __shfl(f, srcLane);
  return static_cast<bfloat16_t>(r);
}

// Constant XOR distances used by reductions. Keep the runtime-mask overload
// above for general shuffles and preserve its conversion rules for 16-bit FP.
// As with warp shuffle reductions, every participating lane must have an active
// XOR partner. Values fetched from inactive source lanes are not defined.
template <int Mask, typename T> TL_DEVICE T shfl_xor(T val) {
  static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8 ||
                Mask == 16 || Mask == 32);
  if constexpr (std::is_same<T, half_t>::value ||
                std::is_same<T, bfloat16_t>::value) {
    return static_cast<T>(shfl_xor<Mask>(static_cast<float>(val)));
  } else if constexpr (sizeof(T) == sizeof(unsigned int)) {
    unsigned int bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    if constexpr (Mask == 1 || Mask == 2) {
      // quad_perm:[1,0,3,2] / quad_perm:[2,3,0,1].
      bits = __builtin_amdgcn_mov_dpp(bits, Mask == 1 ? 0xb1 : 0x4e, 0xf, 0xf,
                                      true);
    } else if constexpr (Mask == 4) {
      // Alternate four-lane banks read right/left by four. A row rotation
      // by four alone is NOT XOR 4 for the middle banks of a 16-lane row.
      unsigned int tmp =
          __builtin_amdgcn_update_dpp(bits, bits, 0x104, 0xf, 0x5, true);
      bits = __builtin_amdgcn_update_dpp(tmp, bits, 0x114, 0xf, 0xa, true);
    } else if constexpr (Mask == 8) {
      bits = __builtin_amdgcn_mov_dpp(bits, 0x128, 0xf, 0xf, true);
    } else {
#if defined(__gfx946__) && __has_builtin(__builtin_hcu_permlane16_swap_b32) && \
    __has_builtin(__builtin_hcu_permlane32_swap_b32)
      // Each result holds the original value on one half and the peer on
      // the other. Select the peer rather than assuming the reducer is
      // commutative. Fetch-inactive stays disabled.
      auto pair =
          Mask == 16
              ? __builtin_hcu_permlane16_swap_b32(bits, bits, false, false)
              : __builtin_hcu_permlane32_swap_b32(bits, bits, false, false);
      bits = (__lane_id() & Mask) ? pair[0] : pair[1];
#else
      if constexpr (Mask == 16) {
        // Bit mode: and_mask=31, or_mask=0, xor_mask=16.
        bits = __builtin_amdgcn_ds_swizzle(bits, 0x401f);
      } else {
        bits = __builtin_amdgcn_ds_bpermute((__lane_id() ^ Mask) << 2, bits);
      }
#endif
    }
    T result;
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
  } else {
    return tl::shfl_xor(val, Mask);
  }
}

} // namespace tl
