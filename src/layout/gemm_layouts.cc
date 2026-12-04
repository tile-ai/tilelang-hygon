/*!
 * \file layout/gemm_layouts.cc
 * \brief Define Layout used in MMA and other operations.
 *
 */

#include "support/check.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/function.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <cmath>

#include "layout.h"

#if defined(_MSC_VER)
#define TILELANG_COMPILER_UNREACHABLE() __assume(0)
#elif defined(__GNUC__) || defined(__clang__)
#define TILELANG_COMPILER_UNREACHABLE() __builtin_unreachable()
#else
#define TILELANG_COMPILER_UNREACHABLE() ((void)0)
#endif

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

IterVar MakeIterVar(std::string name, PrimExpr dom) {
  Var var = Var(name, dom->dtype);
  return IterVar(Range(0, dom), var, IterVarType::kDataPar);
}

Fragment makeGemmFragment8x4() {
  IterVar i = MakeIterVar("i", 8);
  IterVar j = MakeIterVar("j", 4);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = FloorDiv(j->var, 1) + 4 * i;
  PrimExpr index = FloorMod(j->var, 1);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment MakeGemmFragment8x8() {
  IterVar i = MakeIterVar("i", 8);
  IterVar j = MakeIterVar("j", 8);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = FloorDiv(j->var, 2) + 4 * i;
  PrimExpr index = FloorMod(j->var, 2);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragment8x16() {
  IterVar i = MakeIterVar("i", 8);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = FloorDiv(j->var, 4) + 4 * i;
  PrimExpr index = FloorMod(j->var, 4);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment MakeGemmFragment8x8Transposed() {
  IterVar i = MakeIterVar("i", 8);
  IterVar j = MakeIterVar("j", 8);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = FloorDiv(i->var, 2) + 4 * j;
  PrimExpr index = FloorMod(i->var, 2);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

/*
From https://github.com/RadeonOpenCompute/amd_matrix_instruction_calculator
./matrix_calculator.py --architecture cdna1 --instruction v_mfma_f32_16x16x16f16
--detail-instruction
*/
Fragment makeGemmFragmentAB16x16CDNA(const int k_pack) {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 16 * k_pack);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 4 * k_pack) + i;
  PrimExpr index = FloorMod(j->var, 4 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x16CDNATransposed(const int k_pack) {
  IterVar i = MakeIterVar("i", 16 * k_pack);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(i->var, 4 * k_pack) + j;
  PrimExpr index = FloorMod(i->var, 4 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x32CDNA(const int k_pack) {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 32 * k_pack);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 8 * k_pack) + i;
  PrimExpr index = FloorMod(j->var, 8 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x32CDNATransposed(const int k_pack) {
  IterVar i = MakeIterVar("i", 32 * k_pack);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(i->var, 8 * k_pack) + j;
  PrimExpr index = FloorMod(i->var, 8 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x64CDNA(const int k_pack) {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 64 * k_pack);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 16 * k_pack) + i;
  PrimExpr index = FloorMod(j->var, 16 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x64CDNATransposed(const int k_pack) {
  IterVar i = MakeIterVar("i", 64 * k_pack);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(i->var, 16 * k_pack) + j;
  PrimExpr index = FloorMod(i->var, 16 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

// HCU v_mmac f32 16x16x8 (float32 operands; K tile 8 per k_pack slice)
Fragment makeGemmFragmentAB16x8CDNA(const int k_pack) {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 8 * k_pack);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 2 * k_pack) + i;
  PrimExpr index = FloorMod(j->var, 2 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentAB16x8CDNATransposed(const int k_pack) {
  IterVar i = MakeIterVar("i", 8 * k_pack);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(i->var, 2 * k_pack) + j;
  PrimExpr index = FloorMod(i->var, 2 * k_pack);
  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentC16x16CDNA() {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 4) + i;
  PrimExpr index = FloorMod(j->var, 4);

  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentC16x16HCU() {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorMod(j->var, 4) + i;
  PrimExpr index = FloorDiv(j->var, 4);

  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentC16x16HCUV2() {
  IterVar i = MakeIterVar("i", 16);
  IterVar j = MakeIterVar("j", 16);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = 16 * FloorDiv(j->var, 4) + i;
  PrimExpr index = FloorMod(j->var, 4);

  return Fragment({i, j}, {index}, forward_thread, rep);
}

Fragment makeGemmFragmentC_F64(const int block_m, const int block_n,
                               const int warp_m, const int warp_n) {
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0);
  ICHECK(warp_n % 8 == 0);
  auto base_layout = MakeGemmFragment8x8();
  auto warp_layout =
      base_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  auto block_layout =
      warp_layout->Repeat({warp_m / 8, warp_n / 8}, false, false);
  return block_layout;
}

Fragment MakeGemmFragmentC(const int block_m, const int block_n,
                           const int warp_m, const int warp_n,
                           const int element_size) {
  if (element_size == 64)
    return makeGemmFragmentC_F64(block_m, block_n, warp_m, warp_n);
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;
  ICHECK(warp_n % 8 == 0) << "warp_n=" << warp_n;
  auto base_layout = MakeGemmFragment8x8()->Repeat({2, 1}, false);
  auto warp_layout =
      base_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  auto block_layout =
      warp_layout->Repeat({warp_m / 16, warp_n / 8}, false, false);
  return block_layout;
}

Fragment MakeGemmSparseFragmentC(const int block_m, const int block_n,
                                 const int warp_m, const int warp_n,
                                 const int element_size) {
  if (element_size == 64) {
    ICHECK(false) << "Not supported";
  }
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;
  ICHECK(warp_n % 8 == 0) << "warp_n=" << warp_n;
  auto base_layout = MakeGemmFragment8x8()->Repeat({2, 1}, false);
  // NOTE: This func wasn't implemented by following the CUTLASS 2 iterator
  // but by inspecting the output, it appears that we first need to
  // repeat the warp layout while avoiding duplicate thread mappings.
  auto warp_layout =
      base_layout->Repeat({warp_m / 16, warp_n / 8}, false, false);
  auto block_layout =
      warp_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  return block_layout;
}

Fragment MakeGemmFragmentCCDNA(const int block_m, const int block_n,
                               const int warp_m, const int warp_n,
                               const int element_size) {
  if (element_size == 64)
    LOG(FATAL) << "Not supported";
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;
  ICHECK(warp_n % 16 == 0) << "warp_n=" << warp_n;
  auto base_layout = makeGemmFragmentC16x16CDNA()->Repeat({1, 1}, false);
  auto warp_layout =
      base_layout->Repeat({warp_m / 16, warp_n / 16}, false, true);
  auto block_layout =
      warp_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  return block_layout;
}

Fragment makeGemmFragmentHCU(const int block_m, const int block_n,
                             const int num_warp_m, const int num_warp_n,
                             const int num_warp_k, const int element_size,
                             const int min_n_per_warp) {
  if (element_size == 64)
    LOG(FATAL) << "Not supported";

  auto warp_m = block_m / num_warp_m;
  auto num_warp_n_no_recompute = std::min(num_warp_n, block_n / min_n_per_warp);
  auto warp_n = block_n / num_warp_n_no_recompute;
  auto n_recompute = num_warp_n / num_warp_n_no_recompute;
  if (num_warp_k > 1) {
    ICHECK(n_recompute == 1)
        << "n_recompute must be 1 when num_warp_k > 1 for now.";
  }

  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;
  ICHECK(warp_n % 16 == 0) << "warp_n=" << warp_n;
  auto base_layout = makeGemmFragmentC16x16HCU()->Repeat({1, 1}, false);
  auto warp_layout =
      base_layout->Repeat({warp_m / 16, warp_n / 16}, false, true);
  // warp order in block from inner to outer is M->N->K
  auto block_layout =
      warp_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  if (n_recompute > 1 || num_warp_k > 1) {
    block_layout = block_layout->Replicate(n_recompute * num_warp_k);
  }
  return block_layout;
}

// Lit 4 interleaved
Fragment makeGemmFragmentHCULit(const int block_m, const int block_n,
                                const int num_warp_m, const int num_warp_n,
                                const int num_warp_k, const int element_size,
                                const int min_n_per_warp) {
  if (element_size == 64)
    LOG(FATAL) << "Not supported";

  auto warp_m = block_m / num_warp_m;
  auto num_warp_n_no_recompute = std::min(num_warp_n, block_n / min_n_per_warp);
  auto warp_n = block_n / num_warp_n_no_recompute;
  auto n_recompute = num_warp_n / num_warp_n_no_recompute;
  if (num_warp_k > 1) {
    ICHECK(n_recompute == 1)
        << "n_recompute must be 1 when num_warp_k > 1 for now.";
  }

  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;
  ICHECK(warp_n % 16 == 0) << "warp_n=" << warp_n;
  auto base_layout = makeGemmFragmentC16x16HCUV2()->Repeat({1, 1}, false);
  auto warp_layout =
      base_layout->Repeat({warp_m / 16, warp_n / 16}, false, true);
  // warp order in block from inner to outer is M->N->K
  auto block_layout =
      warp_layout->Repeat({block_m / warp_m, block_n / warp_n}, true, false);
  if (n_recompute > 1 || num_warp_k > 1) {
    block_layout = block_layout->Replicate(n_recompute * num_warp_k);
  }
  return block_layout;
}

Fragment MakeGemmFragmentCHopper(const int block_m, const int block_n,
                                 const int warp_m, const int warp_n,
                                 const int element_size) {
  ICHECK(block_m % warp_m == 0);
  ICHECK(warp_m % 16 == 0) << "warp_m=" << warp_m;

  auto warp_layout = MakeGemmFragment8x8()->Repeat({2, warp_n / 8}, false,
                                                   false); // 16 x N (1 warp)
  auto block_layout = warp_layout->Repeat({block_m / warp_m, block_n / warp_n},
                                          true, false); // 16*Y x N (Y warp)
  return block_layout->Repeat({warp_m / 16, 1}, false, false);
}

Fragment MakeGemmFragmentA(const int block_m, const int block_n,
                           const int block_k, const int warp_m,
                           const int warp_n, const int element_size,
                           bool transposed) {
  // assume not transposed
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0);
  ICHECK(block_k % 16 == 0);
  // Only support 8-bit and 16-bit
  ICHECK(element_size == 8 || element_size == 16 || element_size == 32)
      << "unsupported element bitwidth=" << element_size;

  if (transposed) {
    auto base_layout =
        MakeGemmFragment8x8Transposed()->Repeat({2, 2}, false, true);
    auto warp_layout = base_layout->Repeat({1, block_m / warp_m}, true, false)
                           ->Replicate(block_n / warp_n);
    auto block_layout =
        warp_layout->Repeat({block_k / 16, warp_m / 16}, false, true);
    return block_layout;
  } else {
    if (element_size == 8) {
      auto base_layout = makeGemmFragment8x16()->Repeat({2, 2}, false, false);
      auto warp_layout = base_layout->Repeat({block_m / warp_m, 1}, true)
                             ->Replicate(block_n / warp_n);
      auto block_layout =
          warp_layout->Repeat({warp_m / 16, block_k / 32}, false, false);
      return block_layout;
    } else if (element_size == 16) {
      auto base_layout = MakeGemmFragment8x8()->Repeat({2, 2}, false, false);
      auto warp_layout = base_layout->Repeat({block_m / warp_m, 1}, true)
                             ->Replicate(block_n / warp_n);
      auto block_layout =
          warp_layout->Repeat({warp_m / 16, block_k / 16}, false, false);
      return block_layout;
    } else if (element_size == 32) {
      auto base_layout = makeGemmFragment8x4()->Repeat({2, 2}, false, false);
      auto warp_layout = base_layout->Repeat({block_m / warp_m, 1}, true)
                             ->Replicate(block_n / warp_n);
      auto block_layout =
          warp_layout->Repeat({warp_m / 16, block_k / 8}, false, false);
      return block_layout;
    } else {
      ICHECK(0);
      return Fragment();
    }
  }
}

Fragment MakeGemmFragmentB(const int block_m, const int block_n,
                           const int block_k, const int warp_m,
                           const int warp_n, bool transposed) {
  // transposed
  ICHECK(warp_n % 8 == 0);
  ICHECK(block_k % 16 == 0);
  if (transposed) {
    auto base_layout = MakeGemmFragment8x8()->Repeat({1, 2}, false, false);
    auto warp_layout = base_layout->Replicate(block_m / warp_m)
                           ->Repeat({block_n / warp_n, 1}, true, false);
    auto block_layout =
        warp_layout->Repeat({warp_n / 8, block_k / 16}, false, false);
    return block_layout;
  } else {
    auto base_layout =
        MakeGemmFragment8x8Transposed()->Repeat({2, 1}, false, false);
    auto warp_layout = base_layout->Replicate(block_m / warp_m)
                           ->Repeat({1, block_n / warp_n}, true);
    auto block_layout =
        warp_layout->Repeat({block_k / 16, warp_n / 8}, false, true);
    return block_layout;
  }
}

Fragment MakeGemmFragmentACDNA(const int block_m, const int block_n,
                               const int block_k, const int warp_m,
                               const int warp_n, const int element_size,
                               const int k_pack, bool transposed) {
  // assume not transposed
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 16 == 0);
  const int mfma_k = k_pack * (element_size == 16 ? 16 : 32);
  ICHECK(block_k % mfma_k == 0);
  ICHECK(element_size == 8 || element_size == 16)
      << "element bitwidth=" << element_size;
  if (transposed) {
    auto base_layout =
        element_size == 16
            ? makeGemmFragmentAB16x16CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false)
            : makeGemmFragmentAB16x32CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({block_k / mfma_k, warp_m / 16}, false, true);
    auto block_layout = warp_layout->Repeat({1, block_m / warp_m}, true, true)
                            ->Replicate(block_n / warp_n);
    return block_layout;
  } else {
    auto base_layout =
        element_size == 16
            ? makeGemmFragmentAB16x16CDNA(k_pack)->Repeat({1, 1}, false, false)
            : makeGemmFragmentAB16x32CDNA(k_pack)->Repeat({1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({warp_m / 16, block_k / mfma_k}, false, false);
    auto block_layout = warp_layout->Repeat({block_m / warp_m, 1}, true, true)
                            ->Replicate(block_n / warp_n);
    return block_layout;
  }
}

Fragment makeGemmFragmentAHCU(const int block_m, const int block_n,
                              const int block_k, const int num_warp_m,
                              const int num_warp_n, const int num_warp_k,
                              const int element_size, const int k_pack,
                              bool transposed) {
  auto warp_m = block_m / num_warp_m;
  auto warp_k = block_k / num_warp_k;
  // assume not transposed
  ICHECK(block_m % warp_m == 0);
  ICHECK(warp_m % 16 == 0);
  const int mfma_k = k_pack * (element_size == 4    ? 64
                               : element_size == 16 ? 16
                               : element_size == 32 ? 8
                                                    : 32);
  ICHECK(warp_k % mfma_k == 0);
  ICHECK(element_size == 4 || element_size == 8 || element_size == 16 ||
         element_size == 32)
      << "element bitwidth=" << element_size;
  if (transposed) {
    auto base_layout =
        element_size == 4
            ? makeGemmFragmentAB16x64CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false)
        : element_size == 16
            ? makeGemmFragmentAB16x16CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false)
        : element_size == 32
            ? makeGemmFragmentAB16x8CDNATransposed(k_pack)->Repeat({1, 1},
                                                                   false, false)
            : makeGemmFragmentAB16x32CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({warp_k / mfma_k, warp_m / 16}, false, true);
    // warp order in block from inner to outer is M->N->K
    auto block_layout = warp_layout->Repeat({1, num_warp_m}, true, true)
                            ->Replicate(num_warp_n)
                            ->Repeat({num_warp_k, 1}, true, true);
    return block_layout;
  } else {
    auto base_layout =
        element_size == 16
            ? makeGemmFragmentAB16x16CDNA(k_pack)->Repeat({1, 1}, false, false)
        : element_size == 32
            ? makeGemmFragmentAB16x8CDNA(k_pack)->Repeat({1, 1}, false, false)
        : element_size == 4
            ? makeGemmFragmentAB16x64CDNA(k_pack)->Repeat({1, 1}, false, false)
            : makeGemmFragmentAB16x32CDNA(k_pack)->Repeat({1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({warp_m / 16, warp_k / mfma_k}, false, false);
    // warp order in block from inner to outer is M->N->K
    auto block_layout = warp_layout->Repeat({num_warp_m, 1}, true, true)
                            ->Replicate(num_warp_n)
                            ->Repeat({1, num_warp_k}, true, true);
    return block_layout;
  }
}

Fragment makeGemmFragmentBHCU(const int block_m, const int block_n,
                              const int block_k, const int num_warp_m,
                              const int num_warp_n, const int num_warp_k,
                              const int element_size, const int k_pack,
                              bool transposed, const int min_n_per_warp) {
  ICHECK(block_n % min_n_per_warp == 0);
  // for now we only support recompute for N dimension
  auto warp_n_no_recompute = std::min(num_warp_n, block_n / min_n_per_warp);
  auto warp_n = block_n / warp_n_no_recompute;
  auto n_recompute = num_warp_n / warp_n_no_recompute;
  auto warp_k = block_k / num_warp_k;
  if (num_warp_k > 1) {
    ICHECK(n_recompute == 1)
        << "n_recompute must be 1 when num_warp_k > 1 for now.";
  }

  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_n % min_n_per_warp == 0);
  const int mfma_k = k_pack * (element_size == 4    ? 64
                               : element_size == 16 ? 16
                               : element_size == 32 ? 8
                                                    : 32);
  ICHECK(warp_k % mfma_k == 0);
  ICHECK(element_size == 4 || element_size == 8 || element_size == 16 ||
         element_size == 32)
      << "element bitwidth=" << element_size;
  if (transposed) {
    auto base_layout =
        element_size == 16
            ? makeGemmFragmentAB16x16CDNA(k_pack)->Repeat({1, 1}, false, false)
        : element_size == 32
            ? makeGemmFragmentAB16x8CDNA(k_pack)->Repeat({1, 1}, false, false)
        : element_size == 4
            ? makeGemmFragmentAB16x64CDNA(k_pack)->Repeat({1, 1}, false, false)
            : makeGemmFragmentAB16x32CDNA(k_pack)->Repeat({1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({warp_n / 16, warp_k / mfma_k}, false, false);
    // warp order in block from inner to outer is M->N->K
    auto block_layout =
        warp_layout->Replicate(num_warp_m)
            ->Repeat({warp_n_no_recompute, num_warp_k}, true, false);
    if (n_recompute > 1) {
      block_layout = block_layout->Replicate(n_recompute);
    }
    return block_layout;
  } else {
    auto base_layout =
        element_size == 4
            ? makeGemmFragmentAB16x64CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false)
        : element_size == 16
            ? makeGemmFragmentAB16x16CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false)
        : element_size == 32
            ? makeGemmFragmentAB16x8CDNATransposed(k_pack)->Repeat({1, 1},
                                                                   false, false)
            : makeGemmFragmentAB16x32CDNATransposed(k_pack)->Repeat(
                  {1, 1}, false, false);
    auto warp_layout =
        base_layout->Repeat({warp_k / mfma_k, warp_n / 16}, false, true);
    // warp order in block from inner to outer is M->N->K
    auto block_layout =
        warp_layout->Replicate(num_warp_m)
            ->Repeat({num_warp_k, warp_n_no_recompute}, true, true);
    if (n_recompute > 1) {
      block_layout = block_layout->Replicate(n_recompute);
    }
    return block_layout;
  }
}

Fragment MakeGemmFragmentAHCUInterleave2(int block_m, int block_k,
                                         int num_warp_m, int num_warp_n,
                                         int num_warp_k, int element_size,
                                         int k_pack, bool transposed) {
  ICHECK(element_size == 8 || element_size == 16)
      << "element bitwidth=" << element_size;
  ICHECK_EQ(k_pack, 1);
  ICHECK_EQ(block_m % num_warp_m, 0);
  ICHECK_EQ(block_k % num_warp_k, 0);
  const int warp_m = block_m / num_warp_m;
  const int warp_k = block_k / num_warp_k;
  ICHECK_EQ(warp_m % 32, 0);
  const int atom_k = element_size == 8 ? 32 : 16;
  ICHECK_EQ(warp_k % atom_k, 0);
  IterVar m = MakeIterVar("m", 32);
  IterVar k = MakeIterVar("k", atom_k);
  IterVar rep = MakeIterVar("rep", 1);
  const int values_per_lane = element_size == 8 ? 8 : 4;
  Fragment base(transposed ? Array<IterVar>{k, m} : Array<IterVar>{m, k},
                {values_per_lane * FloorMod(m->var, 2) +
                 FloorMod(k->var, values_per_lane)},
                16 * FloorDiv(k->var, values_per_lane) + FloorDiv(m->var, 2),
                rep);
  base = base->Repeat({1, 1}, false, false);
  if (transposed) {
    return base->Repeat({warp_k / atom_k, warp_m / 32}, false, true)
        ->Repeat({1, num_warp_m}, true, true)
        ->Replicate(num_warp_n)
        ->Repeat({num_warp_k, 1}, true, true);
  }
  return base->Repeat({warp_m / 32, warp_k / atom_k}, false, false)
      ->Repeat({num_warp_m, 1}, true, true)
      ->Replicate(num_warp_n)
      ->Repeat({1, num_warp_k}, true, true);
}

Fragment MakeGemmFragmentBHCUInterleaved(
    const int block_m, const int block_n, const int block_k,
    const int num_warp_m, const int num_warp_n, const int num_warp_k,
    const int element_size, const int k_pack, bool transposed,
    const int min_n_per_warp, const int interleave) {
  ICHECK(element_size == 8 || element_size == 16)
      << "element bitwidth=" << element_size;
  ICHECK(interleave == 2 || (interleave == 4 && element_size == 8))
      << "B Alt4 requires B8";
  ICHECK_EQ(k_pack, 1);
  ICHECK_EQ(block_n % min_n_per_warp, 0);

  const int warp_n_no_recompute =
      std::min(num_warp_n, block_n / min_n_per_warp);
  const int warp_n = block_n / warp_n_no_recompute;
  const int n_recompute = num_warp_n / warp_n_no_recompute;
  const int warp_k = block_k / num_warp_k;
  const int atom_n = 16 * interleave;
  ICHECK_EQ(warp_n % atom_n, 0);
  const int atom_k = element_size == 8 ? 32 : 16;
  ICHECK_EQ(warp_k % atom_k, 0);
  if (num_warp_k > 1) {
    ICHECK_EQ(n_recompute, 1);
  }

  IterVar n = MakeIterVar("n", atom_n);
  IterVar k = MakeIterVar("k", atom_k);
  IterVar rep = MakeIterVar("rep", 1);
  const int values_per_lane = element_size == 8 ? 8 : 4;
  PrimExpr forward_thread =
      16 * FloorDiv(k->var, values_per_lane) + FloorDiv(n->var, interleave);
  PrimExpr forward_index = values_per_lane * FloorMod(n->var, interleave) +
                           FloorMod(k->var, values_per_lane);
  Fragment base_layout(transposed ? ffi::Array<IterVar>{n, k}
                                  : ffi::Array<IterVar>{k, n},
                       {forward_index}, forward_thread, rep);
  base_layout = base_layout->Repeat({1, 1}, false, false);
  Fragment warp_layout =
      transposed ? base_layout->Repeat({warp_n / atom_n, warp_k / atom_k},
                                       false, false)
                 : base_layout->Repeat({warp_k / atom_k, warp_n / atom_n},
                                       false, true);
  Fragment block_layout =
      transposed ? warp_layout->Replicate(num_warp_m)
                       ->Repeat({warp_n_no_recompute, num_warp_k}, true, false)
                 : warp_layout->Replicate(num_warp_m)
                       ->Repeat({num_warp_k, warp_n_no_recompute}, true, true);
  if (n_recompute > 1) {
    block_layout = block_layout->Replicate(n_recompute);
  }
  return block_layout;
}

Fragment makeDsReadFormatFragmentHCU(const int block_mn, const int block_k,
                                     const int num_warp_mn,
                                     const int num_warp_k,
                                     const int fragment_bits,
                                     const int num_warp_mn_no_recompute,
                                     bool trans) {
  // trans=true: dst shape (mn, k), layout dims (MN, K).
  // trans=false: dst shape (k, mn), layout dims (K, MN).
  int n = num_warp_mn_no_recompute;
  if (n < 1)
    n = 1;
  auto warp_mn = block_mn / n;
  auto mn_recompute = num_warp_mn / n;
  auto warp_k = block_k / num_warp_k;

  const int k_pack = 1;
  ICHECK(fragment_bits == 4 || fragment_bits == 8 || fragment_bits == 16 ||
         fragment_bits == 32)
      << "fragment bitwidth=" << fragment_bits;
  const int mfma_k = k_pack * (fragment_bits == 4    ? 64
                               : fragment_bits == 8  ? 32
                               : fragment_bits == 16 ? 16
                                                     : 8);

  auto base_layout =
      fragment_bits == 16
          ? (trans ? makeGemmFragmentAB16x16CDNA(k_pack)->Repeat({1, 1}, false,
                                                                 false)
                   : makeGemmFragmentAB16x16CDNATransposed(k_pack)->Repeat(
                         {1, 1}, false, false))
      : fragment_bits == 32
          ? (trans ? makeGemmFragmentAB16x8CDNA(k_pack)->Repeat({1, 1}, false,
                                                                false)
                   : makeGemmFragmentAB16x8CDNATransposed(k_pack)->Repeat(
                         {1, 1}, false, false))
          : (trans ? (fragment_bits == 4 ? makeGemmFragmentAB16x64CDNA(k_pack)
                                         : makeGemmFragmentAB16x32CDNA(k_pack))
                         ->Repeat({1, 1}, false, false)
                   : (fragment_bits == 4
                          ? makeGemmFragmentAB16x64CDNATransposed(k_pack)
                          : makeGemmFragmentAB16x32CDNATransposed(k_pack))
                         ->Repeat({1, 1}, false, false));
  auto warp_layout =
      trans ? base_layout->Repeat({warp_mn / 16, warp_k / mfma_k}, false, false)
            : base_layout->Repeat({warp_k / mfma_k, warp_mn / 16}, false, true);
  auto block_layout = trans ? warp_layout->Repeat({n, num_warp_k}, true, false)
                            : warp_layout->Repeat({num_warp_k, n}, true, true);
  if (mn_recompute > 1) {
    block_layout = block_layout->Replicate(mn_recompute);
  }
  return block_layout;
}

Fragment makeGemmFragment32x32(int element_size) {
  IterVar i = MakeIterVar("i", 32);
  IterVar j = MakeIterVar("j", 32);
  IterVar rep = MakeIterVar("rep", 1);
  ICHECK(element_size == 16 || element_size == 32);
  if (element_size == 16) {
    PrimExpr thd = FloorMod(i, 4) + FloorDiv(FloorMod(i, 16), 8) * 4 +
                   FloorDiv(FloorMod(j, 16), 8) * 8 + FloorDiv(i, 16) * 16;
    PrimExpr idx = FloorMod(j, 4) + FloorDiv(j, 16) * 4 +
                   FloorDiv(FloorMod(i, 8), 4) * 8 +
                   FloorDiv(FloorMod(j, 8), 4) * 16;
    return Fragment({i, j}, {idx}, thd, rep);
  } else {
    PrimExpr thd = FloorMod(i, 2) + 2 * FloorDiv(FloorMod(j, 4), 2) +
                   FloorDiv(FloorMod(i, 16), 8) * 4 +
                   FloorDiv(FloorMod(j, 16), 8) * 8 + FloorDiv(i, 16) * 16;
    PrimExpr idx = FloorMod(j, 2) + 2 * FloorDiv(FloorMod(i, 4), 2) +
                   FloorDiv(j, 16) * 4 + FloorDiv(FloorMod(i, 8), 4) * 8 +
                   FloorDiv(FloorMod(j, 8), 4) * 16;
    return Fragment({i, j}, {idx}, thd, rep);
  }
}

Fragment MakeGemmVoltaFragmentC(const int block_m, const int block_n,
                                const int warp_m, const int warp_n,
                                int element_size) {
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 32 == 0);
  ICHECK(warp_n % 32 == 0);
  auto base_layout = makeGemmFragment32x32(element_size);
  auto warp_layout =
      base_layout->Repeat({warp_m / 32, warp_n / 32}, false, false);
  auto block_layout =
      warp_layout->Repeat({block_m / warp_m, block_n / warp_n}, true);
  return block_layout;
}

Fragment MakeGemmVoltaFragmentA(const int block_m, const int block_n,
                                const int block_k, const int warp_m,
                                const int warp_n) {
  // assume not transposed
  ICHECK(block_m % warp_m == 0);
  ICHECK(block_n % warp_n == 0);
  ICHECK(warp_m % 32 == 0);
  ICHECK(block_k % 4 == 0);
  // this is a special case
  IterVar i = MakeIterVar("i", 32);
  IterVar j = MakeIterVar("j", 4);
  IterVar rep = MakeIterVar("rep", 2);
  PrimExpr thd = FloorDiv(FloorMod(i, 16), 8) * 4 + 16 * FloorDiv(i, 16) +
                 FloorMod(i, 4) + 8 * rep;
  PrimExpr idx = j + FloorDiv(FloorMod(i, 8), 4) * 4;
  Fragment base_layout = Fragment({i, j}, {idx}, thd, rep);
  auto warp_layout =
      base_layout->Repeat({warp_m / 32, block_k / 4}, false, false);
  auto block_layout = warp_layout->Replicate(block_n / warp_n)
                          ->Repeat({block_m / warp_m, 1}, true);
  return block_layout;
}

PrimExpr xor2x2(const PrimExpr &i, const PrimExpr &j) {
  return FloorMod(i + j, 2);
}

PrimExpr xor4x4(const PrimExpr &i, const PrimExpr &j) {
  PrimExpr i0 = FloorMod(i, 2);
  PrimExpr j0 = FloorMod(j, 2);
  PrimExpr i1 = FloorDiv(i, 2);
  PrimExpr j1 = FloorDiv(j, 2);
  return 2 * xor2x2(i1, j1) + xor2x2(i0, j0);
}

PrimExpr xor8x8(const PrimExpr &i, const PrimExpr j) {
  PrimExpr i0 = FloorMod(i, 2);
  PrimExpr j0 = FloorMod(j, 2);
  PrimExpr i1 = FloorDiv(i, 2);
  PrimExpr j1 = FloorDiv(j, 2);
  return 2 * xor4x4(i1, j1) + xor2x2(i0, j0);
}

namespace {
struct SwizzleShapeInfo {
  int64_t stride;
  int64_t continuous;
  int element_size;
};

SwizzleShapeInfo GetSwizzleShapeInfoChecked(const Buffer &buffer) {
  ICHECK(buffer.defined()) << "Swizzle layout expects a defined buffer";
  ICHECK(buffer->shape.size() >= 2)
      << "Swizzle layout expects rank >= 2 buffer, got rank="
      << buffer->shape.size();
  size_t ndim = buffer->shape.size();
  auto stride = as_const_int(buffer->shape[ndim - 2]);
  auto continuous = as_const_int(buffer->shape[ndim - 1]);
  ICHECK(stride && continuous)
      << "Swizzle layout requires constant last-2 dims";
  return SwizzleShapeInfo{*stride, *continuous, buffer->dtype.bits()};
}

bool TryGetSwizzleShapeInfo(const Buffer &buffer, SwizzleShapeInfo *info) {
  if (!buffer.defined() || buffer->shape.size() < 2) {
    return false;
  }
  size_t ndim = buffer->shape.size();
  auto stride = as_const_int(buffer->shape[ndim - 2]);
  auto continuous = as_const_int(buffer->shape[ndim - 1]);
  if (!stride || !continuous) {
    return false;
  }
  *info = SwizzleShapeInfo{*stride, *continuous, buffer->dtype.bits()};
  return true;
}

} // namespace

static Layout ExpandLayout2D(const Layout &base, const Buffer &buffer) {
  Array<PrimExpr> leading_shape;
  leading_shape.reserve(buffer->shape.size() - 2);
  for (size_t i = 0; i + 2 < buffer->shape.size(); ++i) {
    leading_shape.push_back(buffer->shape[i]);
  }
  return base->Expand(leading_shape);
}

// Layout swizzling for 32 bytes
static Layout MakeQuarterBankSwizzleLayout2D(int stride, int continuous,
                                             int element_size) {
  // Swizzle 1 bit
  Var i = InputPlaceholder(0);
  Var j = InputPlaceholder(1);
  int vector_size = 128 / element_size;
  // stride==4 is a truncated 4-row period used by tile::gather4/scatter4
  // (s=i%8 ∈ [0,4) is a valid subset of the 8-row XOR pattern, matching
  // what TMA applies per-row in hardware).
  ICHECK(stride == 4 || stride % 8 == 0) << "stride=" << stride;
  ICHECK(continuous % (vector_size * 2) == 0)
      << "continuous=" << continuous << ", vector_size=" << vector_size;
  PrimExpr ts = FloorDiv(i, 8);
  PrimExpr s = FloorMod(i, 8);
  PrimExpr tc = FloorDiv(FloorDiv(j, vector_size), 2);
  PrimExpr c = FloorMod(FloorDiv(j, vector_size), 2);
  PrimExpr vec = FloorMod(j, vector_size);
  PrimExpr c_swizzle = xor2x2(c, FloorDiv(s, 4));
  PrimExpr index = vec + (c_swizzle + s * 2) * vector_size;
  return Layout(Array<PrimExpr>{stride, continuous}, {tc, ts, index});
}

Layout MakeQuarterBankSwizzleLayout(const Buffer &buffer) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  auto base = MakeQuarterBankSwizzleLayout2D(static_cast<int>(info.stride),
                                             static_cast<int>(info.continuous),
                                             info.element_size);
  return ExpandLayout2D(base, buffer);
}

// Layout swizzling for 64 bytes
static Layout MakeHalfBankSwizzleLayout2D(int stride, int continuous,
                                          int element_size) {
  // Swizzle 2 bit
  Var i = InputPlaceholder(0);
  Var j = InputPlaceholder(1);
  int vector_size = 128 / element_size;
  // See MakeQuarterBankSwizzleLayout2D for stride==4 rationale.
  ICHECK(stride == 4 || stride % 8 == 0) << "stride=" << stride;
  ICHECK(continuous % (vector_size * 4) == 0)
      << "continuous=" << continuous << ", vector_size=" << vector_size;
  PrimExpr ts = FloorDiv(i, 8);
  PrimExpr s = FloorMod(i, 8);
  PrimExpr tc = FloorDiv(FloorDiv(j, vector_size), 4);
  PrimExpr c = FloorMod(FloorDiv(j, vector_size), 4);
  PrimExpr vec = FloorMod(j, vector_size);
  PrimExpr c_swizzle = xor4x4(c, FloorDiv(s, 2));
  PrimExpr index = vec + (c_swizzle + s * 4) * vector_size;
  return Layout(Array<PrimExpr>{stride, continuous}, {tc, ts, index});
}

Layout MakeHalfBankSwizzleLayout(const Buffer &buffer) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  auto base = MakeHalfBankSwizzleLayout2D(static_cast<int>(info.stride),
                                          static_cast<int>(info.continuous),
                                          info.element_size);
  return ExpandLayout2D(base, buffer);
}

// Layout swizzling for 128 bytes
static Layout MakeFullBankSwizzleLayout2D(int stride, int continuous,
                                          int element_size) {
  // Swizzle 3 bit
  Var i = InputPlaceholder(0);
  Var j = InputPlaceholder(1);
  int vector_size = 128 / element_size;
  // See MakeQuarterBankSwizzleLayout2D for stride==4 rationale.
  ICHECK(stride == 4 || stride % 8 == 0) << "stride=" << stride;
  ICHECK(continuous % (vector_size * 8) == 0)
      << "continuous=" << continuous << ", vector_size=" << vector_size;
  PrimExpr ts = FloorDiv(i, 8);
  PrimExpr s = FloorMod(i, 8);
  PrimExpr tc = FloorDiv(FloorDiv(j, vector_size), 8);
  PrimExpr c = FloorMod(FloorDiv(j, vector_size), 8);
  PrimExpr vec = FloorMod(j, vector_size);
  PrimExpr c_swizzle = xor8x8(c, s);
  PrimExpr index = vec + (c_swizzle + s * 8) * vector_size;
  return Layout(Array<PrimExpr>{stride, continuous}, {tc, ts, index});
}

Layout MakeFullBankSwizzleLayout(const Buffer &buffer) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  auto base = MakeFullBankSwizzleLayout2D(static_cast<int>(info.stride),
                                          static_cast<int>(info.continuous),
                                          info.element_size);
  return ExpandLayout2D(base, buffer);
}

// Detail implementation please ref to
// bitblas::tl::mfma_layout::make_mfma_swizzle_layout
Layout makeMatrixCoreSwizzleLayout(int stride, int continuous, int element_size,
                                   int kPack = 1, int numBanks = 32) {
  const int bankBitWidth = 32;
  const int SIMDWidth = 16;
  // vecSize is in elements; 64 banks retain at least 16 contiguous bytes.
  const int vecSize =
      numBanks == 64 ? std::max(128 / element_size, (64 / element_size) * kPack)
                     : (64 / element_size) * kPack;
  const int innerDimLength = continuous;
  const int typeWidthInBit = element_size;

  const int elemsPerOneBanksRow = (numBanks * bankBitWidth) / typeWidthInBit;
  // perPhase counts whole rows per bank ring, not hardware instruction phases.
  const int perPhase = std::max(1, elemsPerOneBanksRow / innerDimLength);
  // maxPhase bounds the column-vector selector.
  int maxPhase = std::min(SIMDWidth / perPhase, innerDimLength / vecSize);

  IterVar row = MakeIterVar("row", stride);
  IterVar col = MakeIterVar("col", continuous);
  PrimExpr phase = FloorDiv(row, perPhase);
  if (numBanks == 64) {
    // Round the selector count up to a power of two for XOR addressing.
    int phaseCount = 1;
    while (phaseCount < maxPhase)
      phaseCount *= 2;
    maxPhase = phaseCount;
    // 64-bank selector: rN is row bit N; pN is selector bit N.
    if (perPhase == 1) {
      // p0=r0, p1=r1, p2=r2^r4, p3=r3^r5.
      phase = FloorMod(row, 16) ^ (FloorMod(FloorDiv(row, 16), 4) * 4);
    } else {
      // p0=r1^r3^r5, p1=r2^r4, p2=r2^r3.
      phase = FloorMod(FloorDiv(row, 2), 8) ^ FloorMod(FloorDiv(row, 8), 4) ^
              FloorMod(FloorDiv(row, 32), 2) ^
              (FloorMod(FloorDiv(row, 4), 2) * 4);
    }
  }
  phase = FloorMod(phase, maxPhase);
  // XOR the column-vector index; keep the offset within each vector.
  PrimExpr colOffSwizzled = (FloorDiv(col, vecSize) ^ phase) * vecSize;
  PrimExpr colOffOrdered = FloorMod(col, vecSize);
  PrimExpr colOff = colOffSwizzled + colOffOrdered;

  return Layout(Array{row, col}, {row, colOff});
}

Layout makeGemmABLayoutF64_Kinner(int stride, int continuous) {
  // Swizzle<2, 0, 4>
  Var i = InputPlaceholder(0);
  Var j = InputPlaceholder(1);
  PrimExpr tc = FloorDiv(j, 16);
  PrimExpr ts = FloorDiv(i, 4);
  PrimExpr c = FloorMod(j, 16);
  PrimExpr s = FloorMod(i, 4);
  PrimExpr swizzled_c = FloorDiv(c, 4) * 4 + xor4x4(FloorMod(c, 4), s);
  PrimExpr index = swizzled_c + s * 16;
  return Layout(Array<PrimExpr>{stride, continuous}, {tc, ts, index});
}

Layout makeGemmABLayoutF64_Kouter(int stride, int continuous) {
  // Swizzle<2, 2, 2>
  Var i = InputPlaceholder(0);
  Var j = InputPlaceholder(1);
  PrimExpr tc = FloorDiv(j, 16);
  PrimExpr ts = FloorDiv(i, 4);
  PrimExpr c = FloorMod(j, 16);
  PrimExpr s = FloorMod(i, 4);
  PrimExpr swizzled_c = FloorMod(c, 4) + xor4x4(FloorDiv(c, 4), s) * 4;
  PrimExpr index = swizzled_c + s * 16;
  return Layout(Array<PrimExpr>{stride, continuous}, {tc, ts, index});
}

// The Default Layout for Tensor Access (row-major linear layout)
Layout MakeLinearLayout(Array<PrimExpr> shape) {
  int ndim = static_cast<int>(shape.size());
  Array<IterVar> iter_vars;
  for (int i = 0; i < ndim; i++) {
    iter_vars.push_back(MakeIterVar(std::string{char('i' + i)}, shape[i]));
  }
  // Row-major: index = i0 * (d1 * d2 * ...) + i1 * (d2 * ...) + ... + i_{n-1}
  PrimExpr linear_index = 0;
  for (int i = 0; i < ndim; i++) {
    PrimExpr stride = 1;
    for (int j = i + 1; j < ndim; j++) {
      stride = stride * shape[j];
    }
    linear_index = linear_index + iter_vars[i]->var * stride;
  }
  return Layout(iter_vars, {linear_index});
}

Layout MakeGemmABLayoutPadded(int stride, int continuous, int element_size) {
  IterVar i = MakeIterVar("i", stride);
  IterVar j = MakeIterVar("j", continuous);
  int padded = continuous;
  // Add 128 bits padding when the last dim is a multiple of 256 bits
  if ((element_size * continuous) % 256 == 0)
    padded += 128 / element_size;
  return Layout(Array{i, j}, {i * padded + j});
}

Layout MakeGemmVoltaABLayoutCrosswise(int stride, int continuous) {
  ICHECK(stride % 32 == 0 && continuous % 32 == 0);
  IterVar i = MakeIterVar("i", stride);
  IterVar j = MakeIterVar("j", continuous);
  PrimExpr vec_contiguous_idx = FloorDiv(j, 4);
  PrimExpr vec_strided_within_tile = FloorMod(vec_contiguous_idx, 8);

  PrimExpr bit2 =
      FloorMod(FloorDiv(FloorMod(i, 32), 16) + FloorDiv(FloorMod(i, 16), 8) +
                   FloorDiv(vec_strided_within_tile, 4),
               2);
  PrimExpr bit1 = xor2x2(FloorDiv(FloorMod(i, 8), 4),
                         FloorDiv(FloorMod(vec_strided_within_tile, 4), 2));
  PrimExpr permuted_vec_contiguous =
      FloorDiv(i, 16) * 16 + FloorMod(i, 4) * 4 + bit2 * 2 + bit1;

  PrimExpr offset = FloorMod(j, 4) + permuted_vec_contiguous * 4 +
                    vec_contiguous_idx * stride * 4;
  return Layout(Array{i, j}, {offset});
}

Layout MakeGemmVoltaALayoutCongruous(int stride, int continuous) {
  ICHECK(stride % 4 == 0 && continuous % 64 == 0);
  IterVar i = MakeIterVar("i", stride);
  IterVar j = MakeIterVar("j", continuous);
  PrimExpr vec_contiguous_idx = FloorDiv(j, 8);
  PrimExpr vec_strided_idx = i;
  PrimExpr tile_contiguous_idx = FloorDiv(vec_contiguous_idx, 8);
  PrimExpr tile_strided_idx = FloorDiv(vec_strided_idx, 4);
  PrimExpr tile_contiguous_residual = FloorMod(vec_contiguous_idx, 8);
  PrimExpr tile_strided_residual = FloorMod(vec_strided_idx, 4);

  PrimExpr permuted_strided_within_tile = FloorDiv(tile_contiguous_residual, 2);
  PrimExpr permuted_contiguous_within_tile =
      FloorMod(tile_contiguous_residual, 2) * 4 +
      xor4x4(tile_strided_residual, permuted_strided_within_tile);

  PrimExpr element_strided =
      permuted_strided_within_tile + tile_strided_idx * 4;
  PrimExpr element_contiguous =
      FloorMod(j, 8) +
      (permuted_contiguous_within_tile + tile_contiguous_idx * 8) * 8;
  PrimExpr offset = element_strided * continuous + element_contiguous;
  return Layout(Array{i, j}, {offset});
}

Layout MakeGemmVoltaBLayoutCongruous(int stride, int continuous) {
  ICHECK(stride % 4 == 0 && continuous % 64 == 0);
  IterVar i = MakeIterVar("i", stride);
  IterVar j = MakeIterVar("j", continuous);
  PrimExpr vec_contiguous_idx = FloorDiv(j, 8);
  PrimExpr vec_strided_idx = i;
  PrimExpr tile_contiguous_idx = FloorDiv(vec_contiguous_idx, 8);
  PrimExpr tile_strided_idx = FloorDiv(vec_strided_idx, 4);
  PrimExpr tile_contiguous_residual = FloorMod(vec_contiguous_idx, 8);
  PrimExpr tile_strided_residual = FloorMod(vec_strided_idx, 4);

  PrimExpr permuted_strided_within_tile = FloorMod(tile_contiguous_residual, 4);
  PrimExpr permuted_contiguous_within_tile =
      FloorDiv(tile_contiguous_residual, 4) * 4 +
      xor4x4(tile_strided_residual, permuted_strided_within_tile);

  PrimExpr element_strided =
      permuted_strided_within_tile + tile_strided_idx * 4;
  PrimExpr element_contiguous =
      FloorMod(j, 8) +
      (permuted_contiguous_within_tile + tile_contiguous_idx * 8) * 8;
  PrimExpr offset = element_strided * continuous + element_contiguous;
  return Layout(Array{i, j}, {offset});
}

Layout MakeGemmVoltaABLayout(int stride, int continuous, bool is_a,
                             bool k_inner) {
  if (k_inner && continuous % 32 == 0 && stride % 32 == 0)
    return MakeGemmVoltaABLayoutCrosswise(stride, continuous);
  if (is_a && continuous % 64 == 0 && stride % 4 == 0)
    return MakeGemmVoltaALayoutCongruous(stride, continuous);
  if (!is_a && continuous % 64 == 0 && stride % 4 == 0)
    return MakeGemmVoltaBLayoutCongruous(stride, continuous);
  return MakeGemmABLayoutPadded(stride, continuous, 16);
}

// ref:
// https://github.com/nvidia/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/include/cutlass/layout/tensor_op_multiplicand_sm75.h#L54
// Although the four settings (T or NT) used distinct layouts in CUTLASS, they
// appeared to result in the same mem layout
Layout MakeTensorOpMultiplicand(int mat_stride, int mat_continuous,
                                int elementsize, int crosswise) {
  /// This layout is optimized for 128b accesses
  static int const kAccessSize = 128;
  int kCrosswise = crosswise;

  int kElementSize = elementsize;
  int kElementsPerAccess = kAccessSize / kElementSize;

  /// Contiguous dimension of the tile shape matches one shared memory cache
  /// line - 128B.  For 128bit access size, it equals to 8 accesses.
  int kTileShapeContiguous = 128 / (kAccessSize / 8);

  int kFactor = kTileShapeContiguous * kElementsPerAccess / kCrosswise;

  ICHECK(kFactor > 0)
      << "kCrosswise should be no large than one shared memory cache line.";

  /// The strided dimension needs to be at least (WarpSize(32) /
  /// kTileShapeContiguous) for a warp to access.  To ensure conflict free
  /// access, it also needs to be at least (kTileShapeContiguous / kFactor).
  /// See comments below
  /// Fundamental tile shape in units of vectors to guarantee bank conflict free
  /// shared memory load/store.
  /// For kFactor = 1, TileShape = <8, 8>
  /// For kFactor > 1, TileShape = <8, 4>
  int kTileShapeStride =
      ((kTileShapeContiguous / kFactor) > (32 / kTileShapeContiguous))
          ? (kTileShapeContiguous / kFactor)
          : (32 / kTileShapeContiguous);

  const int kPartitionShapeContiguous = 4;
  const int kPartitionShapeStride = 4;

  // NOTE: it's always row major for tl
  IterVar i = MakeIterVar("i", mat_stride);
  IterVar j = MakeIterVar("j", mat_continuous);

  PrimExpr vec_contiguous_idx = FloorDiv(j, kElementsPerAccess);
  PrimExpr vec_strided_idx = FloorDiv(i, kFactor);

  // Compute the fundamental tile being accessed
  PrimExpr tile_contiguous_idx =
      FloorDiv(vec_contiguous_idx, FloorDiv(kTileShapeContiguous, kFactor));

  PrimExpr tile_contiguous_residual =
      FloorMod(vec_contiguous_idx, FloorDiv(kTileShapeContiguous, kFactor)) +
      (FloorMod(i, kFactor) * FloorDiv(kTileShapeContiguous, kFactor));
  PrimExpr tile_strided_residual = FloorMod(vec_strided_idx, kTileShapeStride);

  // Compute the 'partition' within the fundamental tile
  PrimExpr partition_contiguous_idx =
      FloorDiv(tile_contiguous_residual, kPartitionShapeContiguous);
  PrimExpr partition_strided_idx =
      FloorDiv(tile_strided_residual, kPartitionShapeStride);

  PrimExpr partition_contiguous_residual =
      FloorMod(tile_contiguous_residual, kPartitionShapeContiguous);
  PrimExpr partition_strided_residual =
      FloorMod(tile_strided_residual, kPartitionShapeStride);

  //
  // Then swizzle
  //

  PrimExpr permuted_vec_contiguous_within_partition = xor4x4(
      partition_contiguous_residual, FloorMod(partition_strided_residual, 4));

  PrimExpr permuted_partition_contiguous_within_tile =
      xor2x2(partition_contiguous_idx, FloorMod(partition_strided_idx, 2));

  //
  // Compute final element location
  //

  PrimExpr element_contiguous =
      (tile_contiguous_idx * kTileShapeContiguous +
       permuted_partition_contiguous_within_tile * kPartitionShapeContiguous +
       permuted_vec_contiguous_within_partition) *
          kElementsPerAccess +
      FloorMod(j, kElementsPerAccess);

  const PrimExpr &element_strided = vec_strided_idx;

  const int stride = mat_continuous;

  return Layout(Array{i, j},
                {element_contiguous + element_strided * stride * kFactor});
}

Layout MakeGemmSparseAmpereABLayout(int mat_stride, int mat_continuous,
                                    int elementsize) {
  int kCrosswise = std::min(mat_continuous, (1024 / elementsize));
  return MakeTensorOpMultiplicand(mat_stride, mat_continuous, elementsize,
                                  kCrosswise);
}

/*!
 * \brief Creates a memory layout for GEMM's A or B matrices.
 *
 * This function selects an appropriate memory layout based on the matrix
 * dimensions, element size, continuity, and a k-factor. It aims to optimize
 * memory access patterns, potentially using swizzling techniques or specialized
 * layouts for different data types and hardware characteristics.
 *
 * \param mat_stride The leading dimension of the matrix (e.g., K for a
 * row-major M x K matrix). This is the number of elements to skip to get to the
 * same column in the next row (row-major) or to the same row in the next column
 * (column-major). \param mat_continuous The length of the dimension stored
 * contiguously in memory (e.g., K for a row-major M x K matrix, or M for a
 * column-major M x K matrix). \param continuity The size of the dimension that
 * is continuous from the perspective of memory bank access. This is used to
 * select specific swizzling strategies. It might be the same as mat_continuous
 *                   or different based on tiling or hardware details.
 * \param element_size The size of each element in the matrix, in bits (e.g., 8,
 * 16, 32, 64). \param k_inner Whether the K dimension is in the inner loop.
 * selection, particularly for fp64 and int8 types. It often relates to how the
 * K dimension of the GEMM (M x K * K x N) is handled or tiled.
 *                - For fp64 (element_size == 64):
 *                  - k_inner == false often implies K is in the "outer" loop
 * (e.g., KxN matrix).
 *                  - k_inner == true often implies K is in the "inner" loop
 * (e.g., NxK matrix).
 *                - For int8 (element_size == 8):
 *                  - k_inner == false uses a padded layout.
 * \return A Layout object representing the chosen memory layout.
 */
Layout MakeGemmABLayout(int mat_stride, int mat_continuous, int continuity,
                        int element_size, bool k_inner) {
  if (element_size == 64) {
    if (!k_inner && continuity % 16 == 0) // float64 KxN
      return makeGemmABLayoutF64_Kouter(mat_stride, mat_continuous);
    if (k_inner && continuity % 16 == 0) // float64 NxK
      return makeGemmABLayoutF64_Kinner(mat_stride, mat_continuous);
    return MakeGemmABLayoutPadded(mat_stride, mat_continuous, element_size);
  }
  int vector_size = 128 / element_size;
  if (!k_inner && element_size == 8) // int8 KxN
    return MakeGemmABLayoutPadded(mat_stride, mat_continuous, element_size);
  else if (mat_continuous % (vector_size * 8) == 0)
    return MakeFullBankSwizzleLayout2D(mat_stride, mat_continuous,
                                       element_size);
  else if (mat_continuous % (vector_size * 4) == 0)
    return MakeHalfBankSwizzleLayout2D(mat_stride, mat_continuous,
                                       element_size);
  else if (mat_continuous % (vector_size * 2) == 0)
    return MakeQuarterBankSwizzleLayout2D(mat_stride, mat_continuous,
                                          element_size);
  else {
    return MakeGemmABLayoutPadded(mat_stride, mat_continuous, element_size);
  }
}

Layout MakeGemmABLayoutHopper(int mat_stride, int mat_continuous,
                              int continuity, int element_size, bool k_inner) {
  if (element_size == 64) {
    if (!k_inner && continuity % 16 == 0) // float64 KxN
      return makeGemmABLayoutF64_Kouter(mat_stride, mat_continuous);
    if (k_inner && continuity % 16 == 0) // float64 NxK
      return makeGemmABLayoutF64_Kinner(mat_stride, mat_continuous);
    // fallback for float64 when stride % 8 != 0
    if (mat_stride % 8 != 0)
      return MakeLinearLayout(
          Array<PrimExpr>{Integer(mat_stride), Integer(mat_continuous)});
    return MakeQuarterBankSwizzleLayout2D(mat_stride, mat_continuous,
                                          element_size);
  }
  int vector_size = 128 / element_size;

  if (mat_stride % 8 == 0) {
    if (mat_continuous % (vector_size * 8) == 0)
      return MakeFullBankSwizzleLayout2D(mat_stride, mat_continuous,
                                         element_size);
    else if (mat_continuous % (vector_size * 4) == 0)
      return MakeHalfBankSwizzleLayout2D(mat_stride, mat_continuous,
                                         element_size);
    else if (mat_continuous % (vector_size * 2) == 0)
      return MakeQuarterBankSwizzleLayout2D(mat_stride, mat_continuous,
                                            element_size);
  }

  if (mat_continuous % vector_size == 0)
    return MakeLinearLayout(
        Array<PrimExpr>{Integer(mat_stride), Integer(mat_continuous)});
  else
    ICHECK(0) << "Unsupported layout for Hopper with stride=" << mat_stride
              << ", continuous=" << mat_continuous
              << ", element_size=" << element_size << ", k_inner=" << k_inner;
  TILELANG_COMPILER_UNREACHABLE(); // to prevent compiler warning
}

Layout MakeGemmABLayoutSm100(int mat_stride, int mat_continuous, int continuity,
                             int element_size, bool k_inner) {
  if (element_size == 64) {
    ICHECK(0) << "float64 on sm100 is not supported now";
  }
  int vector_size = 128 / element_size;

  if (mat_stride % 8 == 0) {
    if (mat_continuous % (vector_size * 8) == 0)
      return MakeFullBankSwizzleLayout2D(mat_stride, mat_continuous,
                                         element_size);
    else if (mat_continuous % (vector_size * 4) == 0)
      return MakeHalfBankSwizzleLayout2D(mat_stride, mat_continuous,
                                         element_size);
    else if (mat_continuous % (vector_size * 2) == 0)
      return MakeQuarterBankSwizzleLayout2D(mat_stride, mat_continuous,
                                            element_size);
  }

  if (mat_continuous % vector_size == 0)
    return MakeLinearLayout(
        Array<PrimExpr>{Integer(mat_stride), Integer(mat_continuous)});
  else
    ICHECK(0) << "Unsupported layout for sm100 with stride=" << mat_stride
              << ", continuous=" << mat_continuous
              << ", element_size=" << element_size << ", k_inner=" << k_inner;
  TILELANG_COMPILER_UNREACHABLE(); // to prevent compiler warning
}

Layout MakeSwizzledLayout(const Buffer &buffer, bool k_inner, bool allow_pad) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  Layout base;
  if (allow_pad) {
    base = MakeGemmABLayout(
        static_cast<int>(info.stride), static_cast<int>(info.continuous),
        static_cast<int>(info.continuous), info.element_size, k_inner);
  } else {
    base = MakeGemmABLayoutHopper(
        static_cast<int>(info.stride), static_cast<int>(info.continuous),
        static_cast<int>(info.continuous), info.element_size, k_inner);
  }
  return ExpandLayout2D(base, buffer);
}

Layout makeHCUSwizzledLayout(const Buffer &buffer, int kPack) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  int bank_count = 32;
  Target target = Target::Current(/*allow_not_defined=*/true);
  if (target.defined() && target->kind->name == "hcu") {
    // Query through FFI to keep the HCU backend optional.
    auto get_bank_count =
        ffi::Function::GetGlobal("tl.TargetHcuGetLdsBankCount");
    ICHECK(get_bank_count.has_value());
    bank_count = (*get_bank_count)(target).cast<int>();
  }
  auto base = makeMatrixCoreSwizzleLayout(static_cast<int>(info.stride),
                                          static_cast<int>(info.continuous),
                                          info.element_size, kPack, bank_count);
  Layout layout = ExpandLayout2D(base, buffer);
  arith::Analyzer analyzer;
  Array<PrimExpr> output_shape = layout->OutputShape();
  for (size_t i = 0; i < layout->InputDim(); ++i) {
    if (!analyzer.CanProveEqual(layout->InputShape()[i], output_shape[i]))
      return layout;
  }
  // A compact row-wise XOR layout is self-inverse.
  return layout->WithInverse(layout);
}

Layout MakeVoltaSwizzledLayout(const Buffer &buffer, bool is_a, bool k_inner) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  auto base =
      MakeGemmVoltaABLayout(static_cast<int>(info.stride),
                            static_cast<int>(info.continuous), is_a, k_inner);
  return ExpandLayout2D(base, buffer);
}

Layout MakeWgmmaSwizzledLayout(const Buffer &buffer, int continuity,
                               bool k_inner) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  if (continuity < 0)
    continuity = static_cast<int>(info.continuous);
  auto base = MakeGemmABLayoutHopper(static_cast<int>(info.stride),
                                     static_cast<int>(info.continuous),
                                     continuity, info.element_size, k_inner);
  return ExpandLayout2D(base, buffer);
}

Layout MakeTcgen05MmaSwizzledLayout(const Buffer &buffer, int continuity,
                                    bool k_inner) {
  auto info = GetSwizzleShapeInfoChecked(buffer);
  if (continuity < 0)
    continuity = static_cast<int>(info.continuous);
  auto base = MakeGemmABLayoutSm100(static_cast<int>(info.stride),
                                    static_cast<int>(info.continuous),
                                    continuity, info.element_size, k_inner);
  return ExpandLayout2D(base, buffer);
}

SwizzleMode DetectSwizzleMode(const Layout &layout, const Buffer &buffer) {
  SwizzleShapeInfo info;
  if (!TryGetSwizzleShapeInfo(buffer, &info)) {
    return SwizzleMode::None();
  }
  int vector_size = 128 / info.element_size;

  // Check from smallest to largest granularity
  // Need to verify stride and continuous constraints before comparing.
  // stride==4 is the truncated 4-row period used by tile::gather4/scatter4
  // (see Make{Quarter,Half,Full}BankSwizzleLayout2D).
  bool stride_ok = info.stride == 4 || info.stride % 8 == 0;
  if (stride_ok &&
      info.continuous % (static_cast<int64_t>(vector_size) * 2) == 0) {
    if (StructuralEqual()(layout, MakeQuarterBankSwizzleLayout(buffer))) {
      return SwizzleMode::Swizzle32B();
    }
  }
  if (stride_ok &&
      info.continuous % (static_cast<int64_t>(vector_size) * 4) == 0) {
    if (StructuralEqual()(layout, MakeHalfBankSwizzleLayout(buffer))) {
      return SwizzleMode::Swizzle64B();
    }
  }
  if (stride_ok &&
      info.continuous % (static_cast<int64_t>(vector_size) * 8) == 0) {
    if (StructuralEqual()(layout, MakeFullBankSwizzleLayout(buffer))) {
      return SwizzleMode::Swizzle128B();
    }
  }
  return SwizzleMode::None();
}

Optional<Layout> MergeSwizzleLayouts(const Layout &layout1,
                                     const Layout &layout2,
                                     const Buffer &buffer) {
  SwizzleShapeInfo info;
  if (!TryGetSwizzleShapeInfo(buffer, &info)) {
    return std::nullopt;
  }
  SwizzleMode mode1 = DetectSwizzleMode(layout1, buffer);
  SwizzleMode mode2 = DetectSwizzleMode(layout2, buffer);

  // If either is not a swizzle layout, cannot merge
  if (mode1.IsNone() || mode2.IsNone()) {
    return std::nullopt;
  }

  // Take the smaller swizzle granularity (smaller canonical ordinal)
  SwizzleMode min_mode =
      mode1.CanonicalOrdinal() <= mode2.CanonicalOrdinal() ? mode1 : mode2;

  if (min_mode == SwizzleMode::Swizzle32B()) {
    return MakeQuarterBankSwizzleLayout(buffer);
  } else if (min_mode == SwizzleMode::Swizzle64B()) {
    return MakeHalfBankSwizzleLayout(buffer);
  } else if (min_mode == SwizzleMode::Swizzle128B()) {
    return MakeFullBankSwizzleLayout(buffer);
  }
  return std::nullopt;
}

} // namespace tl
} // namespace tvm
