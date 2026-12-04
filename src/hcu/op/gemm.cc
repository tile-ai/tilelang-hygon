/*!
 * \file hcu/op/gemm.cc
 * \brief HCU implementation for tl.gemm instruction selection and MLS warp
 * partition.
 */

#include "op/gemm.h"
#include "hcu/op/gemm_partition.h"
#include "hcu/op/mls.h"
#include "op/gemm_blockscaled.h"
#include "support/check.h"

#include "hcu/target_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace hcu {

constexpr const char *kHCUMMAC = "hcu.mmac";
constexpr const char *kHCUMMACBlockScaled = "hcu.mmac.blockscaled";

HcuMmacModeInfo ResolveHcuMmacMode(DataType a_dtype, DataType b_dtype,
                                   DataType c_dtype, bool a_is_fragment,
                                   bool b_is_fragment, bool is_blockscaled,
                                   int block_k, ScaleLdsFormat scale_format_a,
                                   ScaleLdsFormat scale_format_b, Target target,
                                   bool use_tf32) {
  HcuMmacModeInfo info;
  const bool a_fp4 = a_dtype.is_float4();
  const bool b_fp4 = b_dtype.is_float4();
  const bool has_fp4 = a_fp4 || b_fp4;
  const std::string arch = GetHcuArchString(target);
  const bool a_f8_family = a_fp4 || a_dtype.is_float8() || a_dtype.is_float6();
  const bool b_f8_family = b_fp4 || b_dtype.is_float8() || b_dtype.is_float6();
  const bool pure_fp8 = a_dtype.is_float8() && b_dtype.is_float8();
  const bool f16_or_bf16_accum = c_dtype.is_float16() || c_dtype.is_bfloat16();
  const bool consider_f8f6f4 = ((a_f8_family || b_f8_family) && !pure_fp8) ||
                               is_blockscaled ||
                               (f16_or_bf16_accum && pure_fp8);
  const bool a_requires_b8 = a_dtype.is_float4_e2m1_unpacked() ||
                             a_dtype.is_float8() || a_dtype.is_float6();
  const bool b_requires_b8 = b_dtype.is_float4_e2m1_unpacked() ||
                             b_dtype.is_float8() || b_dtype.is_float6();

  bool use_f8f6f4 = false;
  if (consider_f8f6f4) {
    ICHECK(a_f8_family && b_f8_family)
        << "HCU f8f6f4 GEMM requires f8/f6/f4 operands, got A=" << a_dtype
        << " B=" << b_dtype;
    if (a_is_fragment && b_is_fragment) {
      ICHECK_EQ(a_requires_b8, b_requires_b8)
          << "Explicit GEMM fragments have incompatible packed/unpacked "
             "representations: A="
          << a_dtype << " B=" << b_dtype;
      use_f8f6f4 = a_requires_b8;
    } else if (a_is_fragment || b_is_fragment) {
      const bool fragment_b8 = a_is_fragment ? a_requires_b8 : b_requires_b8;
      const bool shared_b8 = a_is_fragment ? b_requires_b8 : a_requires_b8;
      ICHECK(fragment_b8 || !shared_b8)
          << "Packed FP4 fragment cannot consume an unpacked-b8 shared peer "
             "because b8->b4 compression is unsupported";
      use_f8f6f4 = fragment_b8;
    } else {
      const bool mixed_logical_width =
          a_dtype.is_float8() || b_dtype.is_float8() || a_dtype.is_float6() ||
          b_dtype.is_float6();
      const bool packed_fp4_pair =
          a_dtype.is_float4_e2m1fn() && b_dtype.is_float4_e2m1fn();
      const bool scale_requires_k32 =
          is_blockscaled && (ScaleFormatRequiresMmacK32(scale_format_a) ||
                             ScaleFormatRequiresMmacK32(scale_format_b));
      const bool expand_packed_fp4_for_k =
          packed_fp4_pair && (block_k % 64 != 0 || scale_requires_k32);
      ICHECK(!expand_packed_fp4_for_k || block_k % 32 == 0)
          << "Packed FP4 shared GEMM block_K=" << block_k
          << " satisfies neither native FP4 K64 nor f8f6f4 K32";
      // A direct shared/shared GEMM may expand only the packed FP4 side via
      // ds_read_format.  The MMAC-facing register representations still
      // converge to b8 on both sides; b8->b4 compression is never inferred.
      use_f8f6f4 = mixed_logical_width || a_requires_b8 || b_requires_b8 ||
                   arch == "gfx92a" || expand_packed_fp4_for_k;
    }
  }

  info.mode =
      use_f8f6f4 ? HcuMmacOperandMode::kF8F6F4 : HcuMmacOperandMode::kNative;
  info.element_bits = use_f8f6f4 ? 8 : a_dtype.bits();
  const bool native_fp32_k4 =
      !use_tf32 && info.mode == HcuMmacOperandMode::kNative &&
      info.element_bits == 32 && (arch == "gfx92a" || arch == "gfx946");
  info.mmac_k =
      use_f8f6f4
          ? 32
          : (has_fp4 ? 64 : (native_fp32_k4 ? 4 : 256 / info.element_bits));
  if (use_f8f6f4) {
    auto type_id = [](DataType dtype) {
      if (dtype.is_float8_e4m3() || dtype.is_float8_e4m3fn() ||
          dtype.is_float8_e4m3fnuz())
        return 0;
      if (dtype.is_float8_e5m2() || dtype.is_float8_e5m2fnuz())
        return 1;
      if (dtype.is_float6_e2m3fn())
        return 2;
      if (dtype.is_float6_e3m2fn())
        return 3;
      ICHECK(dtype.is_float4()) << "Unsupported f8f6f4 dtype " << dtype;
      return 4;
    };
    info.real_ab_type = type_id(a_dtype) * 5 + type_id(b_dtype);
  }
  return info;
}

HcuMmacModeInfo ResolveHcuMmacModeForGemm(const GemmNode *gemm, Target target) {
  ICHECK(gemm != nullptr);
  auto get_int_annotation = [&](const char *key, int default_value) {
    if (auto value = gemm->annotations_.Get(key)) {
      if (const auto *imm = value.value().as<IntImmNode>()) {
        return static_cast<int>(imm->value);
      }
      LOG(FATAL) << "Annotation `" << key << "` expects IntImm, got "
                 << value.value()->GetTypeKey();
    }
    return default_value;
  };
  const bool is_blockscaled = gemm->IsInstance<GemmBlockScaledNode>();
  const auto scale_format_a = static_cast<ScaleLdsFormat>(
      get_int_annotation("tl.hcu.scale_a_format", 0));
  const auto scale_format_b = static_cast<ScaleLdsFormat>(
      get_int_annotation("tl.hcu.scale_b_format", 0));
  const bool use_tf32 = get_int_annotation("tl.hcu.use_tf32", 0) != 0;
  const Buffer &a = gemm->aRegion_->buffer;
  const Buffer &c = gemm->cRegion_->buffer;
  const Buffer &b = gemm->bRegion_->buffer;
  return ResolveHcuMmacMode(
      a->dtype, b->dtype, c->dtype, a.scope() == "local.fragment",
      b.scope() == "local.fragment", is_blockscaled, gemm->k_, scale_format_a,
      scale_format_b, target, use_tf32);
}

HcuMnPerWarp ResolveHcuMnPerWarp(int element_bits, bool A_from_mls,
                                 bool B_from_mls, bool A_mls_trans,
                                 bool B_mls_trans, int extra_min_m_per_warp,
                                 int extra_min_n_per_warp) {
  // MLS non-trans ds_read_format only has MN=32 tiles; non-b4 trans can use 16.
  // gfx946 b4 no-pad: B MLS always needs N floor 32 (trans and non-trans).
  HcuMnPerWarp floors;
  floors.m_per_warp = (A_from_mls && !A_mls_trans) ? 32 : 16;
  floors.n_per_warp =
      (B_from_mls && (element_bits == 4 || !B_mls_trans)) ? 32 : 16;
  if (extra_min_m_per_warp > 0) {
    floors.m_per_warp = std::max(floors.m_per_warp, extra_min_m_per_warp);
  }
  if (extra_min_n_per_warp > 0) {
    floors.n_per_warp = std::max(floors.n_per_warp, extra_min_n_per_warp);
  }
  return floors;
}

int ResolveMlsConsumerMnAtom(bool from_mls, bool mls_trans, int block_mn,
                             int block_k, int block_size, Target target,
                             int element_bits,
                             const Optional<MlsLdsDescriptor> &descriptor) {
  if (!from_mls) {
    return 0;
  }

  int producer_warp_mn, producer_warp_k, tile_mn, tile_k;
  if (descriptor.defined()) {
    const auto &desc = descriptor.value();
    ICHECK_EQ(desc->trans, mls_trans)
        << "GEMM operand orientation conflicts with producer LDS descriptor";
    ICHECK_GT(desc->tile_mn, 0);
    ICHECK_GT(desc->tile_k, 0);
    tile_mn = desc->tile_mn;
    tile_k = desc->tile_k;
    element_bits = desc->physical_bits;
  } else {
    // Legacy/manual paths without producer metadata retain MLS inference.
    ComputeMlsWarpPartition(mls_trans, block_mn, block_k, block_size, target,
                            element_bits, producer_warp_mn, producer_warp_k,
                            tile_mn, tile_k, element_bits);
  }

  // Keep GEMM consumer warp boundaries compatible with MLS atoms whose LDS
  // layout is not additive across an arbitrary MN split.  The large b16/b8/b4
  // atoms have 4KB discontinuities.  The packed-b4 128x16 fallback is also
  // sensitive: ds_read_format folds the warp origin into its base and uses
  // origin-zero immediates, so a 192-row consumer chunk cannot cross its
  // 128-row atom boundary.  Apply the same rule to transposed counterparts.
  const bool is_b16_4k =
      element_bits == 16 &&
      ((tile_mn == 64 && tile_k == 16) || (tile_mn == 16 && tile_k == 64));
  const bool is_b8_4k =
      element_bits == 8 &&
      ((tile_mn == 128 && tile_k == 16) || (tile_mn == 16 && tile_k == 128));
  const bool is_b4_partition_sensitive =
      element_bits == 4 &&
      (((tile_mn == 128 || tile_mn == 256) && tile_k == 16) ||
       (tile_mn == 16 && (tile_k == 128 || tile_k == 256)));
  return is_b16_4k || is_b8_4k || is_b4_partition_sensitive ? tile_mn : 0;
}

HcuMnPerWarp ComputeWarpPartitionHCU(const GemmWarpPolicyNode &policy, int M,
                                     int N, int K, int k_pack, int element_bits,
                                     int block_size, Target target,
                                     bool A_from_mls, bool B_from_mls,
                                     bool A_mls_trans, bool B_mls_trans,
                                     int extra_min_m_per_warp,
                                     int extra_min_n_per_warp, int mmac_k,
                                     Optional<MlsLdsDescriptor> a_descriptor,
                                     Optional<MlsLdsDescriptor> b_descriptor) {
  const bool use_mls = A_from_mls || B_from_mls;
  const int warp_size = TargetHcuGetWarpSize(target);
  ICHECK_GE(block_size, warp_size)
      << "HCU T.gemm needs at least one full wave, but this block has only "
      << block_size << " threads while the wave size for " << target->str()
      << " is " << warp_size << ". Raise the kernel thread count to at least "
      << warp_size << ".";
  int num_warps = block_size / warp_size;
  int m_warp = 1, n_warp = 1, k_warp = 1;
  HcuMnPerWarp floors = ResolveHcuMnPerWarp(
      element_bits, A_from_mls, B_from_mls, A_mls_trans, B_mls_trans,
      extra_min_m_per_warp, extra_min_n_per_warp);
  if (b_descriptor.defined() && b_descriptor.value()->alt > 1) {
    floors.n_per_warp =
        std::max(floors.n_per_warp, 16 * b_descriptor.value()->alt);
  }
  int a_consumer_atom_mn =
      ResolveMlsConsumerMnAtom(A_from_mls, A_mls_trans, M, K, block_size,
                               target, element_bits, a_descriptor);
  int b_consumer_atom_mn =
      ResolveMlsConsumerMnAtom(B_from_mls, B_mls_trans, N, K, block_size,
                               target, element_bits, b_descriptor);
  const int kMPerWarp = floors.m_per_warp;
  const int kNPerWarp = floors.n_per_warp;
  ICHECK(element_bits == 4 || element_bits == 8 || element_bits == 16 ||
         element_bits == 32)
      << "element bitwidth=" << element_bits;
  const int default_instruction_k = 256 / element_bits;
  const int instruction_k = mmac_k > 0 ? mmac_k : default_instruction_k;
  const int kKPerWarp = k_pack * instruction_k;

  ICHECK(M % kMPerWarp == 0)
      << "M must be divisible by " << kMPerWarp << ", but got " << M;
  ICHECK(N % kNPerWarp == 0)
      << "N must be divisible by " << kNPerWarp << ", but got " << N;
  ICHECK(K % kKPerWarp == 0)
      << "K must be divisible by " << kKPerWarp << ", but got " << K;

  if (policy.IsFullRow()) {
    m_warp = num_warps;
    n_warp = 1;
    if (M % (m_warp * kMPerWarp) != 0) {
      m_warp = M / kMPerWarp;
      n_warp = num_warps / m_warp;
      if (n_warp == 0) {
        n_warp = 1;
      }
    }
  } else if (policy.IsFullCol()) {
    m_warp = 1;
    n_warp = num_warps;
    if (N % (n_warp * kNPerWarp) != 0) {
      int n_warps_no_recompute = N / kNPerWarp;
      m_warp = num_warps / n_warps_no_recompute;
      if (m_warp == 0) {
        m_warp = 1;
      }
      if (M % (m_warp * kMPerWarp) != 0) {
        m_warp = M / kMPerWarp;
      }
      n_warp = num_warps / m_warp;
    }
  } else if (policy.IsSquare()) {
    int max_m_warps = M / kMPerWarp;
    // Compare per-wave work in units of the legal MLS atoms.  Using the raw
    // M/N ratio here biases the partition when the M/N atom floors differ
    // (for example 16x32 for an N-major B operand).
    float ideal_ratio =
        N > 0 ? static_cast<float>(M / kMPerWarp) / (N / kNPerWarp) : 1.0f;

    int best_m = 1;
    int best_n = 1;
    float best_balance = std::numeric_limits<float>::max();
    int max_no_recompute_warps = (M / kMPerWarp) * (N / kNPerWarp);
    max_no_recompute_warps = std::min(max_no_recompute_warps, num_warps);
    auto tiles_consumer_atom = [](int block_mn, int warp_mn, int atom_mn) {
      if (atom_mn == 0) {
        return true;
      }
      int per_warp_mn = block_mn / warp_mn;
      return per_warp_mn % atom_mn == 0 || atom_mn % per_warp_mn == 0;
    };
    for (int m = 1; m <= max_m_warps && m <= max_no_recompute_warps; m++) {
      int n = max_no_recompute_warps / m;

      float m_per_warp = static_cast<float>(M) / (m * kMPerWarp);
      float n_per_warp = static_cast<float>(N) / (n * kNPerWarp);
      if (m_per_warp < 1 || n_per_warp < 1) {
        continue;
      }
      if (m * n != max_no_recompute_warps) {
        continue;
      }
      // Each warp must own an integral number of the resolved MLS/MMAC MN
      // atoms.  A fractional atom can pass the minimum-size checks above but
      // cannot be consumed by ds_read_format (for example, 96 / 2 = 48 rows
      // with a 32-row read atom).
      if (M % (m * kMPerWarp) != 0 || N % (n * kNPerWarp) != 0) {
        continue;
      }
      if (!tiles_consumer_atom(M, m, a_consumer_atom_mn) ||
          !tiles_consumer_atom(N, n, b_consumer_atom_mn)) {
        continue;
      }
      float balance = std::abs(m_per_warp / n_per_warp - ideal_ratio);
      if (balance < best_balance) {
        best_balance = balance;
        best_m = m;
        best_n = n;
      }
    }
    int recompute = num_warps / max_no_recompute_warps;
    m_warp = best_m;
    n_warp = best_n * recompute;
  } else if (policy.IsFullColK()) {
    ICHECK(!use_mls)
        << "gemm_mls does not support warp partitioning on K (FullColK policy)";
    n_warp = num_warps;
    k_warp = 1;
    if (N % (n_warp * kNPerWarp) != 0) {
      n_warp = N / kNPerWarp;
      k_warp = num_warps / n_warp;
      if (k_warp == 0) {
        k_warp = 1;
      }
      ICHECK(K % (k_warp * kKPerWarp) == 0)
          << "K must be divisible by " << k_warp << " * " << kKPerWarp;
    }
  } else {
    ICHECK(0) << "Unknown GemmWarpPolicy";
  }

  ICHECK(m_warp * n_warp * k_warp == num_warps)
      << "m_warp * n_warp * k_warp must equal num_warps, m_warp: " << m_warp
      << ", n_warp: " << n_warp << ", k_warp: " << k_warp
      << ", num_warps: " << num_warps;

  policy.m_warp = m_warp;
  policy.n_warp = n_warp;
  policy.k_warp = k_warp;
  return floors;
}

int ScaleFormatMinMnPerWarp(ScaleLdsFormat scale_format) {
  if (scale_format == ScaleLdsFormat::kK2MN2Interleave ||
      scale_format == ScaleLdsFormat::kMN2Interleave) {
    return 32; // K2MN2 / MN2
  }
  if (scale_format == ScaleLdsFormat::kMN4Interleave) {
    return 64; // MN4
  }
  return 0; // identity / K2 / K4
}

ScaleWarpSeg ComputeScaleWarpSeg(const GemmWarpPolicyNode &policy, int M, int N,
                                 int K, int k_pack, int element_bits,
                                 int block_size, Target target, bool A_from_mls,
                                 bool B_from_mls, bool A_mls_trans,
                                 bool B_mls_trans, int extra_min_m_per_warp,
                                 int extra_min_n_per_warp) {
  HcuMnPerWarp floors = ComputeWarpPartitionHCU(
      policy, M, N, K, k_pack, element_bits, block_size, target, A_from_mls,
      B_from_mls, A_mls_trans, B_mls_trans, extra_min_m_per_warp,
      extra_min_n_per_warp);
  ScaleWarpSeg seg;
  seg.total_warps = block_size / TargetHcuGetWarpSize(target);
  seg.k_warp = policy.k_warp;
  seg.m_seg = policy.m_warp;
  seg.m_per_warp = floors.m_per_warp;
  seg.n_per_warp = floors.n_per_warp;
  // Match emitter ``block_col_warps_no_recompute``.
  seg.n_seg = std::min(policy.n_warp, N / floors.n_per_warp);
  if (seg.n_seg < 1) {
    seg.n_seg = 1;
  }
  return seg;
}

struct Gemm {
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    (void)op;
    (void)block_size;
    ICHECK(TargetIsHCU(target))
        << "HCU gemm implementation requires target=hcu, got " << target;
    return kHCUMMAC;
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    (void)gemm_inst;
    int num_warps = block_size / TargetHcuGetWarpSize(target);
    policy.m_warp = 1;
    policy.n_warp = num_warps;
    policy.k_warp = 1;
    return {1, num_warps};
  }

  static bool ReuseExistingSharedLayout(String gemm_inst) {
    (void)gemm_inst;
    return false;
  }
};

String SelectBlockScaledInst(const GemmBlockScaled &op, int block_size,
                             const Target &target) {
  (void)block_size;
  ICHECK(TargetIsHCU(target))
      << "HCU block-scaled GEMM implementation requires target=hcu, got "
      << target;
  ICHECK(is_zero(op->sfKStart_))
      << "HCU block-scaled GEMM currently requires k_start=0 because its "
         "wave-local shared.scale allocation is coupled to the GEMM warp "
         "partition";
  return kHCUMMACBlockScaled;
}

} // namespace hcu

namespace {

bool MatchHCUGemmTarget(Target target) { return TargetIsHCU(target); }

bool RegisterHCUGemm() {
  RegisterGemmImpl(GemmImpl{
      "hcu.Gemm",
      MatchHCUGemmTarget,
      hcu::Gemm::SelectInst,
      hcu::Gemm::ComputeWarpPartition,
      hcu::Gemm::ReuseExistingSharedLayout,
  });
  RegisterGemmBlockScaledImpl(GemmBlockScaledImpl{
      "hcu.GemmBlockScaled",
      MatchHCUGemmTarget,
      hcu::SelectBlockScaledInst,
  });
  return true;
}

const bool hcu_gemm_registered = RegisterHCUGemm();

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def(
      "tl.ResolveHcuMmacMode",
      [](DataType a_dtype, DataType b_dtype, DataType c_dtype,
         bool a_is_fragment, bool b_is_fragment, bool is_blockscaled,
         int block_k, int scale_format_a, int scale_format_b, Target target,
         bool use_tf32) {
        hcu::HcuMmacModeInfo info = hcu::ResolveHcuMmacMode(
            a_dtype, b_dtype, c_dtype, a_is_fragment, b_is_fragment,
            is_blockscaled, block_k,
            static_cast<ScaleLdsFormat>(scale_format_a),
            static_cast<ScaleLdsFormat>(scale_format_b), target, use_tf32);
        return Array<Integer>{Integer(static_cast<int>(info.mode)),
                              Integer(info.element_bits), Integer(info.mmac_k),
                              Integer(info.real_ab_type)};
      });
  refl::GlobalDef().def_packed(
      "tl.GemmWarpPolicyComputeWarpPartitionHCU",
      [](ffi::PackedArgs args, ffi::Any *result) {
        ICHECK(args.size() == 15 || args.size() == 17);
        auto policy = args[0].cast<GemmWarpPolicy>();
        ICHECK(policy.defined());
        Optional<MlsLdsDescriptor> a_descriptor, b_descriptor;
        if (args.size() == 17) {
          a_descriptor = args[15].cast<Optional<MlsLdsDescriptor>>();
          b_descriptor = args[16].cast<Optional<MlsLdsDescriptor>>();
        }
        hcu::HcuMnPerWarp floors = hcu::ComputeWarpPartitionHCU(
            *policy.get(), args[1].cast<int>(), args[2].cast<int>(),
            args[3].cast<int>(), args[4].cast<int>(), args[5].cast<int>(),
            args[6].cast<int>(), args[7].cast<Target>(), args[9].cast<bool>(),
            args[10].cast<bool>(), args[11].cast<bool>(), args[12].cast<bool>(),
            args[13].cast<int>(), args[14].cast<int>(), args[8].cast<int>(),
            a_descriptor, b_descriptor);
        *result = Array<Integer>{Integer(floors.m_per_warp),
                                 Integer(floors.n_per_warp)};
      });
}

} // namespace tl
} // namespace tvm
