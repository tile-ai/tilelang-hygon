/*!
 * \file hcu/target_utils.cc
 */
#include "hcu/target_utils.h"
#include "hcu/utils/gemm_lds_strategy_utils.h"
#include "op/builtin.h"
#include "support/check.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/target/target_kind.h>
#include <tvm/tirx/expr.h>

#include <set>
#include <string>

namespace tvm {
namespace tl {
namespace refl = ffi::reflection;
namespace {

const std::set<std::string> &HcuMcpuSet() {
  static const std::set<std::string> kSet = {"gfx928", "gfx936", "gfx938",
                                             "gfx92a", "gfx946", "gfx948"};
  return kSet;
}

bool IsKnownHcuMcpu(const std::string &mcpu) {
  return HcuMcpuSet().find(mcpu) != HcuMcpuSet().end();
}

bool TargetHasMcpu(const Target &target) {
  return target->attrs.count("mcpu") != 0;
}

std::string GetMcpu(Target target) {
  return Downcast<ffi::String>(target->attrs.at("mcpu"));
}

struct HcuDsReadInterleaves {
  unsigned non_transposed;
  unsigned transposed;
};

struct HcuMatrixCapabilities {
  const char *mcpu;
  HcuDsReadInterleaves b8;
  HcuDsReadInterleaves b16;
  // Non-transposed B8 Alt4 can read the default Alt1 MLS LDS packing.
  bool b8_alt4_non_transposed_mls;
  // The LLVM MMAC instruction family exposes both LIT and LTS controls.
  bool mmac_lit_lts;
};

constexpr unsigned kAlt2 = 1U << 2;
constexpr unsigned kAlt4 = 1U << 4;
constexpr HcuDsReadInterleaves kBothAlt2{kAlt2, kAlt2};
constexpr HcuDsReadInterleaves kBothAlt2Alt4{kAlt2 | kAlt4, kAlt2 | kAlt4};

const HcuMatrixCapabilities *LookupHcuMatrixCapabilities(Target target) {
  // The availability of a DS format is independent of the MMAC switches.
  static constexpr HcuMatrixCapabilities caps[] = {
      {"gfx938", {kAlt2 | kAlt4, kAlt2}, kBothAlt2, false, true},
      {"gfx92a", kBothAlt2Alt4, kBothAlt2, true, false},
      {"gfx946", kBothAlt2Alt4, kBothAlt2, true, true},
      {"gfx948", kBothAlt2Alt4, kBothAlt2, true, true},
  };
  if (!TargetIsHCU(target) || !TargetHasMcpu(target))
    return nullptr;
  const std::string mcpu = GetMcpu(target);
  for (const auto &entry : caps) {
    if (mcpu == entry.mcpu)
      return &entry;
  }
  return nullptr;
}

} // namespace

bool TargetIsHCU(Target target) { return target->kind->name == "hcu"; }

bool TargetSupportsHcuWdra(Target target) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target)) {
    return false;
  }
  const std::string arch = GetMcpu(target);
  return arch == "gfx946" || arch == "gfx948";
}

bool TargetSupportsHcuEBarrier(Target target) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target)) {
    return false;
  }
  static const std::set<std::string> kSupported = {"gfx92a", "gfx946",
                                                   "gfx948"};
  return kSupported.count(GetMcpu(target)) > 0;
}

bool TargetSupportsHcuABarrier(Target target) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target)) {
    return false;
  }
  const std::string arch = GetMcpu(target);
  return arch == "gfx946" || arch == "gfx948";
}

bool TargetHasMmacLitLts(Target target) {
  const auto *caps = LookupHcuMatrixCapabilities(target);
  return caps && caps->mmac_lit_lts;
}

bool TargetSupportsHcuMlsDsReadInterleave(Target target, int element_bits,
                                          bool trans, int interleave) {
  if ((element_bits != 8 && element_bits != 16) ||
      (interleave != 2 && interleave != 4))
    return false;
  const auto *caps = LookupHcuMatrixCapabilities(target);
  if (!caps)
    return false;
  const auto &formats = element_bits == 8 ? caps->b8 : caps->b16;
  return ((trans ? formats.transposed : formats.non_transposed) &
          (1U << interleave)) != 0;
}

bool TargetSupportsHcuDsReadB8Alt4(Target target, bool trans) {
  return TargetSupportsHcuMlsDsReadInterleave(target, 8, trans, 4);
}

bool TargetSupportsHcuNonTransposedMlsB8Alt4(Target target) {
  const auto *caps = LookupHcuMatrixCapabilities(target);
  return caps && caps->b8_alt4_non_transposed_mls;
}

std::string GetHcuArchString(Target target) {
  ICHECK(TargetIsHCU(target)) << "GetHcuArchString requires HCU target";
  ICHECK(TargetHasMcpu(target)) << "HCU target must have mcpu attribute";
  std::string mcpu = GetMcpu(target);
  return mcpu;
}

bool TargetHcuHasAsyncCopy(Target target) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target)) {
    return false;
  }
  static const std::set<std::string> kSupported = {"gfx936", "gfx938", "gfx92a",
                                                   "gfx946", "gfx948"};
  return kSupported.count(GetMcpu(target)) > 0;
}

bool IsHCUEnableAutoAsyncCopyTarget(Target target) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target)) {
    return false;
  }
  static const std::set<std::string> auto_async_whitelist = {
      "gfx936", "gfx938", "gfx92a", "gfx946", "gfx948"};
  return auto_async_whitelist.count(GetMcpu(target)) > 0;
}

bool DefaultEnableAutoAsyncCopy(Target target) {
  if (TargetIsHCU(target)) {
    return IsHCUEnableAutoAsyncCopyTarget(target);
  }
  return true;
}

int TargetHcuGetWarpSize(Target target) {
  ICHECK(TargetIsHCU(target)) << "TargetHcuGetWarpSize requires HCU target";
  if (target->attrs.count("thread_warp_size")) {
    return static_cast<int>(
        Downcast<IntImm>(target->attrs.at("thread_warp_size"))->value);
  }
  return 64;
}

int TargetHcuGetLdsBankCount(Target target) {
  ICHECK(TargetIsHCU(target)) << "TargetHcuGetLdsBankCount requires HCU target";
  const std::string arch = GetHcuArchString(target);
  if (arch == "gfx928" || arch == "gfx936" || arch == "gfx938" ||
      arch == "gfx92a") {
    return 32;
  }
  if (arch == "gfx946" || arch == "gfx948") {
    return 64;
  }
  ICHECK(false) << "LDS bank count is not defined for HCU architecture: "
                << arch;
  return 0;
}

int TargetHcuGetLdsBankWidthBytes(Target target) {
  ICHECK(TargetIsHCU(target))
      << "TargetHcuGetLdsBankWidthBytes requires HCU target";
  ICHECK(IsKnownHcuMcpu(GetHcuArchString(target)))
      << "Unknown HCU architecture: " << GetHcuArchString(target);
  return 4;
}

HcuLdsWrapConfig TargetHcuGetLdsWrapConfig(Target target) {
  ICHECK(TargetIsHCU(target))
      << "TargetHcuGetLdsWrapConfig requires HCU target";
  const std::string arch = GetHcuArchString(target);
  if (arch == "gfx936") {
    return {/*field_bits=*/5, /*field_shift=*/16,
            /*lds_offset_bits=*/16, HcuLdsWrapEncoding::kFourDword};
  }
  if (arch == "gfx938") {
    return {/*field_bits=*/5, /*field_shift=*/16,
            /*lds_offset_bits=*/16, HcuLdsWrapEncoding::kHybridFourAndOneDword};
  }
  if (arch == "gfx92a") {
    return {/*field_bits=*/5, /*field_shift=*/24,
            /*lds_offset_bits=*/16, HcuLdsWrapEncoding::kHybridFourAndOneDword};
  }
  if (arch == "gfx946" || arch == "gfx948") {
    return {/*field_bits=*/6, /*field_shift=*/24,
            /*lds_offset_bits=*/17, HcuLdsWrapEncoding::kOneDword};
  }
  return {};
}

int TargetHcuGetLdsWrapFieldBits(Target target) {
  return TargetHcuGetLdsWrapConfig(target).field_bits;
}

int TargetHcuGetLdsWrapGranularityDwords(Target target) {
  HcuLdsWrapConfig config = TargetHcuGetLdsWrapConfig(target);
  switch (config.encoding) {
  case HcuLdsWrapEncoding::kFourDword:
    return 4;
  case HcuLdsWrapEncoding::kHybridFourAndOneDword:
  case HcuLdsWrapEncoding::kOneDword:
    return 1;
  case HcuLdsWrapEncoding::kNone:
    return 0;
  }
  return 0;
}

int TargetHcuGetLdsWrapMaxOffsetDwords(Target target) {
  HcuLdsWrapConfig config = TargetHcuGetLdsWrapConfig(target);
  if (config.encoding == HcuLdsWrapEncoding::kNone) {
    return 0;
  }
  const int max_field_value = (1 << config.field_bits) - 1;
  switch (config.encoding) {
  case HcuLdsWrapEncoding::kFourDword:
    return max_field_value * 4;
  case HcuLdsWrapEncoding::kHybridFourAndOneDword:
  case HcuLdsWrapEncoding::kOneDword:
    return max_field_value;
  case HcuLdsWrapEncoding::kNone:
    return 0;
  }
  return 0;
}

TVM_REGISTER_TARGET_KIND("hcu", kDLROCM)
    .add_attr_option<ffi::String>("mcpu")
    .add_attr_option<ffi::String>("mtriple")
    .add_attr_option<ffi::String>("dist_backend")
    .add_attr_option<ffi::Array<ffi::String>>("mattr")
    .add_attr_option<int64_t>("max_num_threads",
                              refl::DefaultValue(int64_t{1024}))
    .add_attr_option<int64_t>("max_threads_per_block",
                              refl::DefaultValue(int64_t{1024}))
    .add_attr_option<int64_t>("max_shared_memory_per_block",
                              refl::DefaultValue(int64_t{65536}))
    .add_attr_option<int64_t>("thread_warp_size",
                              refl::DefaultValue(int64_t{64}))
    .set_attr<ffi::String>(attr::kAsyncCopyPromotionAnnotation,
                           ffi::String(attr::kHcuCopyAsyncPromotable))
    .set_default_keys({"hcu", "gpu"});

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef()
      .def("tl.TargetIsHCU", [](Target target) { return TargetIsHCU(target); })
      .def("tl.TargetSupportsHcuWdra",
           [](Target target) { return TargetSupportsHcuWdra(target); })
      .def("tl.TargetSupportsHcuEBarrier",
           [](Target target) { return TargetSupportsHcuEBarrier(target); })
      .def("tl.TargetSupportsHcuABarrier",
           [](Target target) { return TargetSupportsHcuABarrier(target); })
      .def("tl.TargetHasMmacLitLts",
           [](Target target) { return TargetHasMmacLitLts(target); })
      .def("tl.TargetSupportsHcuMlsDsReadInterleave",
           TargetSupportsHcuMlsDsReadInterleave)
      .def("tl.TargetSupportsHcuDsReadB8Alt4", TargetSupportsHcuDsReadB8Alt4)
      .def("tl.GetHcuArchString",
           [](Target target) { return GetHcuArchString(target); })
      .def("tl.TargetHcuHasAsyncCopy",
           [](Target target) { return TargetHcuHasAsyncCopy(target); })
      .def("tl.IsHCUEnableAutoAsyncCopyTarget",
           [](Target target) { return IsHCUEnableAutoAsyncCopyTarget(target); })
      .def("tl.DefaultEnableAutoAsyncCopy",
           [](Target target) { return DefaultEnableAutoAsyncCopy(target); })
      .def("tl.TargetHcuGetWarpSize",
           [](Target target) { return TargetHcuGetWarpSize(target); })
      .def("tl.TargetHcuGetLdsBankCount",
           [](Target target) { return TargetHcuGetLdsBankCount(target); })
      .def("tl.TargetHcuGetLdsBankWidthBytes",
           [](Target target) { return TargetHcuGetLdsBankWidthBytes(target); })
      .def("tl.TargetHcuGetLdsWrapFieldBits",
           [](Target target) { return TargetHcuGetLdsWrapFieldBits(target); });
}

} // namespace tl
} // namespace tvm
