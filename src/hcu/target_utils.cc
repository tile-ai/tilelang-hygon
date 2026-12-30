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

#include <algorithm>
#include <initializer_list>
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

struct HcuMatrixCapabilities {
  const char *mcpu;
  // The LLVM MMAC instruction family exposes both LIT and LTS controls.
  bool mmac_lit_lts;
};

const HcuMatrixCapabilities *LookupHcuMatrixCapabilities(Target target) {
  // MMAC controls are independent of the per-instruction MLS and DS formats.
  static constexpr HcuMatrixCapabilities caps[] = {
      {"gfx938", true},
      {"gfx92a", false},
      {"gfx946", true},
      {"gfx948", true},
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

// The instruction dimensions here follow the ISA. MLS uses the opcode's
// width and height, DS uses the encoded row and column counts. Alt1 means
// no interleave (encoding zero).
using Targets = std::initializer_list<const char *>;
constexpr Targets kGfx938 = {"gfx938"};
constexpr Targets kGfx946_948 = {"gfx946", "gfx948"};
constexpr Targets kGfx92a_946_948 = {"gfx92a", "gfx946", "gfx948"};
constexpr Targets kAll = {"gfx938", "gfx92a", "gfx946", "gfx948"};

struct MatrixInstructionAlts {
  Targets targets;
  int bits;
  int rows;
  int cols;
  std::initializer_list<int> non_transposed;
  std::initializer_list<int> transposed;
};

// matrix_load_<width>x<height>_b<bits>. Only gfx938 has an MLS m_fmt
// field. The 64x16 FP4 opcode expands to B8 LDS.
// clang-format off
constexpr MatrixInstructionAlts kMlsAlts[] = {
    {kGfx938,         8,  64, 16, {1, 2, 4}, {1, 2, 4}},
    {kGfx938,         8,  64, 32, {1, 2, 4}, {1, 2, 4}},
    {kGfx938,         8, 128, 16, {1, 2, 4}, {1, 2, 4}},
    {kGfx938,        16,  32, 16, {1, 2},    {1, 2}},
    {kGfx938,        16,  32, 32, {1, 2},    {1, 2}},
    {kGfx938,        16,  64, 16, {1, 2},    {1, 2}},
    {kGfx92a_946_948, 8,  64, 16, {1}, {1}},
    {kGfx92a_946_948, 8,  64, 32, {1}, {1}},
    {kGfx92a_946_948, 8, 128, 16, {1}, {1}},
    {kGfx92a_946_948,16,  32, 16, {1}, {1}},
    {kGfx92a_946_948,16,  32, 32, {1}, {1}},
    {kGfx92a_946_948,16,  64, 16, {1}, {1}},
    {kGfx92a_946_948,32,  16, 16, {1}, {1}},
    {kGfx92a_946_948, 4,  64, 16, {1}, {1}},
    {kGfx946_948,     4, 128, 16, {1}, {1}},
    {kGfx946_948,     4, 256, 16, {1}, {1}},
};

// DS_READ_MATRIX_[TRANS_]FORMAT. A logical fragment may need multiple
// native reads. In particular, gfx938 has no transposed B8 Alt4 read.
constexpr MatrixInstructionAlts kDsReadAlts[] = {
    {kAll,            8,  64, 16, {4},    {1}},
    {kGfx938,         8,  32, 32, {1, 2}, {2}},
    {kGfx92a_946_948, 8,  32, 32, {1, 2}, {2, 4}},
    {kAll,           16,  32, 16, {1, 2}, {1}},
    {kAll,           16,  16, 32, {},     {2}},
    {kGfx92a_946_948,32,  16, 16, {1},    {1}},
    {kGfx946_948,     4,  32, 64, {1},    {}},
    {kGfx946_948,     4,  64, 32, {},     {1}},
    {kGfx946_948,     4, 128, 16, {},     {1}},
    // DS_READ_MATRIX_[TRANS_]PADBYTE expands B4 LDS into a 32x32 B8 fragment.
    {kGfx946_948,     4,  32, 32, {1, 2, 4}, {1, 2, 4}},
};
// clang-format on

template <size_t N>
bool SupportsMatrixAlt(const MatrixInstructionAlts (&table)[N], Target target,
                       int bits, bool trans, int alt, int rows, int cols) {
  if (!TargetIsHCU(target) || !TargetHasMcpu(target))
    return false;
  const auto arch = GetMcpu(target);
  for (const auto &inst : table) {
    if (inst.bits != bits ||
        (rows && (inst.rows != rows || inst.cols != cols)) ||
        std::find(inst.targets.begin(), inst.targets.end(), arch) ==
            inst.targets.end())
      continue;
    const auto &alts = trans ? inst.transposed : inst.non_transposed;
    if (std::find(alts.begin(), alts.end(), alt) != alts.end())
      return true;
  }
  return false;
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

bool TargetSupportsHcuMlsAlt(Target target, int src_bits, int width, int height,
                             bool trans, int alt) {
  return width > 0 && height > 0 &&
         SupportsMatrixAlt(kMlsAlts, target, src_bits, trans, alt, width,
                           height);
}

bool TargetSupportsHcuDsReadAlt(Target target, int lds_bits, int rows, int cols,
                                bool trans, int alt) {
  return rows > 0 && cols > 0 &&
         SupportsMatrixAlt(kDsReadAlts, target, lds_bits, trans, alt, rows,
                           cols);
}

bool TargetSupportsHcuMlsDsReadInterleave(Target target, int element_bits,
                                          bool trans, int interleave) {
  // Preserve the public B8/B16 FORMAT query. PADBYTE has its own opcode.
  return (element_bits == 8 || element_bits == 16) && interleave > 1 &&
         SupportsMatrixAlt(kDsReadAlts, target, element_bits, trans, interleave,
                           0, 0);
}

bool TargetSupportsHcuDsReadB8Alt4(Target target, bool trans) {
  return TargetSupportsHcuMlsDsReadInterleave(target, 8, trans, 4);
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
