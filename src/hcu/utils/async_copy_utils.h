// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#ifndef TVM_TL_HCU_UTILS_ASYNC_COPY_UTILS_H_
#define TVM_TL_HCU_UTILS_ASYNC_COPY_UTILS_H_

#include "op/builtin.h"

namespace tvm {
namespace tl {
namespace hcu {

// Standalone async loads commit their own group. InjectAsyncCopyWait supplies
// consumption waits when ThreadSync is enabled. Pipelines and explicitly
// grouped schedules suppress the per-op commit through this annotation.
inline bool ShouldOmitImplicitAsyncCommitWait(
    const ffi::Map<ffi::String, ffi::ObjectRef> &annotations) {
  if (auto value = annotations.Get(attr::kAsyncCopyNoImplicitCommitWait)) {
    const auto *flag = value.value().as<tirx::IntImmNode>();
    return flag != nullptr && flag->value != 0;
  }
  return false;
}

} // namespace hcu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_HCU_UTILS_ASYNC_COPY_UTILS_H_
