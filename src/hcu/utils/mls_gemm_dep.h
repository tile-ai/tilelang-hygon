/*!
 * \file mls_gemm_dep.h
 * \brief Annotated consumer-GEMM snapshot for matrix_load / ds_read_format.
 */

#ifndef TVM_TL_OP_MLS_GEMM_DEP_H_
#define TVM_TL_OP_MLS_GEMM_DEP_H_

#include <optional>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/target/target.h>

#include "propagation_tir_collector.h"
#include "propagation_util.h"

namespace tvm {
namespace tl {

namespace attr {
static constexpr const char *kMlsGemmDep = "tl.mls_gemm_dep";
static constexpr const char *kMlsTrans = "tl.mls_trans";
static constexpr const char *kMlsLdsDescriptor = "tl.mls_lds_descriptor";
static constexpr const char *kHcuAFromMls = "tl.a_from_mls";
static constexpr const char *kHcuBFromMls = "tl.b_from_mls";
static constexpr const char *kHcuALdsDescriptor = "tl.hcu_a_lds_descriptor";
static constexpr const char *kHcuBLdsDescriptor = "tl.hcu_b_lds_descriptor";
static constexpr const char *kHcuARespectLayoutMap =
    "tl.hcu_a_respect_layout_map";
static constexpr const char *kHcuBRespectLayoutMap =
    "tl.hcu_b_respect_layout_map";
static constexpr const char *kHcuAFromAsyncCopyLinear =
    "tl.hcu_a_from_async_copy_linear";
static constexpr const char *kHcuBFromAsyncCopyLinear =
    "tl.hcu_b_from_async_copy_linear";
static constexpr const char *kHcuADsReadAlt = "tl.hcu_a_ds_read_alt";
static constexpr const char *kHcuBDsReadAlt = "tl.hcu_b_ds_read_alt";
// Native ds-read MN interleave (Alt), not a boolean instruction toggle.
static constexpr const char *kHcuDsReadAlt = "tl.hcu_ds_read_alt";
static constexpr const char *kHcuLinearDsRead = "tl.hcu_linear_ds_read";
static constexpr const char *kHcuLayoutDsRead = "tl.hcu_layout_ds_read";
} // namespace attr

// Physical producer protocol, independent of the reader's GEMM partition.
// The full plane shape and target come from the buffer and compilation scope.
class MlsLdsDescriptorNode : public Object {
public:
  int tile_mn{0};
  int tile_k{0};
  bool trans{true};
  int alt{1};
  int physical_bits{16};
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.MlsLdsDescriptor", MlsLdsDescriptorNode,
                                    Object);
  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<MlsLdsDescriptorNode>()
        .def_ro("tile_mn", &MlsLdsDescriptorNode::tile_mn)
        .def_ro("tile_k", &MlsLdsDescriptorNode::tile_k)
        .def_ro("trans", &MlsLdsDescriptorNode::trans)
        .def_ro("alt", &MlsLdsDescriptorNode::alt)
        .def_ro("physical_bits", &MlsLdsDescriptorNode::physical_bits);
  }
};

class MlsLdsDescriptor : public ObjectRef {
public:
  explicit MlsLdsDescriptor(ObjectPtr<MlsLdsDescriptorNode> ptr)
      : ObjectRef(std::move(ptr)) {}
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(MlsLdsDescriptor, ObjectRef,
                                                MlsLdsDescriptorNode);
};

MlsLdsDescriptor MakeMlsLdsDescriptor(int tile_mn, int tile_k, bool trans,
                                      int alt, int physical_bits);
Optional<MlsLdsDescriptor>
GetMlsLdsDescriptorFromAnnotations(const Map<String, ObjectRef> &annotations);
bool SameMlsLdsDescriptor(const MlsLdsDescriptor &a, const MlsLdsDescriptor &b);

/*!
 * \brief Minimal GEMM-side facts needed by ds_read_format InferLayout/Lower.
 *
 * feeds_slot: 0 = feeds Gemm A, 1 = feeds Gemm B.
 * trans: MLS/ds_read_format trans for this site (!gemm_trans_a or
 * gemm_trans_b).
 */
class MlsGemmDepMetaNode : public Object {
public:
  int feeds_slot{0};
  bool trans{true};
  int gemm_m{0};
  int gemm_n{0};
  int gemm_k{0};
  int gemm_k_pack{1};
  int gemm_mmac_k{0};
  // Ordinary LDS reads retain the consumer's pre-selection warp partition.
  // Zero means the explicit MLS ds_read_format path (historical inference).
  int plain_warp_m{0};
  int plain_warp_n{0};
  int plain_warp_k{0};
  int plain_min_n{0};
  bool gemm_trans_a{false};
  bool gemm_trans_b{false};
  bool a_from_mls{false};
  bool b_from_mls{false};
  Optional<MlsLdsDescriptor> a_lds_descriptor;
  Optional<MlsLdsDescriptor> b_lds_descriptor;
  int gemm_policy{0};
  // Blockscaled ScaleFormat MN-atom floors; set by AnnotateScaleGemmDep.
  int min_m_per_warp{0};
  int min_n_per_warp{0};

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.MlsGemmDepMeta", MlsGemmDepMetaNode,
                                    Object);

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<MlsGemmDepMetaNode>()
        .def_ro("feeds_slot", &MlsGemmDepMetaNode::feeds_slot)
        .def_ro("trans", &MlsGemmDepMetaNode::trans)
        .def_ro("gemm_m", &MlsGemmDepMetaNode::gemm_m)
        .def_ro("gemm_n", &MlsGemmDepMetaNode::gemm_n)
        .def_ro("gemm_k", &MlsGemmDepMetaNode::gemm_k)
        .def_ro("gemm_k_pack", &MlsGemmDepMetaNode::gemm_k_pack)
        .def_ro("gemm_mmac_k", &MlsGemmDepMetaNode::gemm_mmac_k)
        .def_ro("plain_warp_m", &MlsGemmDepMetaNode::plain_warp_m)
        .def_ro("plain_warp_n", &MlsGemmDepMetaNode::plain_warp_n)
        .def_ro("plain_warp_k", &MlsGemmDepMetaNode::plain_warp_k)
        .def_ro("plain_min_n", &MlsGemmDepMetaNode::plain_min_n)
        .def_ro("gemm_trans_a", &MlsGemmDepMetaNode::gemm_trans_a)
        .def_ro("gemm_trans_b", &MlsGemmDepMetaNode::gemm_trans_b)
        .def_ro("a_from_mls", &MlsGemmDepMetaNode::a_from_mls)
        .def_ro("b_from_mls", &MlsGemmDepMetaNode::b_from_mls)
        .def_ro("a_lds_descriptor", &MlsGemmDepMetaNode::a_lds_descriptor)
        .def_ro("b_lds_descriptor", &MlsGemmDepMetaNode::b_lds_descriptor)
        .def_ro("gemm_policy", &MlsGemmDepMetaNode::gemm_policy)
        .def_ro("min_m_per_warp", &MlsGemmDepMetaNode::min_m_per_warp)
        .def_ro("min_n_per_warp", &MlsGemmDepMetaNode::min_n_per_warp);
  }
};

class MlsGemmDepMeta : public ObjectRef {
public:
  explicit MlsGemmDepMeta(ObjectPtr<MlsGemmDepMetaNode> ptr)
      : ObjectRef(std::move(ptr)) {}
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(MlsGemmDepMeta, ObjectRef,
                                                MlsGemmDepMetaNode);
};

class GemmNode;

MlsGemmDepMeta BuildMlsGemmDepMeta(const GemmWithInput &gwi,
                                   const PropagationTirCollector *collector,
                                   Target target);

bool ComputeSharedDstMlsTrans(const Buffer &dst,
                              const PropagationTirCollector *collector,
                              Target target, bool *out_trans);

Optional<MlsGemmDepMeta>
GetMlsGemmDepFromAnnotations(const Map<String, ObjectRef> &annotations);

Optional<bool>
GetMlsTransFromAnnotations(const Map<String, ObjectRef> &annotations);

Map<String, ObjectRef>
AnnotateGemmHcuMlsFlags(const Map<String, ObjectRef> &annotations,
                        const GemmNode *gemm,
                        const PropagationTirCollector *collector);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_MLS_GEMM_DEP_H_
