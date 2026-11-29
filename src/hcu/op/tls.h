// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#ifndef TVM_TL_OP_TLS_H_
#define TVM_TL_OP_TLS_H_

#include "hcu/utils/mls_gemm_dep.h"
#include "op/operator.h"

namespace tvm {
namespace tl {
using namespace tirx;
using namespace ffi;

/// Select a TLS atom and producer warp partition. Atom/dtype policy belongs
/// to TLS; B16 initially reuses the major-axis-first warp-packing arithmetic.
/// Explicit LDS descriptor atoms take precedence over automatic selection.
void ComputeTlsWarpPartition(int block_mn, int block_k, int block_size,
                             Target target, DataType dtype, int &warp_mn,
                             int &warp_k, int &tile_mn, int &tile_k,
                             int requested_tile_mn = 0,
                             int requested_tile_k = 0);

class TlsImg2ColLoadNode : public TileOperatorNode {
public:
  Buffer src, dst;
  Array<Range> src_ranges, dst_ranges;
  PrimExpr ox, oy, on, coffset;
  int stride{1};
  int dilation{1};
  int padding{1};
  int filter_size{3};
  PrimExpr sample_idx;
  int sample_num{1};
  bool is_filter{false};
  bool bypass_l1{false};
  bool no_implicit_async_commit_wait_{false};
  int boundary{-1};
  Optional<MlsLdsDescriptor> lds_descriptor_;
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.TlsImg2ColLoad", TlsImg2ColLoadNode,
                                    TileOperatorNode);
  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<TlsImg2ColLoadNode>()
        .def_ro("src", &TlsImg2ColLoadNode::src)
        .def_ro("dst", &TlsImg2ColLoadNode::dst)
        .def_ro("src_ranges", &TlsImg2ColLoadNode::src_ranges)
        .def_ro("dst_ranges", &TlsImg2ColLoadNode::dst_ranges)
        .def_ro("ox", &TlsImg2ColLoadNode::ox)
        .def_ro("oy", &TlsImg2ColLoadNode::oy)
        .def_ro("on", &TlsImg2ColLoadNode::on)
        .def_ro("coffset", &TlsImg2ColLoadNode::coffset)
        .def_ro("stride", &TlsImg2ColLoadNode::stride)
        .def_ro("dilation", &TlsImg2ColLoadNode::dilation)
        .def_ro("padding", &TlsImg2ColLoadNode::padding)
        .def_ro("filter_size", &TlsImg2ColLoadNode::filter_size)
        .def_ro("sample_idx", &TlsImg2ColLoadNode::sample_idx)
        .def_ro("sample_num", &TlsImg2ColLoadNode::sample_num)
        .def_ro("is_filter", &TlsImg2ColLoadNode::is_filter)
        .def_ro("bypass_l1", &TlsImg2ColLoadNode::bypass_l1)
        .def_ro("no_implicit_async_commit_wait",
                &TlsImg2ColLoadNode::no_implicit_async_commit_wait_)
        .def_ro("boundary", &TlsImg2ColLoadNode::boundary)
        .def_ro("lds_descriptor_", &TlsImg2ColLoadNode::lds_descriptor_);
  }
  Stmt Lower(const LowerArgs &, arith::Analyzer *) const override;
  // As for MatrixLoad, the verified MLS descriptor/DS reader contract owns
  // the opaque LDS layout. The GEMM consumer infers the fragment layout.
  LayoutMap InferLayout(const LayoutInferArgs &, InferLevel) const override {
    return {};
  }
  TileOperator Clone() const override;
  bool IsAsyncGlobalToSharedCopy() const override { return true; }
};

class TlsImg2ColLoad : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(TlsImg2ColLoad, TileOperator,
                                             TlsImg2ColLoadNode);
  TVM_DLL TlsImg2ColLoad(Array<PrimExpr> args,
                         Map<String, ObjectRef> annotations = {});
  static const Op &Get();
};
} // namespace tl
} // namespace tvm
#endif
