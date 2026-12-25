/*!
 * \file tl/op/mls.h
 * \brief MLS (Matrix Load Store) operator for HCU.
 */

#ifndef TVM_TL_OP_MLS_H_
#define TVM_TL_OP_MLS_H_

#include "hcu/utils/load_warp_partition.h"
#include "hcu/utils/mls_gemm_dep.h"
#include "op/operator.h"
#include <functional>
#include <initializer_list>
#include <utility>

namespace tvm {
namespace tl {
using namespace tirx;
using namespace ffi;

class CopyNode;
class MatrixLoad;

/// Whether a Copy explicitly requests HCU MatrixLoad lowering.
bool IsMatrixLoadPreferredCopy(const CopyNode &copy);

/// Adapt a Copy to MatrixLoad while preserving its regions and annotations.
MatrixLoad MakeMatrixLoadFromCopy(const CopyNode &copy);

struct MlsLdsLayout {
  int slots_per_part{0};
  int parts{1};
  bool pack_outer{false};
};

struct MlsFormat {
  int read_alt;   // Logical fragment requested by ds_read_format.
  int writer_alt; // Packing selected on the MLS producer.
  struct {
    int rows, cols, alt; // One native DS instruction, before composition.
  } ds;
  std::pair<int, int> read_tile;
  MlsLdsLayout layout{};
};

struct MlsTileConfig {
  std::initializer_list<const char *> targets;
  int src_bits;
  int lds_bits;
  bool trans;
  int tile_mn;
  int tile_k;
  hcu::LoadWarpRepeatPolicy repeat_policy;
  bool align_consumer_mn;
  std::initializer_list<MlsFormat> formats;

  const MlsFormat *FindReadFormat(Target target, int read_alt) const;
  const MlsFormat &GetReadFormat(Target target, int read_alt) const;
  bool SupportsWriterAlt(Target target, int writer_alt) const;
  const MlsLdsLayout &GetWriterLayout(int writer_alt) const;
};

const MlsTileConfig &GetMlsTileConfig(Target target, int tile_mn, int tile_k,
                                      bool trans, int src_bits, int lds_bits);

/// Derive MLS warp division (warp_mn, warp_k) from block shape and num_warps.
/// num_warps = block_size / TargetHcuGetWarpSize(target); warp_mn * warp_k =
/// num_warps. Pack along the storage-major axis first (K if trans, MN
/// otherwise); leftover warps go to the non-major axis, and surplus warps
/// repeat on the non-major axis. An optional predicate restricts candidates
/// to tiles compatible with all readers of the destination.
const MlsFormat &ComputeMlsWarpPartition(
    bool trans, int block_mn, int block_k, int block_size, Target target,
    int elem_bits, int &warp_mn, int &warp_k, int &mls_tile_mn, int &mls_tile_k,
    int requested_lds_bits = 0, int requested_tile_mn = 0,
    int requested_tile_k = 0, int read_alt = 1,
    const std::function<bool(const MlsTileConfig &, const MlsFormat &)>
        &accept_tile = {});

/// Logical warp index base for scoped MLS: thread_bounds.min / warp_size.
int MlsScopedWarpIdOffset(const Range &thread_bounds, Target target);

/// Last-2 buffer dims as (MN, K) according to mls_trans.
std::pair<int64_t, int64_t> MlsBlockDims(const Buffer &buf, bool mls_trans);

Optional<Integer> TryGetMlsDstActualSizeBytes(const Buffer &dst,
                                              int mls_tile_mn, int mls_tile_k,
                                              bool trans, Target target,
                                              int lds_physical_bits = -1,
                                              int writer_alt = 1);

Optional<PrimExpr> TryGetMlsPackedLeadingElemOffset(
    const Buffer &buffer, const Array<Range> &ranges, int mls_tile_mn,
    int mls_tile_k, bool trans, Target target, int lds_physical_bits = -1,
    int writer_alt = 1);

class MatrixLoadNode : public TileOperatorNode {
public:
  Buffer src, dst;
  Array<Range>
      src_ranges; // from src region, last 2 dims = MN,K (order from Gemm)
  Array<Range>
      dst_ranges; // leading dims select ping-pong slice; last 2 = MN,K tile
  /// Per-axis policy: -1 analyze, 0 skip, 1 refresh (see MlsBoundaryMode).
  int mn_boundary;
  int k_boundary;
  bool bypass_l1_{false};
  // Resolved from the annotation or ThreadSync config when parsing the op.
  bool no_implicit_async_commit_wait_{true};
  /// Validated by AnnotateMlsGemmDep and stored as tl.mls_trans on the call.
  bool mls_trans_{true};
  Optional<MlsLdsDescriptor> lds_descriptor_;
  /// Source's trailing matrix axis: -1/-2; 0 retains the automatic policy.
  int mls_resource_axis_{0};

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.MatrixLoad", MatrixLoadNode,
                                    TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<MatrixLoadNode>()
        .def_ro("src", &MatrixLoadNode::src)
        .def_ro("dst", &MatrixLoadNode::dst)
        .def_ro("src_ranges", &MatrixLoadNode::src_ranges)
        .def_ro("dst_ranges", &MatrixLoadNode::dst_ranges)
        .def_ro("mn_boundary", &MatrixLoadNode::mn_boundary)
        .def_ro("k_boundary", &MatrixLoadNode::k_boundary)
        .def_ro("bypass_l1", &MatrixLoadNode::bypass_l1_)
        .def_ro("mls_resource_axis", &MatrixLoadNode::mls_resource_axis_)
        .def_ro("lds_descriptor", &MatrixLoadNode::lds_descriptor_)
        .def_ro("no_implicit_async_commit_wait",
                &MatrixLoadNode::no_implicit_async_commit_wait_);
  }

  Stmt Lower(const LowerArgs &T, arith::Analyzer *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &T,
                        InferLevel level) const override;
  TileOperator Clone() const override;
  bool IsAsyncGlobalToSharedCopy() const override { return true; }
};

class MatrixLoad : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(MatrixLoad, TileOperator,
                                             MatrixLoadNode);
  TVM_DLL
  MatrixLoad(Array<PrimExpr> args,
             Map<String, ObjectRef> annotations = Map<String, ObjectRef>());
  static const Op &Get();
};

class MatrixStoreNode : public TileOperatorNode {
public:
  Map<String, ObjectRef> annotations;
  Buffer src, dst;
  Array<Range> src_ranges;
  Array<Range> dst_ranges;
  /// Per-axis policy: -1 analyze, 0 skip, 1 refresh (see MlsBoundaryMode).
  int mn_boundary;
  int k_boundary;

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.MatrixStore", MatrixStoreNode,
                                    TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<MatrixStoreNode>()
        .def_ro("annotations", &MatrixStoreNode::annotations)
        .def_ro("src", &MatrixStoreNode::src)
        .def_ro("dst", &MatrixStoreNode::dst)
        .def_ro("src_ranges", &MatrixStoreNode::src_ranges)
        .def_ro("dst_ranges", &MatrixStoreNode::dst_ranges)
        .def_ro("mn_boundary", &MatrixStoreNode::mn_boundary)
        .def_ro("k_boundary", &MatrixStoreNode::k_boundary);
  }

  Stmt Lower(const LowerArgs &T, arith::Analyzer *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &T,
                        InferLevel level) const override;
  TileOperator Clone() const override;
};

class MatrixStore : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(MatrixStore, TileOperator,
                                             MatrixStoreNode);
  TVM_DLL
  MatrixStore(Array<PrimExpr> args,
              Map<String, ObjectRef> annotations = Map<String, ObjectRef>());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_MLS_H_
