// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

/*!
 * \file copy_scale.cc
 * \brief CopyScale: LDS scale -> HCU scale_buffer (ds_scale_copy).
 */

#include "copy_scale.h"

#include "hcu/op/builtin.h"
#include "hcu/op/gemm_partition.h"
#include "hcu/target_utils.h"
#include "hcu/utils/layout_functor.h"
#include "hcu/utils/scale_gemm_dep.h"
#include "hcu/utils/scale_lds_layout.h"
#include "layout/layout.h"
#include "op/gemm.h"
#include "op/utils.h"

#include <algorithm>
#include <sstream>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

int GetIntAnnOrDefault(const Map<String, ObjectRef> &annotations,
                       const char *key, int default_val) {
  if (auto val = annotations.Get(key)) {
    if (const auto *imm = val->as<IntImmNode>()) {
      return static_cast<int>(imm->value);
    }
    LOG(FATAL) << "Annotation `" << key << "` expects IntImm, got "
               << val->GetTypeKey();
  }
  return default_val;
}

PrimExpr GetRowBaseFromAnnotations(const Map<String, ObjectRef> &annotations) {
  if (auto val = annotations.Get(attr::kScaleRowBase)) {
    if (const auto *vnode = val->as<VarNode>()) {
      return GetRef<Var>(vnode);
    }
    if (const auto *imm = val->as<IntImmNode>()) {
      return IntImm(imm->dtype, imm->value);
    }
    LOG(FATAL) << "Annotation `" << attr::kScaleRowBase
               << "` expects Var or IntImm, got " << val->GetTypeKey();
  }
  return IntImm(DataType::Int(32), 0);
}

size_t ScaleFormatPhysicalRank(ScaleLdsFormat format) {
  if (format == ScaleLdsFormat::kIdentity) {
    return 2;
  }
  if (format == ScaleLdsFormat::kK2MN2Interleave) {
    return 5;
  }
  return 3;
}

PrimExpr FlattenLayoutOffset(const Layout &layout,
                             const Array<PrimExpr> &inputs) {
  Array<PrimExpr> physical = layout->Forward(inputs);
  Array<PrimExpr> shape = layout->OutputShape();
  ICHECK_EQ(physical.size(), shape.size());
  PrimExpr offset = make_zero(DataType::Int(32));
  PrimExpr stride = make_const(DataType::Int(32), 1);
  for (int i = static_cast<int>(physical.size()) - 1; i >= 0; --i) {
    offset = offset + Cast(DataType::Int(32), physical[i]) * stride;
    stride = stride * Cast(DataType::Int(32), shape[i]);
  }
  return offset;
}

void ValidateScaleStageBroadcastLayout(const Layout &layout,
                                       size_t leading_stage_dims,
                                       arith::Analyzer *analyzer) {
  if (leading_stage_dims == 0) {
    return;
  }
  const size_t rank = layout->InputDim();
  ICHECK_LT(leading_stage_dims, rank);
  Array<PrimExpr> sx, s0, zx, z0;
  for (size_t i = 0; i < rank; ++i) {
    PrimExpr value =
        Var(i < leading_stage_dims ? "scale_stage_" + std::to_string(i)
                                   : "scale_plane_" + std::to_string(i),
            DataType::Int(32));
    PrimExpr zero = make_zero(DataType::Int(32));
    sx.push_back(value);
    s0.push_back(i < leading_stage_dims ? value : zero);
    zx.push_back(i < leading_stage_dims ? zero : value);
    z0.push_back(zero);
  }
  PrimExpr interaction =
      FlattenLayoutOffset(layout, sx) - FlattenLayoutOffset(layout, s0) -
      FlattenLayoutOffset(layout, zx) + FlattenLayoutOffset(layout, z0);
  interaction = analyzer->Simplify(interaction);
  ICHECK(analyzer->CanProveEqual(interaction, make_zero(interaction.dtype())))
      << "copy_scale stage dimensions must be broadcast-only in annotated "
         "layout; stage/plane coordinates may not be mixed, got "
      << interaction << " from layout " << layout->DebugOutput();
}

} // namespace

CopyScale::CopyScale(Array<PrimExpr> args, Map<String, ObjectRef> annotations) {
  ICHECK(args.size() >= 3)
      << "copy_scale expects at least 3 args: src_region, dst_region, op_ctrl";
  BufferRegion src_region = NormalizeToBufferRegion(args[0]);
  BufferRegion dst_region = NormalizeToBufferRegion(args[1]);
  auto src_ranges = src_region->region;
  auto dst_ranges = dst_region->region;

  ICHECK(src_ranges.size() >= 2) << "copy_scale src region must be at least 2D "
                                    "(optional leading stage dims)";
  ICHECK_EQ(dst_ranges.size(), 2u)
      << "copy_scale dst (scale_buffer) region must be exactly 2D, got rank="
      << dst_ranges.size();

  Buffer src_buf = src_region->buffer;
  Buffer dst_buf = dst_region->buffer;
  ICHECK(src_buf.scope() == "shared" || src_buf.scope() == "shared.dyn")
      << "copy_scale src must be shared memory, got scope=" << src_buf.scope();
  ICHECK(dst_buf.scope() == "shared.scale")
      << "copy_scale dst must be shared.scale, got scope=" << dst_buf.scope();
  ICHECK_EQ(dst_buf->shape.size(), 2u)
      << "copy_scale dst scale_buffer must be exactly 2D, got rank="
      << dst_buf->shape.size();

  ObjectPtr<CopyScaleNode> node = tvm::ffi::make_object<CopyScaleNode>();
  node->src = src_buf;
  node->dst = dst_buf;
  node->src_ranges = src_ranges;
  node->dst_ranges = dst_ranges;
  node->op_ctrl_ = args[2].as<IntImm>().value()->value;
  ICHECK(node->op_ctrl_ >= 0 && node->op_ctrl_ <= 2)
      << "copy_scale op_ctrl must be 0/1/2, got " << node->op_ctrl_;
  ICHECK(args.size() == 3 || args.size() == 10)
      << "copy_scale expects 3 args for a plain Buffer or 10 args for a "
         "ScaleView";
  if (args.size() == 10) {
    node->has_scale_view_ = true;
    node->scale_format_ = args[3].as<IntImm>().value()->value;
    node->parent_k_ = args[4];
    node->parent_mn_ = args[5];
    node->origin_k_ = args[6];
    node->origin_mn_ = args[7];
    node->tile_k_ = args[8];
    node->tile_mn_ = args[9];
  }

  node->use_hardware_wave_id_ =
      GetIntAnnOrDefault(annotations, attr::kScaleHardwareWaveId, 0) != 0;
  node->granularity_mn_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGranularityMN, 1);
  node->granularity_k_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGranularityK, 1);
  node->scale_k_major_ = GetIntAnnOrDefault(annotations, attr::kScaleKMajor, 0);
  node->role_ = GetIntAnnOrDefault(annotations, attr::kScaleRole, 0);
  node->gemm_threads_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGemmThreads, 0);
  node->copy_threads_ = GetIntAnnOrDefault(annotations, attr::kScaleThreads, 0);
  node->row_order_ = GetIntAnnOrDefault(annotations, attr::kScaleRowOrder, 0);
  if (auto layout = annotations.Get("tl.hcu.scale_row_layout")) {
    node->row_layout_type_ = Downcast<StringImm>(layout.value())->value;
  }
  node->lds_from_async_copy_ =
      GetIntAnnOrDefault(annotations, attr::kScaleLdsFromAsync, 0);
  node->gemm_m_ = GetIntAnnOrDefault(annotations, attr::kScaleGemmM, 0);
  node->gemm_n_ = GetIntAnnOrDefault(annotations, attr::kScaleGemmN, 0);
  node->gemm_k_ = GetIntAnnOrDefault(annotations, attr::kScaleGemmK, 0);
  node->gemm_policy_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGemmPolicy, 0);
  node->gemm_k_pack_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGemmKPack, 1);
  node->gemm_elem_bits_ =
      GetIntAnnOrDefault(annotations, attr::kScaleGemmElemBits, 4);
  node->a_from_mls_ = GetIntAnnOrDefault(annotations, attr::kScaleAFromMls, 0);
  node->b_from_mls_ = GetIntAnnOrDefault(annotations, attr::kScaleBFromMls, 0);
  node->a_mls_trans_ =
      GetIntAnnOrDefault(annotations, attr::kScaleAMlsTrans, 1);
  node->b_mls_trans_ =
      GetIntAnnOrDefault(annotations, attr::kScaleBMlsTrans, 1);
  node->min_m_per_warp_ =
      GetIntAnnOrDefault(annotations, attr::kScaleMinMPerWarp, 0);
  node->min_n_per_warp_ =
      GetIntAnnOrDefault(annotations, attr::kScaleMinNPerWarp, 0);
  node->row_base_ = GetRowBaseFromAnnotations(annotations);

  AccessRegion src_access{BufferRegion(node->src, node->src_ranges),
                          kAccessRead};
  AccessRegion dst_access{BufferRegion(node->dst, node->dst_ranges),
                          kAccessWrite};
  node->SetAccessRegions({src_access, dst_access});
  data_ = std::move(node);
}

TileOperator CopyScaleNode::Clone() const {
  auto op = tvm::ffi::make_object<CopyScaleNode>(*this);
  return CopyScale(op);
}

LayoutMap CopyScaleNode::InferLayout(const LayoutInferArgs &T,
                                     InferLevel level) const {
  // Like GEMM, copy_scale is the defining consumer for its source LDS layout.
  // Select exactly once in the first strict inference; normal T.copy then
  // propagates from this anchor during the common/free BFS stages.
  if (!IsSharedBuffer(src) || completed_ || level != InferLevel::kStrict) {
    return {};
  }
  completed_ = true;
  LayoutMap result;
  // Explicit T.annotate_layout entries seed layout_map before strict inference
  // and always take precedence over automatic selection.
  if (T.layout_map.count(src)) {
    if (lds_from_async_copy_) {
      Layout linear = MakeLinearLayout(src->shape);
      ICHECK(StructuralEqual()(T.layout_map[src], linear))
          << "copy_scale source LDS `" << src->name
          << "` is written by async_copy and therefore requires a linear "
             "layout; an explicit non-linear T.annotate_layout is not "
             "supported";
    }
    const auto format = static_cast<ScaleLdsFormat>(scale_format_);
    const size_t plane_rank =
        has_scale_view_ ? ScaleFormatPhysicalRank(format) : 2;
    ICHECK_GE(src->shape.size(), plane_rank);
    ValidateScaleStageBroadcastLayout(
        T.layout_map[src], src->shape.size() - plane_rank, T.analyzer);
    return result;
  }
  Optional<Layout> automatic = lds_from_async_copy_
                                   ? Optional<Layout>()
                                   : hcu::SelectAutoScaleLdsLayout(this, T);
  result.Set(src, automatic.defined() ? automatic.value()
                                      : MakeLinearLayout(src->shape));
  return result;
}

Stmt CopyScaleNode::Lower(const LowerArgs &T, arith::Analyzer *analyzer) const {
  if (!TargetIsHCU(T.target)) {
    LOG(FATAL) << "copy_scale is only supported on HCU target";
  }

  ICHECK_EQ(dst->shape.size(), 2u)
      << "copy_scale dst scale_buffer must be exactly 2D";
  const int64_t *shape_mn_c = nullptr;
  const int64_t *shape_k_c = nullptr;
  if (scale_k_major_) {
    shape_mn_c = as_const_int(dst->shape[0]);
    shape_k_c = as_const_int(dst->shape[1]);
  } else {
    shape_k_c = as_const_int(dst->shape[0]);
    shape_mn_c = as_const_int(dst->shape[1]);
  }
  ICHECK(shape_mn_c && shape_k_c)
      << "copy_scale requires static dst shape dims";
  const int scale_shape_mn = static_cast<int>(*shape_mn_c);
  const int scale_shape_k = static_cast<int>(*shape_k_c);

  const auto scale_format = static_cast<ScaleLdsFormat>(scale_format_);
  ICHECK(gemm_elem_bits_ == 4 || gemm_elem_bits_ == 8)
      << "copy_scale requires consumer GEMM operand bits 4 or 8, got "
      << gemm_elem_bits_;
  const int kMmacK = gemm_elem_bits_ == 8 ? 32 : 64;
  if (op_ctrl_ != 0) {
    if (scale_k_major_) {
      ICHECK(!has_scale_view_)
          << "K-major copy_scale op_ctrl=1/2 requires a plain Identity LDS "
             "buffer, not a physically interleaved ScaleView";
      ICHECK_EQ(static_cast<int>(scale_format),
                static_cast<int>(ScaleLdsFormat::kIdentity));
      ICHECK_EQ(row_order_, static_cast<int>(ScaleBufferRowOrder::kKInner))
          << "K-major copy_scale op_ctrl=1/2 requires KInner scale-buffer "
             "row order";
      ICHECK(!(kMmacK == 64 && granularity_k_ >= 64))
          << "K-major copy_scale op_ctrl=1/2 cannot be used when one logical "
             "scale must be duplicated across MMAC scale rows";
      ICHECK_EQ(scale_shape_k % (1 << op_ctrl_), 0)
          << "K-major copy_scale op_ctrl=" << op_ctrl_
          << " requires ScaleShapeK divisible by " << (1 << op_ctrl_)
          << ", got " << scale_shape_k;
    } else {
      ICHECK(has_scale_view_)
          << "MN-major copy_scale op_ctrl=1/2 requires an explicit physically "
             "interleaved ScaleView";
    }
    if (kMmacK == 64) {
      ICHECK_EQ(granularity_k_, 32)
          << "copy_scale mmac_k=64 op_ctrl=1/2 requires granularity_k==32, got "
          << granularity_k_;
    }
    ICHECK(granularity_k_ % 32 == 0);
    if (op_ctrl_ == 1 && kMmacK == 64) {
      ICHECK_EQ(scale_shape_k % 2, 0)
          << "copy_scale mmac_k=64 op_ctrl=1 requires even ScaleShapeK";
    } else if (kMmacK == 64) {
      ICHECK(scale_shape_k % 4 == 0 || scale_shape_k == 2)
          << "copy_scale mmac_k=64 op_ctrl=2 requires scaleShapeK %4==0 (K4) "
             "or "
             "==2 (K2MN2); ==1 is mmac_k=32-only, got "
          << scale_shape_k;
    } else {
      ICHECK(scale_shape_k % 4 == 0 || scale_shape_k == 2 || scale_shape_k == 1)
          << "copy_scale mmac_k=32 op_ctrl=2 requires scaleShapeK %4==0 / ==2 "
             "/ "
             "==1; half-superblock illegal, got "
          << scale_shape_k;
    }
  } else {
    ICHECK_EQ(granularity_k_ % 32, 0)
        << "copy_scale granularity_k must be divisible by 32, got "
        << granularity_k_;
  }

  int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
  int warp_size = TargetHcuGetWarpSize(T.target);
  ICHECK(block_size % warp_size == 0)
      << "copy_scale requires thread_bounds.extent divisible by warp_size="
      << warp_size;
  const int num_warps = block_size / warp_size;

  ICHECK(gemm_m_ > 0 && gemm_n_ > 0 && gemm_k_ > 0)
      << "copy_scale missing gemm M/N/K annotations from AnnotateScaleGemmDep";
  auto policy = GemmWarpPolicy(gemm_policy_);
  hcu::ScaleWarpSeg seg = hcu::ComputeScaleWarpSeg(
      *policy.get(), gemm_m_, gemm_n_, gemm_k_, gemm_k_pack_, gemm_elem_bits_,
      gemm_threads_ > 0 ? gemm_threads_ : block_size, T.target,
      a_from_mls_ != 0, b_from_mls_ != 0, a_mls_trans_ != 0, b_mls_trans_ != 0,
      min_m_per_warp_, min_n_per_warp_);
  ICHECK_EQ(seg.k_warp, 1)
      << "gemm_blockscaled / copy_scale requires k_warp==1, got " << seg.k_warp;
  const int mn_warps = (role_ == 0) ? seg.m_seg : seg.n_seg;
  ICHECK_GE(mn_warps, 1);

  PrimExpr warp_id;
  if (use_hardware_wave_id_) {
    const auto *thread_min = as_const_int(T.thread_bounds->min);
    ICHECK(thread_min && *thread_min % warp_size == 0)
        << "scale copy with hardware wave ID requires a wave-aligned scope";
    // Reuse WDRA's hardware wave ID for scalar copy address calculations.
    warp_id = Call(DataType::Int(32), tl::get_wave_id(), {}) -
              IntImm(DataType::Int(32), *thread_min / warp_size);
  } else {
    warp_id = FloorDiv(T.thread_index - T.thread_bounds->min, warp_size);
  }

  // The remapped buffer may already be flattened by LowerTileOp.  Addressing
  // metadata always comes from the logical buffer / ScaleView descriptor.
  Buffer src_phys = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;

  size_t sr = src_ranges.size();
  ICHECK_EQ(src->shape.size(), sr)
      << "copy_scale physical src buffer rank must match its access region";

  const size_t plane_rank =
      has_scale_view_ ? ScaleFormatPhysicalRank(scale_format) : 2;
  ICHECK_GE(sr, plane_rank);
  size_t leading_stage_dims = sr - plane_rank;
  for (size_t i = 0; i < leading_stage_dims; ++i) {
    const int64_t *extent = as_const_int(src_ranges[i]->extent);
    ICHECK(extent && *extent == 1)
        << "copy_scale leading stage dimensions must be single indices";
  }

  PrimExpr origin_mn;
  PrimExpr origin_k;
  PrimExpr src_elem_offset;
  const int64_t *parent_mn_c = nullptr;
  const int64_t *parent_k_c = nullptr;

  if (has_scale_view_) {
    // ScaleView keeps logical [K, MN] metadata independent of the true
    // physical Buffer rank/shape. The StorageLayout functor maps the physical
    // coordinates selected by the format policy to a byte offset.
    ICHECK_EQ(scale_k_major_, 0)
        << "ScaleView formats require MN-major scale; K-major copy_scale uses "
           "a plain Identity LDS buffer";
    parent_k_c = as_const_int(parent_k_);
    parent_mn_c = as_const_int(parent_mn_);
    const int64_t *tile_k_c = as_const_int(tile_k_);
    const int64_t *tile_mn_c = as_const_int(tile_mn_);
    ICHECK(parent_k_c && parent_mn_c && tile_k_c && tile_mn_c)
        << "ScaleView Parent/Tile shapes must be static";
    ICHECK_EQ(*tile_k_c, scale_shape_k);
    ICHECK_EQ(*tile_mn_c, scale_shape_mn);
    if (scale_format == ScaleLdsFormat::kIdentity) {
      ICHECK_EQ(op_ctrl_, 0)
          << "identity ScaleView requires copy_scale op_ctrl=0";
      ICHECK(StructuralEqual()(src->shape[sr - 2], parent_k_) &&
             StructuralEqual()(src->shape[sr - 1], parent_mn_))
          << "Identity ScaleView physical Buffer must be [ParentK, ParentMN]";
    } else if (scale_format == ScaleLdsFormat::kK2Interleave) {
      ICHECK_EQ(op_ctrl_, 1) << "K2 ScaleView requires copy_scale op_ctrl=1";
      ICHECK_EQ(scale_shape_k % 2, 0)
          << "K2 ScaleView requires tile ScaleShapeK divisible by 2";
      ICHECK_EQ(*parent_k_c % 2, 0);
    } else if (scale_format == ScaleLdsFormat::kK4Interleave) {
      ICHECK_EQ(op_ctrl_, 2) << "K4 ScaleView requires copy_scale op_ctrl=2";
      ICHECK_EQ(scale_shape_k % 4, 0)
          << "K4 ScaleView requires tile ScaleShapeK divisible by 4";
      ICHECK_EQ(*parent_k_c % 4, 0);
    } else if (scale_format == ScaleLdsFormat::kK2MN2Interleave) {
      ICHECK_EQ(op_ctrl_, 2) << "K2MN2 ScaleView requires copy_scale op_ctrl=2";
      ICHECK_EQ(scale_shape_k % 2, 0)
          << "K2MN2 ScaleView requires even tile ScaleShapeK";
      ICHECK_EQ(*parent_k_c % 2, 0);
      ICHECK_EQ(*parent_mn_c % 32, 0);
    } else if (scale_format == ScaleLdsFormat::kMN2Interleave) {
      ICHECK_EQ(op_ctrl_, 1);
      ICHECK_EQ(*parent_mn_c % 2, 0);
    } else {
      ICHECK(scale_format == ScaleLdsFormat::kMN4Interleave)
          << "unknown ScaleView format id " << scale_format_;
      ICHECK_EQ(op_ctrl_, 2);
      ICHECK_EQ(*parent_mn_c % 4, 0);
    }
    origin_k = origin_k_;
    origin_mn = origin_mn_;
    Array<PrimExpr> src_idx;
    DataType idx_dtype = src->DefaultIndexType();
    for (size_t i = 0; i < sr; ++i) {
      src_idx.push_back(i < leading_stage_dims
                            ? Cast(idx_dtype, src_ranges[i]->min)
                            : make_const(idx_dtype, 0));
    }
    Array<PrimExpr> src_offs = src.OffsetOf(src_idx);
    ICHECK_EQ(src_offs.size(), 1u);
    src_elem_offset = src_offs[0];
  } else {
    ICHECK(sr >= 2) << "copy_scale src region must be at least 2D";
    const int64_t *ext_a = as_const_int(src_ranges[sr - 2]->extent);
    const int64_t *ext_b = as_const_int(src_ranges[sr - 1]->extent);
    ICHECK(ext_a && ext_b)
        << "copy_scale requires static src region last-2 extents";
    if (scale_k_major_) {
      ICHECK_EQ(static_cast<int>(*ext_a), scale_shape_mn);
      ICHECK_EQ(static_cast<int>(*ext_b), scale_shape_k);
    } else {
      ICHECK_EQ(static_cast<int>(*ext_a), scale_shape_k);
      ICHECK_EQ(static_cast<int>(*ext_b), scale_shape_mn);
    }
    Array<PrimExpr> src_idx;
    DataType idx_dtype = src->DefaultIndexType();
    for (size_t j = 0; j < sr; ++j) {
      src_idx.push_back(j + 2 < sr ? Cast(idx_dtype, src_ranges[j]->min)
                                   : make_const(idx_dtype, 0));
    }
    Array<PrimExpr> src_offs = src.OffsetOf(src_idx);
    ICHECK_EQ(src_offs.size(), 1u);
    src_elem_offset = src_offs[0];
    const PrimExpr origin_dim0 = src_ranges[sr - 2]->min;
    const PrimExpr origin_dim1 = src_ranges[sr - 1]->min;
    origin_mn = scale_k_major_ ? origin_dim0 : origin_dim1;
    origin_k = scale_k_major_ ? origin_dim1 : origin_dim0;
    const PrimExpr parent_dim0 = src->shape[sr - 2];
    const PrimExpr parent_dim1 = src->shape[sr - 1];
    parent_mn_c = as_const_int(scale_k_major_ ? parent_dim0 : parent_dim1);
    parent_k_c = as_const_int(scale_k_major_ ? parent_dim1 : parent_dim0);
  }

  ICHECK(parent_mn_c && parent_k_c)
      << "copy_scale requires static parent last-2 shape";
  const int parent_scale_mn = static_cast<int>(*parent_mn_c);
  const int parent_scale_k = static_cast<int>(*parent_k_c);
  ICHECK_LE(scale_shape_mn, parent_scale_mn);
  ICHECK_LE(scale_shape_k, parent_scale_k);
  if (scale_k_major_ && op_ctrl_ != 0) {
    const int width = 1 << op_ctrl_;
    PrimExpr misalignment =
        FloorMod(origin_k, make_const(origin_k.dtype(), width));
    PrimExpr zero = make_zero(misalignment.dtype());
    if (analyzer->CanProve(misalignment != zero)) {
      LOG(FATAL) << "K-major copy_scale op_ctrl=" << op_ctrl_
                 << " requires origin_k aligned to " << width << ", got "
                 << origin_k;
    }
    if (!analyzer->CanProveEqual(misalignment, zero)) {
      LOG(WARNING) << "Cannot prove K-major copy_scale op_ctrl=" << op_ctrl_
                   << " origin_k=" << origin_k << " is aligned to " << width
                   << "; continuing because the kernel author is responsible "
                      "for satisfying the ds_scale_copy LDS address alignment "
                      "contract";
    }
  }

  ICHECK(T.layout_map.count(src))
      << "copy_scale requires the resolved layout for LDS buffer `" << src->name
      << "`; LayoutInference should provide either annotate layout or linear";
  Layout resolved_layout = T.layout_map[src];
  ICHECK(StructuralEqual()(resolved_layout->InputShape(), src->shape))
      << "copy_scale resolved layout input shape must match the true physical "
         "LDS Buffer shape; layout="
      << resolved_layout->DebugOutput() << ", buffer shape=" << src->shape;
  if (leading_stage_dims != 0) {
    Array<PrimExpr> layout_inputs;
    DataType idx_dtype = src->DefaultIndexType();
    for (size_t i = 0; i < sr; ++i) {
      layout_inputs.push_back(i < leading_stage_dims
                                  ? Cast(idx_dtype, src_ranges[i]->min)
                                  : make_const(idx_dtype, 0));
    }
    Array<PrimExpr> physical = resolved_layout->Forward(layout_inputs);
    Array<PrimExpr> physical_shape = resolved_layout->OutputShape();
    ICHECK_EQ(physical.size(), physical_shape.size());
    src_elem_offset = make_zero(idx_dtype);
    PrimExpr stride = make_const(idx_dtype, 1);
    for (int i = static_cast<int>(physical.size()) - 1; i >= 0; --i) {
      src_elem_offset = src_elem_offset + Cast(idx_dtype, physical[i]) * stride;
      stride = stride * Cast(idx_dtype, physical_shape[i]);
    }
    src_elem_offset = analyzer->Simplify(src_elem_offset);
  }
  PrimExpr src_plane_extent = make_const(src_elem_offset.dtype(), 1);
  for (size_t i = leading_stage_dims; i < sr; ++i) {
    src_plane_extent =
        src_plane_extent * Cast(src_plane_extent.dtype(), src->shape[i]);
  }
  auto src_ptr = src_phys.access_ptr(1, DataType::Handle(), 1, src_elem_offset,
                                     src_plane_extent);
  hcu::GeneratedLayoutFunctor generated_layout = hcu::MakeLayoutOffsetFunctor(
      resolved_layout, src->dtype, analyzer, "TLGeneratedScaleLdsLayout_",
      leading_stage_dims);

  std::stringstream ss;
  ICHECK(!row_layout_type_.empty())
      << "copy_scale missing allocated ScaleRowLayout descriptor";
  ss << "tl::hcu::ds_scale_copy<" << op_ctrl_ << ", " << scale_format_ << ", "
     << parent_scale_mn << ", " << parent_scale_k << ", " << scale_shape_mn
     << ", " << scale_shape_k << ", " << granularity_mn_ << ", "
     << granularity_k_ << ", " << scale_k_major_ << ", " << mn_warps << ", "
     << num_warps << ", " << generated_layout.name << ", " << kMmacK << ", "
     << row_order_ << ", " << row_layout_type_ << ">";

  Array<PrimExpr> call_args;
  call_args.push_back(StringImm(ss.str()));
  call_args.push_back(src_ptr);
  call_args.push_back(row_base_);
  call_args.push_back(Cast(DataType::Int(32), warp_id));
  call_args.push_back(Cast(DataType::Int(32), origin_mn));
  call_args.push_back(Cast(DataType::Int(32), origin_k));

  Stmt copy_call =
      Evaluate(Call(DataType::Handle(), builtin::call_extern(), call_args));
  Array<PrimExpr> register_args{
      StringImm("__tl_hcu_register_scale_layout_functor"),
      StringImm(generated_layout.name), StringImm(generated_layout.source)};
  Stmt register_functor =
      Evaluate(Call(DataType::Handle(), builtin::call_extern(), register_args));
  return SeqStmt({register_functor, copy_call});
}

TIR_REGISTER_TL_TILE_OP(CopyScale, copy_scale)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() { CopyScaleNode::RegisterReflection(); }

} // namespace tl
} // namespace tvm
