/*!
 * \file ds_read_format.cc
 * \brief DsReadFormat: read MLS-formatted shared memory into register.
 */

#include "ds_read_format.h"
#include "gemm_partition.h"
#include "hcu/op/builtin.h"
#include "hcu/target_utils.h"
#include "layout/utils.h"
#include "mls.h"
#include "op/gemm.h"
#include "op/utils.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>

#include <algorithm>
#include <map>
#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// mls_ds_traits: (mls_tile_mn, mls_tile_k, trans, alt) -> (read_tile_mn,
// read_tile_k).
using MlsReadKey = std::tuple<int, int, bool, int>;
using MlsReadMap = std::map<MlsReadKey, std::pair<int, int>>;

// b16: from mls_ds_traits.hpp (gfx938/gfx946).
static const MlsReadMap kMlsToReadTileB16 = {
    {{32, 16, false, 1}, {32, 16}}, {{32, 16, false, 2}, {32, 16}},
    {{64, 16, false, 1}, {32, 16}}, {{64, 16, false, 2}, {32, 16}},
    {{32, 32, false, 1}, {32, 16}}, {{32, 32, false, 2}, {32, 16}},
    {{16, 32, true, 1}, {16, 32}},  {{16, 32, true, 2}, {16, 32}},
    {{32, 32, true, 1}, {16, 32}},  {{32, 32, true, 2}, {16, 32}},
    {{16, 64, true, 1}, {16, 32}},  {{16, 64, true, 2}, {16, 32}},
};

// B8 logical read tiles. Alt4 combines two native reads into a single
// 64x32 MMAC fragment.
static const MlsReadMap kMlsToReadTileB8 = {
    {{64, 16, false, 1}, {32, 32}},  {{64, 16, false, 2}, {32, 32}},
    {{64, 16, false, 4}, {64, 32}},  {{128, 16, false, 1}, {32, 32}},
    {{128, 16, false, 2}, {32, 32}}, {{128, 16, false, 4}, {64, 32}},
    {{64, 32, false, 1}, {32, 32}},  {{64, 32, false, 2}, {32, 32}},
    {{64, 32, false, 4}, {64, 32}},  {{16, 64, true, 1}, {16, 64}},
    {{16, 128, true, 1}, {16, 64}},  {{16, 128, true, 2}, {32, 32}},
    {{32, 64, true, 1}, {16, 64}},   {{32, 64, true, 2}, {32, 32}},
    {{32, 64, true, 4}, {64, 32}},
};

// b4 format path: source and destination are both packed b4.
static const MlsReadMap kMlsToReadTileB4 = {
    {{128, 16, false, 1}, {32, 64}},
    {{256, 16, false, 1}, {32, 64}},
    {{16, 128, true, 1}, {32, 64}},
    {{16, 256, true, 1}, {16, 128}},
};

static const MlsReadMap kMlsToReadTileB32 = {
    {{16, 16, false, 1}, {16, 16}},
    {{16, 16, true, 1}, {16, 16}},
};

void GetReadTileFromMlsTile(bool trans, int mls_tile_mn, int mls_tile_k,
                            int alt, int element_bits, bool packed_b4_as_b16,
                            int &read_tile_mn, int &read_tile_k) {
  int channels_per_element = 1;
  if (packed_b4_as_b16) {
    ICHECK(trans && alt == 1 && element_bits == 4 && mls_tile_k % 4 == 0);
    channels_per_element = 4;
    element_bits = 16;
  }
  MlsReadKey key(mls_tile_mn, mls_tile_k / channels_per_element, trans, alt);
  const MlsReadMap *m = element_bits == 16   ? &kMlsToReadTileB16
                        : element_bits == 8  ? &kMlsToReadTileB8
                        : element_bits == 4  ? &kMlsToReadTileB4
                        : element_bits == 32 ? &kMlsToReadTileB32
                                             : nullptr;
  ICHECK(m != nullptr) << "GetReadTileFromMlsTile: unsupported element "
                          "bitwidth="
                       << element_bits;
  auto it = m->find(key);
  if (it != m->end()) {
    read_tile_mn = it->second.first;
    read_tile_k = it->second.second * channels_per_element;
  } else {
    LOG(FATAL) << "GetReadTileFromMlsTile: no entry for (mls_mn=" << mls_tile_mn
               << ", mls_k=" << mls_tile_k << ", trans=" << trans
               << ", alt=" << alt << ", element_bits=" << element_bits
               << "). Add to kMlsToReadTileB16/B8/B4/B32.";
  }
}

std::string DsReadFormatDTypeString(DataType dtype) {
  if (dtype.is_bfloat16()) {
    return "bfloat16_t";
  }
  if (dtype.is_float16()) {
    return "half_t";
  }
  if (dtype.is_float8_e4m3fn() || dtype.is_float8_e4m3()) {
    return "tl::fp8_t";
  }
  if (dtype.is_float8_e5m2() || dtype.is_float8_e5m2fnuz()) {
    return "tl::bf8_t";
  }
  if (dtype.is_float4()) {
    return "tl::pk_fp4_t";
  }
  if (dtype.is_tfloat32()) {
    return "int";
  }
  if (dtype.is_float() && dtype.bits() == 32) {
    return "float";
  }
  if (dtype == DataType::Int(8)) {
    return "int8_t";
  }
  if (dtype.is_uint() && dtype.bits() == 8) {
    return "uint8_t";
  }
  LOG(FATAL) << "ds_read_format unsupported dtype: " << dtype;
  return "";
}

void ComputeDsReadFormatWarpPartition(bool trans, int block_mn, int block_k,
                                      int block_size, Target target,
                                      int read_tile_mn, int read_tile_k,
                                      int &warp_mn, int &warp_k) {
  int num_warps = block_size / TargetHcuGetWarpSize(target);
  ICHECK(num_warps >= 1);
  ICHECK(block_mn % read_tile_mn == 0 && block_k % read_tile_k == 0);
  int max_wm = std::min(block_mn / read_tile_mn, num_warps);
  int max_wk = std::min(block_k / read_tile_k, num_warps);
  warp_k = num_warps / max_wm;
  warp_k = warp_k > max_wk ? max_wk : warp_k;
  warp_mn = num_warps / warp_k;
}

struct DsReadMlsPhysicalInfo {
  int warp_mn;
  int warp_k;
  int tile_mn;
  int tile_k;
  int element_bits;
};

DsReadMlsPhysicalInfo InferDsReadMlsPhysicalInfo(
    const Buffer &src, bool trans, int block_size, Target target,
    const Optional<MlsLdsDescriptor> &descriptor, int alt) {
  auto [lds_mn, lds_k] = MlsBlockDims(src, trans);
  DsReadMlsPhysicalInfo info{0, 0, 0, 0, src->dtype.bits()};
  if (descriptor.defined()) {
    const auto &desc = descriptor.value();
    ICHECK_EQ(desc->trans, trans)
        << "ds_read_format LDS descriptor trans conflicts with reader";
    ICHECK_EQ(desc->alt, alt)
        << "ds_read_format LDS descriptor alt conflicts with reader";
    ICHECK_EQ(desc->physical_bits, src->dtype.bits())
        << "ds_read_format LDS descriptor bitwidth conflicts with buffer";
    ICHECK_GT(desc->tile_mn, 0);
    ICHECK_GT(desc->tile_k, 0);
    ICHECK_EQ(lds_mn % desc->tile_mn, 0);
    ICHECK_EQ(lds_k % desc->tile_k, 0);
    info.tile_mn = desc->tile_mn;
    info.tile_k = desc->tile_k;
    info.element_bits = desc->physical_bits;
    return info;
  }
  const bool fp4 = src->dtype.is_float4();
  const int requested_lds_bits = src->dtype.bits();
  ComputeMlsWarpPartition(
      trans, static_cast<int>(lds_mn), static_cast<int>(lds_k), block_size,
      target, fp4 ? 4 : src->dtype.bits(), info.warp_mn, info.warp_k,
      info.tile_mn, info.tile_k, requested_lds_bits);
  info.element_bits = src->dtype.bits();
  return info;
}

LayoutMap InferLayoutWithGemmDep(const DsReadFormatNode *self,
                                 const MlsGemmDepMetaNode *meta,
                                 const LayoutInferArgs &T) {
  LayoutMap result;
  GemmWarpPolicy policy(meta->gemm_policy);
  int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
  int element_bits = self->dst->dtype.bits();
  const bool a_mls_trans = !meta->gemm_trans_a;
  const bool b_mls_trans = meta->gemm_trans_b;
  hcu::HcuMnPerWarp floors;
  if (meta->plain_warp_m > 0) {
    policy->m_warp = meta->plain_warp_m;
    policy->n_warp = meta->plain_warp_n;
    policy->k_warp = meta->plain_warp_k;
    floors.n_per_warp = meta->plain_min_n;
  } else {
    floors = hcu::ComputeWarpPartitionHCU(
        *policy.get(), meta->gemm_m, meta->gemm_n, meta->gemm_k,
        meta->gemm_k_pack, element_bits, block_size, T.target, meta->a_from_mls,
        meta->b_from_mls, a_mls_trans, b_mls_trans, meta->min_m_per_warp,
        meta->min_n_per_warp, meta->gemm_mmac_k, meta->a_lds_descriptor,
        meta->b_lds_descriptor);
  }
  int warp_m = policy->m_warp;
  int warp_n = policy->n_warp;
  int warp_k = policy->k_warp;
  // ds_read_format has a fixed native fragment layout.  GEMM k_pack only
  // controls how that fragment is consumed by one or more MMAC instructions;
  // layout inference below must describe the producer rather than adapt it to
  // the consumer.
  constexpr int ds_layout_k_pack = 1;
  Fragment fragment;
  if (meta->feeds_slot == 0) {
    if (self->alt_ == 2) {
      fragment = MakeGemmFragmentAHCUInterleave2(
          meta->gemm_m, meta->gemm_k, warp_m, warp_n, warp_k, element_bits,
          ds_layout_k_pack, meta->gemm_trans_a);
    } else {
      ICHECK_EQ(self->alt_, 1) << "unsupported GEMM A ds_read Alt";
      fragment = makeGemmFragmentAHCU(meta->gemm_m, meta->gemm_n, meta->gemm_k,
                                      warp_m, warp_n, warp_k, element_bits,
                                      ds_layout_k_pack, meta->gemm_trans_a);
    }
  } else if (self->alt_ == 2 || self->alt_ == 4) {
    fragment = MakeGemmFragmentBHCUInterleaved(
        meta->gemm_m, meta->gemm_n, meta->gemm_k, warp_m, warp_n, warp_k,
        element_bits, ds_layout_k_pack, meta->gemm_trans_b, floors.n_per_warp,
        self->alt_);
  } else {
    ICHECK_EQ(self->alt_, 1)
        << "unsupported GEMM B ds_read_format Alt=" << self->alt_;
    fragment = makeGemmFragmentBHCU(
        meta->gemm_m, meta->gemm_n, meta->gemm_k, warp_m, warp_n, warp_k,
        element_bits, ds_layout_k_pack, meta->gemm_trans_b, floors.n_per_warp);
  }
  auto layout = fragment->BindThreadRange(T.thread_bounds);
  if (T.layout_map.count(self->dst)) {
    if (!StructuralEqual()(layout, T.layout_map[self->dst])) {
      std::ostringstream oss;
      oss << "DsReadFormat layout conflict: inferred layout differs from "
             "existing layout for buffer "
          << self->dst;
      throw LayoutConflictException(oss.str());
    }
  } else {
    result.Set(self->dst, layout);
  }
  return result;
}

} // namespace

DsReadFormat::DsReadFormat(Array<PrimExpr> args,
                           Map<String, ObjectRef> annotations) {
  ICHECK(args.size() >= 2)
      << "ds_read_format expects at least 2 args: src_region, dst_region";
  BufferRegion src_region = NormalizeToBufferRegion(args[0]);
  BufferRegion dst_region = NormalizeToBufferRegion(args[1]);
  auto src_ranges = src_region->region;
  auto dst_ranges = dst_region->region;

  ICHECK(src_ranges.size() >= 2) << "ds_read_format src region must be 2D";
  ICHECK(dst_ranges.size() >= 2) << "ds_read_format dst region must be 2D";

  Buffer src_buf = src_region->buffer;
  Buffer dst_buf = dst_region->buffer;
  ICHECK(src_buf.scope() == "shared" || src_buf.scope() == "shared.dyn")
      << "ds_read_format src must be shared memory, got scope="
      << src_buf.scope();
  ICHECK(dst_buf.scope() == "local.fragment")
      << "ds_read_format dst must be register (local.fragment), got scope="
      << dst_buf.scope();

  ObjectPtr<DsReadFormatNode> node = tvm::ffi::make_object<DsReadFormatNode>();
  node->src = src_buf;
  node->dst = dst_buf;
  node->src_ranges = src_ranges;
  node->dst_ranges = dst_ranges;
  AccessRegion src_access{BufferRegion(node->src, node->src_ranges),
                          kAccessRead};
  AccessRegion dst_access{BufferRegion(node->dst, node->dst_ranges),
                          kAccessWrite};
  node->SetAccessRegions({src_access, dst_access});
  if (args.size() >= 3) {
    const auto *alt = args[2].as<IntImmNode>();
    ICHECK(alt) << "ds_read_format alt must be IntImm";
    node->alt_ = static_cast<int>(alt->value);
  }
  ICHECK(node->alt_ == 1 || node->alt_ == 2 || node->alt_ == 4)
      << "ds_read_format alt must be 1, 2, or 4, got " << node->alt_;
  node->gemm_dep_ = GetMlsGemmDepFromAnnotations(annotations);
  node->lds_descriptor_ = GetMlsLdsDescriptorFromAnnotations(annotations);
  if (auto trans = GetMlsTransFromAnnotations(annotations)) {
    node->has_mls_trans_ = true;
    node->mls_trans_ = trans.value();
    ICHECK(!node->gemm_dep_.defined() ||
           node->gemm_dep_.value()->trans == node->mls_trans_)
        << "ds_read_format producer trans contract conflicts with GEMM "
           "consumer";
  }
  if (auto value = annotations.Get(attr::kHcuLinearDsRead)) {
    const auto *imm = value.value().as<IntImmNode>();
    ICHECK(imm) << attr::kHcuLinearDsRead << " must be IntImm";
    node->hcu_linear_ds_read_ = imm->value != 0;
  }
  if (auto value = annotations.Get(attr::kHcuLayoutDsRead)) {
    const auto *imm = value.value().as<IntImmNode>();
    ICHECK(imm) << attr::kHcuLayoutDsRead << " must be IntImm";
    node->hcu_layout_ds_read_ = imm->value != 0;
  }
  if (auto value = annotations.Get("tl.hcu.tls_packed_b4_as_b16")) {
    const auto *imm = value.value().as<IntImmNode>();
    ICHECK(imm) << "tl.hcu.tls_packed_b4_as_b16 must be IntImm";
    node->tls_packed_b4_as_b16_ = imm->value != 0;
  }
  data_ = std::move(node);
}

TileOperator DsReadFormatNode::Clone() const {
  auto op = tvm::ffi::make_object<DsReadFormatNode>(*this);
  return DsReadFormat(op);
}

LayoutMap DsReadFormatNode::InferLayout(const LayoutInferArgs &T,
                                        InferLevel level) const {
  if (completed_)
    return {};

  if (!hcu_linear_ds_read_ && alt_ != 1) {
    const int bits = src->dtype.bits();
    ICHECK(alt_ != 4 || bits == 8)
        << "Alt4 ds_read_format requires an 8-bit LDS format";
    const bool trans = gemm_dep_.defined()
                           ? gemm_dep_.value()->trans
                           : (has_mls_trans_ ? mls_trans_ : true);
    ICHECK(TargetSupportsHcuMlsDsReadInterleave(T.target, bits, trans, alt_))
        << "Target does not support the requested "
        << (trans ? "transposed" : "non-transposed") << " B" << bits << " Alt"
        << alt_ << " DS read";
    ICHECK(alt_ != 4 || trans ||
           TargetSupportsHcuNonTransposedMlsB8Alt4(T.target))
        << "Non-transposed B8 Alt4 cannot read the default MLS LDS packing";
  }

  LayoutMap result;
  if (gemm_dep_.defined()) {
    result = InferLayoutWithGemmDep(this, gemm_dep_.get(), T);
  } else {
    ICHECK_NE(alt_, 4) << "Alt4 ds_read_format requires a GEMM B consumer";
    const bool trans = has_mls_trans_ ? mls_trans_ : true;
    int64_t block_mn = *as_const_int(dst->shape[0]);
    int64_t block_k = *as_const_int(dst->shape[1]);
    int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
    DsReadMlsPhysicalInfo info = InferDsReadMlsPhysicalInfo(
        src, trans, block_size, T.target, lds_descriptor_, alt_);
    const int alt = alt_;
    int read_tile_mn, read_tile_k;
    GetReadTileFromMlsTile(trans, info.tile_mn, info.tile_k, alt,
                           info.element_bits, tls_packed_b4_as_b16_,
                           read_tile_mn, read_tile_k);
    int warp_mn, warp_k;
    ComputeDsReadFormatWarpPartition(
        trans, static_cast<int>(block_mn), static_cast<int>(block_k),
        block_size, T.target, read_tile_mn, read_tile_k, warp_mn, warp_k);
    int num_warp_mn_no_recompute =
        std::min(warp_mn, static_cast<int>(block_mn / read_tile_mn));
    if (num_warp_mn_no_recompute < 1)
      num_warp_mn_no_recompute = 1;
    auto fragment = makeDsReadFormatFragmentHCU(
        static_cast<int>(block_mn), static_cast<int>(block_k), warp_mn, warp_k,
        dst->dtype.bits(), num_warp_mn_no_recompute, trans);
    auto layout = fragment->BindThreadRange(T.thread_bounds);
    if (T.layout_map.count(dst)) {
      if (!StructuralEqual()(layout, T.layout_map[dst])) {
        std::ostringstream oss;
        oss << "DsReadFormat layout conflict: inferred layout differs from "
               "existing layout for buffer "
            << dst;
        throw LayoutConflictException(oss.str());
      }
    } else {
      result.Set(dst, layout);
    }
  }
  this->completed_ = true;
  return result;
}

Stmt DsReadFormatNode::Lower(const LowerArgs &T,
                             arith::Analyzer *analyzer) const {
  (void)analyzer;
  if (!TargetIsHCU(T.target)) {
    LOG(FATAL) << "ds_read_format is only supported on HCU target";
  }

  int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
  int warp_id_offset = MlsScopedWarpIdOffset(T.thread_bounds, T.target);
  bool ds_trans = has_mls_trans_ ? mls_trans_ : true;
  if (gemm_dep_.defined()) {
    ds_trans = gemm_dep_.get()->trans;
  }

  size_t sr = this->src_ranges.size();
  ICHECK(sr >= 2) << "ds_read_format src region must be at least 2D";
  ICHECK_EQ(src->shape.size(), sr)
      << "ds_read_format src buffer rank must match src region rank, got "
         "shape.size()="
      << src->shape.size() << " vs region rank=" << sr;

  // Full LDS last-2 shape matches the matrix_load write and LdsDesc. The read
  // extent and logical origin come from the source region last-2 dims.
  auto [lds_mn, lds_k] = MlsBlockDims(src, ds_trans);
  const PrimExpr origin_dim0 = this->src_ranges[sr - 2]->min;
  const PrimExpr origin_dim1 = this->src_ranges[sr - 1]->min;
  const PrimExpr extent_dim0 = this->src_ranges[sr - 2]->extent;
  const PrimExpr extent_dim1 = this->src_ranges[sr - 1]->extent;
  PrimExpr origin_mn = ds_trans ? origin_dim0 : origin_dim1;
  PrimExpr origin_k = ds_trans ? origin_dim1 : origin_dim0;
  PrimExpr read_mn_expr = ds_trans ? extent_dim0 : extent_dim1;
  PrimExpr read_k_expr = ds_trans ? extent_dim1 : extent_dim0;

  const int64_t *read_mn_c = as_const_int(read_mn_expr);
  const int64_t *read_k_c = as_const_int(read_k_expr);
  ICHECK(read_mn_c && read_k_c)
      << "ds_read_format requires static last-2 read extents, got "
      << read_mn_expr << ", " << read_k_expr;
  int64_t read_mn = *read_mn_c;
  int64_t read_k = *read_k_c;

  // Fragment / gemm tile must match the read extent.
  int64_t frag_mn =
      ds_trans ? *as_const_int(dst->shape[0]) : *as_const_int(dst->shape[1]);
  int64_t frag_k =
      ds_trans ? *as_const_int(dst->shape[1]) : *as_const_int(dst->shape[0]);
  ICHECK_EQ(frag_mn, read_mn)
      << "ds_read_format dst fragment MN must match src read extent MN, got "
      << frag_mn << " vs " << read_mn;
  ICHECK_EQ(frag_k, read_k)
      << "ds_read_format dst fragment K must match src read extent K, got "
      << frag_k << " vs " << read_k;

  ICHECK(read_mn > 0 && read_k > 0);
  ICHECK_LE(read_mn, lds_mn);
  ICHECK_LE(read_k, lds_k);

  if (hcu_linear_ds_read_) {
    ICHECK(gemm_dep_.defined()) << "linear ds_read requires a GEMM consumer";
    ICHECK(alt_ == 1 ||
           (alt_ == 2 && hcu_layout_ds_read_ && src->dtype.is_bfloat16()))
        << "ordinary LDS Alt2 requires layout-aware BF16 reads";
    const auto *meta = gemm_dep_.get();
    const bool feeds_a = meta->feeds_slot == 0;
    ICHECK(feeds_a || meta->feeds_slot == 1);
    ICHECK(!ds_trans && (feeds_a ? meta->gemm_trans_a : !meta->gemm_trans_b))
        << "linear ds_read only supports GEMM AN or BT access";
    const bool b8 =
        src->dtype.is_float8_e4m3fn() || src->dtype.is_float8_e5m2();
    ICHECK(src->dtype.is_float16() || src->dtype.is_bfloat16() ||
           (hcu_layout_ds_read_ && b8))
        << "fp8 AN/BT ds_read requires the layout-aware path";
    const int read_tile_k = b8 ? 32 : 16;
    const int elements_per_lane = b8 ? 16 : 8;
    const int lanes_per_row = 32 / elements_per_lane;
    ICHECK_EQ(read_k % read_tile_k, 0);
    ICHECK_EQ(read_mn % 32, 0);

    GemmWarpPolicy policy(meta->gemm_policy);
    if (meta->plain_warp_m > 0) {
      policy->m_warp = meta->plain_warp_m;
      policy->n_warp = meta->plain_warp_n;
      policy->k_warp = meta->plain_warp_k;
    } else {
      hcu::ComputeWarpPartitionHCU(
          *policy.get(), meta->gemm_m, meta->gemm_n, meta->gemm_k,
          meta->gemm_k_pack, dst->dtype.bits(), block_size, T.target,
          meta->a_from_mls, meta->b_from_mls, !meta->gemm_trans_a,
          meta->gemm_trans_b, meta->min_m_per_warp, meta->min_n_per_warp,
          meta->gemm_mmac_k, meta->a_lds_descriptor, meta->b_lds_descriptor);
    }
    int warp_mn = feeds_a ? policy->m_warp : policy->n_warp;
    int warp_k = policy->k_warp;

    Buffer src_buf = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
    Buffer dst_buf = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;
    size_t sr = src_ranges.size();
    size_t dr = dst_ranges.size();
    ICHECK_GE(sr, 2U);
    ICHECK_GE(dr, 2U);
    Array<PrimExpr> src_slice_indices;
    for (size_t i = 0; i < sr; ++i)
      src_slice_indices.push_back(src_ranges[i]->min);
    PrimExpr src_slice_offset = src_buf.OffsetOf(src_slice_indices)[0];
    PrimExpr dst_leading_offset = IntImm(DataType::Int(32), 0);
    if (dr > 2) {
      Array<PrimExpr> indices;
      for (size_t i = 0; i + 2 < dr; ++i)
        indices.push_back(dst_ranges[i]->min);
      indices.push_back(make_zero(dst_buf->DefaultIndexType()));
      indices.push_back(make_zero(dst_buf->DefaultIndexType()));
      dst_leading_offset = dst_buf.OffsetOf(indices)[0];
    }

    if (hcu_layout_ds_read_) {
      ICHECK(T.layout_map.count(src))
          << "layout-aware AN/BT ds_read source layout was not inferred";
      Layout layout = T.layout_map.at(src);
      ICHECK_EQ(layout->InputDim(), sr)
          << "layout-aware AN/BT ds_read layout rank must match input rank";
      ICHECK_GE(layout->OutputDim(), 2U);

      int warp_size = TargetHcuGetWarpSize(T.target);
      int total_warp = block_size / warp_size;
      ICHECK_GT(policy->m_warp, 0);
      ICHECK_GT(policy->n_warp, 0);
      ICHECK_GT(warp_k, 0);
      ICHECK_EQ(total_warp, policy->m_warp * policy->n_warp * warp_k);
      ICHECK_EQ(read_k % warp_k, 0);
      const int per_warp_k = read_k / warp_k;
      ICHECK_EQ(per_warp_k % read_tile_k, 0)
          << "matrix ds_read requires a complete K atom per warp";
      int warp_mn_no_recompute =
          feeds_a ? warp_mn : std::min(warp_mn, static_cast<int>(read_mn / 32));
      ICHECK_GT(warp_mn_no_recompute, 0);
      ICHECK(warp_k == 1 || warp_mn_no_recompute == warp_mn)
          << "matrix ds_read does not support WarpK with MN recompute";
      ICHECK_EQ(read_mn % warp_mn_no_recompute, 0);
      int per_warp_mn = read_mn / warp_mn_no_recompute;
      ICHECK_EQ(per_warp_mn % 32, 0);

      PrimExpr scoped_thread = analyzer->Simplify(
          T.thread_index - Cast(T.thread_index.dtype(), T.thread_bounds->min));
      PrimExpr lane =
          FloorMod(scoped_thread, make_const(scoped_thread.dtype(), warp_size));
      PrimExpr warp_id =
          FloorDiv(scoped_thread, make_const(scoped_thread.dtype(), warp_size));
      PrimExpr warp_mn_idx;
      if (feeds_a) {
        warp_mn_idx = FloorMod(warp_id, make_const(warp_id.dtype(), warp_mn));
      } else {
        warp_mn_idx = FloorMod(
            FloorDiv(warp_id, make_const(warp_id.dtype(), policy->m_warp)),
            make_const(warp_id.dtype(), policy->n_warp));
      }
      if (warp_mn_no_recompute != warp_mn) {
        warp_mn_idx = FloorMod(
            warp_mn_idx, make_const(warp_mn_idx.dtype(), warp_mn_no_recompute));
      }

      // GEMM orders warps M, N, K from the innermost dimension outward.
      PrimExpr warp_k_idx =
          FloorDiv(warp_id, make_const(warp_id.dtype(),
                                       policy->m_warp * policy->n_warp));
      Array<Stmt> reads;
      for (int mn_panel = 0; mn_panel < per_warp_mn / 32; ++mn_panel) {
        for (int k_tile = 0; k_tile < per_warp_k / read_tile_k; ++k_tile) {
          PrimExpr panel = analyzer->Simplify(
              warp_mn_idx * make_const(warp_mn_idx.dtype(), per_warp_mn / 32) +
              make_const(warp_mn_idx.dtype(), mn_panel));
          PrimExpr logical_k = analyzer->Simplify(
              origin_dim0 +
              warp_k_idx * make_const(warp_id.dtype(), per_warp_k) +
              make_const(lane.dtype(), k_tile * read_tile_k) +
              FloorDiv(lane, make_const(lane.dtype(), lanes_per_row)));
          PrimExpr logical_n = analyzer->Simplify(
              origin_dim1 + panel * make_const(panel.dtype(), 32) +
              FloorMod(lane, make_const(lane.dtype(), lanes_per_row)) *
                  make_const(lane.dtype(), elements_per_lane));
          Array<PrimExpr> logical;
          for (size_t i = 0; i + 2 < sr; ++i) {
            logical.push_back(src_ranges[i]->min);
          }
          logical.push_back(logical_k);
          logical.push_back(logical_n);
          Array<PrimExpr> physical = layout->Forward(logical);
          // The instruction fetches one contiguous 16-byte segment per lane.
          // Prove every element, not just the endpoints: an interior bit
          // permutation can preserve both endpoints while corrupting the read.
          for (int element = 1; element < elements_per_lane; ++element) {
            Array<PrimExpr> logical_element = logical;
            logical_element.Set(logical_element.size() - 1,
                                logical_n +
                                    make_const(logical_n.dtype(), element));
            Array<PrimExpr> physical_element = layout->Forward(logical_element);
            ICHECK_EQ(physical.size(), physical_element.size());
            for (size_t i = 0; i + 1 < physical.size(); ++i) {
              ICHECK(analyzer->CanProveEqual(physical[i], physical_element[i]))
                  << "layout-aware AN/BT ds_read of buffer " << src->name
                  << " requires each 16-byte segment to remain in one physical "
                     "row";
            }
            ICHECK(analyzer->CanProveEqual(physical.back() + element,
                                           physical_element.back()))
                << "layout-aware AN/BT ds_read of buffer " << src->name
                << " requires each 16-byte segment to remain contiguous";
          }
          ICHECK(analyzer->CanProveEqual(
              floormod(src_buf.OffsetOf(physical)[0], elements_per_lane), 0))
              << "layout-aware AN/BT ds_read of buffer " << src->name
              << " requires a 16-byte aligned source segment";
          PrimExpr local_offset = analyzer->Simplify(
              dst_leading_offset +
              make_const(dst_leading_offset.dtype(),
                         (k_tile * per_warp_mn / 16 + mn_panel * 2) *
                             (read_tile_k / 4)));
          Map<String, ObjectRef> read_annotations;
          if (alt_ != 1) {
            read_annotations.Set(attr::kHcuDsReadAlt, Integer(alt_));
          }
          reads.push_back(Evaluate(
              Call(DataType::Handle(), tl::ds_read_vector(),
                   {dst_buf->data, local_offset, BufferLoad(src_buf, physical)},
                   read_annotations)));
        }
      }
      ICHECK(!reads.empty());
      return reads.size() == 1 ? reads[0] : SeqStmt(reads);
    }

    ICHECK_EQ(warp_k, 1) << "unmapped linear AN/BT ds_read requires WarpK == 1";
    ICHECK(!feeds_a)
        << "GEMM AN linear ds_read requires a compiler-derived or explicit "
           "LDS layout";
    // Unmapped pointer arithmetic in the external template is legal only
    // for a final row-major layout. Selection precedes LayoutInference.
    if (T.layout_map.count(src)) {
      Layout source_layout = T.layout_map.at(src);
      Layout linear_layout = MakeLinearLayout(src->shape);
      arith::Analyzer layout_analyzer;
      Array<PrimExpr> input_vars = source_layout->GetForwardVars();
      ICHECK_EQ(input_vars.size(), src->shape.size());
      for (size_t axis = 0; axis < input_vars.size(); ++axis) {
        layout_analyzer.Bind(Downcast<Var>(input_vars[axis]),
                             Range(make_zero(input_vars[axis].dtype()),
                                   source_layout->InputShape()[axis]));
      }
      ICHECK(layout_analyzer.CanProveEqual(
          source_layout->GetLinearizedForwardIndex(),
          linear_layout->GetLinearizedForwardIndex()))
          << "Unmapped linear ds_read of buffer " << src->name
          << " requires a final row-major source layout; use a compatible "
             "N8 layout and layout-aware ds_read_vector for swizzled LDS";
    }
    std::string dtype_str = DsReadFormatDTypeString(src->dtype);
    int total_warp = block_size / TargetHcuGetWarpSize(T.target);
    std::stringstream ss;
    ss << "tl::mls::ds_read_format_tensor_b_linear<tl::sequence<" << read_mn
       << ", " << read_k << ">, " << total_warp << ", " << warp_mn << ", "
       << dtype_str << ", " << src_buf->shape[sr - 1] << ">";
    auto src_ptr =
        src_buf.access_ptr(1, DataType::Handle(), 1, src_slice_offset);
    auto dst_ptr =
        dst_buf.access_ptr(2, DataType::Handle(), 1, dst_leading_offset);
    return Evaluate(Call(DataType::Handle(), builtin::call_extern(),
                         {StringImm(ss.str()), src_ptr, dst_ptr,
                          IntImm(DataType::Int(32), warp_id_offset)}));
  }

  int tile_mn = 0;
  int tile_k = 0;
  int w_mn = 0;
  int w_k = 0;
  int min_n_per_warp = 0;
  // Mls tile / LdsDesc must follow the *full* LDS write shape.
  DsReadMlsPhysicalInfo info = InferDsReadMlsPhysicalInfo(
      src, ds_trans, block_size, T.target, lds_descriptor_, alt_);
  tile_mn = info.tile_mn;
  tile_k = info.tile_k;
  const int lds_physical_bits = info.element_bits;
  const int reg_bits = dst->dtype.bits();
  if (src->dtype.is_float4()) {
    ICHECK(dst->dtype.is_float4())
        << "ds_read_format FP4 source requires packed/unpacked FP4 fragment, "
           "got dst dtype="
        << dst->dtype;
    ICHECK(!(src->dtype.is_float4_e2m1_unpacked() &&
             dst->dtype.is_float4_e2m1fn()))
        << "ds_read_format does not support unpacked-b8 LDS to packed-b4 "
           "fragment compression";
  }

  const int64_t *origin_mn_c = as_const_int(origin_mn);
  const int64_t *origin_k_c = as_const_int(origin_k);
  ICHECK(origin_mn_c && origin_k_c)
      << "ds_read_format requires static last-2 logical origins, got "
      << origin_mn << ", " << origin_k;
  int read_tile_mn = tile_mn, read_tile_k = tile_k;
  if (!gemm_dep_.defined()) {
    GetReadTileFromMlsTile(ds_trans, tile_mn, tile_k, alt_, lds_physical_bits,
                           tls_packed_b4_as_b16_, read_tile_mn, read_tile_k);
  }
  const int slice_mn_align = tls_packed_b4_as_b16_ ? read_tile_mn : tile_mn;
  ICHECK_EQ(*origin_mn_c % slice_mn_align, 0)
      << "ds_read_format slice origin_mn=" << *origin_mn_c
      << " must be divisible by " << slice_mn_align;
  ICHECK_EQ(*origin_k_c % tile_k, 0)
      << "ds_read_format slice origin_k=" << *origin_k_c
      << " must be divisible by mls_tile_k=" << tile_k;
  ICHECK_EQ(read_mn % slice_mn_align, 0)
      << "ds_read_format slice extent_mn=" << read_mn
      << " must be divisible by " << slice_mn_align;
  ICHECK_EQ(read_k % tile_k, 0)
      << "ds_read_format slice extent_k=" << read_k
      << " must be divisible by mls_tile_k=" << tile_k;
  ICHECK_LE(*origin_mn_c + read_mn, lds_mn);
  ICHECK_LE(*origin_k_c + read_k, lds_k);

  if (gemm_dep_.defined()) {
    if (alt_ == 4) {
      ICHECK(lds_physical_bits == 8 &&
             kMlsToReadTileB8.count({tile_mn, tile_k, ds_trans, alt_}))
          << "Unsupported Alt4 DS read for LDS atom " << tile_mn << "x"
          << tile_k << ", trans=" << ds_trans
          << ", LDS bits=" << lds_physical_bits;
    }
    const auto *meta = gemm_dep_.get();
    GemmWarpPolicy policy(meta->gemm_policy);
    const bool a_mls_trans = !meta->gemm_trans_a;
    const bool b_mls_trans = meta->gemm_trans_b;
    auto floors = hcu::ComputeWarpPartitionHCU(
        *policy.get(), meta->gemm_m, meta->gemm_n, meta->gemm_k,
        meta->gemm_k_pack, reg_bits, block_size, T.target, meta->a_from_mls,
        meta->b_from_mls, a_mls_trans, b_mls_trans, meta->min_m_per_warp,
        meta->min_n_per_warp, meta->gemm_mmac_k, meta->a_lds_descriptor,
        meta->b_lds_descriptor);
    min_n_per_warp = floors.n_per_warp;
    int warp_m = policy->m_warp;
    int warp_n = policy->n_warp;
    int warp_k_part = policy->k_warp;
    w_mn = meta->feeds_slot == 0 ? warp_m : warp_n;
    w_k = warp_k_part;
  } else {
    ComputeDsReadFormatWarpPartition(
        ds_trans, static_cast<int>(read_mn), static_cast<int>(read_k),
        block_size, T.target, read_tile_mn, read_tile_k, w_mn, w_k);
  }

  const bool packed_b4_as_b16 = tls_packed_b4_as_b16_;
  if (packed_b4_as_b16) {
    ICHECK_EQ(alt_, 1) << "tls_packed_b4_as_b16 requires alt=1";
    ICHECK(src->dtype.is_float4_e2m1fn() && dst->dtype.is_float4_e2m1fn())
        << "tls_packed_b4_as_b16 requires packed float4_e2m1fn src and dst, "
           "got src="
        << src->dtype << " dst=" << dst->dtype;
    ICHECK(lds_k % 4 == 0 && read_k % 4 == 0 && tile_k % 4 == 0 &&
           *origin_k_c % 4 == 0)
        << "tls_packed_b4_as_b16 requires K dimensions divisible by 4";
  }
  const int emit_lds_k = packed_b4_as_b16 ? (lds_k / 4) : lds_k;
  const int emit_read_k = packed_b4_as_b16 ? (read_k / 4) : read_k;
  const int emit_tile_k = packed_b4_as_b16 ? (tile_k / 4) : tile_k;
  const int emit_lds_bits = packed_b4_as_b16 ? 16 : lds_physical_bits;
  const int emit_reg_bits = packed_b4_as_b16 ? 16 : reg_bits;

  std::string dtype_str =
      packed_b4_as_b16 ? "half_t" : DsReadFormatDTypeString(src->dtype);
  std::string target_dtype_str =
      packed_b4_as_b16
          ? "half_t"
          : (dst->dtype.is_float4_e2m1_unpacked()
                 ? "uint8_t"
                 : DsReadFormatDTypeString(dst->dtype));

  std::stringstream ss;
  if (gemm_dep_.defined()) {
    const auto *dep = gemm_dep_.get();
    if (dep->feeds_slot == 0) {
      ss << "tl::mls::ds_read_format_tensor_a<tl::sequence<" << lds_mn << ", "
         << emit_lds_k << ">, tl::sequence<" << read_mn << ", " << emit_read_k
         << ">, tl::sequence<" << tile_mn << ", " << emit_tile_k << ">, "
         << w_mn << ", " << w_k << ", " << dtype_str << ", " << alt_ << ", "
         << (ds_trans ? "true" : "false")
         << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
         << target_dtype_str << ", " << emit_lds_bits << ", " << emit_reg_bits
         << ">";
    } else {
      int total_warp = block_size / TargetHcuGetWarpSize(T.target);
      ss << "tl::mls::ds_read_format_tensor_b<tl::sequence<" << lds_mn << ", "
         << emit_lds_k << ">, tl::sequence<" << read_mn << ", " << emit_read_k
         << ">, tl::sequence<" << tile_mn << ", " << emit_tile_k << ">, "
         << total_warp << ", " << w_mn << ", " << w_k << ", " << dtype_str
         << ", " << alt_ << ", " << (ds_trans ? "true" : "false")
         << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
         << target_dtype_str << ", " << emit_lds_bits << ", " << emit_reg_bits;
      if (alt_ != 1) {
        ss << ", " << min_n_per_warp;
      }
      ss << ">";
    }
  } else {
    ss << "tl::mls::ds_read_format_tensor_common<tl::sequence<" << lds_mn
       << ", " << emit_lds_k << ">, tl::sequence<" << read_mn << ", "
       << emit_read_k << ">, tl::sequence<" << tile_mn << ", " << emit_tile_k
       << ">, " << w_mn << ", " << w_k << ", " << dtype_str << ", " << alt_
       << ", " << (ds_trans ? "true" : "false")
       << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
       << target_dtype_str << ", " << emit_lds_bits << ", " << emit_reg_bits
       << ">";
  }

  Buffer src_buf = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  Buffer dst_buf = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;

  // Leading dims only; last-2 are handled via logical origin and full LdsDesc.
  PrimExpr src_leading_elem_offset = IntImm(DataType::Int(32), 0);
  if (sr > 2) {
    ICHECK_EQ(src_buf->shape.size(), sr)
        << "ds_read_format src buffer rank must match src region rank, got "
           "shape.size()="
        << src_buf->shape.size() << " vs region rank=" << sr;
    if (!packed_b4_as_b16) {
      if (auto packed_offset = TryGetMlsPackedLeadingElemOffset(
              src_buf, this->src_ranges, tile_mn, tile_k, ds_trans, T.target,
              lds_physical_bits)) {
        src_leading_elem_offset = packed_offset.value();
      } else {
        Array<PrimExpr> src_idx_leading;
        DataType idx_dtype = src_buf->DefaultIndexType();
        for (size_t j = 0; j + 2 < sr; ++j) {
          src_idx_leading.push_back(this->src_ranges[j]->min);
        }
        src_idx_leading.push_back(make_const(idx_dtype, 0));
        src_idx_leading.push_back(make_const(idx_dtype, 0));
        Array<PrimExpr> src_offs = src_buf.OffsetOf(src_idx_leading);
        ICHECK_EQ(src_offs.size(), 1u)
            << "ds_read_format src OffsetOf expects a single flat offset, got "
               "size="
            << src_offs.size();
        src_leading_elem_offset = src_offs[0];
      }
    } else {
      Array<PrimExpr> src_idx_leading;
      DataType idx_dtype = src_buf->DefaultIndexType();
      for (size_t j = 0; j + 2 < sr; ++j) {
        src_idx_leading.push_back(this->src_ranges[j]->min);
      }
      src_idx_leading.push_back(make_const(idx_dtype, 0));
      src_idx_leading.push_back(make_const(idx_dtype, 0));
      Array<PrimExpr> src_offs = src_buf.OffsetOf(src_idx_leading);
      ICHECK_EQ(src_offs.size(), 1u)
          << "ds_read_format src OffsetOf expects a single flat offset, got "
             "size="
          << src_offs.size();
      src_leading_elem_offset = src_offs[0];
    }
  }

  size_t dr = this->dst_ranges.size();
  ICHECK(dr >= 2) << "ds_read_format dst region must be at least 2D";
  PrimExpr dst_leading_elem_offset = IntImm(DataType::Int(32), 0);
  if (dr > 2) {
    ICHECK_EQ(dst_buf->shape.size(), dr)
        << "ds_read_format dst buffer rank must match dst region rank, got "
           "shape.size()="
        << dst_buf->shape.size() << " vs region rank=" << dr;
    Array<PrimExpr> dst_idx_leading;
    DataType dst_idx_dtype = dst_buf->DefaultIndexType();
    for (size_t j = 0; j + 2 < dr; ++j) {
      dst_idx_leading.push_back(this->dst_ranges[j]->min);
    }
    dst_idx_leading.push_back(make_const(dst_idx_dtype, 0));
    dst_idx_leading.push_back(make_const(dst_idx_dtype, 0));
    Array<PrimExpr> dst_offs = dst_buf.OffsetOf(dst_idx_leading);
    ICHECK_EQ(dst_offs.size(), 1u)
        << "ds_read_format dst OffsetOf expects a single flat offset, got size="
        << dst_offs.size();
    dst_leading_elem_offset = dst_offs[0];
  }

  auto src_ptr =
      src_buf.access_ptr(1, DataType::Handle(), 1, src_leading_elem_offset);
  auto dst_ptr =
      dst_buf.access_ptr(2, DataType::Handle(), 1, dst_leading_elem_offset);

  Array<PrimExpr> call_args;
  call_args.push_back(StringImm(ss.str()));
  call_args.push_back(src_ptr);
  call_args.push_back(dst_ptr);
  call_args.push_back(IntImm(DataType::Int(32), warp_id_offset));
  call_args.push_back(Cast(DataType::Int(32), origin_mn));
  call_args.push_back(
      Cast(DataType::Int(32),
           packed_b4_as_b16 ? floordiv(origin_k, 4) : origin_k));

  return Evaluate(Call(DataType::Handle(), builtin::call_extern(), call_args));
}

TIR_REGISTER_TL_TILE_OP(DsReadFormat, ds_read_format)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() { DsReadFormatNode::RegisterReflection(); }

} // namespace tl
} // namespace tvm
