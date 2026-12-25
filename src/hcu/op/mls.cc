/*!
 * \file tl/op/mls.cc
 * \brief MLS (Matrix Load Store) operator implementation.
 */

#include "mls.h"
#include "hcu/op/builtin.h"
#include "hcu/op/gemm_partition.h"
#include "hcu/target_utils.h"
#include "hcu/utils/async_copy_utils.h"
#include "hcu/utils/mls_boundary.h"
#include "hcu/utils/mls_gemm_dep.h"
#include "layout/layout.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "transform/common/pipeline_utils.h"
#include <algorithm>
#include <optional>
#include <string_view>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool UsesGfx946MlsCompat(const std::string &arch) {
  return arch == "gfx946" || arch == "gfx948";
}

int GetMlsResourceAxis(const Map<String, ObjectRef> &annotations) {
  auto value = annotations.Get("tl.mls_resource_axis");
  if (!value)
    return 0;
  const auto *axis = value.value().as<IntImmNode>();
  ICHECK(axis && !axis->dtype.is_bool() &&
         (axis->value == -1 || axis->value == -2))
      << "tl.mls_resource_axis must be a compile-time integer: -1 or -2";
  return static_cast<int>(axis->value);
}

} // namespace

bool IsMatrixLoadPreferredCopy(const CopyNode &copy) {
  auto preferred = copy.annotations.Get("prefer_instruction");
  if (!preferred) {
    return false;
  }
  const auto *value = preferred.value().as<StringImmNode>();
  return value != nullptr && value->value == "matrix_load";
}

MatrixLoad MakeMatrixLoadFromCopy(const CopyNode &copy) {
  auto node = tvm::ffi::make_object<MatrixLoadNode>();
  node->src = copy.src;
  node->dst = copy.dst;
  node->src_ranges = copy.src_range;
  node->dst_ranges = copy.dst_range;
  AccessRegion src_access{BufferRegion(node->src, node->src_ranges),
                          kAccessRead};
  AccessRegion dst_access{BufferRegion(node->dst, node->dst_ranges),
                          kAccessWrite};
  node->SetAccessRegions({src_access, dst_access});
  node->mn_boundary = static_cast<int>(MlsBoundaryMode::kAnalyze);
  node->k_boundary = static_cast<int>(MlsBoundaryMode::kAnalyze);
  node->no_implicit_async_commit_wait_ =
      hcu::ShouldOmitImplicitAsyncCommitWait(copy.annotations);
  node->mls_resource_axis_ = GetMlsResourceAxis(copy.annotations);
  node->lds_descriptor_ = GetMlsLdsDescriptorFromAnnotations(copy.annotations);
  if (auto mls_trans = GetMlsTransFromAnnotations(copy.annotations)) {
    node->mls_trans_ = mls_trans.value();
  }
  return MatrixLoad(std::move(node));
}

/// If expr is constant, return IntImm for compile-time optimization; otherwise
/// return expr as variable.
static PrimExpr ToInt64ConstOrVar(const PrimExpr &expr) {
  if (const int64_t *p = as_const_int(expr)) {
    return IntImm(DataType::Int(64), *p);
  }
  return expr;
}

static int64_t CeilDiv(int64_t x, int64_t y) { return (x + y - 1) / y; }

static int64_t DTypeStorageBits(DataType dtype) {
  return static_cast<int64_t>(dtype.bits()) * dtype.lanes();
}

Optional<Integer> TryGetMlsDstActualSizeBytes(const Buffer &dst,
                                              int mls_tile_mn, int mls_tile_k,
                                              bool trans, Target target,
                                              int lds_physical_bits,
                                              int writer_alt) {
  if (!TargetIsHCU(target) || dst->shape.size() < 2) {
    return std::nullopt;
  }

  const size_t nd = dst->shape.size();
  const int64_t *dim0 = as_const_int(dst->shape[nd - 2]);
  const int64_t *dim1 = as_const_int(dst->shape[nd - 1]);
  if (dim0 == nullptr || dim1 == nullptr) {
    return std::nullopt;
  }

  int64_t leading_count = 1;
  for (size_t i = 0; i + 2 < nd; ++i) {
    const int64_t *dim = as_const_int(dst->shape[i]);
    if (dim == nullptr) {
      return std::nullopt;
    }
    leading_count *= *dim;
  }

  const int64_t block_mn = trans ? *dim0 : *dim1;
  const int64_t block_k = trans ? *dim1 : *dim0;
  if (block_mn <= 0 || block_k <= 0 || mls_tile_mn <= 0 || mls_tile_k <= 0 ||
      block_mn % mls_tile_mn != 0 || block_k % mls_tile_k != 0) {
    return std::nullopt;
  }

  const int64_t tile_issue_mn = block_mn / mls_tile_mn;
  const int64_t tile_issue_k = block_k / mls_tile_k;
  const int64_t logical_elements = block_mn * block_k;
  const int64_t bits_per_elem = DTypeStorageBits(dst->dtype);
  const int64_t physical_bits_per_elem =
      lds_physical_bits > 0 ? lds_physical_bits : bits_per_elem;
  const auto &config =
      GetMlsTileConfig(target, mls_tile_mn, mls_tile_k, trans,
                       dst->dtype.is_float4() ? 4 : physical_bits_per_elem,
                       physical_bits_per_elem);
  ICHECK(config.SupportsWriterAlt(target, writer_alt))
      << "Unsupported MLS writer Alt" << writer_alt << " on "
      << GetHcuArchString(target);
  const auto &layout = config.GetWriterLayout(writer_alt);
  const int64_t slots = layout.slots_per_part;
  int64_t packed_bytes = CeilDiv(logical_elements * physical_bits_per_elem, 8);
  if (slots > 0) {
    const int64_t payload_bytes = CeilDiv(
        mls_tile_mn * mls_tile_k * physical_bits_per_elem, 8 * layout.parts);
    const int64_t inner = trans ? tile_issue_mn : tile_issue_k;
    const int64_t outer = trans ? tile_issue_k : tile_issue_mn;
    const int64_t padded_inner = CeilDiv(inner, slots) * slots;
    // Match the descriptor's stride between K (trans) or MN (non-trans)
    // issues. Only the last part of the last group can omit trailing slots.
    const bool compact = layout.pack_outer && slots % inner == 0;
    const int64_t stride = compact ? inner : padded_inner;
    const int64_t end = (outer - 1) * stride + inner;
    const int64_t groups = CeilDiv(end, slots);
    packed_bytes = (end + (layout.parts - 1) * groups * slots) * payload_bytes;
  }

  // MergeSharedMemoryAllocations uses dtype.bytes(), which rounds packed b4
  // storage up to one byte per logical element. Override both expansions for
  // 4K slot holes and contractions for genuinely packed 4-bit LDS storage.
  const int64_t default_bytes =
      logical_elements * dst->dtype.bytes() * dst->dtype.lanes();
  if (packed_bytes == default_bytes) {
    return std::nullopt;
  }
  return Integer(leading_count * packed_bytes);
}

static Integer MlsDstActualPlaneExtentElems(const Buffer &dst,
                                            Integer actual_size_bytes) {
  int64_t leading_count = 1;
  for (size_t i = 0; i + 2 < dst->shape.size(); ++i) {
    const int64_t *dim = as_const_int(dst->shape[i]);
    ICHECK(dim != nullptr)
        << "MLS actual LDS footprint requires static leading dimensions";
    leading_count *= *dim;
  }
  const int64_t bits_per_elem = DTypeStorageBits(dst->dtype);
  ICHECK_EQ((actual_size_bytes->value * 8) % (leading_count * bits_per_elem), 0)
      << "MLS actual LDS footprint must be representable in access_ptr "
         "element units";
  return Integer((actual_size_bytes->value * 8) /
                 (leading_count * bits_per_elem));
}

Optional<PrimExpr>
TryGetMlsPackedLeadingElemOffset(const Buffer &buffer,
                                 const Array<Range> &ranges, int mls_tile_mn,
                                 int mls_tile_k, bool trans, Target target,
                                 int lds_physical_bits, int writer_alt) {
  if (ranges.size() <= 2 || buffer->shape.size() != ranges.size()) {
    return std::nullopt;
  }

  auto actual_size_bytes =
      TryGetMlsDstActualSizeBytes(buffer, mls_tile_mn, mls_tile_k, trans,
                                  target, lds_physical_bits, writer_alt);
  if (!actual_size_bytes) {
    return std::nullopt;
  }

  int64_t leading_count = 1;
  for (size_t i = 0; i + 2 < buffer->shape.size(); ++i) {
    const int64_t *dim = as_const_int(buffer->shape[i]);
    if (dim == nullptr) {
      return std::nullopt;
    }
    leading_count *= *dim;
  }
  if (leading_count <= 0) {
    return std::nullopt;
  }

  const int64_t *actual_bytes = as_const_int(actual_size_bytes.value());
  if (actual_bytes == nullptr) {
    return std::nullopt;
  }
  const int64_t bits_per_elem = DTypeStorageBits(buffer->dtype);
  ICHECK_EQ((*actual_bytes * 8) % (leading_count * bits_per_elem), 0)
      << "MLS packed leading offset must be representable in logical elements";
  const int64_t packed_tile_elems =
      (*actual_bytes * 8) / (leading_count * bits_per_elem);
  if (packed_tile_elems <= 0) {
    return std::nullopt;
  }

  DataType idx_dtype = buffer->DefaultIndexType();
  PrimExpr leading_index = make_const(idx_dtype, 0);
  PrimExpr stride = make_const(idx_dtype, 1);
  for (int i = static_cast<int>(ranges.size()) - 3; i >= 0; --i) {
    PrimExpr min = ranges[i]->min;
    if (min.dtype() != idx_dtype) {
      min = cast(idx_dtype, min);
    }
    leading_index = leading_index + min * stride;
    PrimExpr dim = buffer->shape[i];
    if (dim.dtype() != idx_dtype) {
      dim = cast(idx_dtype, dim);
    }
    stride = stride * dim;
  }

  return leading_index * make_const(idx_dtype, packed_tile_elems);
}

MatrixLoad::MatrixLoad(Array<PrimExpr> args,
                       Map<String, ObjectRef> annotations) {
  ICHECK(args.size() == 4 || args.size() == 5)
      << "matrix_load expects src_region, dst_region, mn_boundary, k_boundary"
         "[, bypass_l1]";
  BufferRegion src_region = NormalizeToBufferRegion(args[0]);
  BufferRegion dst_region = NormalizeToBufferRegion(args[1]);
  auto src_ranges = src_region->region;
  auto dst_ranges = dst_region->region;

  ICHECK(dst_ranges.size() >= 2) << "matrix_load dst region must be 2D";
  ICHECK(src_ranges.size() >= 2) << "matrix_load src region must have at least "
                                    "2 dims (last 2 match dst MN,K)";

  Buffer dst_buf = dst_region->buffer;
  ICHECK(dst_buf.scope() == "shared" || dst_buf.scope() == "shared.dyn")
      << "matrix_load dst must be shared memory, got scope=" << dst_buf.scope();

  ObjectPtr<MatrixLoadNode> node = tvm::ffi::make_object<MatrixLoadNode>();
  node->src = src_region->buffer;
  node->dst = dst_buf;
  node->src_ranges = src_ranges;
  node->dst_ranges = dst_ranges;
  AccessRegion src_access{BufferRegion(node->src, node->src_ranges),
                          kAccessRead};
  AccessRegion dst_access{BufferRegion(node->dst, node->dst_ranges),
                          kAccessWrite};
  node->SetAccessRegions({src_access, dst_access});
  node->mn_boundary =
      static_cast<int>(MlsModeFromInt(args[2].as<IntImmNode>()->value));
  node->k_boundary =
      static_cast<int>(MlsModeFromInt(args[3].as<IntImmNode>()->value));
  if (args.size() == 5) {
    const auto *bypass = args[4].as<IntImmNode>();
    ICHECK(bypass && (bypass->value == 0 || bypass->value == 1))
        << "matrix_load bypass_l1 must be a compile-time bool";
    node->bypass_l1_ = bypass->value != 0;
  }
  node->no_implicit_async_commit_wait_ =
      hcu::ShouldOmitImplicitAsyncCommitWait(annotations);
  node->mls_resource_axis_ = GetMlsResourceAxis(annotations);
  node->lds_descriptor_ = GetMlsLdsDescriptorFromAnnotations(annotations);
  if (auto mls_trans = GetMlsTransFromAnnotations(annotations)) {
    node->mls_trans_ = mls_trans.value();
  }

  data_ = std::move(node);
}

MatrixStore::MatrixStore(Array<PrimExpr> args,
                         Map<String, ObjectRef> annotations) {
  ICHECK(GetMlsTransFromAnnotations(annotations).value_or(true))
      << "matrix_store only supports trans=True";
  ICHECK_EQ(args.size(), 4)
      << "matrix_store expects src_region, dst_region, mn_boundary, "
         "k_boundary";
  BufferRegion src_region = NormalizeToBufferRegion(args[0]);
  BufferRegion dst_region = NormalizeToBufferRegion(args[1]);
  auto src_ranges = src_region->region;
  auto dst_ranges = dst_region->region;

  ICHECK(src_ranges.size() >= 2)
      << "matrix_store src region must be at least 2D";
  ICHECK(dst_ranges.size() >= 2)
      << "matrix_store dst region must be at least 2D";

  Buffer src_buf = src_region->buffer;
  Buffer dst_buf = dst_region->buffer;
  ICHECK(IsFragmentBuffer(src_buf))
      << "matrix_store src must be a local.fragment MMAC result, got scope="
      << src_buf.scope();
  ICHECK(IsGlobalBuffer(dst_buf))
      << "matrix_store dst must be global memory, got scope="
      << dst_buf.scope();

  ObjectPtr<MatrixStoreNode> node = tvm::ffi::make_object<MatrixStoreNode>();
  node->annotations = annotations;
  node->src = src_buf;
  node->dst = dst_buf;
  node->src_ranges = src_ranges;
  node->dst_ranges = dst_ranges;
  AccessRegion src_access{BufferRegion(node->src, node->src_ranges),
                          kAccessRead};
  AccessRegion dst_access{BufferRegion(node->dst, node->dst_ranges),
                          kAccessWrite};
  node->SetAccessRegions({src_access, dst_access});
  node->mn_boundary =
      static_cast<int>(MlsModeFromInt(args[2].as<IntImmNode>()->value));
  node->k_boundary =
      static_cast<int>(MlsModeFromInt(args[3].as<IntImmNode>()->value));
  data_ = std::move(node);
}

TileOperator MatrixLoadNode::Clone() const {
  auto op = tvm::ffi::make_object<MatrixLoadNode>(*this);
  return MatrixLoad(op);
}

TileOperator MatrixStoreNode::Clone() const {
  auto op = tvm::ffi::make_object<MatrixStoreNode>(*this);
  return MatrixStore(op);
}

namespace {

// Match the MLS atom dispatcher. The order within a direction and data type
// is the load preference. Packed FP4 is tried before the B8 fallback.
using Targets = std::initializer_list<const char *>;
constexpr Targets kGfx938 = {"gfx938"};
constexpr Targets kGfx946_948 = {"gfx946", "gfx948"};
constexpr Targets kGfx92a_946_948 = {"gfx92a", "gfx946", "gfx948"};
constexpr Targets kAll = {"gfx938", "gfx92a", "gfx946", "gfx948"};

// Pair the writer and reader used by the device templates. Native support
// for both instructions is checked in target_utils.cc.
// Columns: logical Alt, MLS Alt, native DS {rows, cols, Alt}, logical MN/K,
// then optional slots per part, parts and cross-axis packing.
constexpr MlsLdsLayout k4KSlots{4, 2, true};
using Formats = std::initializer_list<MlsFormat>;
// Standalone B16 reads partition the logical fragment into 16x32 tiles
// even when a transposed Alt2 instruction returns a 32x16 native fragment.
constexpr Formats kB16Trans = {{1, 1, {32, 16, 1}, {16, 32}},
                               {2, 1, {16, 32, 2}, {16, 32}}};
constexpr Formats kB16NonTrans = {{1, 1, {32, 16, 1}, {32, 16}},
                                  {2, 1, {32, 16, 2}, {32, 16}}};
constexpr Formats kB8Trans = {{1, 1, {64, 16, 1}, {16, 64}},
                              {2, 1, {32, 32, 2}, {32, 32}}};
constexpr Formats kB8NonTrans = {{1, 1, {32, 32, 1}, {32, 32}},
                                 {2, 1, {32, 32, 2}, {32, 32}},
                                 {4, 1, {64, 16, 4}, {64, 32}}};

constexpr auto kDistinct = hcu::LoadWarpRepeatPolicy::kDisallow;
constexpr auto kRepeat = hcu::LoadWarpRepeatPolicy::kAllow;

// Targets, source/LDS bits, trans, tile MN/K, warp repeat policy,
// consumer MN alignment and supported formats. An absent Alt is unsupported.
// clang-format off
constexpr MlsTileConfig kMlsTileConfigTable[] = {
    // B16
    {kGfx938, 16, 16, true, 16, 64, kDistinct, true,
     {{1, 1, {32, 16, 1}, {16, 32}}, {2, 2, {16, 32, 2}, {16, 32}, {2, 2}}}},
    {kGfx92a_946_948, 16, 16, true, 16, 64, kDistinct, true,
     {{1, 1, {32, 16, 1}, {16, 32}, k4KSlots}, {2, 1, {16, 32, 2}, {16, 32}, k4KSlots}}},
    {kAll, 16, 16, true, 32, 32, kDistinct, false, kB16Trans},
    {kAll, 16, 16, true, 16, 32, kRepeat, false, kB16Trans},
    {kGfx938, 16, 16, false, 64, 16, kDistinct, true, kB16NonTrans},
    {kGfx92a_946_948, 16, 16, false, 64, 16, kDistinct, true,
     {{1, 1, {32, 16, 1}, {32, 16}, k4KSlots}, {2, 1, {32, 16, 2}, {32, 16}, k4KSlots}}},
    {kAll, 16, 16, false, 32, 32, kDistinct, false, kB16NonTrans},
    {kAll, 16, 16, false, 32, 16, kRepeat, false, kB16NonTrans},

    // gfx938 B8. Transposed Alt4 combines two native Alt2 reads.
    {kGfx938, 8, 8, true, 16, 128, kDistinct, true,
     {{1, 1, {64, 16, 1}, {16, 64}},
      {2, 2, {32, 32, 2}, {32, 32}, {2, 2}},
      {4, 4, {32, 32, 2}, {64, 32}, {4, 4}}}},
    {kGfx938, 8, 8, true, 32, 64, kDistinct, false,
     {{1, 1, {64, 16, 1}, {16, 64}},
      {2, 1, {32, 32, 2}, {32, 32}},
      {4, 4, {32, 32, 2}, {64, 32}, {2, 2}}}},
    {kGfx938, 8, 8, true, 16, 64, kRepeat, false,
     {{1, 1, {64, 16, 1}, {16, 64}},
      {2, 1, {32, 32, 2}, {32, 32}},
      {4, 4, {32, 32, 2}, {64, 32}, {4, 2}}}},
    {kGfx938, 8, 8, false, 128, 16, kDistinct, true,
     {{1, 1, {32, 32, 1}, {32, 32}, {2, 2}},
      {2, 2, {32, 32, 2}, {32, 32}, {2, 4}},
      {4, 4, {64, 16, 4}, {64, 32}, {2, 4}}}},
    {kGfx938, 8, 8, false, 64, 32, kDistinct, false,
     {{1, 1, {32, 32, 1}, {32, 32}},
      {2, 2, {32, 32, 2}, {32, 32}},
      {4, 4, {64, 16, 4}, {64, 32}}}},
    {kGfx938, 8, 8, false, 64, 16, kRepeat, false,
     {{1, 1, {32, 32, 1}, {32, 32}},
      {2, 2, {32, 32, 2}, {32, 32}, {2, 2}},
      {4, 4, {64, 16, 4}, {64, 32}, {2, 2}}}},

    // gfx92a, gfx946 and gfx948 share B8 atoms and use default MLS packing.
    {kGfx92a_946_948, 8, 8, true, 16, 128, kDistinct, true,
     {{1, 1, {64, 16, 1}, {16, 64}, k4KSlots}, {2, 1, {32, 32, 2}, {32, 32}, k4KSlots}}},
    {kGfx92a_946_948, 8, 8, true, 32, 64, kDistinct, false,
     {{1, 1, {64, 16, 1}, {16, 64}},
      {2, 1, {32, 32, 2}, {32, 32}},
      {4, 1, {32, 32, 4}, {64, 32}}}},
    {kGfx92a_946_948, 8, 8, true, 16, 64, kRepeat, false, kB8Trans},
    {kGfx92a_946_948, 8, 8, false, 128, 16, kDistinct, true,
     {{1, 1, {32, 32, 1}, {32, 32}, k4KSlots}, {2, 1, {32, 32, 2}, {32, 32}, k4KSlots},
      {4, 1, {64, 16, 4}, {64, 32}, k4KSlots}}},
    {kGfx92a_946_948, 8, 8, false, 64, 32, kDistinct, false, kB8NonTrans},
    {kGfx92a_946_948, 8, 8, false, 64, 16, kRepeat, false, kB8NonTrans},

    // B4 and FP4 with B8 storage
    {kGfx946_948, 4, 4, true, 16, 256, kRepeat, true, {{1, 1, {128, 16, 1}, {16, 128}, k4KSlots}}},
    {kGfx946_948, 4, 4, true, 16, 128, kRepeat, true, {{1, 1, {64, 32, 1}, {32, 64}}}},
    {kGfx946_948, 4, 4, false, 256, 16, kRepeat, true, {{1, 1, {32, 64, 1}, {32, 64}, k4KSlots}}},
    {kGfx946_948, 4, 4, false, 128, 16, kRepeat, true, {{1, 1, {32, 64, 1}, {32, 64}}}},
    {kGfx92a_946_948, 4, 8, true, 16, 64, kRepeat, false, {{1, 1, {64, 16, 1}, {16, 64}}}},
    {kGfx92a_946_948, 4, 8, false, 64, 16, kRepeat, false, {{1, 1, {32, 32, 1}, {32, 32}}}},

    // B32
    {kGfx92a_946_948, 32, 32, true, 16, 16, kRepeat, false, {{1, 1, {16, 16, 1}, {16, 16}}}},
    {kGfx92a_946_948, 32, 32, false, 16, 16, kRepeat, false, {{1, 1, {16, 16, 1}, {16, 16}}}},
};
// clang-format on

bool MatchesMlsTile(const MlsTileConfig &tile, std::string_view arch,
                    bool trans, int src_bits, int lds_bits, int tile_mn,
                    int tile_k) {
  return tile.trans == trans && tile.src_bits == src_bits &&
         (!lds_bits || tile.lds_bits == lds_bits) &&
         (!tile_mn || (tile.tile_mn == tile_mn && tile.tile_k == tile_k)) &&
         std::find(tile.targets.begin(), tile.targets.end(), arch) !=
             tile.targets.end();
}

} // namespace

bool MlsTileConfig::SupportsWriterAlt(Target target, int writer_alt) const {
  const int width = trans ? tile_k : tile_mn;
  const int height = trans ? tile_mn : tile_k;
  return TargetSupportsHcuMlsAlt(target, src_bits, width, height, trans,
                                 writer_alt);
}

const MlsFormat *MlsTileConfig::FindReadFormat(Target target,
                                               int read_alt) const {
  for (const auto &format : formats) {
    if (format.read_alt == read_alt &&
        SupportsWriterAlt(target, format.writer_alt) &&
        TargetSupportsHcuDsReadAlt(target, lds_bits, format.ds.rows,
                                   format.ds.cols, trans, format.ds.alt))
      return &format;
  }
  return nullptr;
}

const MlsFormat &MlsTileConfig::GetReadFormat(Target target,
                                              int read_alt) const {
  const auto *format = FindReadFormat(target, read_alt);
  ICHECK(format) << "Unsupported DS read for MLS tile " << tile_mn << "x"
                 << tile_k << " B" << lds_bits << " trans=" << trans << " Alt"
                 << read_alt << " on " << GetHcuArchString(target);
  return *format;
}

const MlsLdsLayout &MlsTileConfig::GetWriterLayout(int writer_alt) const {
  // Several logical reads may use the same MLS packing.
  const auto it = std::find_if(formats.begin(), formats.end(),
                               [writer_alt](const MlsFormat &format) {
                                 return format.writer_alt == writer_alt;
                               });
  ICHECK(it != formats.end())
      << "Unsupported MLS writer Alt" << writer_alt << " for tile " << tile_mn
      << "x" << tile_k << " B" << lds_bits << " trans=" << trans;
  return it->layout;
}

const MlsTileConfig &GetMlsTileConfig(Target target, int tile_mn, int tile_k,
                                      bool trans, int src_bits, int lds_bits) {
  const auto arch = GetHcuArchString(target);
  ICHECK(tile_mn > 0 && tile_k > 0 && lds_bits > 0);
  const MlsTileConfig *selected = nullptr;
  for (const auto &tile : kMlsTileConfigTable) {
    if (MatchesMlsTile(tile, arch, trans, src_bits, lds_bits, tile_mn,
                       tile_k)) {
      selected = &tile;
      break;
    }
  }
  ICHECK(selected) << "Unsupported MLS tile " << tile_mn << "x" << tile_k
                   << " trans=" << trans << " src_bits=" << src_bits
                   << " lds_bits=" << lds_bits << " on " << arch;
  return *selected;
}

std::pair<int64_t, int64_t> MlsBlockDims(const Buffer &buf, bool mls_trans) {
  ICHECK(buf->shape.size() >= 2);
  size_t nd = buf->shape.size();
  if (mls_trans) {
    return {*as_const_int(buf->shape[nd - 2]),
            *as_const_int(buf->shape[nd - 1])};
  }
  return {*as_const_int(buf->shape[nd - 1]), *as_const_int(buf->shape[nd - 2])};
}

int MlsScopedWarpIdOffset(const Range &thread_bounds, Target target) {
  if (!is_const_int(thread_bounds->min)) {
    return 0;
  }
  int min = *as_const_int(thread_bounds->min);
  if (min == 0) {
    return 0;
  }
  int warp_size = TargetHcuGetWarpSize(target);
  ICHECK(min % warp_size == 0)
      << "MLS scoped lowering requires thread_bounds.min to be warp-aligned, "
         "got min="
      << min << " warp_size=" << warp_size;
  return min / warp_size;
}

/*
 * MLS tile size rules:
 * num_warps = block_size / TargetHcuGetWarpSize(target); warp_mn * warp_k =
 * num_warps. Pack warps along the storage-major axis first (K if trans, MN
 * otherwise). Leftover warps go to the non-major axis; if that axis is already
 * full, extra warps repeat the same non-major tiles.
 */
const MlsFormat &ComputeMlsWarpPartition(
    bool trans, int block_mn, int block_k, int block_size, Target target,
    int elem_bits, int &warp_mn, int &warp_k, int &mls_tile_mn, int &mls_tile_k,
    int requested_lds_bits, int requested_tile_mn, int requested_tile_k,
    int read_alt,
    const std::function<bool(const MlsTileConfig &, const MlsFormat &)>
        &accept_tile) {
  const int num_warps = block_size / TargetHcuGetWarpSize(target);
  ICHECK(num_warps >= 1) << "num_warps must be >= 1";
  ICHECK((requested_tile_mn == 0) == (requested_tile_k == 0))
      << "MLS descriptor requires both tile dimensions";
  const auto arch = GetHcuArchString(target);
  const MlsFormat *selected = nullptr;
  for (const auto &tile : kMlsTileConfigTable) {
    if (!MatchesMlsTile(tile, arch, trans, elem_bits, requested_lds_bits,
                        requested_tile_mn, requested_tile_k))
      continue;
    const auto *format = tile.FindReadFormat(target, read_alt);
    if (!format ||
        !hcu::TryComputeLoadWarpPartition(
            trans, block_mn, block_k, num_warps, tile.tile_mn, tile.tile_k,
            tile.repeat_policy, warp_mn, warp_k) ||
        (accept_tile && !accept_tile(tile, *format)))
      continue;
    mls_tile_mn = tile.tile_mn;
    mls_tile_k = tile.tile_k;
    selected = format;
    break;
  }
  ICHECK(selected) << "No valid MLS tile config for "
                   << (trans ? "trans" : "non-trans")
                   << ": block_mn=" << block_mn << " block_k=" << block_k
                   << " num_warps=" << num_warps << " elem_bits=" << elem_bits
                   << " lds_bits=" << requested_lds_bits
                   << " requested_tile=" << requested_tile_mn << "x"
                   << requested_tile_k << " Alt" << read_alt << " on " << arch;
  return *selected;
}

LayoutMap MatrixLoadNode::InferLayout(const LayoutInferArgs &T,
                                      InferLevel level) const {
  (void)T;
  (void)level;
  return {};
}

Stmt MatrixLoadNode::Lower(const LowerArgs &T,
                           arith::Analyzer *analyzer) const {
  if (!TargetIsHCU(T.target)) {
    LOG(FATAL) << "matrix_load is only supported on HCU target";
  }
  ICHECK(!bypass_l1_ || UsesGfx946MlsCompat(GetHcuArchString(T.target)))
      << "matrix_load bypass_l1=True requires gfx946/gfx948";

  ICHECK(dst->shape.size() >= 2)
      << "dst must have rank >= 2; MN×K tile uses the last two dimensions";
  ICHECK(src->shape.size() >= 2) << "src must be 2D";

  // MLS LdsDesc is built from the full last-2 dst shape; forbid last-2 slices.
  {
    size_t dr_chk = this->dst_ranges.size();
    ICHECK(dr_chk >= 2);
    ICHECK_EQ(dst->shape.size(), dr_chk)
        << "matrix_load dst buffer rank must match dst region rank";
    for (size_t i = dr_chk - 2; i < dr_chk; ++i) {
      const int64_t *min_c = as_const_int(this->dst_ranges[i]->min);
      const int64_t *ext_c = as_const_int(this->dst_ranges[i]->extent);
      const int64_t *shape_c = as_const_int(dst->shape[i]);
      ICHECK(min_c && ext_c && shape_c)
          << "matrix_load dst last-2 region must be static, dim=" << i;
      ICHECK_EQ(*min_c, 0) << "matrix_load forbids slicing dst last-2 dims "
                              "(min must be 0), dim="
                           << i << " min=" << *min_c;
      ICHECK_EQ(*ext_c, *shape_c)
          << "matrix_load forbids slicing dst last-2 dims (extent must equal "
             "buffer shape), dim="
          << i << " extent=" << *ext_c << " shape=" << *shape_c;
    }
  }

  const bool mls_trans = mls_trans_;
  auto [block_mn, block_k] = MlsBlockDims(dst, mls_trans);
  int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
  int warp_id_offset = MlsScopedWarpIdOffset(T.thread_bounds, T.target);
  int tile_mn, tile_k, warp_m, warp_k;
  const bool src_fp4 = src->dtype.is_float4();
  const int requested_lds_bits = dst->dtype.bits();
  int requested_mn = 0, requested_k = 0, writer_alt = 1;
  if (lds_descriptor_.defined()) {
    const auto &desc = lds_descriptor_.value();
    ICHECK_EQ(desc->trans, mls_trans);
    ICHECK_EQ(desc->physical_bits, requested_lds_bits);
    requested_mn = desc->tile_mn;
    requested_k = desc->tile_k;
    writer_alt = desc->alt;
  }
  ICHECK(!src_fp4 || src->dtype.is_float4_e2m1fn())
      << "matrix_load global FP4 source must use packed float4_e2m1fn, got "
      << src->dtype;
  ICHECK(!src_fp4 || dst->dtype.is_float4())
      << "matrix_load FP4 destination must be packed or unpacked FP4, got "
      << dst->dtype;
  ComputeMlsWarpPartition(
      mls_trans, static_cast<int>(block_mn), static_cast<int>(block_k),
      block_size, T.target, src_fp4 ? 4 : src->dtype.bits(), warp_m, warp_k,
      tile_mn, tile_k, requested_lds_bits, requested_mn, requested_k);
  size_t nr = this->src_ranges.size();
  ICHECK(nr >= 2);
  PrimExpr block_mn_base, block_k_base;
  if (mls_trans) {
    block_mn_base = this->src_ranges[nr - 2]->min;
    block_k_base = this->src_ranges[nr - 1]->min;
  } else {
    block_k_base = this->src_ranges[nr - 2]->min;
    block_mn_base = this->src_ranges[nr - 1]->min;
  }

  PrimExpr mn_length_raw = mls_trans ? src->shape[nr - 2] : src->shape[nr - 1];
  PrimExpr k_length_raw = mls_trans ? src->shape[nr - 1] : src->shape[nr - 2];
  PrimExpr mls_stride = mls_trans ? k_length_raw : mn_length_raw;

  std::string dtype_str;
  if (src->dtype.is_bfloat16()) {
    dtype_str = "bfloat16_t";
  } else if (src->dtype.is_float16()) {
    dtype_str = "half_t";
  } else if (src->dtype == DataType::Int(8)) {
    dtype_str = "int8_t";
  } else if (src->dtype.is_float8_e4m3fn() || src->dtype.is_float8_e4m3()) {
    dtype_str = "tl::fp8_t";
  } else if (src->dtype.is_float8_e5m2() || src->dtype.is_float8_e5m2fnuz()) {
    dtype_str = "tl::bf8_t";
  } else if (src->dtype.is_float4_e2m1fn()) {
    dtype_str = "tl::pk_fp4_t";
  } else if (src->dtype.is_tfloat32()) {
    dtype_str = "int";
  } else if (src->dtype.is_float() && src->dtype.bits() == 32) {
    dtype_str = "float";
  } else {
    LOG(FATAL) << "matrix_load unsupported dtype: " << src->dtype;
  }

  const int lds_physical_bits = dst->dtype.bits();
  std::stringstream ss;
  ss << "tl::mls::mls_load_tile<tl::sequence<" << block_mn << ", " << block_k
     << ">, tl::sequence<" << tile_mn << ", " << tile_k << ">, " << warp_m
     << ", " << warp_k << ", " << dtype_str << ", " << writer_alt << ", "
     << (mls_trans ? "true" : "false")
     << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
     << lds_physical_bits << ", "
     << MlsResolveBoundary(k_boundary, block_k_base, k_length_raw, block_k,
                           analyzer)
     << ", "
     << MlsResolveBoundary(mn_boundary, block_mn_base, mn_length_raw, block_mn,
                           analyzer);
  // The axis without a resource supplies a signed 10-bit element offset.
  // Leave the choice to hoisting when either axis can encode the last issue.
  constexpr int kMaxMoffset = 511;
  std::optional<bool> resource_is_k;
  if (mls_resource_axis_ != 0) {
    resource_is_k = (mls_resource_axis_ == -1) == mls_trans;
  } else if (block_k - warp_k * tile_k > kMaxMoffset) {
    resource_is_k = true;
  } else if (block_mn - warp_m * tile_mn > kMaxMoffset) {
    resource_is_k = false;
  }
  if (bypass_l1_ || resource_is_k.has_value())
    ss << ", " << (bypass_l1_ ? "true" : "false");
  if (resource_is_k.has_value()) {
    ss << ", tl::mls::mls_resource_axis::" << (*resource_is_k ? "k" : "mn");
  }
  ss << ">";

  Buffer src_buf = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  Buffer dst_buf = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;

  PrimExpr leading_elem_offset = IntImm(DataType::Int(32), 0);
  if (nr > 2) {
    ICHECK_EQ(src_buf->shape.size(), nr)
        << "matrix_load src buffer rank must match src region rank, got "
           "shape.size()="
        << src_buf->shape.size() << " vs region rank=" << nr;
    Array<PrimExpr> idx_leading;
    DataType idx_dtype = src_buf->DefaultIndexType();
    for (size_t j = 0; j + 2 < nr; ++j) {
      idx_leading.push_back(this->src_ranges[j]->min);
    }
    idx_leading.push_back(make_const(idx_dtype, 0));
    idx_leading.push_back(make_const(idx_dtype, 0));
    Array<PrimExpr> offs = src_buf.OffsetOf(idx_leading);
    ICHECK_EQ(offs.size(), 1u)
        << "matrix_load src OffsetOf expects a single flat offset, got size="
        << offs.size();
    leading_elem_offset = offs[0];
  }

  auto src_ptr =
      src_buf.access_ptr(1, DataType::Handle(), 1, leading_elem_offset);

  size_t dr = this->dst_ranges.size();
  ICHECK(dr >= 2) << "matrix_load dst region must be at least 2D";
  PrimExpr dst_leading_elem_offset = IntImm(DataType::Int(32), 0);
  if (dr > 2) {
    ICHECK_EQ(dst_buf->shape.size(), dr)
        << "matrix_load dst buffer rank must match dst region rank, got "
           "shape.size()="
        << dst_buf->shape.size() << " vs region rank=" << dr;
    if (auto packed_offset = TryGetMlsPackedLeadingElemOffset(
            dst_buf, this->dst_ranges, tile_mn, tile_k, mls_trans, T.target,
            lds_physical_bits, writer_alt)) {
      dst_leading_elem_offset = packed_offset.value();
    } else {
      Array<PrimExpr> dst_idx_leading;
      DataType dst_idx_dtype = dst_buf->DefaultIndexType();
      for (size_t j = 0; j + 2 < dr; ++j) {
        dst_idx_leading.push_back(this->dst_ranges[j]->min);
      }
      dst_idx_leading.push_back(make_const(dst_idx_dtype, 0));
      dst_idx_leading.push_back(make_const(dst_idx_dtype, 0));
      Array<PrimExpr> dst_offs = dst_buf.OffsetOf(dst_idx_leading);
      ICHECK_EQ(dst_offs.size(), 1u)
          << "matrix_load dst OffsetOf expects a single flat offset, got size="
          << dst_offs.size();
      dst_leading_elem_offset = dst_offs[0];
    }
  }

  Optional<Integer> actual_size_bytes =
      TryGetMlsDstActualSizeBytes(dst_buf, tile_mn, tile_k, mls_trans, T.target,
                                  lds_physical_bits, writer_alt);
  PrimExpr dst_plane_extent = dst_buf->shape[dr - 2] * dst_buf->shape[dr - 1];
  if (actual_size_bytes) {
    dst_plane_extent =
        cast(dst_leading_elem_offset.dtype(),
             MlsDstActualPlaneExtentElems(dst_buf, actual_size_bytes.value()));
  }
  auto dst_ptr = dst_buf.access_ptr(2, DataType::Handle(), 1,
                                    dst_leading_elem_offset, dst_plane_extent);

  Array<PrimExpr> call_args;
  call_args.push_back(StringImm(ss.str()));
  call_args.push_back(src_ptr);
  call_args.push_back(ToInt64ConstOrVar(mls_stride));
  call_args.push_back(ToInt64ConstOrVar(mn_length_raw));
  call_args.push_back(ToInt64ConstOrVar(k_length_raw));
  call_args.push_back(block_mn_base);
  call_args.push_back(block_k_base);
  call_args.push_back(dst_ptr);
  call_args.push_back(IntImm(DataType::Int(32), warp_id_offset));

  Map<String, ObjectRef> async_annotations;
  async_annotations.Set(tl::attr::kAsyncSharedWrite, Integer(1));
  Stmt stmt = Evaluate(Call(DataType::Handle(), builtin::call_extern(),
                            call_args, async_annotations));
  if (actual_size_bytes) {
    Map<String, PrimExpr> actual_size_bytes_map;
    actual_size_bytes_map.Set(dst_buf->data->name_hint,
                              actual_size_bytes.value());
    stmt = AttrStmt(actual_size_bytes_map, tl::attr::kMlsActualSizeBytesMap,
                    Integer(0), std::move(stmt));
  }
  if (!no_implicit_async_commit_wait_) {
    Stmt commit =
        Evaluate(Call(DataType::Handle(), builtin::ptx_commit_group(), {}));
    stmt = SeqStmt({stmt, commit});
  }
  return stmt;
}

namespace {

struct MatrixStoreTileConfig {
  int elem_bits;
  int alt;
  int tile_mn;
  int tile_k;
  const char *cpp_dtype;
};

const MatrixStoreTileConfig *GetMatrixStoreTileConfig(DataType dtype) {
  // The transposed 64x32 B8 instruction writes 32 rows by 64 columns.
  static constexpr MatrixStoreTileConfig kS8Config{8, 4, 32, 64, "int8_t"};
  static constexpr MatrixStoreTileConfig kU8Config{8, 4, 32, 64, "uint8_t"};
  static constexpr MatrixStoreTileConfig kF16Config{16, 4, 32, 32, "half_t"};
  static constexpr MatrixStoreTileConfig kBF16Config{16, 4, 32, 32,
                                                     "bfloat16_t"};
  static constexpr MatrixStoreTileConfig kF32Config{32, 1, 16, 16, "float"};
  static constexpr MatrixStoreTileConfig kU32Config{32, 1, 16, 16, "uint32_t"};
  if (dtype == DataType::Int(8)) {
    return &kS8Config;
  }
  if (dtype == DataType::UInt(8)) {
    return &kU8Config;
  }
  if (dtype.is_float16()) {
    return &kF16Config;
  }
  if (dtype.is_bfloat16()) {
    return &kBF16Config;
  }
  if (dtype.is_float() && dtype.bits() == 32) {
    return &kF32Config;
  }
  if (dtype.is_uint() && dtype.bits() == 32) {
    return &kU32Config;
  }
  return nullptr;
}

void CheckMatrixStoreDType(const Buffer &src, const Buffer &dst) {
  ICHECK_EQ(src->dtype, dst->dtype)
      << "matrix_store requires matching src/dst dtype; use B16 output for "
         "float16/bfloat16 instead of a packed uint32 alias";
}

Fragment MakeMatrixStoreFragment(int64_t block_mn, int64_t block_k, int warp_mn,
                                 int warp_k,
                                 const MatrixStoreTileConfig &config,
                                 const Range &thread_bounds) {
  const int64_t warp_tile_mn = static_cast<int64_t>(warp_mn) * config.tile_mn;
  const int64_t warp_tile_k = static_cast<int64_t>(warp_k) * config.tile_k;
  ICHECK_EQ(block_mn % warp_tile_mn, 0);
  ICHECK_EQ(block_k % warp_tile_k, 0);
  ICHECK_EQ(32 % config.elem_bits, 0);

  const int elements_per_lane = 32 / config.elem_bits;
  IterVar i = MakeIterVar("i", config.tile_mn);
  IterVar j = MakeIterVar("j", config.tile_k);
  IterVar rep = MakeIterVar("rep", 1);
  PrimExpr forward_thread = FloorDiv(j->var, Integer(elements_per_lane));
  forward_thread += 16 * FloorMod(i->var, 4);
  Array<PrimExpr> forward_index;
  forward_index = {FloorMod(j->var, elements_per_lane) +
                   elements_per_lane * FloorDiv(i->var, 4)};
  Fragment fragment({i, j}, forward_index, forward_thread, rep);
  fragment = fragment->Repeat(
      {Integer(block_mn / warp_tile_mn), Integer(block_k / warp_tile_k)}, false,
      true);
  fragment = fragment->Repeat({warp_mn, warp_k}, true, false);
  return fragment->BindThreadRange(thread_bounds);
}

std::optional<std::pair<int, int>>
FindMatrixStoreWarpPartition(int64_t block_mn, int64_t block_k, int num_warps,
                             const MatrixStoreTileConfig &config,
                             const Range &thread_bounds,
                             Optional<Layout> expected_layout,
                             int producer_warp_m = 0, int producer_warp_n = 0) {
  if (expected_layout.defined()) {
    const auto *fragment = expected_layout.value().as<FragmentNode>();
    if (fragment && !fragment->ThreadRange().defined()) {
      expected_layout = fragment->BindThreadRange(thread_bounds);
    }
  }
  std::vector<int> warp_mn_candidates;
  for (int warp_mn = 1; warp_mn <= num_warps; ++warp_mn) {
    if (num_warps % warp_mn == 0) {
      warp_mn_candidates.push_back(warp_mn);
    }
  }
  for (int warp_mn : warp_mn_candidates) {
    const int warp_k = num_warps / warp_mn;
    if (producer_warp_m &&
        (warp_mn != producer_warp_m || warp_k != producer_warp_n)) {
      continue;
    }
    if (block_mn % (warp_mn * config.tile_mn) != 0 ||
        block_k % (warp_k * config.tile_k) != 0) {
      continue;
    }
    Fragment candidate = MakeMatrixStoreFragment(block_mn, block_k, warp_mn,
                                                 warp_k, config, thread_bounds);
    if (!expected_layout.defined() ||
        StructuralEqual()(candidate, expected_layout.value())) {
      return std::make_pair(warp_mn, warp_k);
    }
  }
  return std::nullopt;
}

std::pair<int, int>
MatrixStoreProducerPartition(const Map<String, ObjectRef> &annotations,
                             int block_size, Target target) {
  auto meta = GetMlsGemmDepFromAnnotations(annotations);
  if (!meta.defined())
    return {0, 0};
  const auto *dep = meta.value().get();
  GemmWarpPolicy policy(dep->gemm_policy);
  auto bits =
      Downcast<IntImm>(annotations.at("tl.store_gemm_element_bits"))->value;
  hcu::ComputeWarpPartitionHCU(
      *policy.get(), dep->gemm_m, dep->gemm_n, dep->gemm_k, dep->gemm_k_pack,
      bits, block_size, target, dep->a_from_mls, dep->b_from_mls,
      !dep->gemm_trans_a, dep->gemm_trans_b, dep->min_m_per_warp,
      dep->min_n_per_warp, dep->gemm_mmac_k, dep->a_lds_descriptor,
      dep->b_lds_descriptor);
  ICHECK_EQ(policy->k_warp, 1)
      << "matrix_store does not support replicated split-K producer fragments";
  return {policy->m_warp, policy->n_warp};
}

} // namespace

LayoutMap MatrixStoreNode::InferLayout(const LayoutInferArgs &T,
                                       InferLevel level) const {
  (void)level;
  if (!TargetIsHCU(T.target) ||
      !UsesGfx946MlsCompat(GetHcuArchString(T.target))) {
    return {};
  }
  if (!IsFragmentBuffer(src) || !IsGlobalBuffer(dst) || src->shape.size() < 2) {
    return {};
  }

  CheckMatrixStoreDType(src, dst);
  const MatrixStoreTileConfig *config = GetMatrixStoreTileConfig(src->dtype);
  if (config == nullptr) {
    return {};
  }
  const auto [block_mn, block_k] = MlsBlockDims(src, true);
  const int64_t *thread_extent = as_const_int(T.thread_bounds->extent);
  if (thread_extent == nullptr) {
    return {};
  }

  const int num_warps =
      static_cast<int>(*thread_extent) / TargetHcuGetWarpSize(T.target);
  Optional<Layout> expected_layout;
  if (T.layout_map.count(src)) {
    expected_layout = T.layout_map[src];
  }
  auto producer =
      MatrixStoreProducerPartition(annotations, *thread_extent, T.target);
  auto partition = FindMatrixStoreWarpPartition(
      block_mn, block_k, num_warps, *config, T.thread_bounds, expected_layout,
      producer.first, producer.second);
  ICHECK(partition.has_value())
      << "matrix_store source layout does not match any legal "
      << "matrix_store_" << config->tile_mn << "x" << config->tile_k << "_b"
      << config->elem_bits << " warp partition; producer warp partition=("
      << producer.first << ", " << producer.second << "), fragment tile=("
      << block_mn << ", " << block_k
      << "). Per-wave fragment extents must be multiples of the store atom; "
         "global output extents may be partial.";
  Layout layout =
      MakeMatrixStoreFragment(block_mn, block_k, partition->first,
                              partition->second, *config, T.thread_bounds);
  LayoutMap result;
  if (!expected_layout.defined()) {
    result.Set(src, layout);
  }
  return result;
}

Stmt MatrixStoreNode::Lower(const LowerArgs &T,
                            arith::Analyzer *analyzer) const {
  if (!TargetIsHCU(T.target)) {
    LOG(FATAL) << "matrix_store is only supported on HCU target";
  }
  ICHECK(UsesGfx946MlsCompat(GetHcuArchString(T.target)))
      << "matrix_store VGPR path is only supported on gfx946/gfx948";
  ICHECK(IsFragmentBuffer(src))
      << "matrix_store src must be a local.fragment MMAC result, got scope="
      << src.scope();
  ICHECK(IsGlobalBuffer(dst))
      << "matrix_store dst must be global memory, got scope=" << dst.scope();
  CheckMatrixStoreDType(src, dst);
  const MatrixStoreTileConfig *config = GetMatrixStoreTileConfig(src->dtype);
  ICHECK(config != nullptr)
      << "matrix_store with trans=True supports i8/u8/f16/bf16 Alt=4 "
         "and f32/u32 Alt=1, got dtype="
      << src->dtype;
  ICHECK(src->shape.size() >= 2)
      << "matrix_store src must have rank >= 2; M/N tile uses the last two "
         "dimensions";
  ICHECK(dst->shape.size() >= 2) << "matrix_store dst must be 2D";

  size_t sr = this->src_ranges.size();
  ICHECK(sr >= 2);
  ICHECK_EQ(src->shape.size(), sr)
      << "matrix_store src buffer rank must match src region rank";
  for (size_t i = sr - 2; i < sr; ++i) {
    const int64_t *min_c = as_const_int(this->src_ranges[i]->min);
    const int64_t *ext_c = as_const_int(this->src_ranges[i]->extent);
    const int64_t *shape_c = as_const_int(src->shape[i]);
    ICHECK(min_c && ext_c && shape_c)
        << "matrix_store src last-2 region must be static, dim=" << i;
    ICHECK_EQ(*min_c, 0)
        << "matrix_store requires full source fragment last-2 dims, dim=" << i;
    ICHECK_EQ(*ext_c, *shape_c)
        << "matrix_store requires full source fragment last-2 dims, dim=" << i;
  }

  const auto [block_mn, block_k] = MlsBlockDims(src, true);
  int block_size = static_cast<int>(*as_const_int(T.thread_bounds->extent));
  int warp_id_offset = MlsScopedWarpIdOffset(T.thread_bounds, T.target);
  Optional<Layout> expected_layout;
  if (T.layout_map.count(src)) {
    expected_layout = T.layout_map[src];
  }
  const int num_warps = block_size / TargetHcuGetWarpSize(T.target);
  auto producer =
      MatrixStoreProducerPartition(annotations, block_size, T.target);
  auto partition = FindMatrixStoreWarpPartition(
      block_mn, block_k, num_warps, *config, T.thread_bounds, expected_layout,
      producer.first, producer.second);
  ICHECK(partition.has_value())
      << "matrix_store block/layout cannot be uniformly partitioned into "
      << config->tile_mn << "x" << config->tile_k << " atoms across "
      << num_warps << " warps";
  const int tile_mn = config->tile_mn;
  const int tile_k = config->tile_k;
  const int warp_mn = partition->first;
  const int warp_k = partition->second;

  const size_t boundary_dr = this->dst_ranges.size();
  ICHECK_GE(boundary_dr, 2);
  const int resolved_k_boundary =
      MlsResolveBoundary(k_boundary, this->dst_ranges[boundary_dr - 1]->min,
                         dst->shape[boundary_dr - 1], block_k, analyzer);
  const int resolved_mn_boundary =
      MlsResolveBoundary(mn_boundary, this->dst_ranges[boundary_dr - 2]->min,
                         dst->shape[boundary_dr - 2], block_mn, analyzer);

  std::stringstream ss;
  ss << "tl::mls::mls_store_tile<tl::sequence<" << block_mn << ", " << block_k
     << ">, tl::sequence<" << tile_mn << ", " << tile_k << ">, " << warp_mn
     << ", " << warp_k << ", " << config->cpp_dtype << ", " << config->alt
     << ", true"
     << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
     << resolved_k_boundary << ", " << resolved_mn_boundary << ">";

  Buffer src_buf = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  Buffer dst_buf = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;

  size_t dr = this->dst_ranges.size();
  ICHECK(dr >= 2);
  PrimExpr block_mn_base = this->dst_ranges[dr - 2]->min;
  PrimExpr block_k_base = this->dst_ranges[dr - 1]->min;
  PrimExpr mn_length_raw = dst->shape[dr - 2];
  PrimExpr k_length_raw = dst->shape[dr - 1];

  PrimExpr leading_elem_offset = IntImm(DataType::Int(32), 0);
  if (dr > 2) {
    ICHECK_EQ(dst_buf->shape.size(), dr)
        << "matrix_store dst buffer rank must match dst region rank, got "
           "shape.size()="
        << dst_buf->shape.size() << " vs region rank=" << dr;
    Array<PrimExpr> idx_leading;
    DataType idx_dtype = dst_buf->DefaultIndexType();
    for (size_t j = 0; j + 2 < dr; ++j) {
      idx_leading.push_back(this->dst_ranges[j]->min);
    }
    idx_leading.push_back(make_const(idx_dtype, 0));
    idx_leading.push_back(make_const(idx_dtype, 0));
    Array<PrimExpr> offs = dst_buf.OffsetOf(idx_leading);
    ICHECK_EQ(offs.size(), 1u)
        << "matrix_store dst OffsetOf expects a single flat offset, got size="
        << offs.size();
    leading_elem_offset = offs[0];
  }

  auto dst_ptr =
      dst_buf.access_ptr(2, DataType::Handle(), 1, leading_elem_offset);

  Array<PrimExpr> call_args;
  call_args.push_back(StringImm(ss.str()));
  call_args.push_back(src_buf->data);
  call_args.push_back(dst_ptr);
  call_args.push_back(ToInt64ConstOrVar(k_length_raw));
  call_args.push_back(ToInt64ConstOrVar(mn_length_raw));
  call_args.push_back(ToInt64ConstOrVar(k_length_raw));
  call_args.push_back(block_mn_base);
  call_args.push_back(block_k_base);
  call_args.push_back(IntImm(DataType::Int(32), warp_id_offset));

  return Evaluate(Call(DataType::Handle(), builtin::call_extern(), call_args));
}

TIR_REGISTER_TL_TILE_OP(MatrixLoad, matrix_load)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_TILE_OP(MatrixStore, matrix_store)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() {
  MatrixLoadNode::RegisterReflection();
  MatrixStoreNode::RegisterReflection();
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def(
      "tl.GetMlsPackedLeadingAccess",
      [](Buffer buffer, Array<Range> ranges, int tile_mn, int tile_k,
         bool trans, Target target,
         int physical_bits) -> Optional<Array<PrimExpr>> {
        auto offset = TryGetMlsPackedLeadingElemOffset(
            buffer, ranges, tile_mn, tile_k, trans, target, physical_bits);
        if (!offset) {
          return std::nullopt;
        }
        auto size = TryGetMlsDstActualSizeBytes(buffer, tile_mn, tile_k, trans,
                                                target, physical_bits);
        ICHECK(size.defined());
        return Array<PrimExpr>{
            offset.value(), MlsDstActualPlaneExtentElems(buffer, size.value())};
      });
  refl::GlobalDef().def(
      "tl.ComputeMlsWarpPartition",
      [](bool trans, int block_mn, int block_k, int block_size, Target target,
         int elem_bits, int requested_lds_bits = 0) {
        int warp_mn = 0;
        int warp_k = 0;
        int mls_tile_mn = 0;
        int mls_tile_k = 0;
        ComputeMlsWarpPartition(trans, block_mn, block_k, block_size, target,
                                elem_bits, warp_mn, warp_k, mls_tile_mn,
                                mls_tile_k, requested_lds_bits);
        return Array<Integer>{Integer(warp_mn), Integer(warp_k),
                              Integer(mls_tile_mn), Integer(mls_tile_k)};
      });
}

} // namespace tl
} // namespace tvm
