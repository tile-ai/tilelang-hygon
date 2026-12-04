// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "tls.h"
#include "hcu/op/builtin.h"
#include "hcu/target_utils.h"
#include "hcu/utils/async_copy_utils.h"
#include "hcu/utils/load_warp_partition.h"
#include "mls.h"
#include "op/builtin.h"
#include "op/utils.h"

namespace tvm {
namespace tl {

namespace {

struct TlsTileConfig {
  int tile_mn;
  int tile_k;
  hcu::LoadWarpRepeatPolicy repeat_policy;
};

// Prefer a native M32 issue when every wave can load a distinct tile.
// The M16 fallback may repeat loads to accommodate a larger wave domain.
constexpr TlsTileConfig kTlsTileConfigsB16Trans[] = {
    {32, 32, hcu::LoadWarpRepeatPolicy::kDisallow},
    {16, 32, hcu::LoadWarpRepeatPolicy::kAllow},
};
constexpr TlsTileConfig kTlsTileConfigsB8Trans[] = {
    {32, 64, hcu::LoadWarpRepeatPolicy::kDisallow},
    {16, 64, hcu::LoadWarpRepeatPolicy::kAllow},
};

int TlsChannelsPerRequest(DataType dtype) {
  const int element_bits = dtype.bits();
  ICHECK(dtype.lanes() == 1 &&
         (dtype.is_float4_e2m1fn() || element_bits == 8 || element_bits == 16))
      << "TLS requires scalar 8-bit, 16-bit, or packed float4_e2m1fn elements, "
         "got "
      << dtype;
  return 64 * 8 / element_bits;
}

} // namespace

void ComputeTlsWarpPartition(int block_mn, int block_k, int block_size,
                             Target target, DataType dtype, int &warp_mn,
                             int &warp_k, int &tile_mn, int &tile_k,
                             int requested_tile_mn, int requested_tile_k) {
  const std::string arch = GetHcuArchString(target);
  ICHECK(arch == "gfx946" || arch == "gfx948")
      << "img2col_load currently requires gfx946/gfx948";
  const int channels = TlsChannelsPerRequest(dtype);
  const bool is_packed_b4 = dtype.is_float4_e2m1fn();
  const int k_pack = is_packed_b4 ? 4 : 1;
  ICHECK((requested_tile_mn == 0) == (requested_tile_k == 0))
      << "TLS descriptor requires both tile dimensions";
  ICHECK(block_k % k_pack == 0 && requested_tile_k % k_pack == 0)
      << "Packed 4-bit TLS-via-B16 requires K divisible by 4, got block_k="
      << block_k << " requested_tile_k=" << requested_tile_k;
  const int block_k_emit = block_k / k_pack;
  const int requested_tile_k_emit = requested_tile_k / k_pack;
  const int warp_size = TargetHcuGetWarpSize(target);
  ICHECK(block_size > 0 && block_size % warp_size == 0)
      << "TLS producer thread extent must be a positive multiple of "
      << warp_size << ", got " << block_size;
  const int num_warps = block_size / warp_size;
  auto try_config = [&](const TlsTileConfig &config) {
    if (requested_tile_mn != 0 && (config.tile_mn != requested_tile_mn ||
                                   config.tile_k != requested_tile_k_emit))
      return false;
    if (!hcu::TryComputeLoadWarpPartition(
            true, block_mn, block_k_emit, num_warps, config.tile_mn,
            config.tile_k, config.repeat_policy, warp_mn, warp_k))
      return false;
    tile_mn = config.tile_mn;
    tile_k = config.tile_k * k_pack;
    return true;
  };
  if (channels == 64) {
    for (const auto &config : kTlsTileConfigsB8Trans) {
      if (try_config(config))
        return;
    }
  } else {
    for (const auto &config : kTlsTileConfigsB16Trans) {
      if (try_config(config))
        return;
    }
    // Preserve an explicitly pinned MLS-compatible 16x64 B16 descriptor by
    // issuing two native 16x32 requests.
    if (!is_packed_b4 && requested_tile_mn == 16 && requested_tile_k == 64 &&
        try_config({16, 64, hcu::LoadWarpRepeatPolicy::kDisallow}))
      return;
  }
  LOG(FATAL) << "No valid TLS tile config: block_mn=" << block_mn
             << " block_k=" << block_k << " num_warps=" << num_warps
             << " dtype=" << dtype << " target=" << arch
             << " requested_tile=" << requested_tile_mn << "x"
             << requested_tile_k;
}

TlsImg2ColLoad::TlsImg2ColLoad(Array<PrimExpr> args,
                               Map<String, ObjectRef> annotations) {
  ICHECK_EQ(args.size(), 15U);
  auto sr = NormalizeToBufferRegion(args[0]);
  auto dr = NormalizeToBufferRegion(args[1]);
  ICHECK(IsGlobalBuffer(sr->buffer));
  ICHECK(IsSharedBuffer(dr->buffer));
  auto node = tvm::ffi::make_object<TlsImg2ColLoadNode>();
  node->src = sr->buffer;
  node->dst = dr->buffer;
  node->src_ranges = sr->region;
  node->dst_ranges = dr->region;
  node->ox = args[2];
  node->oy = args[3];
  node->on = args[4];
  node->coffset = args[5];
  auto get_int = [&](size_t index, const char *name) {
    const auto *value = as_const_int(args[index]);
    ICHECK(value) << "img2col_load " << name
                  << " must be constant after loop unrolling";
    return static_cast<int>(*value);
  };
  node->stride = get_int(6, "stride");
  node->dilation = get_int(7, "dilation");
  node->padding = get_int(8, "padding");
  node->filter_size = get_int(9, "filter_size");
  node->sample_idx = args[10];
  node->boundary = get_int(11, "check_bounds");
  node->sample_num = get_int(12, "sample_num");
  const int is_filter = get_int(13, "is_filter");
  ICHECK(is_filter == 0 || is_filter == 1);
  node->is_filter = is_filter;
  const int bypass_l1 = get_int(14, "bypass_l1");
  ICHECK(bypass_l1 == 0 || bypass_l1 == 1);
  node->bypass_l1 = bypass_l1;
  node->no_implicit_async_commit_wait_ =
      hcu::ShouldOmitImplicitAsyncCommitWait(annotations);
  node->lds_descriptor_ = GetMlsLdsDescriptorFromAnnotations(annotations);
  node->SetAccessRegions(
      {AccessRegion{sr, kAccessRead}, AccessRegion{dr, kAccessWrite}});
  data_ = std::move(node);
}

TileOperator TlsImg2ColLoadNode::Clone() const {
  return TlsImg2ColLoad(tvm::ffi::make_object<TlsImg2ColLoadNode>(*this));
}

Stmt TlsImg2ColLoadNode::Lower(const LowerArgs &T,
                               arith::Analyzer *analyzer) const {
  ICHECK(TargetIsHCU(T.target));
  const auto arch = GetHcuArchString(T.target);
  ICHECK(arch == "gfx946" || arch == "gfx948")
      << "img2col_load currently requires gfx946/gfx948";
  ICHECK(!bypass_l1 || arch == "gfx948")
      << "TLS bypass_l1=True requires gfx948/B1; gfx946 does not support BPS";
  ICHECK_EQ(dst->dtype, src->dtype)
      << "TLS img2col requires matching source and destination dtypes";
  const int channels = TlsChannelsPerRequest(src->dtype);
  const int element_bits = src->dtype.bits();
  const bool is_packed_b4 = src->dtype.is_float4_e2m1fn();
  const int k_pack = is_packed_b4 ? 4 : 1;
  const int emit_bits = is_packed_b4 ? 16 : element_bits;
  ICHECK_EQ(src->shape.size(), 4U)
      << "TLS source must be contiguous NHWC or (OC, KH, KW, IC)";
  PrimExpr dims[4];
  int template_dims[4]{};
  bool dynamic_nhw = false;
  for (size_t i = 0; i < 4; ++i) {
    dims[i] = analyzer->Simplify(src->shape[i]);
    if (const auto *dim = as_const_int(dims[i])) {
      if (i == 3 && is_packed_b4) {
        ICHECK(*dim > 0 && *dim % 4 == 0 && (*dim / 4) <= 65535)
            << "Packed 4-bit TLS-via-B16 requires IC divisible by 4 and "
               "IC/4 <= 65535, got IC="
            << *dim;
        template_dims[i] = static_cast<int>(*dim / 4);
      } else {
        ICHECK(*dim > 0 && *dim <= 65535)
            << "TLS source dimensions must be positive and fit 16 bits";
        template_dims[i] = static_cast<int>(*dim);
      }
    } else {
      ICHECK(!is_filter && i < 3)
          << "TLS IC and filter dimensions must be static; input N/H/W may "
             "be dynamic";
      // Zero marks a constructor-supplied dimension. The caller must keep
      // each runtime extent in [1, 65535], the hardware T# field range.
      dynamic_nhw = true;
    }
    ICHECK(analyzer->CanProveEqual(src_ranges[i]->min, 0) &&
           analyzer->CanProveEqual(src_ranges[i]->extent, src->shape[i]))
        << "TLS expects the full source, use coordinates/coffset to select a "
           "tile";
  }
  if (!src->strides.empty()) {
    PrimExpr expected = Integer(1);
    for (int i = 3; i >= 0; --i) {
      ICHECK(analyzer->CanProveEqual(src->strides[i], expected))
          << "TLS requires contiguous NHWC or (OC, KH, KW, IC) strides";
      expected = expected * src->shape[i];
    }
  }
  ICHECK(stride == 1 || stride == 2);
  ICHECK(dilation >= 1 && dilation <= 3);
  ICHECK(padding >= 0 && padding <= 3);
  ICHECK(filter_size == 1 || filter_size == 3 || filter_size == 5 ||
         filter_size == 7)
      << "TLS supports square 1/3/5/7 filters";
  PrimExpr sample_expr = analyzer->Simplify(sample_idx);
  const auto *sample = as_const_int(sample_expr);
  ICHECK(sample_num > 0 && sample_num <= filter_size * filter_size)
      << "TLS sample_num must be a positive count within the filter window";
  if (sample)
    ICHECK(*sample >= 0 && *sample <= filter_size * filter_size - sample_num)
        << "TLS sample_idx + sample_num must stay within the filter window";
  const bool sample_in_bounds =
      analyzer->CanProve(sample_expr >= 0,
                         arith::ProofStrength::kSymbolicBound) &&
      analyzer->CanProve(sample_expr <= filter_size * filter_size - sample_num,
                         arith::ProofStrength::kSymbolicBound);
  ICHECK(boundary >= -1 && boundary <= 1);
  if (is_filter) {
    ICHECK(template_dims[1] == filter_size && template_dims[2] == filter_size)
        << "TLS filter source must be (OC, KH, KW, IC) with square KH=KW";
  }
  const PrimExpr output_h =
      is_filter
          ? Integer(1)
          : analyzer->Simplify(floordiv(dims[1] + 2 * padding -
                                            dilation * (filter_size - 1) - 1,
                                        stride) +
                               1);
  const PrimExpr output_w =
      is_filter
          ? Integer(1)
          : analyzer->Simplify(floordiv(dims[2] + 2 * padding -
                                            dilation * (filter_size - 1) - 1,
                                        stride) +
                               1);
  for (const auto &extent : {output_h, output_w}) {
    if (const auto *value = as_const_int(extent))
      ICHECK(*value > 0) << "TLS convolution must have a nonempty output";
  }

  ICHECK_GE(dst->shape.size(), 2U);
  const size_t dr = dst->shape.size();
  ICHECK_EQ(dst_ranges.size(), dr);
  for (size_t i = 0; i + 2 < dr; ++i) {
    ICHECK(analyzer->CanProveEqual(dst_ranges[i]->extent, 1))
        << "TLS destination leading dimensions must select a single plane";
  }
  for (size_t i = dr - 2; i < dr; ++i) {
    ICHECK(analyzer->CanProveEqual(dst_ranges[i]->min, 0) &&
           analyzer->CanProveEqual(dst_ranges[i]->extent, dst->shape[i]))
        << "TLS, like matrix_load, requires a full destination matrix plane";
  }
  const int block_m = MlsBlockDims(dst, true).first;
  const int block_k = MlsBlockDims(dst, true).second;
  ICHECK(block_m >= 16 && block_m % 16 == 0 && block_k >= channels &&
         block_k % channels == 0)
      << "TLS B" << element_bits << " destination must be a multiple of 16x"
      << channels;
  ICHECK(block_k % sample_num == 0 && (block_k / sample_num) % channels == 0)
      << "TLS B" << element_bits << ": IC=" << dims[3]
      << ", sample_num=" << sample_num << ", destination K=" << block_k
      << ". Each sample needs a positive multiple of " << channels
      << " K slots; declare destination/fragment/GEMM K as " << channels
      << "*sample_num=" << channels * sample_num
      << " or a larger multiple. Keep the real input IC and align weight K.";
  const int sample_k = block_k / sample_num;
  auto threads = as_const_int(T.thread_bounds->extent);
  ICHECK(threads);
  int warp_m, warp_k, tile_m, tile_k;
  int requested_m = 0, requested_k = 0;
  if (lds_descriptor_.defined()) {
    const auto &desc = lds_descriptor_.value();
    ICHECK(desc->trans && desc->alt == 1 && desc->physical_bits == element_bits)
        << "TLS img2col requires a B" << element_bits
        << " trans=1 alt=1 LDS descriptor";
    requested_m = desc->tile_mn;
    requested_k = desc->tile_k;
  }
  ComputeTlsWarpPartition(block_m, block_k, *threads, T.target, src->dtype,
                          warp_m, warp_k, tile_m, tile_k, requested_m,
                          requested_k);

  // Auto mode retains zero fill unless all pixels and channels are proven
  // valid.
  PrimExpr pixel = on * output_h * output_w + oy * output_w + ox;
  int oob_fill = boundary != 0;
  const bool channel_in_bounds = analyzer->CanProve(
      coffset >= 0 && coffset * channels + sample_k <= dims[3]);
  // Channel padding is part of the logical matrix even if spatial checks
  // were disabled by the caller. Never read the next sample's channel data.
  if (!channel_in_bounds)
    oob_fill = 1;
  if (is_filter) {
    if (boundary == -1 && channel_in_bounds &&
        analyzer->CanProve(on >= 0 && on + block_m <= dims[0]))
      oob_fill = 0;
  } else if (boundary == -1 && channel_in_bounds) {
    PrimExpr last = pixel + block_m - 1;
    PrimExpr first_y = floormod(floordiv(pixel, output_w), output_h);
    PrimExpr last_y = floormod(floordiv(last, output_w), output_h);
    PrimExpr safe = pixel >= 0 && last < dims[0] * output_h * output_w &&
                    floordiv(pixel, output_h * output_w) ==
                        floordiv(last, output_h * output_w);
    // Dynamic sample indices need not force zero fill: check every tap that
    // may occur in this invocation's window. Loop bounds can exclude taps.
    for (int tap = 0; tap < filter_size * filter_size; ++tap) {
      if (analyzer->CanProve(tap < sample_expr ||
                             tap >= sample_expr + sample_num))
        continue;
      const int tap_y = (tap / filter_size) * dilation - padding;
      const int tap_x = (tap % filter_size) * dilation - padding;
      if (tap_x < 0 ||
          !analyzer->CanProve((output_w - 1) * stride + tap_x < dims[2])) {
        safe = make_const(DataType::Bool(), false);
        break;
      }
      safe = safe && first_y * stride + tap_y >= 0 &&
             last_y * stride + tap_y < dims[1];
    }
    if (analyzer->CanProve(safe))
      oob_fill = 0;
  }

  Buffer sb = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  Buffer db = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;
  PrimExpr dst_offset = Integer(0);
  if (dr > 2) {
    if (auto packed = TryGetMlsPackedLeadingElemOffset(
            db, dst_ranges, tile_m, tile_k, true, T.target, element_bits)) {
      dst_offset = packed.value();
    } else {
      Array<PrimExpr> indices;
      for (size_t i = 0; i + 2 < dr; ++i) {
        indices.push_back(dst_ranges[i]->min);
      }
      indices.push_back(Integer(0));
      indices.push_back(Integer(0));
      dst_offset = db.OffsetOf(indices)[0];
    }
  }
  auto size = TryGetMlsDstActualSizeBytes(db, tile_m, tile_k, true, T.target,
                                          element_bits);
  PrimExpr plane_elems = Integer(block_m * block_k);
  if (size) {
    PrimExpr leading_count = Integer(1);
    for (size_t i = 0; i + 2 < dr; ++i)
      leading_count = leading_count * dst->shape[i];
    plane_elems = floordiv(size.value() * 8, leading_count * element_bits);
  }
  std::ostringstream sym;
  sym << "tl::tls::img2col_load_b" << emit_bits << "<";
  for (int dim : template_dims)
    sym << dim << ", ";
  sym << "tl::sequence<" << block_m << ", " << (block_k / k_pack)
      << ">, tl::sequence<" << tile_m << ", " << (tile_k / k_pack) << ">, "
      << warp_m << ", " << warp_k
      << ", tl::hcu_target_enum::" << GetHcuArchString(T.target) << ", "
      << filter_size << ", " << padding << ", " << stride << ", " << dilation
      << ", " << oob_fill << ", " << sample_num << ", " << is_filter << ", "
      << !sample_in_bounds << ", " << bypass_l1 << ">";
  PrimExpr linear_pixel = analyzer->Simplify(pixel);
  // The generic simplifier does not always cancel a mixed-radix decode
  // involving a product of dynamic divisors. Recognize the complete decode
  // only after proving each coordinate and both positive radix extents.
  const PrimExpr batch_coord = analyzer->Simplify(on);
  if (!is_filter) {
    if (const auto *batch = batch_coord.as<FloorDivNode>()) {
      if (analyzer->CanProve(output_h > 0 && output_w > 0) &&
          analyzer->CanProveEqual(batch->b, output_h * output_w) &&
          analyzer->CanProveEqual(ox, floormod(batch->a, output_w)) &&
          analyzer->CanProveEqual(
              oy, floormod(floordiv(batch->a, output_w), output_h)))
        linear_pixel = batch->a;
    }
  }
  Array<PrimExpr> args{
      StringImm(sym.str()), sb.access_ptr(1, DataType::Handle()),
      db.access_ptr(2, DataType::Handle(), 1, dst_offset, plane_elems),
      // Normalize img2col origins before codegen, while the analyzer still
      // knows positive output extents and loop bounds. Passing the linear
      // pixel in X with Y=N=0 is equivalent under the constructor's origin
      // recomposition, and cancels caller-side coordinate div/rem pairs.
      is_filter ? ox : linear_pixel, is_filter ? oy : Integer(0),
      is_filter ? on : Integer(0), coffset, sample_idx,
      Integer(MlsScopedWarpIdOffset(T.thread_bounds, T.target))};
  if (dynamic_nhw) {
    for (size_t i = 0; i < 3; ++i)
      args.push_back(dims[i]);
  }
  Map<String, ObjectRef> ann;
  ann.Set(attr::kAsyncSharedWrite, Integer(1));
  Stmt result =
      Evaluate(Call(DataType::Handle(), builtin::call_extern(), args, ann));
  if (size) {
    Map<String, PrimExpr> sizes;
    sizes.Set(db->data->name_hint, size.value());
    result = AttrStmt(sizes, attr::kMlsActualSizeBytesMap, Integer(0), result);
  }
  // Match other HCU async producers: manual ThreadSync-disabled schedules
  // retain a per-op commit, while pipeline annotations own group control.
  // The template itself emits neither waits nor barriers.
  if (!no_implicit_async_commit_wait_) {
    result = SeqStmt({result, Evaluate(Call(DataType::Handle(),
                                            builtin::ptx_commit_group(), {}))});
  }
  return result;
}

TIR_REGISTER_TL_TILE_OP(TlsImg2ColLoad, hcu_img2col_load)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() { TlsImg2ColLoadNode::RegisterReflection(); }

} // namespace tl
} // namespace tvm
