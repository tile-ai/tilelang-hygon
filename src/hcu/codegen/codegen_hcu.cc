/*!
 * \file target/codegen_hcu.cc
 */

#include "codegen_hcu.h"
#include "arith/pattern_match.h"
#include "backend/common/codegen/codegen_utils.h"
#include "support/check.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/function.h>
#include <tvm/ir/cast.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hcu/distributed/backend.h"
#include "hcu/op/builtin.h"
#include "hcu/target_utils.h"
#include "hcu/utils/gemm_lds_strategy_utils.h"
#include "hcu/utils/mls_boundary.h"
#include "hcu/utils/mls_gemm_dep.h"
#include "op/builtin.h"
#include "op/distributed.h"

namespace tvm {
namespace codegen {

using namespace ffi;
using namespace tirx;

namespace {

class BufferOffsetDependencyChecker : public StmtExprVisitor {
public:
  enum class Kind { kBlock, kThread };

  BufferOffsetDependencyChecker(
      Kind kind, const std::unordered_set<const VarNode *> &block_vars,
      const std::unordered_set<const VarNode *> &thread_vars)
      : kind_(kind), block_vars_(block_vars), thread_vars_(thread_vars) {}

  bool Check(const PrimExpr &expr) {
    found_ = false;
    VisitExpr(expr);
    return found_;
  }

private:
  void VisitExpr_(const VarNode *op) final {
    if (kind_ == Kind::kBlock)
      found_ = found_ || block_vars_.count(op);
    else
      found_ = found_ || thread_vars_.count(op);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (kind_ == Kind::kThread)
      found_ = true;
    StmtExprVisitor::VisitExpr_(op);
  }

  Kind kind_;
  const std::unordered_set<const VarNode *> &block_vars_;
  const std::unordered_set<const VarNode *> &thread_vars_;
  bool found_{false};
};

bool DependsOnBlockIdx(const PrimExpr &expr,
                       const std::unordered_set<const VarNode *> &block_vars,
                       const std::unordered_set<const VarNode *> &thread_vars) {
  return BufferOffsetDependencyChecker(
             BufferOffsetDependencyChecker::Kind::kBlock, block_vars,
             thread_vars)
      .Check(expr);
}

bool DependsOnThreadIdx(
    const PrimExpr &expr, const std::unordered_set<const VarNode *> &block_vars,
    const std::unordered_set<const VarNode *> &thread_vars) {
  return BufferOffsetDependencyChecker(
             BufferOffsetDependencyChecker::Kind::kThread, block_vars,
             thread_vars)
      .Check(expr);
}

struct BufferOffsetSplit {
  PrimExpr block_base;
  PrimExpr residual;
};

// Extract blockIdx-dependent, threadIdx-independent additive terms.  This is
// intentionally syntax-directed: the surrounding buffer annotation is the
// user's safety contract. Only the swizzled SRD clamp needs a range proof.
BufferOffsetSplit SplitAnnotatedBufferOffset(
    const PrimExpr &expr, const std::unordered_set<const VarNode *> &block_vars,
    const std::unordered_set<const VarNode *> &thread_vars) {
  PrimExpr zero = make_zero(expr.dtype());
  if (const auto *add = expr.as<AddNode>()) {
    BufferOffsetSplit lhs =
        SplitAnnotatedBufferOffset(add->a, block_vars, thread_vars);
    BufferOffsetSplit rhs =
        SplitAnnotatedBufferOffset(add->b, block_vars, thread_vars);
    return {lhs.block_base + rhs.block_base, lhs.residual + rhs.residual};
  }
  if (const auto *sub = expr.as<SubNode>()) {
    BufferOffsetSplit lhs =
        SplitAnnotatedBufferOffset(sub->a, block_vars, thread_vars);
    return {lhs.block_base, lhs.residual - sub->b};
  }
  if (const auto *mul = expr.as<MulNode>()) {
    if (!DependsOnBlockIdx(mul->a, block_vars, thread_vars) &&
        !DependsOnThreadIdx(mul->a, block_vars, thread_vars)) {
      BufferOffsetSplit rhs =
          SplitAnnotatedBufferOffset(mul->b, block_vars, thread_vars);
      return {mul->a * rhs.block_base, mul->a * rhs.residual};
    }
    if (!DependsOnBlockIdx(mul->b, block_vars, thread_vars) &&
        !DependsOnThreadIdx(mul->b, block_vars, thread_vars)) {
      BufferOffsetSplit lhs =
          SplitAnnotatedBufferOffset(mul->a, block_vars, thread_vars);
      return {lhs.block_base * mul->b, lhs.residual * mul->b};
    }
  }
  if (DependsOnBlockIdx(expr, block_vars, thread_vars) &&
      !DependsOnThreadIdx(expr, block_vars, thread_vars))
    return {expr, zero};
  return {zero, expr};
}

class InlineIfThenElseAsSelect : public StmtExprMutator {
public:
  PrimExpr Rewrite(PrimExpr expr) { return VisitExpr(expr); }

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (!op->op.same_as(builtin::if_then_else()))
      return StmtExprMutator::VisitExpr_(op);
    ICHECK_EQ(op->args.size(), 3U);
    return Select(VisitExpr(op->args[0]), VisitExpr(op->args[1]),
                  VisitExpr(op->args[2]));
  }
};

// Convert an element-wise vector expression into one scalar lane while
// preserving lazy Select branch evaluation.  Physical vector representation
// remains owned by the HCU codegen.
class VectorLaneScalarizer : public ExprMutator {
public:
  explicit VectorLaneScalarizer(int lane) : lane_(lane) {}

private:
  PrimExpr VisitExpr(const PrimExpr &expr) final {
    PrimExpr result = ExprMutator::VisitExpr(expr);
    if (result.dtype().is_fixed_length_vector())
      return Shuffle::ExtractElement(expr, lane_);
    return result;
  }

  PrimExpr VisitExpr_(const RampNode *op) final {
    PrimExpr base = VisitExpr(op->base);
    PrimExpr stride = VisitExpr(op->stride);
    return base + stride * IntImm(stride.dtype(), lane_);
  }

  PrimExpr VisitExpr_(const BroadcastNode *op) final {
    return VisitExpr(op->value);
  }

  PrimExpr VisitExpr_(const LetNode *op) final {
    return VisitExpr(Substitute(op->body, {{op->var, op->value}}));
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->dtype.is_fixed_length_vector()) {
      if (op->op.same_as(builtin::reinterpret())) {
        ICHECK_EQ(op->args.size(), 1U);
        DataType source_dtype = op->args[0].dtype();
        if (source_dtype.lanes() == op->dtype.lanes() &&
            source_dtype.bits() == op->dtype.bits()) {
          return Call(op->dtype.element_of(), op->op, {VisitExpr(op->args[0])},
                      op->annotations);
        }
        ICHECK_EQ(source_dtype.lanes() * source_dtype.bits(),
                  op->dtype.lanes() * op->dtype.bits())
            << "reinterpret expects source and target to have the same number "
               "of bits";
        DataType result_element_dtype = op->dtype.element_of();
        DataType source_bits_dtype = DataType::UInt(source_dtype.bits());
        DataType result_bits_dtype = DataType::UInt(op->dtype.bits());
        auto as_unsigned_bits = [](PrimExpr value,
                                   DataType unsigned_dtype) -> PrimExpr {
          return value.dtype() == unsigned_dtype
                     ? value
                     : Call(unsigned_dtype, builtin::reinterpret(), {value});
        };
        auto from_unsigned_bits = [](PrimExpr value,
                                     DataType result_dtype) -> PrimExpr {
          return value.dtype() == result_dtype
                     ? value
                     : Call(result_dtype, builtin::reinterpret(), {value});
        };

        if (source_dtype.bits() < op->dtype.bits()) {
          ICHECK_EQ(op->dtype.bits() % source_dtype.bits(), 0);
          int source_lanes_per_result = op->dtype.bits() / source_dtype.bits();
          PrimExpr packed = make_zero(result_bits_dtype);
          for (int i = 0; i < source_lanes_per_result; ++i) {
            int source_lane = lane_ * source_lanes_per_result + i;
            PrimExpr source_value =
                VectorLaneScalarizer(source_lane)(op->args[0]);
            PrimExpr source_bits =
                as_unsigned_bits(source_value, source_bits_dtype);
            PrimExpr widened = Cast(result_bits_dtype, source_bits);
            packed = packed | (widened << IntImm(result_bits_dtype,
                                                 i * source_dtype.bits()));
          }
          return from_unsigned_bits(packed, result_element_dtype);
        }

        ICHECK_EQ(source_dtype.bits() % op->dtype.bits(), 0);
        int result_lanes_per_source = source_dtype.bits() / op->dtype.bits();
        int source_lane = lane_ / result_lanes_per_source;
        int bit_offset =
            (lane_ % result_lanes_per_source) * result_element_dtype.bits();
        PrimExpr source_value = VectorLaneScalarizer(source_lane)(op->args[0]);
        PrimExpr source_bits =
            as_unsigned_bits(source_value, source_bits_dtype);
        PrimExpr shifted = source_bits >> IntImm(source_bits_dtype, bit_offset);
        PrimExpr narrowed = Cast(result_bits_dtype, shifted);
        return from_unsigned_bits(narrowed, result_element_dtype);
      }

      Array<PrimExpr> args;
      args.reserve(op->args.size());
      for (const PrimExpr &arg : op->args)
        args.push_back(VisitExpr(arg));
      if (op->op.same_as(builtin::call_pure_extern()) ||
          op->op.same_as(builtin::call_extern()))
        return Call(op->dtype.element_of(), op->op, args, op->annotations);
      if (op->op.same_as(tl::add2()))
        return args[0] + args[1];
      if (op->op.same_as(tl::sub2()))
        return args[0] - args[1];
      if (op->op.same_as(tl::mul2()))
        return args[0] * args[1];
      if (op->op.same_as(tl::fma2()))
        return args[0] * args[1] + args[2];
      if (op->op.same_as(tl::max2()))
        return Select(args[0] > args[1], args[0], args[1]);
      if (op->op.same_as(tl::min2()))
        return Select(args[0] < args[1], args[0], args[1]);
      if (op->op.same_as(tl::abs2())) {
        if (args[0].dtype().is_bfloat16())
          return Call(args[0].dtype(), builtin::call_pure_extern(),
                      {StringImm("__habs"), args[0]});
        PrimExpr zero = make_zero(args[0].dtype());
        return Select(args[0] >= zero, args[0], -args[0]);
      }
    }
    return ExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const ShuffleNode *op) final {
    int output_lane = op->dtype.is_scalar() ? 0 : lane_;
    ICHECK_LT(output_lane, op->indices.size());
    const int64_t *index = as_const_int(op->indices[output_lane]);
    ICHECK(index) << "Vector select scalarization requires constant Shuffle "
                     "indices: "
                  << GetRef<Shuffle>(op);
    int64_t source_lane = *index;
    for (const PrimExpr &vector : op->vectors) {
      ICHECK(!vector.dtype().is_scalable_vector());
      int lanes = vector.dtype().lanes();
      if (source_lane < lanes) {
        if (vector.dtype().is_scalar()) {
          ICHECK_EQ(source_lane, 0);
          return VisitExpr(vector);
        }
        return VectorLaneScalarizer(static_cast<int>(source_lane))(vector);
      }
      source_lane -= lanes;
    }
    ICHECK(false) << "Shuffle index out of range: " << GetRef<Shuffle>(op);
    return PrimExpr();
  }

  PrimExpr VisitExpr_(const CastNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    DataType dtype =
        op->dtype.is_fixed_length_vector() ? op->dtype.element_of() : op->dtype;
    return value.dtype() == dtype ? value : Cast(dtype, value);
  }

  int lane_;
};

bool IsValidCPAsyncTransferBytes(int64_t bytes) {
  return bytes == 4 || bytes == 8 || bytes == 16;
}

struct Fp4PackedVectorDesc {
  int lanes;
  std::string c_type;
};

Fp4PackedVectorDesc GetFp4PackedVectorDesc(int lanes) {
  switch (lanes) {
  case 2:
    return {lanes, "uint8_t"};
  case 4:
    return {lanes, "int16_t"};
  case 8:
    return {lanes, "int"};
  case 16:
    return {lanes, "int2"};
  case 32:
    return {lanes, "tl::uint8x16_t"};
  default:
    LOG(FATAL) << "HCU fp4 packed vector load/store only supports lanes 2, "
                  "4, 8, 16, or 32; got lanes="
               << lanes;
  }
  return {};
}

bool CanProveMultiple(const PrimExpr &base, int multiple) {
  arith::ModularSet me = arith::Analyzer().modular_set(base);
  return me->coeff % multiple == 0 && me->base % multiple == 0;
}

bool IsFp4PackedVectorStore(DataType value_dtype, DataType element_dtype) {
  return element_dtype.is_float4_e2m1fn() && element_dtype.is_scalar() &&
         value_dtype.lanes() > 1 && value_dtype.element_of() == element_dtype;
}

bool CanStoreValueAsBufferVector(DataType value_dtype, DataType element_dtype) {
  if (IsFp4PackedVectorStore(value_dtype, element_dtype)) {
    return true;
  }
  return (element_dtype.lanes() == 1)
             ? (value_dtype.element_of() == element_dtype.element_of())
             : (value_dtype.lanes() == element_dtype.lanes());
}

enum RealABTypeId : unsigned {
  FP8_FP8,
  FP8_BF8,
  FP8_FP6,
  FP8_BF6,
  FP8_FP4,
  BF8_FP8,
  BF8_BF8,
  BF8_FP6,
  BF8_BF6,
  BF8_FP4,
  FP6_FP8,
  FP6_BF8,
  FP6_FP6,
  FP6_BF6,
  FP6_FP4,
  BF6_FP8,
  BF6_BF8,
  BF6_FP6,
  BF6_BF6,
  BF6_FP4,
  FP4_FP8,
  FP4_BF8,
  FP4_FP6,
  FP4_BF6,
  FP4_FP4,
};

enum class RealABType : unsigned {
  kFP8 = 0,
  kBF8 = 1,
  kFP6 = 2,
  kBF6 = 3,
  kFP4 = 4,
};

bool HasPrefix(const std::string &value, const std::string &prefix) {
  return value.rfind(prefix, 0) == 0;
}

RealABType GetF8F6F4OperandType(const std::string &dtype) {
  if (HasPrefix(dtype, "float8_e4m3")) {
    return RealABType::kFP8;
  }
  if (HasPrefix(dtype, "float8_e5m2")) {
    return RealABType::kBF8;
  }
  if (HasPrefix(dtype, "float6_e2m3fn")) {
    return RealABType::kFP6;
  }
  if (HasPrefix(dtype, "float6_e3m2fn")) {
    return RealABType::kBF6;
  }
  if (HasPrefix(dtype, "float4_e2m1fn") ||
      HasPrefix(dtype, "float4_e2m1_unpacked") ||
      HasPrefix(dtype, "custom[float4_e2m1_unpacked]")) {
    return RealABType::kFP4;
  }
  LOG(FATAL) << "Unsupported f8f6f4 MMAC operand dtype: " << dtype;
  return RealABType::kFP4;
}

int GetF8F6F4RealABTypeId(const std::string &a_dtype,
                          const std::string &b_dtype) {
  constexpr int kRealABTypeCount = 5;
  int a_type = static_cast<int>(GetF8F6F4OperandType(a_dtype));
  int b_type = static_cast<int>(GetF8F6F4OperandType(b_dtype));
  return a_type * kRealABTypeCount + b_type;
}

std::optional<std::string>
GetStringImmAnnotation(const ffi::Map<ffi::String, ObjectRef> &annotations,
                       const char *key) {
  auto it = annotations.find(key);
  if (it == annotations.end()) {
    return std::nullopt;
  }
  if (const auto *str = (*it).second.as<StringImmNode>()) {
    return str->value;
  }
  LOG(FATAL) << "Annotation " << key << " must be a StringImm";
  return std::nullopt;
}

std::optional<DataType> GetAccessPtrElementType(const PrimExpr &expr) {
  const auto *ptr_call = expr.as<CallNode>();
  if (ptr_call == nullptr) {
    return std::nullopt;
  }
  if (ptr_call->op.same_as(builtin::address_of())) {
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load) << "address_of arg must be BufferLoad";
    return buffer_load->buffer->dtype;
  }
  if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
    ICHECK(!ptr_call->args.empty());
    return ptr_call->args[0].dtype();
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(ptr_call->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load) << "tl.access_ptr arg0 must be BufferLoad";
    return buffer_load->buffer->dtype;
  }
  return std::nullopt;
}

PrimExpr GetBufferLoadLinearizedOffset(const BufferLoadNode *load) {
  PrimExpr offset = make_zero(load->indices[0].dtype());
  PrimExpr stride = make_const(load->indices[0].dtype(), 1);
  for (int i = static_cast<int>(load->buffer->shape.size()) - 1; i >= 0; --i) {
    PrimExpr index = load->indices[i];
    if (const auto *ramp = index.as<RampNode>())
      index = ramp->base;
    offset = offset + index * stride;
    stride = stride * load->buffer->shape[i];
  }
  return offset;
}

struct CPAsyncSourceInfo {
  const VarNode *buffer_var{nullptr};
  DataType elem_type;
  PrimExpr element_offset;
  std::optional<int> struct_stride_byte_bit;
};

struct CPAsyncDestinationInfo {
  Var buffer_var;
  DataType elem_type;
  PrimExpr element_offset;
};

std::optional<CPAsyncSourceInfo> GetCPAsyncSourceInfo(const PrimExpr &expr) {
  const auto *ptr_call = expr.as<CallNode>();
  if (!ptr_call)
    return std::nullopt;
  if (ptr_call->op.same_as(builtin::address_of())) {
    const auto *load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(load);
    return CPAsyncSourceInfo{load->buffer->data.get(),
                             load->buffer->dtype.element_of(),
                             GetBufferLoadLinearizedOffset(load)};
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    const auto *load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(load);
    return CPAsyncSourceInfo{load->buffer->data.get(),
                             load->buffer->dtype.element_of(),
                             GetBufferLoadLinearizedOffset(load)};
  }
  if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
    const auto *var = ptr_call->args[1].as<VarNode>();
    ICHECK(var);
    auto elem_type = GetAccessPtrElementType(expr);
    ICHECK(elem_type.has_value());
    return CPAsyncSourceInfo{var, elem_type.value().element_of(),
                             ptr_call->args[2]};
  }
  return std::nullopt;
}

std::optional<CPAsyncDestinationInfo>
GetCPAsyncDestinationInfo(const PrimExpr &expr) {
  const auto *ptr_call = expr.as<CallNode>();
  if (!ptr_call)
    return std::nullopt;
  const BufferLoadNode *load =
      ptr_call->args.empty() ? nullptr : ptr_call->args[0].as<BufferLoadNode>();
  if (!load && ptr_call->op.same_as(builtin::tvm_access_ptr())) {
    const auto *var = ptr_call->args[1].as<VarNode>();
    auto elem_type = GetAccessPtrElementType(expr);
    if (!var || !elem_type.has_value())
      return std::nullopt;
    return CPAsyncDestinationInfo{
        GetRef<Var>(var), elem_type.value().element_of(), ptr_call->args[2]};
  }
  if (!load)
    return std::nullopt;

  return CPAsyncDestinationInfo{load->buffer->data,
                                load->buffer->dtype.element_of(),
                                GetBufferLoadLinearizedOffset(load)};
}

int GetTileLangCPAsyncTransferBytes(const CallNode *op) {
  ICHECK(op->args.size() == 3 || op->args.size() == 4 || op->args.size() == 6)
      << "HCU async copy expects 3, 4, or 6 arguments";
  const auto *num_elems_imm = op->args[2].as<IntImmNode>();
  ICHECK(num_elems_imm) << "tl::ptx_cp_async num_elems must be IntImm, but got "
                        << op->args[2];
  int64_t num_elems = num_elems_imm->value;
  ICHECK_GT(num_elems, 0);

  auto dst_elem_type = GetAccessPtrElementType(op->args[0]);
  auto src_elem_type = GetAccessPtrElementType(op->args[1]);
  ICHECK(dst_elem_type.has_value() && src_elem_type.has_value())
      << "tl::ptx_cp_async expects address_of, tl.access_ptr, or "
         "tvm_access_ptr operands";

  int64_t dst_total_bits =
      num_elems * dst_elem_type.value().bits() * dst_elem_type.value().lanes();
  int64_t src_total_bits =
      num_elems * src_elem_type.value().bits() * src_elem_type.value().lanes();
  ICHECK_EQ(dst_total_bits, src_total_bits)
      << "tl::ptx_cp_async requires src/dst transfer widths to match, but got "
      << dst_total_bits << " vs " << src_total_bits << " bits";
  ICHECK_EQ(dst_total_bits % 8, 0)
      << "tl::ptx_cp_async requires byte-aligned transfers, but got "
      << dst_total_bits << " bits";

  int64_t total_bytes = dst_total_bits / 8;
  ICHECK(IsValidCPAsyncTransferBytes(total_bytes))
      << "tl::ptx_cp_async requires a final PTX byte width in {4, 8, 16}, but "
         "got "
      << total_bytes;
  return static_cast<int>(total_bytes);
}

/// CK buffer templates use raw ``unsigned short`` for bf16; LDS/MMAC use
/// ``bfloat16_t`` (__bf16).
std::string HcuCkTemplateElemType(DataType dtype) {
  DataType elem_type = dtype.element_of();
  int elem_bits = elem_type.bits();
  if (elem_type.is_float4_e2m1fn()) {
    switch (dtype.lanes()) {
    case 2:
      // CK's byte-load implementation accepts int8_t, not uint8_t. The
      // packed FP4 byte is bit-reinterpreted, so signedness is immaterial.
      return "int8_t";
    case 4:
      return "uint16_t";
    case 8:
      return "tl::uint8x4_t";
    case 16:
      return "tl::uint8x8_t";
    case 32:
      return "tl::uint8x16_t";
    default:
      LOG(FATAL) << "HCU fp4 buffer ops only support lanes 2, 4, 8, 16, or "
                    "32; got lanes="
                 << dtype.lanes();
    }
  }
  if (elem_bits == 8) {
    if (elem_type.is_float8_e4m3fn() || elem_type.is_float8_e4m3fnuz() ||
        elem_type.is_float8_e4m3() ||
        elem_type.code() == DataType::kFloat8_e4m3b11fnuz) {
      return "tl::fp8_t";
    }
    if (elem_type.is_float8_e5m2() || elem_type.is_float8_e5m2fnuz() ||
        elem_type.code() == DataType::kFloat8_e5m2) {
      return "tl::bf8_t";
    }
    return "int8_t";
  }
  if (elem_bits == 16) {
    return elem_type.is_bfloat16() ? "unsigned short" : "half_t";
  }
  if (elem_bits == 32) {
    return "float";
  }
  if (elem_bits == 64) {
    return "double";
  }
  LOG(FATAL) << "Unsupported HCU CK element bits: " << elem_bits;
  return "";
}

/// CK **src** pointers (`const T*`): special-case bf16/i64 mappings, and always
/// cast generic pointers to `const T*` (some HCU paths materialize tensor
/// handles as `void*`).
std::string HcuCkBufferSrcPtrExpr(DataType dtype,
                                  const std::string &wave_ptr_expr) {
  return "reinterpret_cast<const " + HcuCkTemplateElemType(dtype) + "*>(" +
         wave_ptr_expr + ")";
}

/// CK **dst** pointers (`T*`): `reinterpret_cast<unsigned short*>` for
/// `bfloat16_t`, else C-style cast to element pointer, e.g. `(float*)buf`.
std::string HcuCkBufferDstPtrExpr(DataType dtype,
                                  const std::string &wave_ptr_expr) {
  return "reinterpret_cast<" + HcuCkTemplateElemType(dtype) + "*>(" +
         wave_ptr_expr + ")";
}

} // namespace

static std::string GetFP8Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "_2";
  } else if (lanes == 4) {
    vec = "_4";
  } else if (lanes == 8) {
    vec = "_8";
  } else if (lanes == 16) {
    vec = "_16";
  } else {
    LOG(FATAL) << "Only support scalar and vector types of width (2, 4, 8, 16) "
                  "for FP8";
  }
  if (type.is_float8_e4m3fn() || type.is_float8_e4m3fnuz() ||
      type.is_float8_e4m3() || type.code() == DataType::kFloat8_e4m3b11fnuz) {
    stream << "fp8_e4" << vec << "_t";
  } else if (type.is_float8_e5m2() || type.is_float8_e5m2fnuz() ||
             type.code() == DataType::kFloat8_e5m2) {
    stream << "fp8_e5" << vec << "_t";
  } else if (type.code() == DataType::kFloat8_e8m0fnu) {
    stream << "fp8_e8" << vec << "_t";
  } else {
    LOG(FATAL) << "Unsupported FP8 type in HCU codegen: " << type;
  }
  return stream.str();
}

/*!
 * \brief Replace patterns with replacement strings.
 * \note should use std::format instead when codebase is ported to C++20.
 */
class Replacer {
public:
  void register_rule(const std::string &pattern,
                     const std::string &replacement) {
    _rules.emplace_back(pattern, replacement);
  }
  std::string rewrite(std::string str) {
    for (auto &&rule : _rules) {
      auto [pattern, replacement] = rule;
      size_t len = pattern.size();
      size_t new_len = replacement.size();
      size_t pos = str.find(pattern);
      while (pos != std::string::npos) {
        str = str.replace(pos, len, replacement);
        pos = str.find(pattern, pos + new_len);
      }
    }
    return str;
  }
  void empty_rules() { _rules.clear(); }

private:
  std::vector<std::pair<std::string, std::string>> _rules;
};

CodeGenTileLangHCU::CodeGenTileLangHCU() { restrict_keyword_ = "__restrict__"; }

void CodeGenTileLangHCU::Init(bool output_ssa) {
  CodeGenC::Init(output_ssa);
  uses_distributed_metadata_ = false;
}

void CodeGenTileLangHCU::PrintFuncPrefix(std::ostream &os) {
  os << "extern \"C\" __global__ ";
}

class LaunchConfigExtractor : public tirx::StmtVisitor {
private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->var->name_hint == "threadIdx.x" ||
          iv->thread_tag == "threadIdx.x") {
        threadIdx_x_ext = op->value;
      } else if (iv->var->name_hint == "threadIdx.y" ||
                 iv->thread_tag == "threadIdx.y") {
        threadIdx_y_ext = op->value;
      } else if (iv->var->name_hint == "threadIdx.z" ||
                 iv->thread_tag == "threadIdx.z") {
        threadIdx_z_ext = op->value;
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

public:
  PrimExpr threadIdx_x_ext = Integer(1);
  PrimExpr threadIdx_y_ext = Integer(1);
  PrimExpr threadIdx_z_ext = Integer(1);
};

// TODO: Add a optimization pass to identify eligible direct_to_lds buffer store
//       patterns instead of performing check here.
bool CodeGenTileLangHCU::StoreWouldEmitLDSBufferOp(
    const BufferStoreNode *buffer_store) const {
  const auto *buffer_load = buffer_store->value.as<BufferLoadNode>();
  const auto *dst_var = buffer_store->buffer->data.get();
  // Same as TryToEmitLDSBufferOp: count + lookup. Use at() (const map has no
  // []).
  if (buffer_load == nullptr || !direct_to_lds_map_.count(dst_var) ||
      !direct_to_lds_map_.at(dst_var))
    return false;
  auto src_scope = GetPtrStorageScope(buffer_load->buffer->data);
  auto dst_scope = GetPtrStorageScope(buffer_store->buffer->data);
  int read_bytes = buffer_load->dtype.bits() * buffer_load->dtype.lanes() / 8;
  return src_scope == "global" &&
         (dst_scope == "shared" || dst_scope == "shared.dyn") &&
         (read_bytes == 4 || read_bytes == 8 || read_bytes == 16);
}

bool CodeGenTileLangHCU::TryToEmitLDSBufferOp(
    const BufferStoreNode *buffer_store) {
  if (!StoreWouldEmitLDSBufferOp(buffer_store))
    return false;
  const auto *buffer_load = buffer_store->value.as<BufferLoadNode>();
  ICHECK(buffer_load != nullptr);

  DataType value_dtype = buffer_store->value.dtype();
  auto store_desc = GetBufferDesc(value_dtype, buffer_store->buffer.get(),
                                  buffer_store->indices[0], false);
  auto load_desc = GetBufferDesc(buffer_load->dtype, buffer_load->buffer.get(),
                                 buffer_load->indices[0], false);
  std::string lds_base =
      HcuCkBufferDstPtrExpr(value_dtype, store_desc.wave_ptr);
  std::string global_base =
      HcuCkBufferSrcPtrExpr(buffer_load->dtype, load_desc.wave_ptr);
  PrintIndent();
  stream << "ck::hcu_direct_load_global_to_lds<"
         << HcuCkTemplateElemType(buffer_load->dtype) << ", "
         << value_dtype.lanes() << ", false>(" << global_base
         << ", "                      // global_base_ptr
         << load_desc.offset << ", "  // global_offset (in elements)
         << lds_base << ", "          // lds_base_ptr
         << store_desc.offset << ", " // lds_offset (in elements)
         << "true, "                  // is_valid
         << load_desc.element_space_size
         << ", "     // src_element_space_size (in elements)
         << "0);\n"; // wave_lds_wrap_offset

  return true;
}

void CodeGenTileLangHCU::PrintExtraAttrs(const PrimFunc &f, std::ostream &os) {
  if (auto waves = f->GetAttr<Integer>(tl::attr::kHcuWdraWavesPerTg)) {
    stream << " __attribute__((hcu_wdra_waves_per_tg(" << waves.value()->value
           << ")))";
  }
  if (auto slots = f->GetAttr<Integer>(tl::attr::kHcuScaleBufferSize)) {
    enable_scale_buffer_ = true;
    stream << " __attribute__((hcu_scale_buffer_size(" << slots.value()->value
           << ")))";
  }
  LaunchConfigExtractor extractor;
  extractor(f->body);
  arith::Analyzer analyzer;
  PrimExpr threadIdx_ext =
      analyzer.Simplify(extractor.threadIdx_x_ext * extractor.threadIdx_y_ext *
                        extractor.threadIdx_z_ext);
  if (const IntImmNode *const threadIdx_ext_int =
          threadIdx_ext.as<IntImmNode>()) {
    if (threadIdx_ext_int->value == 1) {
      // unable to extract the number of threads per block, hence directly
      // return
      return;
    }
    stream << " __launch_bounds__(" << threadIdx_ext_int->value << ")";
  }
}

bool CodeGenTileLangHCU::TryEmitDistributedCall(const Call &call,
                                                std::ostream &os) {
  enum class DistributedCallKind {
    kRank,
    kNumRanks,
    kBlockGet,
    kSignalOp,
    kSignalWait
  };
  const auto *op = call.get();
  DistributedCallKind kind;
  if (op->op.same_as(tl::get_rank())) {
    kind = DistributedCallKind::kRank;
  } else if (op->op.same_as(tl::get_num_ranks())) {
    kind = DistributedCallKind::kNumRanks;
  } else if (op->op.same_as(tl::get_block())) {
    kind = DistributedCallKind::kBlockGet;
  } else if (op->op.same_as(tl::signal_op())) {
    kind = DistributedCallKind::kSignalOp;
  } else if (op->op.same_as(tl::signal_wait_until())) {
    kind = DistributedCallKind::kSignalWait;
  } else {
    return false;
  }

  const auto &backend = tl::hcu::GetHcuDistributedBackend(target_);
  const auto capability =
      kind == DistributedCallKind::kBlockGet
          ? tl::hcu::DistributedCapability::kBlockRemoteGet
      : (kind == DistributedCallKind::kSignalOp ||
         kind == DistributedCallKind::kSignalWait)
          ? tl::hcu::DistributedCapability::kSignal
          : tl::hcu::DistributedCapability::kRankAndWorldSize;
  tl::hcu::RequireDistributedCapability(backend, capability);
  switch (kind) {
  case DistributedCallKind::kRank:
    os << backend.EmitRankExpr();
    break;
  case DistributedCallKind::kNumRanks:
    os << backend.EmitNumRanksExpr();
    break;
  case DistributedCallKind::kBlockGet: {
    ICHECK_EQ(op->args.size(), 4U);
    const std::string src = PrintExpr(op->args[0]);
    const std::string dst = PrintExpr(op->args[1]);
    const std::string size = PrintExpr(op->args[2]);
    const std::string src_pe = PrintExpr(op->args[3]);
    os << backend.EmitBlockGetExpr(src, dst, size, src_pe);
    break;
  }
  case DistributedCallKind::kSignalOp:
  case DistributedCallKind::kSignalWait: {
    const bool is_signal_op = kind == DistributedCallKind::kSignalOp;
    ICHECK_EQ(op->args.size(), is_signal_op ? 4U : 3U);
    const auto *operation = op->args[is_signal_op ? 2 : 1].as<IntImmNode>();
    if (operation == nullptr || operation->value < 0 ||
        operation->value > (is_signal_op ? 1 : 5)) {
      TVM_FFI_THROW(ValueError)
          << (is_signal_op ? "signal_op" : "signal_wait_until")
          << " requires a supported compile-time operation";
    }
    const std::string address = PrintExpr(op->args[0]);
    const std::string value = PrintExpr(op->args[is_signal_op ? 1 : 2]);
    const std::string peer = is_signal_op ? PrintExpr(op->args[3]) : "";
    os << (is_signal_op ? "tl::distributed_signal_op<"
                        : "tl::distributed_signal_wait_until<")
       << operation->value << ">(" << address << ", " << value;
    if (is_signal_op) {
      os << ", " << peer;
    }
    os << ")";
    break;
  }
  }
  uses_distributed_metadata_ = true;
  return true;
}

void CodeGenTileLangHCU::EmitDistributedDeclarations(std::ostream &os) {
  if (!uses_distributed_metadata_) {
    return;
  }
  os << "// tilelang_distributed_metadata: 1\n";
  const auto &backend = tl::hcu::GetHcuDistributedBackend(target_);
  os << backend.DeviceIncludes();
  os << backend.ModulePreamble();
}

std::string CodeGenTileLangHCU::Finish() {
  decl_stream << "#include <hip/hip_runtime.h>\n";

  EmitDistributedDeclarations(decl_stream);

  if (enable_fp8_) {
    decl_stream << "#include <tl_templates/hcu/hcu_fp8.h>\n";
  }
  if (enable_scaled_cast_) {
    decl_stream << "#include <tl_templates/hcu/scaled_cast.h>\n";
  }

  if (need_hiprand_kernel_h_) {
    decl_stream << "#include <hiprand/hiprand_kernel.h>\n";
  }

  decl_stream << "#include <tl_templates/hcu/atomic.h>\n";
  if (enable_gemm_mls_) {
    decl_stream << "#include <tl_templates/hcu/mls/tilelang_mls_base.hpp>\n";
    decl_stream << "#include <tl_templates/hcu/gemm_mls.h>\n";
  } else {
    decl_stream << "#include <tl_templates/hcu/gemm.h>\n";
  }
  if (enable_ds_read_vector_) {
    decl_stream
        << "#include <tl_templates/hcu/mls/tilelang_ds_read_format.hpp>\n";
  }
  decl_stream << "#include <tl_templates/hcu/copy.h>\n";
  if (enable_tls_) {
    decl_stream << "#include <tl_templates/hcu/tls/tls_img2col.hpp>\n";
  }
  if (enable_cache_warmup_) {
    decl_stream << "#include <tl_templates/hcu/cache_warmup.h>\n";
  }
  decl_stream << "#include <tl_templates/hcu/reduce.h>\n";
  decl_stream << "#include <tl_templates/hcu/scan.h>\n";
  decl_stream << "#include <tl_templates/hcu/threadblock_swizzle.h>\n";
  decl_stream << "#include <tl_templates/hcu/debug.h>\n";
  decl_stream << "#include <tl_templates/hcu/barrier.h>\n";
  if (enable_scale_buffer_) {
    decl_stream << "#include <tl_templates/hcu/scale/scale_buffer.hpp>\n";
  }
  if (!scale_layout_functors_.empty()) {
    std::vector<std::string> names;
    names.reserve(scale_layout_functors_.size());
    for (const auto &entry : scale_layout_functors_) {
      names.push_back(entry.first);
    }
    std::sort(names.begin(), names.end());
    for (const auto &name : names) {
      decl_stream << scale_layout_functors_.at(name);
    }
  }
  decl_stream << "\n";
  return CodeGenC::Finish();
}

int GetWrapAnnotation(const CallNode *call, const char *key) {
  auto value = call->annotations.Get(key);
  if (!value)
    return 0;
  const auto *imm = value.value().as<IntImmNode>();
  ICHECK(imm) << key << " must be IntImm";
  return static_cast<int>(imm->value);
}

std::string ApplyCPAsyncLdsWrap(const CallNode *op, const Target &target,
                                std::string dst,
                                std::string annotated_wrap_index = "") {
  const int wrap_offset = GetWrapAnnotation(op, "wrap_offset");
  const int wrap_idx_mask = GetWrapAnnotation(op, "wrap_idx_mask");
  ICHECK_EQ(wrap_offset != 0, wrap_idx_mask != 0)
      << "wrap_offset and wrap_idx_mask must be enabled together";
  if (wrap_offset == 0)
    return dst;

  const tl::HcuLdsWrapConfig wrap_config =
      tl::TargetHcuGetLdsWrapConfig(target);
  ICHECK(wrap_config.encoding != tl::HcuLdsWrapEncoding::kNone)
      << "LDS wrap encoding is not defined for "
      << tl::GetHcuArchString(target);
  std::string wrap_index;
  if (annotated_wrap_index.empty()) {
    wrap_index =
        "((((int)threadIdx.x) >> 6) & " + std::to_string(wrap_idx_mask) + ")";
  } else {
    wrap_index = "((" + annotated_wrap_index + ") & " +
                 std::to_string(wrap_idx_mask) + ")";
  }
  std::string dword_offset =
      "(" + wrap_index + " * " + std::to_string(wrap_offset) + ")";
  std::string encoded_field;
  switch (wrap_config.encoding) {
  case tl::HcuLdsWrapEncoding::kFourDword:
    ICHECK_EQ(wrap_offset % 4, 0)
        << "BMZ LDS wrap requires a 4-dword-aligned physical shift";
    encoded_field =
        "(" + wrap_index + " * " + std::to_string(wrap_offset / 4) + ")";
    break;
  case tl::HcuLdsWrapEncoding::kHybridFourAndOneDword:
    encoded_field =
        "((" + dword_offset + " / 4) | ((" + dword_offset + " % 4) << 3))";
    break;
  case tl::HcuLdsWrapEncoding::kOneDword:
    encoded_field = dword_offset;
    break;
  case tl::HcuLdsWrapEncoding::kNone:
    ICHECK(false) << "Unreachable LDS wrap encoding";
  }
  return "reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(" + dst +
         ") | static_cast<uint64_t>((" + encoded_field + ") << " +
         std::to_string(wrap_config.field_shift) + "))";
}

void CodeGenTileLangHCU::EmitCPAsyncResource(
    const VarNode *source_var, const HoistedCPAsyncResource &resource) {
  PrintIndent();
  stream << "const int32x4_t " << resource.name << " = tl::";
  if (resource.cache_swizzle_stride.has_value()) {
    stream << "make_wave_buffer_resource_cache_swizzle("
           << "reinterpret_cast<const void *>(" << GetVarID(source_var)
           << "), 0xfffffffcu, " << resource.cache_swizzle_stride.value()
           << ");\n";
  } else {
    stream << "make_wave_buffer_resource("
           << "reinterpret_cast<const void *>(" << GetVarID(source_var)
           << "), 0xfffffffcu);\n";
  }
}

void CodeGenTileLangHCU::EmitCPAsyncIdxenResource(
    const VarNode *source_var, const HoistedCPAsyncIdxenResource &resource) {
  PrintIndent();
  stream << "const int32x4_t " << resource.name
         << " = tl::make_wave_buffer_resource<"
         << resource.struct_stride_byte_bit
         << ">(reinterpret_cast<const void *>(" << GetVarID(source_var)
         << "), 0xfffffffcu);\n";
}

void CodeGenTileLangHCU::EmitHoistedCPAsyncResources(const PrimFunc &func) {
  cp_async_resource_var_names_.clear();
  cp_async_idxen_resource_var_names_.clear();
  cp_async_resources_to_emit_.clear();
  cp_async_idxen_resources_to_emit_.clear();
  cp_async_idxen_lds_bases_to_emit_.clear();
  cp_async_idxen_lds_base_uses_.clear();
  std::vector<CPAsyncSourceInfo> normal_sources;
  std::vector<CPAsyncSourceInfo> idxen_sources;
  std::unordered_map<const VarNode *, int64_t> cache_swizzle_strides;
  std::unordered_set<const VarNode *> function_params;
  for (const Var &param : func->params)
    function_params.insert(param.get());

  auto resource_base_name = [&](const VarNode *source_var) {
    if (function_params.count(source_var))
      return GetVarID(source_var);
    return static_cast<std::string>(source_var->name_hint);
  };

  struct SharedAliasInfo {
    Var root;
    int64_t byte_offset;
  };
  std::unordered_map<Var, SharedAliasInfo, ObjectPtrHash, ObjectPtrEqual>
      shared_aliases;
  Optional<Var> thread_x;
  int64_t thread_x_extent = 0;

  PostOrderVisit(func->body, [&](const ObjectRef &object) {
    if (const auto *attr = object.as<AttrStmtNode>()) {
      if (attr->attr_key == tirx::attr::thread_extent) {
        const auto *iter_var = attr->node.as<IterVarNode>();
        if (iter_var && iter_var->thread_tag == "threadIdx.x") {
          thread_x = iter_var->var;
          if (const auto *extent = attr->value.as<IntImmNode>())
            thread_x_extent = extent->value;
        }
      }
      return;
    }
    const auto *bind = object.as<BindNode>();
    if (!bind)
      return;
    const auto *value = bind->value.as<CallNode>();
    if (!value || !value->op.same_as(builtin::handle_add_byte_offset()) ||
        value->args.size() != 2U)
      return;
    const auto *root = value->args[0].as<VarNode>();
    const auto *offset = value->args[1].as<IntImmNode>();
    if (!root || !offset)
      return;
    shared_aliases.emplace(bind->var,
                           SharedAliasInfo{GetRef<Var>(root), offset->value});
  });

  struct LdsBaseGroup {
    Var root;
    int transaction_bytes{0};
    int wrap_offset{0};
    int wrap_idx_mask{0};
    int64_t base_alias_offset{0};
    Var base_alias;
    Call base_call;
    std::vector<std::pair<Call, int64_t>> calls;
  };
  std::vector<LdsBaseGroup> lds_groups;

  const tl::HcuLdsWrapConfig wrap_config =
      tl::TargetHcuGetLdsWrapConfig(target_);
  arith::Analyzer analyzer;

  PostOrderVisit(func->body, [&](const ObjectRef &object) {
    const auto *call = object.as<CallNode>();
    if (!call || (!call->op.same_as(tl::ptx_cp_async()) &&
                  !call->op.same_as(tl::hcu_cp_async_idxen())))
      return;
    auto source = GetCPAsyncSourceInfo(call->args[1]);
    ICHECK(source.has_value()) << "Unable to identify HCU async-copy source";
    if (auto value =
            call->annotations.Get(tl::attr::kHcuBufferCacheSwizzleStride)) {
      const auto *stride = value.value().as<IntImmNode>();
      ICHECK(stride && stride->value > 0);
      auto [it, inserted] =
          cache_swizzle_strides.emplace(source->buffer_var, stride->value);
      ICHECK(inserted || it->second == stride->value)
          << "Conflicting cache-swizzle strides for one async-copy source";
    }
    if (call->op.same_as(tl::hcu_cp_async_idxen())) {
      ICHECK_EQ(call->args.size(), 6U);
      const auto *struct_stride_byte_bit = call->args[5].as<IntImmNode>();
      ICHECK(struct_stride_byte_bit);
      if (!cp_async_idxen_resource_var_names_.count(source->buffer_var)) {
        source->struct_stride_byte_bit =
            static_cast<int>(struct_stride_byte_bit->value);
        cp_async_idxen_resource_var_names_[source->buffer_var] =
            name_supply_->FreshName(resource_base_name(source->buffer_var) +
                                    "_cp_async_idxen_resource");
        idxen_sources.push_back(*source);
      }

      // A transaction-dependent LDS wrap cannot be folded into one base
      // pointer hoisted outside the copy loop. Keep the per-call pointer path;
      // the idxen source resource remains hoisted as usual.
      if (call->annotations.Get(tl::attr::kHcuLdsWrapIndex))
        return;

      // Hoist only destinations where adjacent lanes write adjacent
      // transactions. More general pointer expressions keep the old path.
      const int transaction_bytes = GetTileLangCPAsyncTransferBytes(call);
      if (!thread_x.defined() ||
          !IsValidCPAsyncTransferBytes(transaction_bytes))
        return;
      auto destination = GetCPAsyncDestinationInfo(call->args[0]);
      if (!destination.has_value())
        return;
      auto alias = shared_aliases.find(destination->buffer_var);
      if (alias == shared_aliases.end())
        return;
      const int elem_bytes = destination->elem_type.bits() / 8;
      if (elem_bytes <= 0 || transaction_bytes % elem_bytes != 0)
        return;
      PrimExpr expected_offset =
          thread_x.value() *
          make_const(thread_x.value().dtype(), transaction_bytes / elem_bytes);
      if (!analyzer.CanProveEqual(destination->element_offset, expected_offset))
        return;
      const int64_t destination_size = thread_x_extent * transaction_bytes;
      if (wrap_config.lds_offset_bits <= 0 || destination_size <= 0 ||
          alias->second.byte_offset < 0 ||
          alias->second.byte_offset + destination_size >
              (int64_t{1} << wrap_config.lds_offset_bits))
        return;

      const int wrap_offset = GetWrapAnnotation(call, "wrap_offset");
      const int wrap_idx_mask = GetWrapAnnotation(call, "wrap_idx_mask");
      LdsBaseGroup *group = nullptr;
      for (LdsBaseGroup &candidate : lds_groups) {
        if (candidate.root.same_as(alias->second.root) &&
            candidate.transaction_bytes == transaction_bytes &&
            candidate.wrap_offset == wrap_offset &&
            candidate.wrap_idx_mask == wrap_idx_mask) {
          group = &candidate;
          break;
        }
      }
      Call call_ref = GetRef<Call>(call);
      if (!group) {
        lds_groups.push_back(
            LdsBaseGroup{alias->second.root,
                         transaction_bytes,
                         wrap_offset,
                         wrap_idx_mask,
                         alias->second.byte_offset,
                         destination->buffer_var,
                         call_ref,
                         {{call_ref, alias->second.byte_offset}}});
        return;
      }
      group->calls.emplace_back(call_ref, alias->second.byte_offset);
      if (alias->second.byte_offset < group->base_alias_offset) {
        group->base_alias_offset = alias->second.byte_offset;
        group->base_alias = destination->buffer_var;
        group->base_call = call_ref;
      }
      return;
    }
    if (cp_async_resource_var_names_.count(source->buffer_var))
      return;
    cp_async_resource_var_names_[source->buffer_var] = name_supply_->FreshName(
        resource_base_name(source->buffer_var) + "_cp_async_resource");
    normal_sources.push_back(*source);
  });

  for (const LdsBaseGroup &group : lds_groups) {
    std::string base_name = name_supply_->FreshName(
        group.base_alias->name_hint + "_cp_async_lds_base");
    cp_async_idxen_lds_bases_to_emit_[group.base_alias].push_back(
        HoistedCPAsyncLdsBase{base_name, group.base_call});
    for (const auto &[call, alias_offset] : group.calls) {
      const int64_t smem_offset = alias_offset - group.base_alias_offset;
      ICHECK_GE(smem_offset, 0);
      cp_async_idxen_lds_base_uses_.emplace(
          call,
          HoistedCPAsyncLdsBaseUse{base_name, static_cast<int>(smem_offset)});
    }
  }

  for (const auto &source : normal_sources) {
    HoistedCPAsyncResource resource{
        cp_async_resource_var_names_.at(source.buffer_var), std::nullopt};
    auto cache_swizzle = cache_swizzle_strides.find(source.buffer_var);
    if (cache_swizzle != cache_swizzle_strides.end())
      resource.cache_swizzle_stride = cache_swizzle->second;
    if (function_params.count(source.buffer_var))
      EmitCPAsyncResource(source.buffer_var, resource);
    else
      cp_async_resources_to_emit_.emplace(GetRef<Var>(source.buffer_var),
                                          std::move(resource));
  }
  for (const auto &source : idxen_sources) {
    HoistedCPAsyncIdxenResource resource{
        cp_async_idxen_resource_var_names_.at(source.buffer_var),
        source.struct_stride_byte_bit.value()};
    if (function_params.count(source.buffer_var))
      EmitCPAsyncIdxenResource(source.buffer_var, resource);
    else
      cp_async_idxen_resources_to_emit_.emplace(GetRef<Var>(source.buffer_var),
                                                std::move(resource));
  }
}

namespace {

bool IsZeroValue(const PrimExpr &expr) {
  if (const auto *int_imm = expr.as<IntImmNode>()) {
    return int_imm->value == 0;
  }
  if (const auto *float_imm = expr.as<FloatImmNode>()) {
    return float_imm->value == 0.0;
  }
  if (const auto *broadcast = expr.as<BroadcastNode>()) {
    return IsZeroValue(broadcast->value);
  }
  if (const auto *cast = expr.as<CastNode>()) {
    return IsZeroValue(cast->value);
  }
  return tirx::is_zero(expr);
}

const BufferLoadNode *ExtractBufferLoad(const PrimExpr &value) {
  if (const auto *load = value.as<BufferLoadNode>()) {
    return load;
  }
  if (const auto *cast = value.as<CastNode>()) {
    return cast->value.as<BufferLoadNode>();
  }
  return nullptr;
}

// Only allow: BufferLoad, Cast(BufferLoad), Broadcast(const), IntImm, FloatImm.
bool IsSafeValueExpr(const PrimExpr &expr) {
  if (expr.as<tirx::BufferLoadNode>()) {
    return true;
  }
  if (expr.as<tirx::IntImmNode>() || expr.as<tirx::FloatImmNode>()) {
    return true;
  }
  if (const auto *cast = expr.as<tirx::CastNode>()) {
    return IsSafeValueExpr(cast->value);
  }
  if (const auto *broadcast = expr.as<tirx::BroadcastNode>()) {
    return broadcast->value.as<tirx::IntImmNode>() ||
           broadcast->value.as<tirx::FloatImmNode>();
  }
  return false;
}

// Extract conditions from a chain of if(cond){body} with no else, ending in
// store. Returns (conditions, store) or (empty, nullptr) if not matching.
struct NestedFoldableResult {
  Array<PrimExpr> conditions;
  const BufferStoreNode *store{nullptr};
  bool ok{false};
};

NestedFoldableResult ExtractNestedFoldableConditions(const Stmt &stmt) {
  if (const auto *store = stmt.as<BufferStoreNode>()) {
    return {{}, store, true};
  }
  if (const auto *iff = stmt.as<IfThenElseNode>()) {
    if (iff->else_case) {
      return {{}, nullptr, false};
    }
    auto inner = ExtractNestedFoldableConditions(iff->then_case);
    if (!inner.ok) {
      return {{}, nullptr, false};
    }
    Array<PrimExpr> conds = {iff->condition};
    for (const auto &c : inner.conditions) {
      conds.push_back(c);
    }
    return {conds, inner.store, true};
  }
  return {{}, nullptr, false};
}

} // namespace

std::string CodeGenTileLangHCU::GetCurrentPredicate() const {
  if (predicate_stack_.empty())
    return "true";
  std::string result = predicate_stack_[0];
  for (size_t i = 1; i < predicate_stack_.size(); ++i) {
    result += " && (" + predicate_stack_[i] + ")";
  }
  return result;
}

bool CodeGenTileLangHCU::IsProvablyZeroOrZeroBroadcast(
    const PrimExpr &expr) const {
  if (IsZeroValue(expr)) {
    return true;
  }
  if (const auto *cast = expr.as<CastNode>()) {
    return IsProvablyZeroOrZeroBroadcast(cast->value);
  }
  if (const auto *broadcast = expr.as<BroadcastNode>()) {
    if (IsZeroValue(broadcast->value)) {
      return true;
    }
    if (const auto *v = broadcast->value.as<VarNode>()) {
      auto it = let_initializer_expr_for_predicate_.find(v);
      if (it != let_initializer_expr_for_predicate_.end() &&
          IsZeroValue(it->second)) {
        return true;
      }
    }
  }
  return false;
}

bool CodeGenTileLangHCU::LoadWillUseAmdBufferOpsWithPredicate(
    const PrimExpr &value_expr) const {
  const BufferLoadNode *load = ExtractBufferLoad(value_expr);
  if (!load) {
    return false;
  }
  if (!CanUseVMBufferOps(load->buffer.get(), load->dtype.lanes())) {
    return false;
  }
  DataType outer_dtype = value_expr.dtype();
  DataType element_dtype = load->buffer->dtype;
  PrimExpr index = load->indices[0];
  int lanes = load->dtype.lanes();

  // Align with CodeGenC::VisitExpr_(BufferLoad): GetBufferRef when the
  // *emitted* value lanes match buffer element lanes. Use outer dtype (e.g.
  // Cast to scalar) so Cast(vector load)->scalar is not mistaken for
  // GetVecLoad.
  if (outer_dtype.lanes() == element_dtype.lanes()) {
    return false;
  }

  bool can_vector_load = false;
  arith::PVar<PrimExpr> base;
  if (arith::ramp(base, 1, lanes).Match(index)) {
    const RampNode *ramp = index.as<RampNode>();
    ICHECK(ramp);
    arith::ModularSet me = arith::Analyzer().modular_set(ramp->base);
    if (me->coeff % lanes == 0 && me->base % lanes == 0) {
      can_vector_load = true;
    }
  }
  if (load->dtype.is_float4_e2m1fn() && lanes != 1) {
    can_vector_load = false;
  }
  return can_vector_load;
}

bool CodeGenTileLangHCU::StoreWillUseAmdBufferOpsWithPredicate(
    const BufferStoreNode *op) const {
  // Predicate is only threaded into buffer_store when
  // VisitStmt_(BufferStore) takes the direct path, or into
  // PrintVecStoreWithPredicate when CodeGenC::VisitStmt_ (BufferStore) calls
  // PrintVecStore (unequal lanes + contiguous ramp, not float4).
  // TryToEmitLDSBufferOp bypasses predicate_stack_ — gate with
  // StoreWouldEmitLDSBufferOp.
  if (StoreWouldEmitLDSBufferOp(op))
    return false;

  DataType value_dtype = op->value.dtype();
  DataType element_dtype = op->buffer->dtype;
  PrimExpr index_expr = op->indices[0];

  if (!CanStoreValueAsBufferVector(value_dtype, element_dtype))
    return false;
  if (!CanUseVMBufferOps(op->buffer.get(), value_dtype.lanes()))
    return false;

  if (value_dtype.lanes() == element_dtype.lanes()) {
    // Matches VisitStmt_(BufferStore) before CodeGenC fallback: GetBufferDesc
    // requires stride-1 ramp when index is a Ramp (else codegen ICHECK).
    if (index_expr.as<RampNode>()) {
      arith::PVar<PrimExpr> base;
      if (!arith::ramp(base, 1, value_dtype.lanes()).Match(index_expr))
        return false;
    }
    return true;
  }

  // Unequal lanes: CodeGenC uses per-lane loop unless
  // ramp(base,1,value_lanes).Match.
  if (value_dtype.is_float4_e2m1fn())
    return false;
  arith::PVar<PrimExpr> base;
  if (!arith::ramp(base, 1, value_dtype.lanes()).Match(index_expr))
    return false;
  return true;
}

bool CodeGenTileLangHCU::IsFoldableIfThenElse(const IfThenElseNode *op) const {
  Stmt then_body = op->then_case;
  if (const auto *seq = then_body.as<tirx::SeqStmtNode>()) {
    if (seq->size() == 1) {
      then_body = seq->seq[0];
    }
  }
  const auto *then_store = then_body.as<BufferStoreNode>();
  if (!then_store) {
    if (const auto *inner = then_body.as<IfThenElseNode>()) {
      return !op->else_case && IsFoldableIfThenElse(inner);
    }
    return false;
  }

  if (!IsSafeValueExpr(then_store->value))
    return false;

  if (!op->else_case) {
    return StoreWillUseAmdBufferOpsWithPredicate(then_store);
  }

  const auto *else_store = op->else_case.value().as<BufferStoreNode>();
  if (!else_store || !then_store->buffer.same_as(else_store->buffer) ||
      then_store->indices.size() != else_store->indices.size())
    return false;
  for (size_t i = 0; i < then_store->indices.size(); i++) {
    if (!StructuralEqual()(then_store->indices[i], else_store->indices[i]))
      return false;
  }
  if (!IsProvablyZeroOrZeroBroadcast(else_store->value))
    return false;
  if (!LoadWillUseAmdBufferOpsWithPredicate(then_store->value))
    return false;
  return true;
}

// Check if if(cond){store} else {if(c0){if(c1){store}}} with cond == c0 && c1.
// When true, we can collapse to a single store with predicate cond (else is
// dead).
bool CodeGenTileLangHCU::IsCollapsibleRedundantIfElse(
    const IfThenElseNode *op) const {
  if (!op->else_case)
    return false;
  const auto *then_store = op->then_case.as<BufferStoreNode>();
  if (!then_store || !IsSafeValueExpr(then_store->value))
    return false;

  auto else_result = ExtractNestedFoldableConditions(op->else_case.value());
  if (!else_result.ok || else_result.conditions.empty())
    return false;

  if (!then_store->buffer.same_as(else_result.store->buffer) ||
      then_store->indices.size() != else_result.store->indices.size())
    return false;
  for (size_t i = 0; i < then_store->indices.size(); i++) {
    if (!StructuralEqual()(then_store->indices[i],
                           else_result.store->indices[i]))
      return false;
  }
  if (!StructuralEqual()(then_store->value, else_result.store->value))
    return false;

  if (!StoreWillUseAmdBufferOpsWithPredicate(then_store))
    return false;

  PrimExpr combined = else_result.conditions[0];
  for (size_t i = 1; i < else_result.conditions.size(); i++) {
    combined = tirx::And(combined, else_result.conditions[i]);
  }
  return arith::Analyzer().CanProveEqual(op->condition, combined);
}

void CodeGenTileLangHCU::VisitStmt_(const IfThenElseNode *op) {
  if (IsCollapsibleRedundantIfElse(op)) {
    std::string cond_str = PrintExpr(op->condition);
    std::string pred_var = name_supply_->FreshName("pred");
    PrintIndent();
    stream << "bool " << pred_var << " = " << cond_str << ";\n";
    predicate_stack_.push_back(pred_var);
    PrintStmt(op->then_case);
    predicate_stack_.pop_back();
    return;
  }
  if (IsFoldableIfThenElse(op)) {
    std::string cond_str = PrintExpr(op->condition);
    std::string pred_var = name_supply_->FreshName("pred");
    PrintIndent();
    stream << "bool " << pred_var << " = " << cond_str << ";\n";
    predicate_stack_.push_back(pred_var);
    PrintStmt(op->then_case);
    predicate_stack_.pop_back();
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangHCU::VisitStmt_(const BindNode *op) {
  // Record Let RHS for predicate folding (IsZeroValue); do not touch
  // var_idmap_.
  let_initializer_expr_for_predicate_[op->var.get()] = op->value;
  CodeGenC::VisitStmt_(op);
  auto resource = cp_async_resources_to_emit_.find(op->var);
  if (resource != cp_async_resources_to_emit_.end()) {
    EmitCPAsyncResource(op->var.get(), resource->second);
    cp_async_resources_to_emit_.erase(resource);
  }
  auto idxen_resource = cp_async_idxen_resources_to_emit_.find(op->var);
  if (idxen_resource != cp_async_idxen_resources_to_emit_.end()) {
    EmitCPAsyncIdxenResource(op->var.get(), idxen_resource->second);
    cp_async_idxen_resources_to_emit_.erase(idxen_resource);
  }
  auto lds_bases = cp_async_idxen_lds_bases_to_emit_.find(op->var);
  if (lds_bases != cp_async_idxen_lds_bases_to_emit_.end()) {
    for (const HoistedCPAsyncLdsBase &base : lds_bases->second) {
      const auto *call = base.call.as<CallNode>();
      ICHECK(call);
      std::string lane_destination =
          "reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(" +
          GetVarID(op->var.get()) + ") + ((int)threadIdx.x) * " +
          std::to_string(GetTileLangCPAsyncTransferBytes(call)) + ")";
      PrintIndent();
      stream << "const uint32_t " << base.name
             << " = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>("
                "reinterpret_cast<uintptr_t>("
             << ApplyCPAsyncLdsWrap(call, target_, lane_destination)
             << ")));\n";
    }
    cp_async_idxen_lds_bases_to_emit_.erase(lds_bases);
  }
}

namespace {

bool IsMlsLoadTileCallExtern(const CallNode *call) {
  if (!call->op.same_as(tirx::builtin::call_extern()) || call->args.empty()) {
    return false;
  }
  const auto *name = call->args[0].as<StringImmNode>();
  return name && static_cast<std::string>(name->value)
                         .find("tl::mls::mls_load_tile<") == 0;
}

bool IsMlsStoreTileCallExtern(const CallNode *call) {
  if (!call->op.same_as(tirx::builtin::call_extern()) || call->args.empty()) {
    return false;
  }
  const auto *name = call->args[0].as<StringImmNode>();
  return name && static_cast<std::string>(name->value)
                         .find("tl::mls::mls_store_tile<") == 0;
}

std::vector<std::string> SplitTopLevelTemplateArgs(const std::string &text) {
  std::vector<std::string> args;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (c == '<') {
      ++depth;
    } else if (c == '>') {
      --depth;
    } else if (c == ',' && depth == 0) {
      size_t end = i;
      while (start < end && text[start] == ' ')
        ++start;
      while (end > start && text[end - 1] == ' ')
        --end;
      args.push_back(text.substr(start, end - start));
      start = i + 1;
    }
  }
  size_t end = text.size();
  while (start < end && text[start] == ' ')
    ++start;
  while (end > start && text[end - 1] == ' ')
    --end;
  args.push_back(text.substr(start, end - start));
  return args;
}

std::string MlsBaseTemplateFromLoadTile(const std::string &sym) {
  const std::string prefix = "tl::mls::mls_load_tile<";
  ICHECK(sym.find(prefix) == 0) << "Unexpected MLS symbol: " << sym;
  ICHECK_EQ(sym.back(), '>') << "Malformed MLS template symbol: " << sym;
  auto args = SplitTopLevelTemplateArgs(
      sym.substr(prefix.size(), sym.size() - prefix.size() - 1));
  ICHECK_GE(args.size(), 8U)
      << "mls_load_tile expects at least 8 template args";
  std::ostringstream os;
  os << "tl::mls::tilelang_mls_base<";
  const bool has_dst_bits_arg = ::tvm::tl::MlsLoadTileHasDstBits(args);
  const size_t base_arg_count = has_dst_bits_arg ? 9 : 8;
  for (size_t i = 0; i < base_arg_count; ++i) {
    if (i != 0)
      os << ", ";
    os << args[i];
  }
  const std::string resource_axis = ::tvm::tl::MlsParseResourceAxis(args);
  if (resource_axis != "auto_select") {
    // ResourceAxis follows DstBits. Legacy symbols may omit DstBits, so
    // materialize its default before supplying the later template argument.
    if (!has_dst_bits_arg)
      os << ", tl::mls::mls_elem_bits_v<" << args[4] << ">";
    os << ", tl::mls::mls_resource_axis::" << resource_axis;
  }
  os << ">";
  return os.str();
}

std::string MlsDataTypeFromLoadTile(const std::string &sym) {
  const std::string prefix = "tl::mls::mls_load_tile<";
  auto args = SplitTopLevelTemplateArgs(
      sym.substr(prefix.size(), sym.size() - prefix.size() - 1));
  ICHECK_GE(args.size(), 5U)
      << "mls_load_tile expects DataType as template arg 4";
  return args[4];
}

::tvm::tl::MlsBoundaryModes MlsBoundaryFromLoadTile(const std::string &sym) {
  const std::string prefix = "tl::mls::mls_load_tile<";
  auto args = SplitTopLevelTemplateArgs(
      sym.substr(prefix.size(), sym.size() - prefix.size() - 1));
  return ::tvm::tl::MlsParseBoundaryArgs(args);
}

std::string MlsAsyncLoadTemplateArgs(const std::string &template_args) {
  auto args = SplitTopLevelTemplateArgs(template_args);
  ICHECK_GE(args.size(), 1U)
      << "MLS async_load expects at least DataType template arg";
  // Hoist emits async_load<dtype, refresh_k, refresh_mn[, bypass_l1]>.
  const std::string refresh_k = args.size() > 1 ? args[1] : "true";
  const std::string refresh_mn = args.size() > 2 ? args[2] : "true";
  std::ostringstream os;
  os << args[0] << ", " << refresh_k << ", " << refresh_mn;
  if (args.size() > 3)
    os << ", " << args[3];
  return os.str();
}

} // namespace

Optional<Array<PrimExpr>> FindHcuWdraInitArgs(const Stmt &body) {
  struct Finder : public StmtExprVisitor {
    Optional<Array<PrimExpr>> args;

    void VisitStmt_(const EvaluateNode *op) final {
      if (args.defined()) {
        return;
      }
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(tl::hcu_wdra_init())) {
          args = call->args;
          return;
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
  } finder;
  finder(body);
  return finder.args;
}

void PrintHcuWdraInit(std::ostream &os, const Array<PrimExpr> &args) {
  os << "__builtin_hcu_wdra_init(";
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << Downcast<IntImm>(args[i])->value;
  }
  os << ")";
}

void CodeGenTileLangHCU::PreFunctionBody(const PrimFunc &f) {
  wdra_init_emitted_ = false;
  if (auto args = FindHcuWdraInitArgs(f->body)) {
    PrintIndent();
    PrintHcuWdraInit(stream, args.value());
    stream << ";\n";
    wdra_init_emitted_ = true;
  }
  CodeGenC::PreFunctionBody(f);
}

void CodeGenTileLangHCU::VisitStmt_(const EvaluateNode *op) {
  const auto *call = op->value.as<CallNode>();
  if (call && call->op.same_as(tl::cache_warmup())) {
    PrintExpr(op->value);
    return;
  }
  if (call && call->op.same_as(tvm::tl::device_assert())) {
    ICHECK_EQ(call->args.size(), 1U);
    PrintIndent();
    stream << "device_assert(" << PrintExpr(call->args[0]) << ");\n";
    return;
  }
  if (call && call->op.same_as(tvm::tl::device_assert_with_msg())) {
    ICHECK_EQ(call->args.size(), 2U);
    PrintIndent();
    stream << "device_assert_with_msg(" << PrintExpr(call->args[0]) << ", "
           << PrintExpr(call->args[1]) << ");\n";
    return;
  }
  if (call && call->op.same_as(tirx::builtin::call_extern()) &&
      !call->args.empty()) {
    const auto *extern_sym = call->args[0].as<StringImmNode>();
    if (extern_sym) {
      const std::string sym = extern_sym->value;
      if (sym == "__tl_hcu_register_scale_layout_functor") {
        ICHECK_EQ(call->args.size(), 3U)
            << "scale layout registration expects symbol, name, source";
        const auto *name = call->args[1].as<StringImmNode>();
        const auto *source = call->args[2].as<StringImmNode>();
        ICHECK(name && source) << "scale layout name/source must be strings";
        auto [it, inserted] =
            scale_layout_functors_.emplace(name->value, source->value);
        ICHECK(inserted || it->second == source->value)
            << "conflicting generated scale layout functor " << name->value;
        enable_scale_buffer_ = true;
        return;
      }
      const std::string tls_init_prefix = "tl::tls::resource_init<";
      if (sym.find(tls_init_prefix) == 0) {
        enable_tls_ = true;
        ICHECK(call->args.size() == 7U || call->args.size() == 10U)
            << "TLS resource_init expects symbol, name, src, ox, oy, on, "
               "warp_id_offset[, N, H, W]";
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "TLS resource_init expects a string context name";
        const std::string type = sym.substr(
            tls_init_prefix.size(), sym.size() - tls_init_prefix.size() - 1);
        std::vector<std::string> args;
        for (size_t i = 2; i < call->args.size(); ++i)
          args.push_back(PrintExpr(call->args[i]));
        PrintIndent();
        stream << "using " << name->value << "_t = " << type << ";\n";
        PrintIndent();
        stream << name->value << "_t " << name->value << "(";
        for (size_t i = 0; i < args.size(); ++i) {
          if (i)
            stream << ", ";
          stream << args[i];
        }
        stream << ");\n";
        return;
      }
      if (sym == "tl::tls::async_load") {
        enable_tls_ = true;
        ICHECK_EQ(call->args.size(), 5U)
            << "TLS async_load expects symbol, name, dst, coffset, sample_idx";
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "TLS async_load expects a string context name";
        const std::string dst = PrintExpr(call->args[2]);
        const std::string channel = PrintExpr(call->args[3]);
        const std::string sample = PrintExpr(call->args[4]);
        PrintIndent();
        stream << name->value << ".issue(" << dst << ", " << channel << ", "
               << sample << ");\n";
        return;
      }
      const std::string resource_init_prefix = "tl::mls::resource_init<";
      const std::string async_load_prefix = "tl::mls::async_load<";
      const std::string update_k_base_prefix = "tl::mls::update_k_base<";
      const std::string update_mn_base_prefix = "tl::mls::update_mn_base<";
      const std::string move_k_base_prefix = "tl::mls::move_k_base<";
      const std::string move_mn_base_prefix = "tl::mls::move_mn_base<";

      if (sym.find(resource_init_prefix) == 0) {
        ICHECK(call->args.size() == 6U || call->args.size() == 7U)
            << "MLS resource_init expects symbol, name, src, stride, mn_len, "
               "k_len[, warp_id_offset]";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS resource_init expects a string resource name";
        const std::string obj_name = name->value;
        const std::string base_template =
            sym.substr(resource_init_prefix.size(),
                       sym.size() - resource_init_prefix.size() - 1);
        // PrintExpr may emit statements (for example, a Let declaration).
        // Materialize every argument before writing any part of the call.
        const std::string src = PrintExpr(call->args[2]);
        const std::string stride = PrintExpr(call->args[3]);
        const std::string mn_len = PrintExpr(call->args[4]);
        const std::string k_len = PrintExpr(call->args[5]);
        const std::string warp_id_offset =
            call->args.size() == 7U ? PrintExpr(call->args[6]) : "0";
        PrintIndent();
        stream << "using " << obj_name << "_t = " << base_template << ";\n";
        PrintIndent();
        stream << obj_name << "_t " << obj_name << "(" << src << ", " << stride
               << ", " << mn_len << ", " << k_len << ", " << warp_id_offset
               << ");\n";
        return;
      }

      if (sym == "tl::mls::set_window_origin") {
        ICHECK_EQ(call->args.size(), 4U)
            << "MLS set_window_origin expects symbol, name, mn_base, k_base";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS set_window_origin expects a string resource name";
        const std::string mn_base = PrintExpr(call->args[2]);
        const std::string k_base = PrintExpr(call->args[3]);
        PrintIndent();
        stream << name->value
               << ".set_window_origin(tl::make_array<tl::index_t>(" << mn_base
               << ", " << k_base << "));\n";
        return;
      }

      if (sym.find(update_k_base_prefix) == 0) {
        ICHECK_EQ(call->args.size(), 3U)
            << "MLS update_k_base expects symbol, name, k_base";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS update_k_base expects a string resource name";
        const std::string k_base = PrintExpr(call->args[2]);
        PrintIndent();
        const std::string refresh_k =
            sym.substr(update_k_base_prefix.size(),
                       sym.size() - update_k_base_prefix.size() - 1);
        stream << name->value << ".template update_k_base<" << refresh_k << ">("
               << k_base << ");\n";
        return;
      }

      if (sym.find(move_k_base_prefix) == 0) {
        ICHECK_EQ(call->args.size(), 4U)
            << "MLS move_k_base expects symbol, name, k_delta, next_k_base";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS move_k_base expects a string resource name";
        const std::string filter_args =
            sym.substr(move_k_base_prefix.size(),
                       sym.size() - move_k_base_prefix.size() - 1);
        const std::string k_delta = PrintExpr(call->args[2]);
        const std::string next_k_base = PrintExpr(call->args[3]);
        PrintIndent();
        stream << name->value << ".template move_k_base<" << filter_args << ">("
               << k_delta << ", " << next_k_base << ");\n";
        return;
      }

      if (sym.find(move_mn_base_prefix) == 0) {
        ICHECK_EQ(call->args.size(), 4U)
            << "MLS move_mn_base expects symbol, name, mn_delta, next_mn_base";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS move_mn_base expects a string resource name";
        const std::string filter_args =
            sym.substr(move_mn_base_prefix.size(),
                       sym.size() - move_mn_base_prefix.size() - 1);
        const std::string mn_delta = PrintExpr(call->args[2]);
        const std::string next_mn_base = PrintExpr(call->args[3]);
        PrintIndent();
        stream << name->value << ".template move_mn_base<" << filter_args
               << ">(" << mn_delta << ", " << next_mn_base << ");\n";
        return;
      }

      if (sym.find(update_mn_base_prefix) == 0) {
        ICHECK_EQ(call->args.size(), 3U)
            << "MLS update_mn_base expects symbol, name, mn_base";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS update_mn_base expects a string resource name";
        const std::string mn_base = PrintExpr(call->args[2]);
        PrintIndent();
        const std::string refresh_mn =
            sym.substr(update_mn_base_prefix.size(),
                       sym.size() - update_mn_base_prefix.size() - 1);
        stream << name->value << ".template update_mn_base<" << refresh_mn
               << ">(" << mn_base << ");\n";
        return;
      }

      if (sym.find(async_load_prefix) == 0) {
        ICHECK(call->args.size() == 4U || call->args.size() == 5U)
            << "MLS async_load expects symbol, name, dst, k_base[, mn_base]";
        enable_gemm_mls_ = true;
        const auto *name = call->args[1].as<StringImmNode>();
        ICHECK(name) << "MLS async_load expects a string resource name";
        const std::string template_args =
            sym.substr(async_load_prefix.size(),
                       sym.size() - async_load_prefix.size() - 1);
        const std::string dst = PrintExpr(call->args[2]);
        const std::string k_base = PrintExpr(call->args[3]);
        const std::string mn_base =
            call->args.size() == 5U ? PrintExpr(call->args[4]) : "";
        PrintIndent();
        stream << name->value << ".template async_mls_load_asm<"
               << MlsAsyncLoadTemplateArgs(template_args) << ">(" << dst << ", "
               << k_base;
        if (call->args.size() == 5U)
          stream << ", " << mn_base;
        stream << ");\n";
        return;
      }
    }
  }
  if (call && IsMlsLoadTileCallExtern(call)) {
    ICHECK(call->args.size() == 8U || call->args.size() == 9U)
        << "mls_load_tile extern expects symbol, src, stride, mn_len, k_len, "
           "mn_base, k_base, dst[, warp_id_offset]";
    enable_gemm_mls_ = true;
    const auto *sym_node = call->args[0].as<StringImmNode>();
    const std::string sym = sym_node->value;

    const std::string base_template = MlsBaseTemplateFromLoadTile(sym);
    const std::string data_type = MlsDataTypeFromLoadTile(sym);
    const auto modes = MlsBoundaryFromLoadTile(sym);
    const std::string refresh_k = ::tvm::tl::MlsRefreshLiteral(modes.k);
    const std::string refresh_mn = ::tvm::tl::MlsRefreshLiteral(modes.mn);
    const std::string src_ptr = PrintExpr(call->args[1]);
    const std::string stride = PrintExpr(call->args[2]);
    const std::string mn_len = PrintExpr(call->args[3]);
    const std::string k_len = PrintExpr(call->args[4]);
    const std::string mn_base = PrintExpr(call->args[5]);
    const std::string k_base = PrintExpr(call->args[6]);
    const std::string dst_ptr = PrintExpr(call->args[7]);
    const std::string warp_id_offset =
        call->args.size() == 9U ? PrintExpr(call->args[8]) : "0";

    const std::string obj_name =
        "_tl_mls_" + std::to_string(mls_resource_object_counter_++);
    PrintIndent();
    stream << "using " << obj_name << "_t = " << base_template << ";\n";
    PrintIndent();
    stream << obj_name << "_t " << obj_name << "(" << src_ptr << ", " << stride
           << ", " << mn_len << ", " << k_len << ", " << warp_id_offset
           << ");\n";
    PrintIndent();
    stream << obj_name << ".set_window_origin(tl::make_array<tl::index_t>("
           << mn_base << ", " << k_base << "));\n";
    PrintIndent();
    stream << obj_name << ".template async_mls_load_asm<" << data_type << ", "
           << refresh_k << ", " << refresh_mn;
    const std::string load_prefix = "tl::mls::mls_load_tile<";
    const auto template_args = SplitTopLevelTemplateArgs(
        sym.substr(load_prefix.size(), sym.size() - load_prefix.size() - 1));
    if (::tvm::tl::MlsParseBypassL1(template_args))
      stream << ", true";
    stream << ">(" << dst_ptr << ", " << k_base << ", " << mn_base << ");\n";
    return;
  }
  if (call && IsMlsStoreTileCallExtern(call)) {
    ICHECK_EQ(call->args.size(), 9U)
        << "mls_store_tile extern expects symbol, src_fragment, dst, stride, "
           "mn_len, k_len, mn_base, k_base, warp_id_offset";
    enable_gemm_mls_ = true;
  }

  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangHCU::VisitStmt_(const tirx::ForNode *op) {
  if (op->kind == tirx::ForKind::kUnrolled) {
    PrintIndent();
    stream << "#pragma unroll\n";
  } else if (op->annotations.find("tl.hcu_loop_unroll_disable") !=
             op->annotations.end()) {
    PrintIndent();
    stream << "#pragma clang loop unroll(disable)\n";
  }
  std::string extent =
      PrintExpr(arith::Analyzer().Simplify(op->extent + op->min));
  std::string vid = AllocVarID(op->loop_var.get());
  std::string start = PrintExpr(op->min);
  PrintIndent();
  stream << "for (";
  PrintType(op->loop_var.dtype(), stream);
  stream << ' ' << vid << " = " << start << "; " << vid << " < " << extent
         << "; ++" << vid << ") {\n";
  int for_scope = BeginScope();
  PrintStmt(op->body);
  this->EndScope(for_scope);
  PrintIndent();
  stream << "}\n";
}

void CodeGenTileLangHCU::VisitStmt_(const BufferStoreNode *op) {
  // Try to use CK buffer store for global memory when enabled.
  DataType value_dtype = op->value.dtype();
  DataType element_dtype = op->buffer->dtype;
  PrimExpr index_expr = op->indices[0];

  if (TryToEmitLDSBufferOp(op))
    return;

  // Packed FP4 indices count logical nibbles, while storage addresses count
  // pairs. Preserve a contiguous packed payload for shared/local stores.
  if (IsFp4PackedVectorStore(value_dtype, element_dtype) &&
      !CanUseVMBufferOps(op->buffer.get(), value_dtype.lanes())) {
    ICHECK_EQ(op->indices.size(), 1);
    const auto *ramp = op->indices[0].as<RampNode>();
    ICHECK(ramp) << "HCU packed fp4 shared/local store requires a ramp";
    const int64_t *stride = as_const_int(ramp->stride);
    ICHECK(stride && *stride == 1)
        << "HCU packed fp4 shared/local store requires logical stride 1";
    const int lanes = value_dtype.lanes();
    const int64_t *ramp_lanes = as_const_int(ramp->lanes);
    ICHECK(ramp_lanes && *ramp_lanes == lanes);
    Fp4PackedVectorDesc fp4_desc = GetFp4PackedVectorDesc(lanes);
    ICHECK(CanProveMultiple(ramp->base, fp4_desc.lanes))
        << "HCU packed fp4 shared/local store requires base aligned to "
        << fp4_desc.lanes << " logical fp4 elements, got " << ramp->base;

    std::string scope = GetPtrStorageScope(op->buffer->data);
    ICHECK(scope == "shared" || scope == "shared.dyn" || scope == "local" ||
           scope == "local.var")
        << "Unexpected packed fp4 store scope: " << scope;
    // PrintExpr may emit temporary declarations before returning its value.
    std::string value = PrintExpr(op->value);
    std::string pred = GetCurrentPredicate();
    PrintIndent();
    if (pred != "true")
      stream << "if (" << pred << ") ";
    stream << "*(reinterpret_cast<" << fp4_desc.c_type << "*>("
           << GetVarID(op->buffer->data.get()) << ") + (("
           << PrintExpr(ramp->base) << ") / " << fp4_desc.lanes
           << ")) = " << value << ";\n";
    return;
  }

  // Only handle the common case where lanes match; otherwise, fall back to the
  // default CodeGenC implementation (which may invoke PrintVecStore to emit
  // buffer/vectorized store instructions).
  if (value_dtype.lanes() == element_dtype.lanes() ||
      IsFp4PackedVectorStore(value_dtype, element_dtype)) {
    BufferDesc desc = GetBufferDesc(value_dtype, op->buffer.get(), index_expr);
    if (CanUseVMBufferOps(op->buffer.get(), value_dtype.lanes())) {
      std::string value = PrintExpr(op->value);

      // C/C++ integer promotion widens scalar int8/uint8/int16/uint16
      // arithmetic and bitwise expressions to int.  So restore that
      // width to result dtype before bit_cast
      const bool is_narrow_integer =
          (value_dtype.is_int() || value_dtype.is_uint()) &&
          (value_dtype.bits() == 8 || value_dtype.bits() == 16);
      if (desc.num_elements == 1 && value_dtype.is_scalar() &&
          is_narrow_integer) {
        std::ostringstream scalar_type;
        PrintType(value_dtype, scalar_type);
        value = "static_cast<" + scalar_type.str() + ">(" + value + ")";
      }

      // Convert the value expression to a thread_buffer using bit_cast.
      // For lanes==1 this becomes thread_buffer<T,1>.
      std::string data_type = HcuCkTemplateElemType(value_dtype);
      std::string src_thread_buffer =
          "tl::bit_cast<tl::thread_buffer<" + data_type + ", " +
          std::to_string(desc.num_elements) + ">>(" + value + ")";

      std::string pred = GetCurrentPredicate();
      PrintIndent();
      if (buffer_cache_swizzle_stride_bytes_.has_value()) {
        stream << "tl::hcu_buffer_store_cache_swizzle<"
               << buffer_cache_swizzle_stride_bytes_.value() << ", "
               << data_type << ", " << desc.num_elements << ", "
               << (pred == "true" ? "false" : "true") << ">(";
      } else {
        stream << "tl::hcu_buffer_store<" << data_type << ", "
               << desc.num_elements << ", "
               << (pred == "true" ? "false" : "true") << ">(";
      }
      stream << src_thread_buffer << ", reinterpret_cast<" << data_type << "*>("
             << desc.wave_ptr << ")"
             << ", " << desc.offset << ", " << pred << ", "
             << desc.element_space_size << ");\n";

      return;
    }
  }

  // Fallback to the base implementation which emits vectorized stores.
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangHCU::VisitExpr_(const BufferLoadNode *op,
                                    std::ostream &os) {
  DataType value_dtype = op->dtype;
  if (!value_dtype.is_float4_e2m1fn() || value_dtype.lanes() == 1) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  ICHECK_EQ(op->indices.size(), 1)
      << "Load from non-flat memory not supported.";
  ICHECK(!op->predicate.defined())
      << "Predicated buffer load is not supported.";

  const RampNode *ramp_index = op->indices[0].as<RampNode>();
  if (!ramp_index) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }
  const int64_t *stride = as_const_int(ramp_index->stride);
  ICHECK(stride && *stride == 1)
      << "HCU fp4 vector load only supports logical stride 1, got "
      << ramp_index->stride;
  const int lanes = value_dtype.lanes();
  const int64_t *ramp_lanes = as_const_int(ramp_index->lanes);
  ICHECK(ramp_lanes && *ramp_lanes == lanes)
      << "HCU fp4 vector load ramp lanes must match value lanes";

  if (CanUseVMBufferOps(op->buffer.get(), lanes)) {
    os << GetVecLoadWithPredicate(value_dtype, op->buffer.get(),
                                  ramp_index->base, GetCurrentPredicate());
    return;
  }

  std::string vid = GetVarID(op->buffer->data.get());
  Fp4PackedVectorDesc fp4_desc = GetFp4PackedVectorDesc(lanes);
  ICHECK(CanProveMultiple(ramp_index->base, fp4_desc.lanes))
      << "HCU fp4 vector load requires logical base aligned to "
      << fp4_desc.lanes << " fp4 elements, got base=" << ramp_index->base;
  os << "*((" << fp4_desc.c_type << "*)" << vid << " + (("
     << PrintExpr(ramp_index->base) << ") / " << fp4_desc.lanes << "))";
}

void CodeGenTileLangHCU::BindThreadIndex(const IterVar &iv) {
  ICHECK(!var_idmap_.count(iv->var.get()));
  var_idmap_[iv->var.get()] =
      CastFromTo(iv->thread_tag, DataType::UInt(32), iv->var.dtype());
}

void CodeGenTileLangHCU::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK(t.is_scalar()) << "do not yet support vector types";
    os << "void*";
    return;
  }

  if (t.is_void()) {
    os << "void";
    return;
  }

  bool fail = false;
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      if (t.is_scalar()) {
        os << "half_t";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp16 vector elements.
        //
        // half4 is stored as uint2
        //
        // h4.x is emitted as *(half2*)(&(u2.x)).x
        // h4.y is emitted as *(half2*)(&(u2.x)).y
        // h4.z is emitted as *(half2*)(&(u2.y)).x
        // h4.w is emitted as *(half2*)(&(u2.y)).y
        //
        ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
        os << "uint" << lanes / 2;
      } else if (lanes == 16) {
        os << "float16x16";
      } else {
        fail = true;
      }
      break;
    case 32:
      if (lanes <= 4) {
        os << "float";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp32 vector elements for 4 < lanes <= 8.
        //
        // float8 is stored as ulonglong4
        //
        // f8.v1 is emitted as *(float2*)(&(ul4.x)).x
        // f8.v2 is emitted as *(float2*)(&(ul4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for float type with lanes > 4";
        os << "ulonglong" << lanes / 2;
      } else if (lanes == 16) {
        os << "float32x16";
        return;
      } else if (lanes == 32) {
        os << "float32x32";
        return;
      } else {
        fail = true;
      }
      break;
    case 64:
      os << "double";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && (t.is_scalar() || t.bits() == 16))
      return;
    if (!fail && (lanes > 4 && lanes <= 8 && t.bits() == 32))
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (t.is_bfloat16()) {
    if (t.is_scalar()) {
      os << "bfloat16_t";
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
      os << "uint" << lanes / 2;
    } else if (lanes == 16) {
      os << "bfloat16x16";
      return;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (t.is_float8()) {
    enable_fp8_ = true;
    os << GetFP8Type(t);
    return;
  } else if (t.is_float4_e2m1_unpacked()) {
    // Restricted HCU operand-storage tag.  Legality is checked before
    // codegen; shared and local.fragment both use one uint8 slot per FP4.
    os << "uint8_t";
    return;
  } else if (t.is_float4_e2m1fn()) {
    if (t.is_scalar()) {
      os << "tl::pk_fp4_t";
      return;
    } else if (t.lanes() == 2) {
      // Match the one-byte payload used by GetFp4PackedVectorDesc(2).
      os << "uint8_t";
      return;
    } else if (t.lanes() <= 4) {
      os << "int16_t";
      return;
    } else if (t.lanes() <= 8) {
      os << "int";
      return;
    } else if (t.lanes() <= 16) {
      os << "int2";
      return;
    } else if (t.lanes() == 32) {
      os << "tl::uint8x16_t";
      return;
    }
    fail = true;
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_vector_bool()) {
    // CUDA does not support bool vectors.
    // Use ushort vectors to represent instead.
    int n = t.lanes();
    if (n <= 4) {
      os << "ushort" << n;
      return;
    }
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
      os << "u";
    }
    switch (t.bits()) {
    case 1: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int8_t";
        return;
      } else if (t.lanes() == 16) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 32) {
        os << "int";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 4: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 4) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 8) {
        // directly 8 4-bit int in integer.
        os << "int";
        return;
      } else if (t.lanes() == 16) {
        os << "int2";
        return;
      } else if (t.lanes() == 32) {
        os << "int4";
        return;
      } else if (t.lanes() == 64) {
        os << "int8";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 8: {
      if (t.lanes() == 4) {
        // directly 4 8 bit int in integer.

        // We use int for int8x4 instead of char4 because using char4 is
        // likely to produce extra instructions to pack four int8 elements
        // into 32-bit data.
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int2";
        return;
      } else if (t.lanes() == 16) {
        os << "int4";
        return;
      } else if (!t.is_uint() && t.is_scalar()) {
        os << "signed char";
        break;
      } else {
        os << "char";
        break;
      }
    }
    case 16: {
      if (t.is_scalar()) {
        os << "short";
      } else if (t.lanes() <= 4) {
        os << "short" << lanes;
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int16 vector elements.
        //
        // short4 is stored as int2
        //
        // s4.x is emitted as *(short2*)(&(i2.x)).x
        // s4.y is emitted as *(short2*)(&(i2.x)).y
        // s4.z is emitted as *(short2*)(&(i2.y)).x
        // s4.w is emitted as *(short2*)(&(i2.y)).y
        //
        ICHECK_EQ(t.lanes() % 2, 0)
            << "only support even lane for shorT type with lanes > 4";
        os << "int" << t.lanes() / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 32: {
      if (t.is_scalar()) {
        os << "int";
      } else if (t.lanes() <= 4) {
        os << "int" << t.lanes();
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int32 vector elements for 4 < lanes <= 8.
        //
        // int8 is stored as longlong4
        //
        // i8.v1 is emitted as *(int2*)(&(l4.x)).x
        // i8.v2 is emitted as *(int2*)(&(l4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for int32 type with lanes > 4";
        os << "longlong" << lanes / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 64: {
      if (t.is_scalar()) {
        os << "int64_t";
      } else if (t.lanes() == 2) {
        os << "longlong2";
      } else if (t.lanes() == 3) {
        os << "longlong3";
      } else if (t.lanes() == 4) {
        os << "longlong4";
      }
      return;
    }
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1) {
      return;
    }
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to CUDA type";
}

void CodeGenTileLangHCU::PrintVecBinaryOp(const std::string &op, DataType t,
                                          PrimExpr lhs, PrimExpr rhs,
                                          std::ostream &os) { // NOLINT(*)
  const bool bf16_mul = t.is_bfloat16() && op == "*" &&
                        (t.lanes() == 2 || t.lanes() == 4 || t.lanes() == 8);
  if (bf16_mul || (t.is_float() && t.bits() == 32 && t.lanes() >= 2 &&
                   t.lanes() % 2 == 0 && t.lanes() <= 4)) {
    std::string tl_func;
    if (op == "+") {
      tl_func = "add2";
    } else if (op == "-") {
      tl_func = "sub2";
    } else if (op == "*") {
      tl_func = "mul2";
    }
    if (!tl_func.empty()) {
      EmitPackedX2Call(tl_func, t, {lhs, rhs}, os);
      return;
    }
  }

  // Declare the result.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    // Unpack into individual ops.
    std::string vlhs = SSAGetID(PrintExpr(lhs), lhs.dtype());
    std::string vrhs = SSAGetID(PrintExpr(rhs), rhs.dtype());

    for (int i = 0, lanes = t.lanes(); i < lanes; ++i) {
      std::ostringstream value_temp;
      if (isalpha(op[0])) {
        value_temp << op << "(";
        PrintVecElemLoad(vlhs, lhs.dtype(), i, value_temp);
        value_temp << ", ";
        PrintVecElemLoad(vrhs, rhs.dtype(), i, value_temp);
        value_temp << ")";
      } else {
        value_temp << "(";
        PrintVecElemLoad(vlhs, lhs.dtype(), i, value_temp);
        value_temp << op;
        PrintVecElemLoad(vrhs, rhs.dtype(), i, value_temp);
        value_temp << ")";
      }
      PrintVecElemStore(sret, t, i, value_temp.str());
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

void CodeGenTileLangHCU::EmitPackedX2Call(const std::string &tl_func,
                                          DataType t,
                                          const std::vector<PrimExpr> &args,
                                          std::ostream &os) { // NOLINT(*)
  const bool bf16_mul = t.is_bfloat16() && tl_func == "mul2";
  ICHECK((bf16_mul && t.lanes() <= 8) ||
         (t.is_float() && t.bits() == 32 && t.lanes() <= 4));
  ICHECK(t.lanes() >= 2 && t.lanes() % 2 == 0);
  ICHECK(tl_func == "add2" || tl_func == "sub2" || tl_func == "mul2");

  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << "{};\n";

  // Keep operand SSA temporaries local: fragment buffers may be updated
  // between consecutive packed operations.
  int ssa_scope = BeginScope();
  std::vector<std::string> packed_vecs;
  packed_vecs.reserve(args.size());
  for (const PrimExpr &arg : args) {
    packed_vecs.push_back(SSAGetID(PrintExpr(arg), arg.dtype()));
  }

  static constexpr char kFields[] = {'x', 'y', 'z', 'w'};
  for (int pair = 0; pair < t.lanes() / 2; ++pair) {
    int field_index = bf16_mul ? pair : pair * 2;
    ICHECK_LT(field_index, 4);
    std::string field(1, kFields[field_index]);

    this->PrintIndent();
    if (bf16_mul) {
      stream << sret << "." << field
             << " = __builtin_bit_cast(unsigned int, tl::mul2("
             << "__builtin_bit_cast(bfloat16x2, " << packed_vecs[0] << "."
             << field << "), __builtin_bit_cast(bfloat16x2, " << packed_vecs[1]
             << "." << field << ")));\n";
    } else {
      stream << "*(float2*)(&(" << sret << "." << field
             << ")) = tl::" << tl_func << "(*(float2*)(&(" << packed_vecs[0]
             << "." << field << ")), *(float2*)(&(" << packed_vecs[1] << "."
             << field << ")));\n";
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

CodeGenTileLangHCU::BufferDesc
CodeGenTileLangHCU::GetBufferDesc(DataType t, const BufferNode *buffer,
                                  PrimExpr offset, bool allow_address_rebase) {
  const VarNode *buffer_var = buffer->data.get();
  std::string scope;

  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }

  ICHECK_NE(buffer->shape.size(), 0) << "Buffer shape is empty";
  PrimExpr total_size = IntImm(DataType::Int(32), 1);
  for (const auto &dim : buffer->shape) {
    total_size = total_size * dim;
  }
  std::string element_space_size = PrintExpr(total_size);

  if (offset.as<RampNode>()) {
    arith::PVar<PrimExpr> base;
    arith::ramp(base, 1, t.lanes()).Match(offset);
    offset = base.Eval();
    ICHECK(offset.defined()) << "Non-contiguous ramp offset is not supported.";
  }

  PrimExpr base_offset;
  if (allow_address_rebase && !t.element_of().is_float4_e2m1fn()) {
    if (buffer_ops_rebase_param_names_.count(buffer_var->name_hint)) {
      BufferOffsetSplit split = SplitAnnotatedBufferOffset(
          offset, block_index_vars_, thread_index_vars_);
      arith::Analyzer analyzer;
      base_offset = analyzer.Simplify(split.block_base);
      offset = analyzer.Simplify(split.residual);
      if (is_zero(base_offset))
        base_offset = PrimExpr();
    }
  }

  std::string data_type = HcuCkTemplateElemType(t);
  int num_elements = t.lanes();
  if (t.element_of().is_float4_e2m1fn()) {
    ICHECK_GT(t.lanes(), 1)
        << "HCU fp4 scalar buffer ops are unsupported; use an aligned vector "
           "access";
    Fp4PackedVectorDesc fp4_desc = GetFp4PackedVectorDesc(t.lanes());
    ICHECK(CanProveMultiple(offset, fp4_desc.lanes))
        << "HCU fp4 buffer op requires logical base aligned to "
        << fp4_desc.lanes << " fp4 elements, got base=" << offset;
    // Keep each packed fp4 vector as one payload for hcu_buffer_load/store.
    // Using thread_buffer<T, N> with N > 1 can make the backend split/repack
    // the value through extra register moves instead of a stable dword vector.
    num_elements = 1;
    offset = floordiv(offset, Integer(fp4_desc.lanes));
    element_space_size = "((" + element_space_size + " + " +
                         std::to_string(fp4_desc.lanes - 1) + ") / " +
                         std::to_string(fp4_desc.lanes) + ")";
  }

  BufferDesc desc;
  desc.wave_ptr = GetVarID(buffer_var);
  if (base_offset.defined()) {
    // T.view can share a handle with a different element type. Rebase in
    // the same element units as the residual offset passed to the buffer op.
    const DataType wide_index = DataType::Int(64);
    PrimExpr rebase = Cast(wide_index, base_offset);
    desc.wave_ptr = "(reinterpret_cast<" + data_type + "*>(" + desc.wave_ptr +
                    ") + " + PrintExpr(rebase) + ")";
    if (buffer_cache_swizzle_stride_bytes_.has_value()) {
      // The swizzled SRD range is measured from the new base.
      PrimExpr remaining = Cast(wide_index, total_size) - rebase;
      // Elide the clamp only when the launch bounds prove it redundant.
      arith::Analyzer analyzer;
      analyzer.Bind(block_index_ranges_);
      if (!analyzer.CanProveGreaterEqual(remaining, 0))
        remaining = Max(remaining, make_zero(wide_index));
      element_space_size = PrintExpr(remaining);
    }
  }
  desc.offset = PrintExpr(offset);
  desc.element_space_size = element_space_size;
  desc.data_type = data_type;
  desc.scope = scope;
  desc.num_elements = num_elements;

  return std::move(desc);
}

std::string CodeGenTileLangHCU::GetVecLoad(DataType t, const BufferNode *buffer,
                                           PrimExpr base) {
  // Generate CK buffer load for global memory accesses
  // FIXME: Should we check if the offset is not negative?
  return GetVecLoadWithPredicate(t, buffer, base, GetCurrentPredicate());
}

std::string CodeGenTileLangHCU::GetVecLoadWithPredicate(
    DataType t, const BufferNode *buffer, PrimExpr base,
    const std::string &pred) {
  if (CanUseVMBufferOps(buffer, t.lanes())) {
    // Async/direct-to-LDS loads likewise pass false at their call sites.
    auto desc = GetBufferDesc(t, buffer, base);
    std::string data_type = HcuCkTemplateElemType(t);
    std::ostringstream os;
    os << "*(";
    PrintType(t, os);
    os << "*)&(tl::";
    if (buffer_cache_swizzle_stride_bytes_.has_value()) {
      os << "hcu_buffer_load_cache_swizzle<"
         << buffer_cache_swizzle_stride_bytes_.value() << ", ";
    } else {
      os << "hcu_buffer_load<";
    }
    os << data_type << ", " << desc.num_elements << ", "
       << (pred == "true" ? "false" : "true") << ">(reinterpret_cast<const "
       << data_type << "*>(" << desc.wave_ptr << "), " << desc.offset << ", "
       << pred << ", " << desc.element_space_size << ").get())";

    return os.str();
  }

  // For other cases, use the global load.
  return CodeGenC::GetVecLoad(t, buffer, base);
}

void CodeGenTileLangHCU::PrintVecStore(const BufferNode *buffer, DataType t,
                                       PrimExpr base,
                                       const std::string &value) {
  PrintVecStoreWithPredicate(buffer, t, base, value, GetCurrentPredicate());
}

void CodeGenTileLangHCU::PrintVecStoreWithPredicate(const BufferNode *buffer,
                                                    DataType t, PrimExpr base,
                                                    const std::string &value,
                                                    const std::string &pred) {
  if (!CanUseVMBufferOps(buffer, t.lanes())) {
    CodeGenC::PrintVecStore(buffer, t, base, value);
    return;
  }

  auto desc = GetBufferDesc(t, buffer, base);
  // Convert the value expression to the element shape required by
  // hcu_buffer_store.
  std::string data_type = HcuCkTemplateElemType(t);
  std::string src_thread_buffer =
      "tl::bit_cast<tl::thread_buffer<" + data_type + ", " +
      std::to_string(desc.num_elements) + ">>(" + value + ")";
  this->PrintIndent();
  if (buffer_cache_swizzle_stride_bytes_.has_value()) {
    this->stream << "tl::hcu_buffer_store_cache_swizzle<"
                 << buffer_cache_swizzle_stride_bytes_.value() << ", "
                 << data_type << ", " << desc.num_elements << ", "
                 << (pred == "true" ? "false" : "true") << ">(";
  } else {
    this->stream << "tl::hcu_buffer_store<" << data_type << ", "
                 << desc.num_elements << ", "
                 << (pred == "true" ? "false" : "true") << ">(";
  }
  this->stream << src_thread_buffer << ", "
               << "reinterpret_cast<" << data_type << "*>(" << desc.wave_ptr
               << "), " << desc.offset << ", " << pred << ", "
               << desc.element_space_size << ");\n";
}

void CodeGenTileLangHCU::PrintVecElemLoad(const std::string &vec, DataType t,
                                          int i,
                                          std::ostream &os) { // NOLINT(*)
  if (t.is_scalar()) {
    os << vec;
    return;
  }

  if (t.code() == DataType::kFloat8_e8m0fnu) {
    os << vec << ".data[" << i << "]";
    return;
  }

  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < (t.bits() == 8                        ? 16
                        : t.is_float4_e2m1fn()               ? 16
                        : (t.lanes() == 16)                  ? 16
                        : (t.lanes() == 32)                  ? 32
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    std::string type_name = t.is_int() ? "char" : "unsigned char";
    if (t.lanes() == 2 || t.lanes() == 3) {
      os << vec << "." << access[i % t.lanes()];
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      os << "((" << type_name << ")(" << ac << " >> " << i % 4 * 8 << "))";
    }
  } else if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 &&
             t.is_float()) {
    os << vec << "[" << i << "]";
  } else if (t.lanes() == 16 && t.is_bfloat16()) {
    // bfloat16x16: aggregate with inner data[N]; element access uses .data[i].
    os << vec << ".data[" << i << "]";
  } else if (t.is_float16() && t.lanes() == 16) {
    os << vec << "[" << i << "]";
  } else if (t.is_float16()) {
    os << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
       << access[i % 2];
  } else if (t.is_bfloat16()) {
    os << "((bfloat16x2*)(&(" << vec << "." << access[i / 2] << ")))->"
       << access[i % 2];
  } else if (t.is_float4_e2m1fn()) {
    if (t.lanes() <= 8) {
      int nibble_shift = i * 4;
      os << "((" << vec << " >> " << nibble_shift << ") & 0xF)";
    } else {
      int word = i / 8;
      int nibble_shift = (i % 8) * 4;
      os << "((" << vec << "." << access[word] << " >> " << nibble_shift
         << ") & 0xF)";
    }
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float()) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    os << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
       << ")))->" << access[i % 2];
  } else {
    os << vec << "." << access[i];
  }
}

void CodeGenTileLangHCU::PrintVecElemStore(const std::string &vec, DataType t,
                                           int i, const std::string &value) {
  this->PrintIndent();
  if (t.code() == DataType::kFloat8_e8m0fnu) {
    stream << vec << ".data[" << i << "] = " << value << ";\n";
    return;
  }
  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < (t.bits() == 8                        ? 16
                        : t.is_float4_e2m1fn()               ? 16
                        : (t.lanes() == 16)                  ? 16
                        : (t.lanes() == 32)                  ? 32
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (t.lanes() == 2 || t.lanes() == 3) {
      stream << vec << '.' << access[i % t.lanes()] << "="
             << "(" << value << ");\n";
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      stream << ac << "=";
      // Do not read the first undef lane.
      if (i != 0) {
        stream << ac << " & ~(0x000000ff << " << i % 4 * 8 << ") |";
      }
      stream << "(" << value << " << " << i % 4 * 8 << ");\n";
    }
  } else if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 &&
             t.is_float()) {
    stream << vec << "[" << i << "] = " << value << ";\n";
  } else if (t.lanes() == 16 && t.is_bfloat16()) {
    stream << vec << ".data[" << i << "] = " << value << ";\n";
  } else if (t.is_float16() && t.lanes() == 16) {
    stream << vec << "[" << i << "] = " << value << ";\n";
  } else if (t.is_float16()) {
    stream << "*((half_t*)(&(((half2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << "))) = " << value << ";\n";
  } else if (t.is_bfloat16()) {
    stream << "((bfloat16_t*)(&(" << vec << "." << access[i / 2] << ")))["
           << (i % 2) << "] = " << value << ";\n";
  } else if (t.is_float4_e2m1fn()) {
    int nibble_shift = (t.lanes() <= 8) ? i * 4 : (i % 8) * 4;
    std::string mask = "0xF";
    std::string dst =
        (t.lanes() <= 8) ? vec : (vec + "." + std::string(1, access[i / 8]));
    if (i == 0) {
      stream << dst << " = ((" << value << " & " << mask << ") << "
             << nibble_shift << ");\n";
    } else {
      stream << dst << " = (" << dst << " & ~(" << mask << " << "
             << nibble_shift << ")) | ((" << value << " & " << mask << ") << "
             << nibble_shift << ");\n";
    }
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float()) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    stream << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << " = " << value << ";\n";
  } else {
    stream << vec << "." << access[i] << " = " << value << ";\n";
  }
}

void CodeGenTileLangHCU::PrintStorageSync(const CallNode *op) {
  const auto &args = op->args;
  const std::string &sync = args[0].as<StringImmNode>()->value;
  if (sync == "warp") {
    // DO nothing.
  } else if (sync == "shared" || sync == "shared.dyn") {
    this->PrintIndent();
    if (args.size() == 3 && tl::TargetSupportsHcuEBarrier(target_)) {
      const auto *barrier_id = args[1].as<IntImmNode>();
      const auto *thread_count = args[2].as<IntImmNode>();
      ICHECK(barrier_id && thread_count)
          << "HCU partial storage sync requires constant barrier ID and "
             "thread count";
      int warp_size = tl::TargetHcuGetWarpSize(target_);
      ICHECK_EQ(thread_count->value % warp_size, 0)
          << "HCU partial storage sync thread count must be a multiple of "
          << warp_size;
      ICHECK_GE(barrier_id->value, 0);
      ICHECK_LT(barrier_id->value, 16);
      this->stream << "tl::ebarrier_sync_cnt(" << barrier_id->value << ", "
                   << thread_count->value / warp_size << ");\n";
    } else {
      // Preserve the existing behavior on HCU targets without EBarrier.
      this->stream << "__syncthreads();\n";
    }
  }
}

void CodeGenTileLangHCU::PrintStorageScope(const std::string &scope,
                                           std::ostream &os) { // NOLINT(*)
  ICHECK_NE(scope, "global")
      << "Cannot allocate global memory when targeting CUDA. You must pass "
         "all global arrays as input instead";
  if (scope == "shared") {
    os << "__shared__ ";
  } else if (scope == "shared.dyn") {
    os << "extern __shared__ __align__(1024) ";
  }
}

namespace {

bool IsFloat8E4m3(DataType t) {
  return t.is_float8_e4m3fn() || t.is_float8_e4m3fnuz() || t.is_float8_e4m3();
}

bool IsFloat8E5m2(DataType t) {
  return t.is_float8_e5m2() || t.is_float8_e5m2fnuz();
}

bool NeedsFp8NumericCvt(DataType from, DataType target) {
  return IsFloat8E4m3(from) || IsFloat8E4m3(target) || IsFloat8E5m2(from) ||
         IsFloat8E5m2(target);
}

// Intermediate cast for true numeric float<->fp8 convert (not bit reinterpret).
// Bare (fp8_e4_t)float C casts skip the converting ctor and yield garbage/NaN.
const char *Fp8NumericCvtCast(DataType from, DataType target) {
  if (IsFloat8E4m3(from) || IsFloat8E4m3(target))
    return "(fp8_cvt_t)";
  if (IsFloat8E5m2(from) || IsFloat8E5m2(target))
    return "(bf8_cvt_t)";
  return "";
}

} // namespace

std::string CodeGenTileLangHCU::CastFromTo(std::string value, DataType from,
                                           DataType target) {
  if (from == target)
    return value;
  ICHECK(from.code() != DataType::kFloat8_e8m0fnu &&
         target.code() != DataType::kFloat8_e8m0fnu)
      << "E8M0 is a bit carrier; use T.reinterpret, not a numeric cast";
  std::ostringstream os;
  os << "((";
  this->PrintType(target, os);
  os << ")";
  if (from.is_float16() && (target.is_int() || target.is_uint()) &&
      target.bits() == 8) {
    os << "(";
    if (target.is_uint()) {
      os << "u";
    }
    os << "int)";
  } else if (NeedsFp8NumericCvt(from, target)) {
    os << Fp8NumericCvtCast(from, target);
  }
  os << value << ")";
  return os.str();
}

void CodeGenTileLangHCU::VisitExpr_(const CastNode *op, std::ostream &os) {
  DataType from_ty = op->value.dtype();
  DataType target_ty = op->dtype;
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());
  ICHECK(from_ty == target_ty ||
         (from_ty.code() != DataType::kFloat8_e8m0fnu &&
          target_ty.code() != DataType::kFloat8_e8m0fnu))
      << "E8M0 is a bit carrier; use T.reinterpret, not a numeric cast";

  if (from_ty.is_scalar()) {
    // Non-fp8: plain C cast. fp8: CastFromTo inserts fp8_cvt_t/bf8_cvt_t.
    if (!NeedsFp8NumericCvt(from_ty, target_ty))
      return CodeGenC::VisitExpr_(op, os);
    os << CastFromTo(PrintExpr(op->value), from_ty, target_ty);
    return;
  }

  // Convert adjacent FP32 values to BF16 pairs.
  if (from_ty.is_float() && from_ty.bits() == 32 && target_ty.is_bfloat16() &&
      (from_ty.lanes() == 2 || from_ty.lanes() == 4 || from_ty.lanes() == 8) &&
      op->annotations.empty()) {
    std::string sret = name_supply_->FreshName("_");
    PrintIndent();
    PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    // Fragment inputs may be updated between casts; do not reuse their SSA
    // loads outside this expression.
    int ssa_scope = BeginScope();
    std::string src = SSAGetID(PrintExpr(op->value), from_ty);
    static constexpr char kFields[] = {'x', 'y', 'z', 'w'};
    for (int pair = 0; pair < from_ty.lanes() / 2; ++pair) {
      PrintIndent();
      stream << sret << '.' << kFields[pair]
             << " = __builtin_bit_cast(unsigned int, "
                "__builtin_hcu_cvt_pk_bf16_f32(";
      PrintVecElemLoad(src, from_ty, 2 * pair, stream);
      stream << ", ";
      PrintVecElemLoad(src, from_ty, 2 * pair + 1, stream);
      // No saturation: match the default round-to-nearest-even BF16 cast.
      stream << ", false));\n";
    }
    EndScope(ssa_scope);
    os << sret;
    return;
  }

  // Emit vector casts as per-lane unary ops (readable vs make_* packs).
  const char *type_cvt = NeedsFp8NumericCvt(from_ty, target_ty)
                             ? Fp8NumericCvtCast(from_ty, target_ty)
                             : "";
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(target_ty, stream);
  stream << ' ' << sret << ";\n";
  {
    std::string src = SSAGetID(PrintExpr(op->value), from_ty);
    for (int i = 0, lanes = from_ty.lanes(); i < lanes; ++i) {
      std::ostringstream val;
      val << "(";
      PrintType(target_ty.element_of(), val);
      val << ")" << type_cvt << "(";
      PrintVecElemLoad(src, from_ty, i, val);
      val << ")";
      PrintVecElemStore(sret, target_ty, i, val.str());
    }
  }
  os << sret;
}

void CodeGenTileLangHCU::VisitExpr_(const SelectNode *op, std::ostream &os) {
  if (!op->condition.dtype().is_fixed_length_vector()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  TVM_FFI_ICHECK(op->false_value->dtype == op->dtype &&
                 op->true_value->dtype == op->dtype &&
                 op->dtype.lanes() == op->condition.dtype().lanes());

  std::string result = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op->dtype, stream);
  stream << ' ' << result << "{};\n";
  for (int lane = 0; lane < op->dtype.lanes(); ++lane) {
    PrimExpr lane_select = VectorLaneScalarizer(lane)(GetRef<PrimExpr>(op));
    ICHECK(lane_select.dtype().is_scalar());
    PrintVecElemStore(result, op->dtype, lane, PrintExpr(lane_select));
  }
  os << result;
}

void CodeGenTileLangHCU::VisitExpr_(const NotNode *op, std::ostream &os) {
  if (!op->dtype.is_fixed_length_vector()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  std::string result = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op->dtype, stream);
  stream << ' ' << result << ";\n";
  int ssa_scope = BeginScope();
  {
    std::string value = SSAGetID(PrintExpr(op->a), op->a.dtype());
    for (int lane_index = 0; lane_index < op->dtype.lanes(); ++lane_index) {
      std::ostringstream lane;
      lane << "!bool(";
      PrintVecElemLoad(value, op->a.dtype(), lane_index, lane);
      lane << ')';
      PrintVecElemStore(result, op->dtype, lane_index, lane.str());
    }
  }
  EndScope(ssa_scope);
  os << result;
}

void CodeGenTileLangHCU::VisitExpr_(const FloorDivNode *op,
                                    std::ostream &os) { // NOLINT(*)
  // Match CUDA codegen behavior: lower FloorDiv to plain Div before printing.
  PrintExpr(tirx::Div(op->a, op->b), os);
}

void CodeGenTileLangHCU::VisitExpr_(const FloorModNode *op,
                                    std::ostream &os) { // NOLINT(*)
  // Match CUDA codegen behavior: lower FloorMod to plain Mod before printing.
  PrintExpr(tirx::Mod(op->a, op->b), os);
}

void CodeGenTileLangHCU::PrintCallExtern(Type ret_type,
                                         ffi::String global_symbol,
                                         const ffi::Array<PrimExpr> &args,
                                         bool skip_first_arg,
                                         std::ostream &os) { // NOLINT(*)
  std::string sym = global_symbol.operator std::string();
  if (sym.find("tl::mls::") != std::string::npos) {
    enable_gemm_mls_ = true;
  }
  if (sym.find("tl::tls::") == 0) {
    enable_tls_ = true;
  }
  DataType ret_dtype = GetRuntimeDataType(ret_type);
  if (ret_dtype.is_vector()) {
    //
    // Emit an unsupported vector call
    //
    // v = intrin_f((float4*)A[0], (float4*)B[0])
    //
    // as
    //
    // float4 __ret;
    // {
    //   float4 __arg0 = ((float4*)A)[0];
    //   float4 __arg1 = ((float4*)B)[0];
    //   __ret.x = intrin_f(__arg0.x, __arg1.x);
    //   __ret.y = intrin_f(__arg0.y, __arg1.y);
    //   __ret.z = intrin_f(__arg0.z, __arg1.z);
    //   __ret.w = intrin_f(__arg0.w, __arg1.w);
    // }
    // v = __ret;
    //
    // Declare the result vector.
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(ret_dtype, stream);
    stream << ' ' << sret << ";\n";
    {
      // Load arguments.
      std::vector<std::string> sargs;
      size_t arg_begin = static_cast<size_t>(skip_first_arg);
      for (size_t i = arg_begin; i < args.size(); ++i) {
        std::string val = SSAGetID(PrintExpr(args[i]), args[i].dtype());
        sargs.push_back(std::move(val));
      }

      // Emit a scalar call for each lane.
      for (int i = 0; i < ret_dtype.lanes(); ++i) {
        std::ostringstream scall;
        scall << global_symbol << "(";
        for (size_t j = 0; j < sargs.size(); ++j) {
          if (j > 0)
            scall << ", ";
          PrintVecElemLoad(sargs[j], args[arg_begin + j].dtype(), i, scall);
        }
        scall << ")";
        PrintVecElemStore(sret, ret_dtype, i, scall.str());
      }
    }
    os << sret;
  } else {
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg,
                              os);
  }
}

// Print a reference expression to a buffer.
std::string CodeGenTileLangHCU::GetBufferRef(DataType t,
                                             const BufferNode *buffer,
                                             PrimExpr index) {
  const VarNode *buffer_var = buffer->data.get();
  std::ostringstream os;
  std::string vid = GetVarID(buffer_var);
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  // bool is_vol = IsVolatile(buffer_var);
  // always false for tl cutlass backend.
  bool is_vol = false;

  auto ptr_cast = [this, is_vol, scope](DataType pointed_to) {
    std::ostringstream ptr_os;
    ptr_os << "(";
    if (is_vol) {
      ptr_os << "volatile ";
    }
    if (!scope.empty() && IsScopePartOfType()) {
      PrintStorageScope(scope, ptr_os);
    }
    PrintType(pointed_to, ptr_os);
    ptr_os << "*)";
    return ptr_os.str();
  };

  DataType buffer_element_dtype = buffer->dtype;

  std::string buffer_str = vid;
  if (!HandleTypeMatch(buffer_var, buffer_element_dtype) || is_vol) {
    std::stringstream temp;
    temp << "(" << ptr_cast(buffer_element_dtype) << vid << ")";
    buffer_str = temp.str();
  }

  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }
  // local.var is emitted as a scalar (see VisitStmt_(AllocBuffer)); no
  // indexing.
  if (scope == "local.var") {
    os << vid;
    return os.str();
  }

  std::string index_str = PrintExpr(index);
  if (t.bits() == 4 || (t.bits() == 1 && t.is_int())) {
    // This is a special case, because CodegenCUDA::PrintType()
    // returns "int" for bool and for 4-bit integers. In most cases,
    // we divide by the number of lanes to determine the index.
    // However, the backing type for scalar int4 and scalar bool is
    // int32.  Therefore, we need to divide by the ratio of their
    // sizes in that case.
    // Scalar float4_e2m1fn is the exception: it uses tl::pk_fp4_t byte
    // storage, with two logical fp4 elements per byte.
    int div_factor = (t.is_float4_e2m1fn() && t.lanes() == 1)
                         ? 2
                         : ((t.lanes() == 1) ? (32 / t.bits()) : t.lanes());

    os << "*("
       << "(" << ptr_cast(t) << vid << ")"
       << " + " << index_str << " / " << div_factor << ")";
  } else if (t == buffer_element_dtype) {
    os << buffer_str << "[" << index_str << "]";
  } else {
    os << "*" << ptr_cast(t) << "(" << buffer_str << " + " << index_str << ")";
  }

  return os.str();
}

void CodeGenTileLangHCU::VisitExpr_(const CallNode *op, std::ostream &os) {
  if (op->op.same_as(tl::scaled_cast()) ||
      op->op.same_as(tl::hcu_scaled_cast())) {
    ICHECK_EQ(tl::GetHcuArchString(target_), "gfx946")
        << "scaled_cast currently requires HCU gfx946";
    ICHECK_EQ(op->args.size(), 3U);
    const auto src = op->args[0].dtype();
    const auto dst = op->dtype;
    const auto sf = op->args[1].dtype();
    auto is_low = [](DataType t) {
      return t.is_float8_e4m3fn() || t.is_float8_e5m2() || t.is_float4_e2m1fn();
    };
    auto is_high = [](DataType t) {
      return t.is_float16() || t.is_bfloat16() ||
             (t.is_float() && t.bits() == 32);
    };
    const bool widen = is_low(src);
    ICHECK((widen && is_high(dst)) || (is_high(src) && is_low(dst)))
        << "scaled_cast unsupported conversion: " << src << " -> " << dst;
    ICHECK_EQ(src.lanes(), dst.lanes());
    ICHECK(!(src.is_float4_e2m1fn() || dst.is_float4_e2m1fn()) ||
           src.lanes() >= 2)
        << "scaled_cast packed FP4 requires vectorized pairs; scalar FP4 "
           "buffer accesses do not preserve logical nibble indexing";
    ICHECK_EQ(sf.bits(), 8);
    ICHECK_EQ(sf.code(), DataType::kFloat8_e8m0fnu);
    ICHECK(sf.lanes() == 1 || sf.lanes() == src.lanes());
    auto scalar_control = [](PrimExpr e) {
      while (const auto *broadcast = e.as<BroadcastNode>())
        e = broadcast->value;
      const auto *imm = e.as<IntImmNode>();
      ICHECK(imm) << "scaled_cast controls must be compile-time constants";
      return imm->value;
    };
    const int64_t clamp = scalar_control(op->args[2]);
    ICHECK(clamp == 0 || clamp == 1);
    ICHECK(widen || !clamp) << "scaled_cast clamp requires widening conversion";
    PrimExpr scale = op->args[1];
    if (const auto *broadcast = scale.as<BroadcastNode>())
      scale = broadcast->value;
    const bool shared_scale = scale.dtype().is_scalar();
    enable_scaled_cast_ = true;
    if (!(src.is_float8() && (dst.is_float16() || dst.is_bfloat16()))) {
      const auto low = widen ? src : dst;
      const auto high = widen ? dst : src;
      const int low_id = low.is_float4_e2m1fn() ? 2
                         : low.is_float8_e5m2() ? 1
                                                : 0;
      const int high_id = high.bits() == 32 ? 2 : high.is_bfloat16() ? 1 : 0;
      os << "tl::hcu::scaled_cast_convert<";
      PrintType(dst, os);
      os << ", " << dst.lanes() << ", " << low_id << ", " << high_id << ", "
         << widen << ", " << clamp << ", " << shared_scale << ">("
         << PrintExpr(op->args[0]) << ", " << PrintExpr(scale) << ")";
      return;
    }
    os << "tl::hcu::scaled_cast<";
    PrintType(dst, os);
    os << ", " << dst.lanes() << ", " << src.is_float8_e5m2() << ", "
       << dst.is_bfloat16() << ", " << clamp << ", " << shared_scale << ">("
       << PrintExpr(op->args[0]) << ", " << PrintExpr(scale) << ")";
    return;
  }

  if (op->op.same_as(tl::cache_warmup())) {
    // Each region contributes a pointer and four range parameters.
    ICHECK(!op->args.empty() && op->args.size() % 5 == 0)
        << "cache_warmup requires five arguments per region";
    enable_cache_warmup_ = true;
    has_cache_warmup_ = true;
    std::vector<std::string> args;
    for (const PrimExpr &arg : op->args) {
      args.push_back(PrintExpr(arg));
    }
    const size_t num_regions = args.size() / 5;
    std::vector<std::string> requests;
    for (size_t i = 0; i < num_regions; ++i) {
      std::string name =
          name_supply_->FreshName("cache_warmup_" + std::to_string(i));
      requests.push_back(name);
      PrintIndent();
      stream << "const auto " << name << " = tl::cache_warmup(";
      for (size_t j = 0; j < 5; ++j) {
        if (j != 0) {
          stream << ", ";
        }
        stream << args[5 * i + j];
      }
      stream << ");\n";
    }
    PrintIndent();
    stream << "unsigned ret"
              ";\n";
    PrintIndent();
    stream << "asm volatile(\n";
    for (size_t i = 0; i < num_regions; ++i) {
      const size_t operand = 1 + 2 * i;
      PrintIndent();
      stream << "  \"buffer_load_dword %0, %" << operand << ", %" << operand + 1
             << ", 0 offen\\n\\t\"\n";
    }
    PrintIndent();
    stream << "  : \"=&v\"(ret)\n";
    for (size_t i = 0; i < num_regions; ++i) {
      PrintIndent();
      stream << (i == 0 ? "  : " : "    ") << "\"v\"(" << requests[i]
             << ".byte_offset), \"s\"(" << requests[i] << ".resource)"
             << (i + 1 == num_regions ? "\n" : ",\n");
    }
    PrintIndent();
    stream << "  : \"memory\");\n";
    return;
  }

  // Optimize if_then_else(cond, BufferLoad/Cast(BufferLoad), zeros) to use
  // buffer_load with predicate instead of if-else.
  if (op->op.same_as(builtin::if_then_else()) && op->args.size() == 3) {
    const BufferLoadNode *load = ExtractBufferLoad(op->args[1]);
    if (load && IsProvablyZeroOrZeroBroadcast(op->args[2]) &&
        LoadWillUseAmdBufferOpsWithPredicate(op->args[1])) {
      std::string cond_str = PrintExpr(op->args[0]);
      std::string pred_var = name_supply_->FreshName("pred");
      PrintIndent();
      stream << "bool " << pred_var << " = " << cond_str << ";\n";
      predicate_stack_.push_back(pred_var);
      os << PrintExpr(op->args[1]);
      predicate_stack_.pop_back();
      return;
    }
  }

  if (op->op.same_as(builtin::reinterpret()) && op->args.size() == 1U &&
      !op->dtype.is_float4() && !op->args[0].dtype().is_float4()) {
    ICHECK_EQ(op->dtype.lanes() * op->dtype.bits(),
              op->args[0].dtype().lanes() * op->args[0].dtype().bits())
        << "reinterpret expects source and target to have the same number of "
           "bits";
    os << "__builtin_bit_cast(";
    this->PrintType(op->dtype, os);
    os << ", ";
    this->PrintExpr(op->args[0], os);
    os << ")";
    return;
  }

  auto print_extern_call_stmt = [&](std::string name, size_t offset = 0) {
    this->PrintIndent();
    this->stream << name << "(";
    for (size_t i = offset; i < op->args.size(); i++) {
      if (i > offset)
        this->stream << ", ";
      this->stream << this->PrintExpr(op->args[i]);
    }
    this->stream << ");\n";
  };
  if (op->op.same_as(builtin::ptx_cp_async())) {
    // args[0] = dst_access_ptr, args[1] = src_access_ptr, args[2] = bytes,
    // args[3] = predicate (optional)
    ICHECK(op->args.size() == 3 || op->args.size() == 4)
        << "ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
           "src_access_ptr, bytes, [predicate])";
    std::string dst = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    std::string size = this->PrintExpr(op->args[2]);
    this->PrintIndent();
    if (op->args.size() == 3) {
      this->stream << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src
                   << ");\n";
    } else {
      std::string condition = this->PrintExpr(op->args[3]);
      this->stream << "tl::cp_async_gs_conditional<" << size << ">(" << dst
                   << ", " << src << ", " << condition << ");\n";
    }
  } else if (op->op.same_as(tl::ptx_cp_async()) ||
             op->op.same_as(tl::hcu_cp_async_idxen())) {
    int total_bytes = GetTileLangCPAsyncTransferBytes(op);
    bool use_idxen = op->op.same_as(tl::hcu_cp_async_idxen());
    auto lds_base = use_idxen
                        ? cp_async_idxen_lds_base_uses_.find(GetRef<Call>(op))
                        : cp_async_idxen_lds_base_uses_.end();
    std::string dst;
    if (lds_base != cp_async_idxen_lds_base_uses_.end()) {
      dst = lds_base->second.name;
    } else {
      std::string annotated_wrap_index;
      if (auto value = op->annotations.Get(tl::attr::kHcuLdsWrapIndex)) {
        annotated_wrap_index =
            this->PrintExpr(Downcast<PrimExpr>(value.value()));
      }
      dst = ApplyCPAsyncLdsWrap(op, target_, this->PrintExpr(op->args[0]),
                                annotated_wrap_index);
    }
    std::string src = this->PrintExpr(op->args[1]);
    std::string size = std::to_string(total_bytes);
    if (use_idxen) {
      ICHECK_EQ(op->args.size(), 6U);
      ICHECK(IsValidCPAsyncTransferBytes(total_bytes));
    } else {
      ICHECK(op->args.size() == 3U || op->args.size() == 4U);
    }

    auto source = GetCPAsyncSourceInfo(op->args[1]);
    ICHECK(source.has_value()) << "Unable to identify HCU async-copy source";
    std::string source_offset_bytes =
        "(" + PrintExpr(source->element_offset) + ") * sizeof(" +
        HcuCkTemplateElemType(source->elem_type) + ")";
    this->PrintIndent();
    if (use_idxen) {
      auto resource =
          cp_async_idxen_resource_var_names_.find(source->buffer_var);
      ICHECK(resource != cp_async_idxen_resource_var_names_.end());
      std::string idxen = PrintExpr(op->args[4]);
      std::string condition = PrintExpr(op->args[3]);
      this->stream << "tl::cp_async_gs_idxen_conditional<" << size;
      if (lds_base != cp_async_idxen_lds_base_uses_.end()) {
        this->stream << ", " << lds_base->second.smem_offset;
      }
      this->stream << ">(" << dst << ", " << resource->second << ", "
                   << source_offset_bytes << ", " << idxen << ", " << condition
                   << ");\n";
    } else {
      auto resource = cp_async_resource_var_names_.find(source->buffer_var);
      ICHECK(resource != cp_async_resource_var_names_.end());
      if (op->args.size() == 3U) {
        this->stream << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src
                     << ", " << resource->second << ", " << source_offset_bytes
                     << ");\n";
      } else {
        std::string condition = this->PrintExpr(op->args[3]);
        this->stream << "tl::cp_async_gs_conditional<" << size << ">(" << dst
                     << ", " << src << ", " << resource->second << ", "
                     << source_offset_bytes << ", " << condition << ");\n";
      }
    }
  } else if (op->op.same_as(tl::ds_read_vector())) {
    ICHECK_EQ(op->args.size(), 3U);
    enable_ds_read_vector_ = true;
    std::string dst = PrintExpr(op->args[0]);
    std::string local_offset = PrintExpr(op->args[1]);
    const auto *load = op->args[2].as<BufferLoadNode>();
    ICHECK(load) << "HCU ds_read_vector requires a shared BufferLoad source";
    DataType shared_dtype = load->buffer->dtype.element_of();
    ICHECK(shared_dtype.is_float16() || shared_dtype.is_bfloat16() ||
           shared_dtype.is_float8_e4m3fn() || shared_dtype.is_float8_e5m2())
        << "HCU ds_read_vector requires fp16/bf16 or E4M3/E5M2 shared sources, "
           "got "
        << shared_dtype;
    const char *shared_elem_type = shared_dtype.bits() == 8     ? "int"
                                   : shared_dtype.is_bfloat16() ? "bfloat16_t"
                                                                : "half_t";
    std::ostringstream load_expr;
    PrintExpr(op->args[2], load_expr);
    PrintIndent();
    int64_t alt = 1;
    if (auto value = op->annotations.Get(tl::attr::kHcuDsReadAlt)) {
      const auto *interleave = value.value().as<IntImmNode>();
      ICHECK(interleave && !interleave->dtype.is_bool())
          << "ds_read_vector Alt must be a compile-time integer interleave";
      alt = interleave->value;
    }
    ICHECK(alt == 1 || alt == 2)
        << "ds_read_vector unsupported Alt=" << alt << "; expected 1 or 2";
    if (alt == 2) {
      ICHECK(shared_dtype.is_bfloat16())
          << "ds_read_vector Alt=2 requires a bfloat16 source";
      stream << "*(uint4 *)(" << dst << " + (" << local_offset
             << ")) = __builtin_bit_cast(uint4, "
                "__builtin_hcu_ds_read_m32x16_bf16_alt("
                "reinterpret_cast<TL_LDS_ADDR short *>(&("
             << load_expr.str() << "))));\n";
    } else {
      stream << "tl::ds_read_vector(*(float32x4 *)(" << dst << " + ("
             << local_offset << ")), reinterpret_cast<TL_LDS_ADDR "
             << shared_elem_type << " *>(&(" << load_expr.str() << ")));\n";
    }
  } else if (op->op.same_as(builtin::ptx_commit_group())) {
    print_extern_call_stmt("tl::cp_async_commit");
  } else if (op->op.same_as(builtin::ptx_wait_group())) {
    int n = Downcast<IntImm>(op->args[0])->value;
    std::string func_name = "tl::cp_async_wait<" + std::to_string(n) + ">";
    print_extern_call_stmt(func_name, 1);
  } else if (op->op.same_as(tl::async_gld_sld_fence())) {
    print_extern_call_stmt("tl::async_gld_sld_fence");
  } else if (op->op.same_as(tl::async_gld_fence())) {
    print_extern_call_stmt("tl::async_gld_fence");
  } else if (op->op.same_as(builtin::create_barriers())) {
    this->PrintIndent();
    int barrier_count = Downcast<IntImm>(op->args[0])->value;
    std::string barrier_name = "_mbarrier";
    this->stream << "__shared__ uint64_t " << barrier_name << "["
                 << barrier_count << "];\n";
  } else if (op->op.same_as(builtin::ptx_arrive_barrier())) {
    print_extern_call_stmt("tl::mbarrier_arrive");
  } else if (op->op.same_as(builtin::ptx_init_barrier_thread_count())) {
    print_extern_call_stmt("tl::mbarrier_init");
  } else if (op->op.same_as(builtin::ptx_arrive_barrier_expect_tx())) {
    print_extern_call_stmt("tl::mbarrier_arrive_expect_tx");
  } else if (op->op.same_as(builtin::ptx_cp_async_barrier())) {
    print_extern_call_stmt("tl::mbarrier_cp_async_arrive");
  } else if (op->op.same_as(tl::mbarrier_expect_tx())) {
    print_extern_call_stmt("tl::mbarrier_expect_tx");
  } else if (op->op.same_as(tl::mbarrier_wait_parity())) {
    print_extern_call_stmt("tl::mbarrier_wait");
  } else if (op->op.same_as(tl::abarrier_init())) {
    print_extern_call_stmt("tl::abarrier_init");
  } else if (op->op.same_as(tl::abarrier_inv())) {
    print_extern_call_stmt("tl::abarrier_inv");
  } else if (op->op.same_as(tl::abarrier_arrive())) {
    std::string abar_id = this->PrintExpr(op->args[0]);
    if (const auto *imm = op->args[1].as<IntImmNode>()) {
      if (imm->value == 1) {
        os << "tl::abarrier_arrive(" << abar_id << ")";
      } else {
        os << "tl::abarrier_arrive_cnt(" << abar_id << ", " << imm->value
           << ")";
      }
    } else {
      os << "tl::abarrier_arrive_cnt(" << abar_id << ", "
         << this->PrintExpr(op->args[1]) << ")";
    }
  } else if (op->op.same_as(tl::abarrier_try_wait())) {
    os << "tl::abarrier_try_wait(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::abarrier_wait())) {
    print_extern_call_stmt("tl::abarrier_wait");
  } else if (op->op.same_as(tl::abarrier_test_wait())) {
    os << "tl::abarrier_test_wait(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::abarrier_seq())) {
    print_extern_call_stmt("tl::abarrier_seq");
  } else if (op->op.same_as(tl::abarrier_expect_tx())) {
    print_extern_call_stmt("tl::abarrier_expect_tx");
  } else if (op->op.same_as(tl::abarrier_complete_tx())) {
    print_extern_call_stmt("tl::abarrier_complete_tx");
  } else if (op->op.same_as(tl::ebarrier_sync())) {
    print_extern_call_stmt("tl::ebarrier_sync");
  } else if (op->op.same_as(tl::ebarrier_sync_cnt())) {
    print_extern_call_stmt("tl::ebarrier_sync_cnt");
  } else if (op->op.same_as(tl::ebarrier_arrive())) {
    print_extern_call_stmt("tl::ebarrier_arrive");
  } else if (op->op.same_as(tl::ptx_stmatrix())) {
    int trans = Downcast<IntImm>(op->args[0])->value;
    int num = Downcast<IntImm>(op->args[1])->value;
    std::string func_name = "tl::ptx_stmatrix_x" + std::to_string(num);
    if (trans == 1)
      func_name += "_trans";
    print_extern_call_stmt(func_name, 2);
  } else if (op->op.same_as(tl::wait_wgmma())) {
    this->PrintIndent();
    int num_mma = Downcast<IntImm>(op->args[0])->value;
    this->stream << "tl::wait_wgmma<" << std::to_string(num_mma) << ">();\n";
  } else if (op->op.same_as(tl::sync_warp())) {
    this->PrintIndent();
    this->stream << "tl::sync_warp(";
    if (!op->args.empty()) {
      this->stream << this->PrintExpr(op->args[0]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::sync_grid())) {
    LOG(FATAL) << "tl.sync_grid is not supported on HCU";
  } else if (op->op.same_as(tl::pack_b16())) {
    os << "__pack_half2(" << this->PrintExpr(op->args[0]) << ", "
       << this->PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::sync_grid())) {
    LOG(FATAL) << "tl.sync_grid is not supported on HCU";
  } else if (op->op.same_as(tl::any_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.any_sync expects <mask, predicate>.";
    os << "__any(" << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::all_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.all_sync expects <mask, predicate>.";
    os << "__all(" << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::ballot_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.ballot_sync expects <mask, predicate>.";
    os << "((unsigned long long)__ballot(" << PrintExpr(op->args[1]) << "))";
  } else if (op->op.same_as(tl::ballot())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.ballot expects <predicate>.";
    os << "((unsigned long long)__ballot(" << PrintExpr(op->args[0]) << "))";
  } else if (op->op.same_as(tl::activemask())) {
    ICHECK(op->args.empty()) << "tl.activemask takes no arguments.";
    os << "((unsigned long long)__ballot(1))";
  } else if (op->op.same_as(tl::syncthreads_count())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.syncthreads_count expects <predicate>.";
    os << "__syncthreads_count(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_and())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_and expects <predicate>.";
    os << "__syncthreads_and(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_or())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_or expects <predicate>.";
    os << "__syncthreads_or(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::shfl_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_sync expects <mask, value, src_lane, width>.";
    os << "__shfl(" << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2])
       << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_xor_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_xor_sync expects <mask, value, lane_mask, width>.";
    os << "__shfl_xor(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_down_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_down_sync expects <mask, value, delta, width>.";
    os << "__shfl_down(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_up_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_up_sync expects <mask, value, delta, width>.";
    os << "__shfl_up(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::match_any_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.match_any_sync expects <mask, value>.";
    os << "tl::match_any_sync((unsigned long long)(" << PrintExpr(op->args[0])
       << "), " << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::match_all_sync())) {
    LOG(FATAL) << "tl.match_all_sync is not supported on HCU";
  } else if (op->op.same_as(tl::hcu_get_lane_idx())) {
    ICHECK_LE(op->args.size(), 1)
        << "tl.get_lane_idx expects at most one argument <warp_size>.";
    os << "tl::get_lane_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::hcu_get_wave_idx())) {
    ICHECK_LE(op->args.size(), 1)
        << "tl.get_warp_idx expects at most one argument <warp_size>.";
    os << "tl::get_warp_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::hcu_get_wave_idx_sync())) {
    ICHECK_LE(op->args.size(), 1)
        << "tl.hcu_get_wave_idx_sync expects at most one wave size argument";
    os << "tl::get_warp_idx_sync(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::hcu_get_wave_group_idx())) {
    ICHECK_LE(op->args.size(), 2)
        << "tl.hcu_get_wave_group_idx expects wave size and waves per group";
    os << "tl::get_warp_group_idx(";
    for (size_t i = 0; i < op->args.size(); ++i) {
      if (i != 0)
        os << ", ";
      os << PrintExpr(op->args[i]);
    }
    os << ")";
  } else if (op->op.same_as(tl::get_wave_id())) {
    os << "__builtin_hcu_get_wave_id()";
  } else if (op->op.same_as(tl::hcu_ieee_fmaf())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.ieee_fmaf expects <x, y, z, rounding_mode>.";
    std::string rounding_mode = Downcast<StringImm>(op->args[3])->value;
    ICHECK(rounding_mode == "rn")
        << "HCU only supports tl.ieee_fmaf(..., rounding_mode=\"rn\").";
    ICHECK(op->dtype.is_float()) << "tl.ieee_fmaf on HCU is currently only "
                                    "implemented for float32/float64.";
    if (op->dtype.bits() == 32) {
      os << "fmaf(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
         << ", " << PrintExpr(op->args[2]) << ")";
    } else {
      os << "fma(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
         << ", " << PrintExpr(op->args[2]) << ")";
    }
  } else if (op->op.same_as(tl::add2()) || op->op.same_as(tl::sub2()) ||
             op->op.same_as(tl::mul2()) || op->op.same_as(tl::fma2()) ||
             op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
             op->op.same_as(tl::abs2())) {
    std::string op_name;
    std::vector<PrimExpr> packed_args(op->args.begin(), op->args.end());
    if (op->op.same_as(tl::add2()))
      op_name = "add2";
    else if (op->op.same_as(tl::sub2()))
      op_name = "sub2";
    else if (op->op.same_as(tl::mul2()))
      op_name = "mul2";
    else if (op->op.same_as(tl::fma2()))
      op_name = "fma2";
    else if (op->op.same_as(tl::max2()))
      op_name = "max2";
    else if (op->op.same_as(tl::min2()))
      op_name = "min2";
    else
      op_name = "abs2";

    DataType dtype = op->dtype;
    bool need_cast =
        (dtype.is_bfloat16() || dtype.is_float16()) && dtype.lanes() == 2;
    std::string native_type;
    if (dtype.is_bfloat16()) {
      native_type = "bfloat16x2";
    } else if (dtype.is_float16()) {
      native_type = "float16x2";
    }

    auto print_arg = [&](const PrimExpr &arg) -> std::string {
      std::string arg_str = PrintExpr(arg);
      if (need_cast) {
        return "tl::from_uint1<" + native_type + ">(" + arg_str + ")";
      }
      return arg_str;
    };

    if (need_cast) {
      os << "tl::to_uint1(tl::" << op_name << "(";
    } else {
      os << "tl::" << op_name << "(";
    }
    os << print_arg(packed_args[0]);
    for (size_t i = 1; i < packed_args.size(); ++i) {
      os << ", " << print_arg(packed_args[i]);
    }
    os << ")";
    if (need_cast) {
      os << ")";
    }
  } else if (op->op.same_as(tl::__ldg())) {
    const BufferLoadNode *bl = op->args[0].as<BufferLoadNode>();
    ICHECK(bl) << "T.__ldg expects a BufferLoad as the first argument.";
    ICHECK_EQ(bl->indices.size(), 1)
        << "T.__ldg currently supports flattened 1D buffer accesses.";
    const BufferNode *buffer = bl->buffer.get();
    PrimExpr base = bl->indices[0];
    auto buffer_ref = this->GetBufferRef(op->dtype, buffer, base);
    os << buffer_ref;
  } else if (op->op.same_as(builtin::tvm_fill_fragment())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 6U);
    os << "nvcuda::wmma::fill_fragment(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ")";
  } else if (op->op.same_as(builtin::tvm_load_matrix_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::load_matrix_sync(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[6], os);
    os << ")";
  } else if (op->op.same_as(builtin::tvm_store_matrix_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::store_matrix_sync(";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[6], os);
    if (const StringImmNode *str = op->args[7].as<StringImmNode>()) {
      os << ", nvcuda::wmma::mem_" << str->value;
    } else {
      LOG(FATAL) << "Invalid parameters";
    }
    os << ")";
  } else if (op->op.same_as(builtin::tvm_mma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::mma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(builtin::tvm_bmma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::bmma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(tl::hcu_mmac())) {
    // arg 0: prefix: {otype}_{intrM}x{intrN}x{intrK}_{itype}
    // arg 1: A layout: row/col
    // arg 2: B layout: row/col
    // arg 3: A precision: float16, float32, ...
    // arg 4: B precision: float16, float32, ...
    // arg 5: C precision: float32, float64, ...
    // arg 6: A multiplicand
    // arg 7: A multiplicand index
    // arg 8: B multiplicand
    // arg 9: B multiplicand index
    // arg 10: C accumulator
    // arg 11: C accumulator index
    // arg 12 (optional): use a zero input accumulator, keeping C as output

    ICHECK(op->args.size() == 12U || op->args.size() == 13U)
        << "Invalid number of arguments for hcu_mmac";
    std::string prefix = Downcast<StringImm>(op->args[0])->value;
    std::string A_layout = Downcast<StringImm>(op->args[1])->value;
    std::string B_layout = Downcast<StringImm>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_bias = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_bias = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);
    ICHECK(A_layout == "row" || B_layout == "row")
        << "Matrix core only support row major";
    bool hcu_tf32_ab = false;
    auto ab_hint = op->annotations.find("tl.hcu_tf32_ab");
    if (ab_hint != op->annotations.end()) {
      const auto *imm = (*ab_hint).second.as<IntImmNode>();
      hcu_tf32_ab = imm && imm->value != 0;
    }
    // TVM dtype -> C type for __builtin_hcu_mmac_*; packed A/B must match
    // tl_templates/hcu/gemm.h (int8 / FP8 MMAC pass int32x2 to builtins).
    std::unordered_map<std::string, std::string> dtype_map = {
        {"int8", "char"},
        {"int32", "int"},
        {"int8x4", "int32_t"},
        {"int8x8", "int32x2"},
        {"uint8x8", "int32x2"},
        {"int32x2", "int32x2"},
        {"int32x4", "int32x4"},
        {"float16", "half"},
        {"float32", "float"},
        {"float64", "double"},
        {"float16x4", "float16x4"},
        {"float16x8", "float16x8"},
        {"bfloat16x4", "bfloat16x4_vec"},
        {"bfloat16x8", "bfloat16x8_vec"},
        {"float32x2", "float32x2"},
        {"float32x4", "float32x4"},
        {"float8_e4m3", "fp8_e4_t"},
        {"float8_e4m3x4", "fp8_e4_4_t"},
        {"float8_e4m3x8", "int32x2"},
        {"float8_e4m3fn", "fp8_e4_t"},
        {"float8_e4m3fnx4", "fp8_e4_4_t"},
        {"float8_e4m3fnx8", "int32x2"},
        {"float8_e4m3fnuz", "fp8_e4_t"},
        {"float8_e4m3fnuzx4", "fp8_e4_4_t"},
        {"float8_e4m3fnuzx8", "int32x2"},
        {"float8_e5m2", "fp8_e5_t"},
        {"float8_e5m2x4", "fp8_e5_4_t"},
        {"float8_e5m2x8", "int32x2"},
        {"float8_e5m2fnuzx4", "fp8_e5_4_t"},
        {"float8_e5m2fnuzx8", "int32x2"},
        {"float4_e2m1fn", "tl::pk_fp4_t"},
        {"float4_e2m1fnx8", "int32_t"},
        {"float4_e2m1fnx16", "int32x2"},
        {"float32x16", "float32x16"},
        {"float32x32", "float32x32"}};

    std::string lit = "";
    if (prefix.find("_lit") != std::string::npos) {
      bool use_lit = true;
      auto lit_hint = op->annotations.find("tl.hcu_use_lit");
      if (lit_hint != op->annotations.end()) {
        const auto *imm = (*lit_hint).second.as<IntImmNode>();
        use_lit = imm && imm->value != 0;
      }
      lit = use_lit ? ", 1" : ", 0";
    }
    std::string clamp = "";
    if (prefix.find("_clamp") != std::string::npos) {
      clamp = ", 0";
    }
    std::string lts = "";
    if (prefix.find("_lts") != std::string::npos) {
      bool use_lts = false;
      auto lts_hint = op->annotations.find("tl.hcu_use_lts");
      if (lts_hint != op->annotations.end()) {
        const auto *imm = (*lts_hint).second.as<IntImmNode>();
        use_lts = imm && imm->value != 0;
      }
      lts = use_lts ? ", 1" : ", 0";
    } else if (prefix == "16x16x4_f32") {
      // The unified native-f32 K4 builtin exposes LTS as an optional argument
      // instead of encoding it in the builtin name.  Emit the argument
      // explicitly so generated code always shows whether transposition is
      // enabled.
      bool use_lts = false;
      auto lts_hint = op->annotations.find("tl.hcu_use_lts");
      if (lts_hint != op->annotations.end()) {
        const auto *imm = (*lts_hint).second.as<IntImmNode>();
        use_lts = imm && imm->value != 0;
      }
      lts = use_lts ? ", 1" : ", 0";
    }
    if (prefix.find("_f8f6f4") != std::string::npos) {
      auto real_a_dtype =
          GetStringImmAnnotation(op->annotations, "tl.hcu_mmac_a_dtype");
      auto real_b_dtype =
          GetStringImmAnnotation(op->annotations, "tl.hcu_mmac_b_dtype");
      ICHECK(real_a_dtype && real_b_dtype)
          << "f8f6f4 MMAC requires tl.hcu_mmac_a_dtype and "
             "tl.hcu_mmac_b_dtype annotations with the logical operand "
             "types; packed uint8 register types are ambiguous";
      lit = ", " +
            std::to_string(GetF8F6F4RealABTypeId(*real_a_dtype, *real_b_dtype));
      if (prefix.find("_lit_lts") != std::string::npos) {
        bool use_lit = false;
        auto lit_hint = op->annotations.find("tl.hcu_use_lit");
        if (lit_hint != op->annotations.end()) {
          const auto *imm = (*lit_hint).second.as<IntImmNode>();
          use_lit = imm && imm->value != 0;
        }
        bool use_lts = false;
        auto lts_hint = op->annotations.find("tl.hcu_use_lts");
        if (lts_hint != op->annotations.end()) {
          const auto *imm = (*lts_hint).second.as<IntImmNode>();
          use_lts = imm && imm->value != 0;
        }
        lts = ", " + std::to_string(use_lit ? 1 : 0) + ", " +
              std::to_string(use_lts ? 1 : 0);
      } else {
        lts = "";
      }
    }
    std::string accumulator =
        "*((" + dtype_map.at(C_dtype) + "*)" + c_ref + " + " + c_bias + ")";
    if (op->args.size() == 13U && !is_zero(op->args[12])) {
      // Value-initialize the actual MMAC accumulator type, including all vector
      // lanes. Do not clear the destination or assume float32x4 accumulators.
      const std::string zero = dtype_map.at(C_dtype) + "{}";
      if (is_one(op->args[12])) {
        accumulator = zero;
      } else {
        accumulator = "(" + PrintExpr(op->args[12]) + " ? " + zero + " : " +
                      accumulator + ")";
      }
    }
    std::string call_mfma_code =
        "*((({C_dtype}*){c_ref}) + {c_bias}) = {mfma_buildin}("
        "*((({A_dtype}*){a_ref_cast}) + {a_bias}), "
        "*((({B_dtype}*){b_ref_cast}) + {b_bias}), "
        "{accumulator}{lit_suffix}{clamp_suffix}{lts_suffix})";
    std::string mfma_buildin = "__builtin_hcu_mmac_" + prefix;
    Replacer replacer;

    replacer.register_rule("{mfma_buildin}", mfma_buildin);
    replacer.register_rule("{accumulator}", accumulator);
    replacer.register_rule("{A_dtype}", dtype_map[A_dtype]);
    replacer.register_rule("{B_dtype}", dtype_map[B_dtype]);
    replacer.register_rule("{C_dtype}", dtype_map[C_dtype]);
    replacer.register_rule(
        "{a_ref_cast}",
        hcu_tf32_ab ? ("reinterpret_cast<int *>(" + a_ref + ")") : a_ref);
    replacer.register_rule(
        "{b_ref_cast}",
        hcu_tf32_ab ? ("reinterpret_cast<int *>(" + b_ref + ")") : b_ref);
    replacer.register_rule("{a_bias}", a_bias);
    replacer.register_rule("{b_bias}", b_bias);
    replacer.register_rule("{c_ref}", c_ref);
    replacer.register_rule("{c_bias}", c_bias);
    replacer.register_rule("{lit_suffix}", lit);
    replacer.register_rule("{clamp_suffix}", clamp);
    replacer.register_rule("{lts_suffix}", lts);
    os << replacer.rewrite(call_mfma_code);
  } else if (op->op.same_as(tl::hcu_wmma())) {
    ICHECK(op->args.size() == 12U) << "tvm_rdna_wmma expects 12 arguments";
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_bias = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_bias = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);

    std::string wmma_builtin = "__builtin_amdgcn_wmma_" + shape + "_gfx12";

    std::string call_wmma_code = R"({
      typedef __attribute__((__vector_size__(8 * sizeof(__fp16)))) __fp16 tl_v8f16;
      typedef __attribute__((__vector_size__(8 * sizeof(float)))) float tl_v8f32;
      *((tl_v8f32*){c_ref} + {c_bias}) = {wmma_builtin}(
          *((tl_v8f16*){a_ref} + {a_bias}),
          *((tl_v8f16*){b_ref} + {b_bias}),
          *((tl_v8f32*){c_ref} + {c_bias}));
    })";
    Replacer wmma_replacer;
    wmma_replacer.register_rule("{wmma_builtin}", wmma_builtin);
    wmma_replacer.register_rule("{a_ref}", a_ref);
    wmma_replacer.register_rule("{a_bias}", a_bias);
    wmma_replacer.register_rule("{b_ref}", b_ref);
    wmma_replacer.register_rule("{b_bias}", b_bias);
    wmma_replacer.register_rule("{c_ref}", c_ref);
    wmma_replacer.register_rule("{c_bias}", c_bias);
    os << wmma_replacer.rewrite(call_wmma_code);
  } else if (op->op.same_as(builtin::thread_return())) {
    os << "return";
  } else if (TryEmitDistributedCall(GetRef<Call>(op), os)) {
    // The distributed emitter owns validation and usage tracking.
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    os << "tl::warp_reduce_sum(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    os << "tl::warp_reduce_max(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    os << "tl::warp_reduce_min(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    os << "tl::warp_reduce_bitand(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    os << "tl::warp_reduce_bitor(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAdd(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    os << "AtomicAddRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx2(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op())) {
    os << "AtomicAddx2Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx4(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    os << "AtomicAddx4Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    os << "AtomicLoad(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string value = PrintExpr(op->args[1]);
    std::string memory_order = PrintExpr(op->args[2]);
    this->PrintIndent();
    this->stream << "AtomicStore(" << dst_ptr << ", " << value << ", "
                 << memory_order << ");\n";
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMax(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    os << "AtomicMaxRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMin(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    os << "AtomicMinRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicOr(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return;
  } else if (op->op.same_as(tl::rng_init())) {
    this->need_hiprand_kernel_h_ = true;
    auto it = rng_state_name_map_.find(op);
    ICHECK(it != rng_state_name_map_.end())
        << "tl.rng_init call was not registered by the AddFunction pre-scan";
    this->hiprand_random_generator_state = it->second;
    this->hiprand_random_generator_state_type =
        op->args[3].as<StringImmNode>()->value;
    this->PrintIndent();
    this->stream << "hiprand_init(" << PrintExpr(op->args[0]) << ", "
                 << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2])
                 << ", &" << this->hiprand_random_generator_state << ");\n";
    return;
  } else if (op->op.same_as(tl::rng_rand())) {
    this->need_hiprand_kernel_h_ = true;
    os << "hiprand(&" << this->hiprand_random_generator_state << ")";
    return;
  } else if (op->op.same_as(tl::rng_rand_float())) {
    this->need_hiprand_kernel_h_ = true;
    os << "hiprand_" << op->args[0].as<StringImmNode>()->value;
    if (op->dtype.bits() == 64) {
      os << "_double";
    }
    os << "(&" << this->hiprand_random_generator_state << ")";
    return;
  } else if (op->op.same_as(tl::hcu_set_max_nreg())) {
    this->PrintIndent();
    int nreg = Downcast<IntImm>(op->args[0])->value;
    this->stream << "__builtin_hcu_s_set_vgpr_size(" << nreg << ");\n";
    return;
  } else if (op->op.same_as(tl::hcu_wdra_init())) {
    if (wdra_init_emitted_) {
      return;
    }
    this->PrintIndent();
    PrintHcuWdraInit(this->stream, op->args);
    this->stream << ";\n";
    return;
  } else if (op->op.same_as(tl::no_set_max_nreg())) {
    // HCU doesn't need explicit register management like CUDA
    // This is a no-op for HIP
    return;
  } else if (op->op.same_as(tl::annotate_producer_reg_dealloc()) ||
             op->op.same_as(tl::annotate_consumer_reg_alloc())) {
    // CUDA warpgroup register hints; not used on HCU (no
    // AnnotateWarpGroupRegAlloc pass). Swallow if they appear from
    // shared/copied kernels.
    return;
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangHCU::VisitStmt_(const AttrStmtNode *op) {
  if (op->attr_key == tl::attr::kHcuBufferCacheSwizzleStride) {
    const auto *stride = op->value.as<IntImmNode>();
    ICHECK(stride && stride->value > 0)
        << "HCU buffer cache-swizzle stride must be a positive integer";
    auto previous = buffer_cache_swizzle_stride_bytes_;
    buffer_cache_swizzle_stride_bytes_ = stride->value;
    VisitStmt(op->body);
    buffer_cache_swizzle_stride_bytes_ = previous;
    return;
  }
  if (op->attr_key == tl::attr::kLexicalAllocScope) {
    PrintIndent();
    stream << "{\n";
    int scope = BeginScope();
    PrintStmt(op->body);
    EndScope(scope);
    PrintIndent();
    stream << "}\n";
    return;
  }
  if (op->attr_key == s_tir::attr::async_commit_queue_scope) {
    const IntImmNode *queue_id = op->value.as<IntImmNode>();
    ICHECK(queue_id && queue_id->value == 0)
        << "For CUDA, the index of an async queue must be 0.";
    this->VisitStmt(op->body);
    auto commit_group = Call(DataType::Void(), builtin::ptx_commit_group(), {});
    this->VisitExpr(commit_group, this->stream);
    return;
  } else if (op->attr_key == s_tir::attr::async_wait_queue_scope) {
    auto wait_attrs = GetAsyncWaitAttributes(op);
    auto queue_id = wait_attrs.first.as<IntImmNode>();
    ICHECK(queue_id && queue_id->value == 0)
        << "For CUDA, the index of an async queue must be 0.";
    auto wait_cnt = wait_attrs.second;
    auto wait_group =
        Call(DataType::Void(), builtin::ptx_wait_group(), {wait_cnt});
    this->VisitExpr(wait_group, this->stream);
    auto inner = op->body.as<AttrStmtNode>();
    ICHECK(inner);
    this->VisitStmt(inner->body);
    return;
  } else if (op->attr_key == "threadblock_swizzle_pattern") {
    this->PrintIndent();
    std::string func_name;
    int panel_size = 0;
    if (const auto *call = op->value.as<CallNode>()) {
      if (call->op.same_as(tirx::builtin::tvm_tuple()) &&
          call->args.size() >= 2) {
        const auto *name_node = call->args[0].as<StringImmNode>();
        const auto *size_node = call->args[1].as<IntImmNode>();
        ICHECK(name_node && size_node) << "threadblock_swizzle_pattern expects "
                                          "tvm_tuple(device_func, panel_size)";
        func_name = name_node->value;
        panel_size = static_cast<int>(size_node->value);
      }
    }
    ICHECK(!func_name.empty() && panel_size > 0)
        << "threadblock_swizzle_pattern: failed to extract func_name and "
           "panel_size";
    ICHECK(func_name == "rasterization2DRow" ||
           func_name == "rasterization2DColumn")
        << "threadblock swizzle pattern `" << func_name
        << "` is not supported by the HCU backend";
    this->stream << "const dim3 blockIdx = tl::" << func_name << "<"
                 << panel_size << ">();\n";
    this->VisitStmt(op->body);
    return;
  } else if (op->attr_key == tl::attr::kHcuDirectToLds) {
    if (auto map = op->node.as<Map<String, PrimExpr>>()) {
      for (const auto &[var, enabled] : map.value()) {
        if (auto int_val = enabled.as<IntImmNode>()) {
          if (int_val->value != 0) {
            buffer_ops_disable_param_names_.insert(var);
          }
        }
      }
    }
  } else if (op->attr_key == tl::attr::kHcuBufferOpsRebaseMap) {
    const auto *var = op->node.as<VarNode>();
    ICHECK(var) << tl::attr::kHcuBufferOpsRebaseMap
                << " expects the buffer data Var in AttrStmt.node";

    const auto *enabled = op->value.as<IntImmNode>();
    ICHECK(enabled) << tl::attr::kHcuBufferOpsRebaseMap
                    << " expects a constant boolean value";

    const std::string name = var->name_hint;
    const bool was_enabled = buffer_ops_rebase_param_names_.count(name);
    if (enabled->value != 0)
      buffer_ops_rebase_param_names_.insert(name);
    else
      buffer_ops_rebase_param_names_.erase(name);
    this->VisitStmt(op->body);
    if (was_enabled)
      buffer_ops_rebase_param_names_.insert(name);
    else
      buffer_ops_rebase_param_names_.erase(name);
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangHCU::VisitStmt_(const AllocBufferNode *op) {
  std::string vid = AllocVarID(op->buffer->data.get());

  this->PrintIndent();
  std::string scope = GetPtrStorageScope(op->buffer->data);
  DataType dtype = op->buffer->dtype;

  PrintStorageScope(scope, stream);
  const bool align_local_fp4_array =
      scope != "shared.dyn" && scope != "local.var" &&
      dtype.is_float4_e2m1fn() && dtype.is_scalar();
  if (align_local_fp4_array) {
    stream << "__align__(16) ";
  }
  PrintType(dtype, stream);

  if (scope == "shared.dyn") {
    stream << ' ' << vid << "[];\n";
  } else {
    auto alloc_ref = GetRef<AllocBuffer>(op);
    auto opt_size = alloc_ref.ConstantAllocationSize();
    ICHECK(opt_size.has_value() && opt_size.value() > 0)
        << "Can only handle constant size stack allocation for now";
    size_t constant_size = static_cast<size_t>(opt_size.value());

    if ((op->buffer->dtype == DataType::Int(4) ||
         op->buffer->dtype == DataType::UInt(4) ||
         op->buffer->dtype == DataType::Int(1)) &&
        scope == "shared") {
      const size_t elements_per_storage_word = 32 / op->buffer->dtype.bits();
      constant_size = (constant_size + elements_per_storage_word - 1) /
                      elements_per_storage_word;
    }

    if (scope == "local.var") {
      PrimExpr init = tirx::make_const(op->buffer->dtype, 0);
      auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
      if (init_it != op->annotations.end()) {
        PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
        if (!user_init.dtype().is_void() &&
            user_init.dtype() != op->buffer->dtype) {
          user_init = tirx::Cast(op->buffer->dtype, user_init);
        }
        init = user_init;
      }
      stream << ' ' << vid << " = " << PrintExpr(init) << ";\n";
    } else {
      stream << ' ' << vid << '[' << constant_size << "];\n";
    }
  }

  RegisterHandleType(op->buffer->data.get(), op->buffer->dtype);
}

void CodeGenTileLangHCU::VisitExpr_(const RampNode *op, std::ostream &os) {
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  ICHECK_LE(lanes, 4)
      << "ValueError: Ramp of more than 4 lanes is not allowed.";
  os << "(make_";
  PrintType(op->dtype, os);
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << PrintExpr(op->base) << ")"
       << "+(" << PrintExpr(op->stride) << "*" << i << ")";
    if (i != lanes - 1)
      os << ", ";
  }
  os << "))";
}

void CodeGenTileLangHCU::VisitExpr_(const ShuffleNode *op,
                                    std::ostream &os) { // NOLINT(*)
  DataType t = op->dtype;
  bool is_bf16x2 = t.is_bfloat16() && t.lanes() == 2;
  bool is_fp16x2 = t.is_float16() && t.lanes() == 2;
  if ((is_bf16x2 || is_fp16x2) && op->vectors.size() == 2 &&
      op->vectors[0].dtype().lanes() == 1 &&
      op->vectors[1].dtype().lanes() == 1) {
    std::string e0 = PrintExpr(op->vectors[0]);
    std::string e1 = PrintExpr(op->vectors[1]);
    if (is_bf16x2) {
      os << "uint1{__pack_bfloat162(" << e0 << ", " << e1 << ")}";
    } else {
      os << "uint1{__pack_half2((half_t)(" << e0 << "), (half_t)(" << e1
         << "))}";
    }
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangHCU::VisitExpr_(const BroadcastNode *op,
                                    std::ostream &os) { // NOLINT(*)
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  if (op->dtype.code() == DataType::kFloat8_e8m0fnu) {
    const std::string value = PrintExpr(op->value);
    PrintType(op->dtype, os);
    os << "{{";
    for (int i = 0; i < lanes; ++i) {
      if (i)
        os << ", ";
      os << value;
    }
    os << "}}";
    return;
  }
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 8) {
    const int64_t *p = as_const_int(op->value);
    if (p && lanes == 4) {
      // make_int8x4
      ICHECK(p);
      int64_t v = *p & 0xFF;
      v = (v << 24) | (v << 16) | (v << 8) | v;
      if (op->dtype.is_uint()) {
        os << "(uint)" << v;
      } else {
        os << "(int)" << v;
      }
      return;
    }
    // Replicate the byte across the carrier type (int/int2/int4).
    if ((lanes == 4 || lanes == 8 || lanes == 16) &&
        tirx::SideEffect(op->value) <= tirx::CallEffectKind::kReadState) {
      std::string sval = SSAGetID(PrintExpr(op->value), op->value.dtype());
      os << "tl::broadcast<";
      PrintType(op->dtype, os);
      os << ">(" << sval << ")";
      return;
    }
  }

  if (op->dtype.is_float16() && lanes == 16) {
    std::string value = PrintExpr(op->value);
    os << "float16x16{";
    for (int i = 0; i < lanes; ++i) {
      if (i)
        os << ", ";
      os << value;
    }
    os << "}";
    return;
  }
  if (op->dtype.is_float16()) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      os << "__pack_half2(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  if (op->dtype.is_bfloat16() && lanes == 16) {
    std::string v = PrintExpr(op->value);
    os << "bfloat16x16{";
    for (int bi = 0; bi < 16; ++bi) {
      if (bi != 0)
        os << ", ";
      os << v;
    }
    os << "}";
    return;
  }

  if (op->dtype.is_bfloat16()) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      os << "__pack_bfloat162(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  if (op->dtype.is_float() && op->dtype.bits() == 32 &&
      op->dtype.lanes() == 8) {
    std::string v = PrintExpr(op->value);
    os << "make_ulonglong4(";
    for (int i = 0; i < 4; ++i) {
      if (i != 0)
        os << ", ";
      os << "*(unsigned long long*)&make_float2(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  // 32-bit int/uint broadcast with lanes > 4 lowers to (u)longlong{lanes/2}
  // (each ulonglong holds two consecutive 32-bit lanes).
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 32 &&
      op->dtype.lanes() > 4 && op->dtype.lanes() % 2 == 0) {
    int lanes = op->dtype.lanes();
    std::string v = PrintExpr(op->value);
    const char *u64 = op->dtype.is_uint() ? "unsigned long long" : "long long";
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      // Widen through `unsigned int` so both lanes are zero-extended.
      os << "(" << u64 << ")(((unsigned long long)(unsigned int)(" << v
         << ")) | ((unsigned long long)(unsigned int)(" << v << ") << 32))";
    }
    os << ')';
    return;
  }

  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 4) {
    bool fail = false;
    const int64_t *p = as_const_int(op->value);
    ICHECK(p);
    int64_t v = *p & 0xF;

    if (lanes == 4) {
      v = (v << 12) | (v << 8) | (v << 4) | v;
      if (op->dtype.is_uint()) {
        os << "(uint16_t)" << v;
      } else {
        os << "(int16_t)" << v;
      }
    } else {
      v = (v << 28) | (v << 24) | (v << 20) | (v << 16) | (v << 12) | (v << 8) |
          (v << 4) | v;
      if (lanes == 8) {
        if (op->dtype.is_uint()) {
          os << "(uint)" << v;
        } else {
          os << "(int)" << v;
        }
      } else if (lanes == 16 || lanes == 32) {
        os << "make_";
        PrintType(op->dtype, os);
        os << '(';
        for (int i = 0; i < lanes / 8; ++i) {
          if (i != 0)
            os << ", ";
          if (op->dtype.is_uint()) {
            os << "(uint)" << v;
          } else {
            os << "(int)" << v;
          }
        }
        os << ')';
      } else {
        fail = true;
      }
    }

    if (!fail) {
      return;
    }
  }

  if (auto call = op->value.as<CallNode>()) {
    if (this->hiprand_random_generator_state_type ==
        "hiprandStatePhilox4_32_10_t") {
      if (call->op.same_as(tl::rng_rand()) && lanes == 4) {
        os << "hiprand4(&" << this->hiprand_random_generator_state << ")";
        return;
      }
      if (call->op.same_as(tl::rng_rand_float())) {
        int bits = call->dtype.bits();
        std::string dist = call->args[0].as<StringImmNode>()->value;
        if (bits == 32) {
          if (lanes == 4) {
            os << "hiprand_" << dist << "4(&"
               << this->hiprand_random_generator_state << ")";
            return;
          } else if (lanes == 2 && dist == "normal") {
            os << "hiprand_normal2(&" << this->hiprand_random_generator_state
               << ")";
            return;
          }

        } else {
          if (lanes == 2) {
            os << "hiprand_" << dist << "2_double(&"
               << this->hiprand_random_generator_state << ")";
            return;
          }
        }
      }
    } else if (this->hiprand_random_generator_state_type ==
                   "hiprandStateMRG32k3a_t" ||
               this->hiprand_random_generator_state_type ==
                   "hiprandStateXORWOW_t") {
      if (call->op.same_as(tl::rng_rand_float())) {
        int bits = call->dtype.bits();
        std::string dist = call->args[0].as<StringImmNode>()->value;
        if (bits == 32) {
          if (lanes == 2 && dist == "normal") {
            os << "hiprand_normal2(&" << this->hiprand_random_generator_state
               << ")";
            return;
          }
        } else {
          if (lanes == 2 && dist == "normal") {
            os << "hiprand_normal2_double(&"
               << this->hiprand_random_generator_state << ")";
            return;
          }
        }
      }
    }
  }

  std::string v = PrintExpr(op->value);
  os << "make_";
  PrintType(op->dtype, os);
  os << '(';
  for (int i = 0; i < lanes; ++i) {
    if (i != 0)
      os << ", ";
    os << v;
  }
  os << ')';
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenTileLangHCU *p) { // NOLINT(*)
  // Safe-memory legalization inserts typed zero padding for BF8 loads.
  // Emit its bits directly; the numeric conversion wrapper may select a
  // different FP8 encoding according to the toolchain's architecture macros.
  if (op->dtype.is_float8_e5m2() && op->value == 0.0) {
    os << "__builtin_bit_cast(";
    p->PrintType(op->dtype, os);
    os << ", (uint8_t)" << (std::signbit(op->value) ? 128 : 0) << ")";
    return;
  }
  // Type code is kBFloat
  if (op->dtype.is_bfloat16()) {
    os << "bfloat16_t(";
    if (std::isinf(op->value) || std::isnan(op->value)) {
      FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
      PrintConst(const_f32.get(), os, p);
    } else {
      os << std::scientific << op->value << 'f';
    }
    os << ')';
    return;
  } else if (op->dtype.is_float8_e4m3fnuz() || op->dtype.is_float8_e4m3() ||
             op->dtype.is_float8_e4m3fn()) {
    os << "fp8_e4_t";
    os << '(' << std::scientific << op->value << 'f' << ')';
    return;
  }
  // Type code is kFloat
  switch (op->dtype.bits()) {
  case 64:
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << ((op->dtype.bits() == 32) ? "HUGE_VALF" : "HUGE_VAL");
    } else if (std::isnan(op->value)) {
      temp << ((op->dtype.bits() == 32) ? "NAN" : "NAN");
    } else {
      // temp << std::scientific << op->value;
      temp << FlexibleHexFormat(op->value);
      if (op->dtype.bits() == 32)
        temp << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 16: {
    os << "half_t" << '(';
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenTileLangHCU::VisitExpr_(const FloatImmNode *op,
                                    std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangHCU::HandleVolatileLoads(const std::string &value,
                                             const BufferLoadNode *op,
                                             std::ostream &os) {
  // Cast away volatile qualifier for fp16 types. That is, only loads and
  // stores are volatile. The loaded objects are not marked as volatile.
  //
  if ((op->dtype.is_float16() || op->dtype.is_bfloat16()) &&
      IsVolatile(op->buffer->data.get())) {
    os << "(";
    PrintType(op->dtype, os);
    os << ")(" << value << ")";
  } else {
    os << value;
  }
}

void CodeGenTileLangHCU::PrintVecElemLoadExpr(DataType t, int i,
                                              const std::string &value,
                                              std::ostream &os) {
  ICHECK_GT(t.lanes(), 1);
  if (t.code() == DataType::kFloat8_e8m0fnu) {
    if (i == 0) {
      PrintType(t, os);
      os << "{{";
    } else {
      os << ", ";
    }
    os << value;
    if (i == t.lanes() - 1)
      os << "}}";
    return;
  }
  if (t.is_float16() && t.lanes() == 16) {
    os << (i == 0 ? "float16x16{" : ", ") << value;
    if (i == 15)
      os << "}";
    return;
  }
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (!(t.lanes() == 2 || t.lanes() == 3)) {
      if (i != 0) {
        os << "|";
      }
      os << "((0x000000ff << " << i * 8 << ") & (" << value << " << " << i * 8
         << "))";
      return;
    }
  }

  if (t.is_float16()) {
    if (i == 0) {
      os << "make_";
      PrintType(t, os);
      os << '(';
    }
    if (i % 2 == 0) {
      os << "__pack_half2(" << value;
    } else {
      os << "," << value << ")";
      if (i != t.lanes() - 1) {
        os << ",";
      } else {
        os << ")";
      }
    }
    return;
  }

  if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 && t.is_float()) {
    // float32x16/x32: compound literal for Clang vector types; no matching
    // make_* in templates.
    if (i == 0)
      os << "(float32x" << t.lanes() << "){";
    os << value;
    if (i != t.lanes() - 1)
      os << ",";
    else
      os << "}";
    return;
  }

  if (t.lanes() == 16 && t.is_bfloat16()) {
    if (i == 0)
      os << "bfloat16x16{";
    os << value;
    if (i != t.lanes() - 1)
      os << ",";
    else
      os << "}";
    return;
  }

  if (t.is_float4_e2m1fn()) {
    if (t.lanes() <= 8) {
      if (i != 0) {
        os << " | ";
      }
      os << "((static_cast<int>(static_cast<uint8_t>(" << value
         << ")) & 0x0f) << " << (i * 4) << ")";
      return;
    }
    ICHECK_LE(t.lanes(), 16);
    if (i == 0) {
      os << "(int2){";
    } else if (i == 8) {
      os << ", ";
    } else {
      os << " | ";
    }
    os << "((static_cast<int>(static_cast<uint8_t>(" << value
       << ")) & 0x0f) << " << ((i % 8) * 4) << ")";
    if (i == t.lanes() - 1) {
      os << "}";
    }
    return;
  }

  if (t.is_bfloat16()) {
    if (i == 0) {
      os << "make_";
      PrintType(t, os);
      os << '(';
    }
    if (i % 2 == 0) {
      os << "__pack_bfloat162(" << value;
    } else {
      os << "," << value << ")";
      if (i != t.lanes() - 1) {
        os << ",";
      } else {
        os << ")";
      }
    }
    return;
  }

  if (i == 0) {
    os << "make_";
    PrintType(t, os);
    os << "(";
  }
  os << value;
  if (i != t.lanes() - 1) {
    os << ",";
  } else {
    os << ")";
  }
  return;
}

void CodeGenTileLangHCU::AddFunction(const PrimFunc &f) {
  // clear previous generated state.
  this->InitFuncState(f);
  // reserve keywords
  ReserveKeywordsAsUnique();
  buffer_ops_disable_param_names_.clear();
  buffer_ops_rebase_param_names_.clear();
  block_index_vars_.clear();
  block_index_ranges_.clear();
  thread_index_vars_.clear();
  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol.has_value())
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  PostOrderVisit(f->body, [&](const ObjectRef &object) {
    const auto *attr = object.as<AttrStmtNode>();
    if (!attr || attr->attr_key != tirx::attr::thread_extent)
      return;
    const auto *iter = attr->node.as<IterVarNode>();
    if (!iter)
      return;
    const std::string thread_tag = iter->thread_tag;
    if (thread_tag.rfind("blockIdx.", 0) == 0) {
      block_index_vars_.insert(iter->var.get());
      block_index_ranges_.Set(
          iter->var,
          Range::FromMinExtent(make_zero(attr->value.dtype()), attr->value));
    } else if (thread_tag.rfind("threadIdx.", 0) == 0)
      thread_index_vars_.insert(iter->var.get());
  });
  cp_async_resource_var_names_.clear();
  cp_async_idxen_resource_var_names_.clear();
  mls_resource_object_counter_ = 0;
  wdra_init_emitted_ = false;
  has_cache_warmup_ = false;

  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias);
  std::unordered_set<const VarNode *> non_restrict;
  if (auto opt =
          f->GetAttr<ffi::Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &v : opt.value())
      non_restrict.insert(v.get());
  }

  this->PrintFuncPrefix(stream);
  CodeGenC::PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f, stream);
  this->stream << " " << global_symbol.value() << "(";

  for (size_t i = 0; i < f->params.size(); ++i) {
    tirx::Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0)
      stream << ", ";
    if (v.dtype().is_handle()) {
      // work around for grid constant parameters.
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (ptr->storage_scope == "grid_constant") {
          stream << "__grid_constant__ const ";
          CodeGenC::PrintType(ptr->element_type, stream);
          stream << ' ' << vid;
          continue;
        }
      }

      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, stream);
      }

      CodeGenC::PrintType(GetType(v), stream);
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }

      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      CodeGenC::PrintType(GetType(v), stream);
    }
    stream << ' ' << vid;
  }
  stream << ") {\n";
  int func_scope = this->BeginScope();
  EmitHoistedCPAsyncResources(f);
  this->PreFunctionBody(f);
  // Declare hiprand states for all tl.rng_init calls at function scope.
  // Sync-insertion passes may split the block containing rng_init across
  // __syncthreads(), so a declaration emitted at the call site can go out
  // of scope before later rng_rand / rng_rand_float uses.
  rng_state_name_map_.clear();
  tirx::PostOrderVisit(f->body, [this](const ObjectRef &n) {
    const auto *call = n.as<CallNode>();
    if (call == nullptr || !call->op.same_as(tl::rng_init())) {
      return;
    }
    this->need_hiprand_kernel_h_ = true;
    std::string name = name_supply_->FreshName("__random_generator_state");
    this->stream << "  " << call->args[3].as<StringImmNode>()->value << " "
                 << name << ";\n";
    rng_state_name_map_.emplace(call, std::move(name));
  });
  this->PrintStmt(f->body);
  if (has_cache_warmup_) {
    PrintIndent();
    stream << "asm volatile(\"\" : : \"v\"(ret) : \"memory\");\n";
  }
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

} // namespace codegen
} // namespace tvm
