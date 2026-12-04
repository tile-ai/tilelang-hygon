// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

/*!
 * \file inject_async_copy_wait.cc
 * \brief Complete standalone async-copy groups before shared-memory use.
 */

#include "hcu/op/mls.h"
#include "hcu/target_utils.h"
#include "hcu/utils/async_copy_utils.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/utils.h"
#include "transform/common/attr.h"
#include "transform/common/pipeline_utils.h"

#include <tvm/ir/transform.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

using Regions = std::vector<BufferRegion>;

bool BoolAnnotation(const Map<String, ObjectRef> &annotations,
                    const char *key) {
  auto value = annotations.Get(key);
  const auto *imm = value ? value.value().as<IntImmNode>() : nullptr;
  return imm != nullptr && imm->value != 0;
}

// Tile ops carry logical regions at this point in the pipeline. Do not visit
// their pointer arguments as scalar loads: those describe addresses, not LDS
// consumption. Ordinary scalar accesses conservatively cover the full buffer.
class SharedAccessCollector : public StmtExprVisitor {
public:
  explicit SharedAccessCollector(const Regions &pending) : pending_(pending) {}

  Regions accesses;
  Regions async_writes;

private:
  void Add(const BufferRegion &region, Regions *regions) {
    if (IsSharedBuffer(region->buffer)) {
      regions->push_back(region);
    }
  }

  void VisitExpr_(const CallNode *op) final {
    auto tile = ParseOperator(GetRef<Call>(op));
    if (!tile.defined()) {
      if (op->op.same_as(builtin::tvm_access_ptr())) {
        const auto *mask = as_const_int(op->args[4]);
        if (!mask || (*mask & 3) != 0) {
          // Buffer.access_ptr carries a data variable and a linear extent.
          // Match the allocation and conservatively cover the whole buffer.
          for (const auto &region : pending_) {
            if (region->buffer->data.same_as(op->args[1])) {
              accesses.push_back(BufferRegion::FullRegion(region->buffer));
              break;
            }
          }
        }
      }
      StmtExprVisitor::VisitExpr_(op);
      return;
    }
    AccessRegions access = tile->GetAccessRegions();
    for (const auto &region : access.reads) {
      Add(region, &accesses);
    }
    for (const auto &region : access.writes) {
      Add(region, &accesses);
    }
    // The software-pipeline injector marks every producer whose groups it
    // owns. The same annotation allows callers to manage groups explicitly.
    if (hcu::ShouldOmitImplicitAsyncCommitWait(op->annotations)) {
      return;
    }
    bool is_async = tile->IsAsyncGlobalToSharedCopy();
    if (const auto *copy = tile.as<CopyNode>()) {
      is_async = IsMatrixLoadPreferredCopy(*copy) ||
                 BoolAnnotation(copy->annotations, "is_async_copy") ||
                 BoolAnnotation(copy->annotations, "force_cp_async");
    }
    if (is_async) {
      for (const auto &region : access.writes) {
        Add(region, &async_writes);
      }
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    Add(BufferRegion::FullRegion(op->buffer), &accesses);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    Add(BufferRegion::FullRegion(op->buffer), &accesses);
    StmtExprVisitor::VisitStmt_(op);
  }

  const Regions &pending_;
};

Stmt WaitAll() {
  return Evaluate(Call(DataType::Handle(), builtin::ptx_wait_group(), {0}));
}

Optional<Buffer> GetStandaloneParallelCopyDestination(const ForNode *loop) {
  auto hint = loop->annotations.Get(attr::kLoopPreferAsync);
  auto prefer_async = hint ? hint.value().try_cast<Bool>() : std::nullopt;
  if (!prefer_async || !prefer_async.value()->value ||
      loop->annotations.Get(attr::kParallelAsyncWithoutAsyncCommitWait)) {
    return {};
  }

  // Take ownership only of a pure copy loop. A mixed loop may need waits
  // between statements in its body, which its own lowering can plan.
  Stmt body = loop->body;
  while (const auto *axis = body.as<ForNode>()) {
    if (axis->kind != ForKind::kParallel) {
      return {};
    }
    body = axis->body;
  }
  const auto *store = body.as<BufferStoreNode>();
  const auto *load = store ? store->value.as<BufferLoadNode>() : nullptr;
  if (!load || store->predicate.defined() || load->predicate.defined() ||
      !IsGlobalBuffer(load->buffer) || !IsSharedBuffer(store->buffer)) {
    return {};
  }
  bool pure = true;
  PostOrderVisit(body, [&](const ObjectRef &node) {
    if (const auto *read = node.as<BufferLoadNode>()) {
      pure &= IsGlobalBuffer(read->buffer);
    } else if (node.as<CallNode>()) {
      pure = false;
    }
  });
  return pure ? Optional<Buffer>(store->buffer) : Optional<Buffer>();
}

class AsyncCopyWaitInjector : public StmtExprMutator {
public:
  explicit AsyncCopyWaitInjector(bool manage_parallel)
      : manage_parallel_(manage_parallel) {}

  Stmt Transform(const Stmt &body) { return VisitStmt(body); }

private:
  bool Overlaps(const Regions &accesses) {
    for (const auto &pending : pending_) {
      for (const auto &access : accesses) {
        if (!pending->buffer->data.same_as(access->buffer->data)) {
          continue;
        }
        bool disjoint = false;
        // Different views of one allocation may have different origins or
        // strides; only compare coordinates of the same logical buffer.
        if (pending->buffer.same_as(access->buffer)) {
          for (size_t i = 0; i < pending->region.size(); ++i) {
            const Range &a = pending->region[i];
            const Range &b = access->region[i];
            if (analyzer_.CanProve(a->min + a->extent <= b->min) ||
                analyzer_.CanProve(b->min + b->extent <= a->min)) {
              disjoint = true;
              break;
            }
          }
        }
        if (!disjoint) {
          return true;
        }
      }
    }
    return false;
  }

  Stmt WaitBefore(const Stmt &stmt, const Regions &accesses) {
    if (!Overlaps(accesses)) {
      return stmt;
    }
    pending_.clear();
    return SeqStmt({WaitAll(), stmt});
  }

  Stmt RewriteAccess(const Stmt &stmt) {
    SharedAccessCollector collector(pending_);
    collector(stmt);
    Stmt result = WaitBefore(stmt, collector.accesses);
    pending_.insert(pending_.end(), collector.async_writes.begin(),
                    collector.async_writes.end());
    return result;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (const auto *call = op->value.as<CallNode>()) {
      if (call->op.same_as(builtin::ptx_wait_group()) &&
          call->args.size() == 1 && is_zero(call->args[0])) {
        pending_.clear();
        return GetRef<Stmt>(op);
      }
    }
    return RewriteAccess(GetRef<Stmt>(op));
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    return RewriteAccess(GetRef<Stmt>(op));
  }

  Stmt VisitStmt_(const BindNode *op) final {
    return RewriteAccess(GetRef<Stmt>(op));
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    for (const auto &buffer : op->alloc_buffers) {
      if (Overlaps({BufferRegion::FullRegion(buffer)})) {
        // An outstanding write must finish before its LDS allocation can be
        // reused by a different logical buffer.
        pending_.clear();
        auto *node = block.CopyOnWrite();
        node->body = SeqStmt({node->body, WaitAll()});
        break;
      }
    }
    return block;
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    // Wait outside the branch when it consumes an incoming transfer. This
    // also gives ThreadSync a common point for the subsequent shared barrier.
    SharedAccessCollector collector(pending_);
    collector(GetRef<Stmt>(op));
    bool wait = Overlaps(collector.accesses);
    if (wait) {
      pending_.clear();
    }
    Regions incoming = pending_;
    Stmt then_case = VisitStmt(op->then_case);
    Regions then_pending = pending_;
    pending_ = incoming;
    Optional<Stmt> else_case;
    if (op->else_case.defined()) {
      else_case = VisitStmt(op->else_case.value());
    }
    // Branch-local indices need not be in scope at the following consumer.
    // Keep one entry per allocation so unrelated branches cannot repeatedly
    // duplicate the incoming state.
    Regions merged;
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> seen;
    for (const Regions *branch : {&pending_, &then_pending}) {
      for (const auto &region : *branch) {
        if (seen.insert(region->buffer->data).second) {
          merged.push_back(BufferRegion::FullRegion(region->buffer));
        }
      }
    }
    pending_ = std::move(merged);
    Stmt result = IfThenElse(op->condition, then_case, else_case, op->span);
    return wait ? SeqStmt({WaitAll(), result}) : result;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    auto stages = GetPipelineNumStages(op);
    if ((stages.defined() && stages.value()->value > 0) ||
        LoopAnnotationIsTruthy(op, attr::kSyncOwnedScope)) {
      // Do not change the pipeline's waits, including its retained groups.
      if (pending_.empty()) {
        return GetRef<Stmt>(op);
      }
      SharedAccessCollector collector(pending_);
      collector(GetRef<Stmt>(op));
      return WaitBefore(GetRef<Stmt>(op), collector.accesses);
    }
    if (manage_parallel_ && op->kind == ForKind::kParallel) {
      if (auto dst = GetStandaloneParallelCopyDestination(op)) {
        For copy = GetRef<For>(op);
        copy.CopyOnWrite()->annotations.Set(
            attr::kParallelAsyncWithoutAsyncCommitWait, Bool(true));
        auto commit =
            Evaluate(Call(DataType::Handle(), builtin::ptx_commit_group(), {}));
        SharedAccessCollector collector(pending_);
        collector(GetRef<Stmt>(op));
        Stmt result = WaitBefore(SeqStmt({copy, commit}), collector.accesses);
        pending_.push_back(BufferRegion::FullRegion(dst.value()));
        return result;
      }
    }
    if (op->kind == ForKind::kParallel || op->kind == ForKind::kVectorized) {
      // A consumer's wait/barrier belongs outside its per-element loop.
      return RewriteAccess(GetRef<Stmt>(op));
    }
    if (op->kind == ForKind::kThreadBinding) {
      return StmtExprMutator::VisitStmt_(op);
    }
    SharedAccessCollector collector(pending_);
    collector(GetRef<Stmt>(op));
    bool wait = Overlaps(collector.accesses);
    if (wait) {
      pending_.clear();
    }
    Regions incoming = std::move(pending_);
    pending_.clear();
    Stmt body = VisitStmt(op->body);
    if (!pending_.empty()) {
      // Drain producers still pending at the backedge. Otherwise a consumer
      // earlier in the next iteration could race a previous iteration's load.
      body = SeqStmt({body, WaitAll()});
    }
    pending_ = std::move(incoming);
    For result = GetRef<For>(op);
    result.CopyOnWrite()->body = body;
    return wait ? SeqStmt({WaitAll(), result}) : Stmt(result);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    SharedAccessCollector collector(pending_);
    collector(GetRef<Stmt>(op));
    bool wait = Overlaps(collector.accesses);
    if (wait) {
      pending_.clear();
    }
    Regions incoming = std::move(pending_);
    pending_.clear();
    Stmt body = VisitStmt(op->body);
    if (!pending_.empty()) {
      body = SeqStmt({body, WaitAll()});
    }
    pending_ = std::move(incoming);
    Stmt result = While(op->condition, body, op->span);
    return wait ? SeqStmt({WaitAll(), result}) : result;
  }

  Regions pending_;
  arith::Analyzer analyzer_;
  bool manage_parallel_;
};

} // namespace

tvm::transform::Pass InjectAsyncCopyWait() {
  using namespace tirx::transform;
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &ctx) {
    if (ctx->GetConfig(kDisableThreadStorageSync, Bool(false)).value()->value) {
      return f;
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsHCU(target.value())) {
      return f;
    }
    Stmt body = AsyncCopyWaitInjector(TargetHcuHasAsyncCopy(target.value()))
                    .Transform(f->body);
    f.CopyOnWrite()->body = body;
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.InjectAsyncCopyWait", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InjectAsyncCopyWait",
                        InjectAsyncCopyWait);
}

} // namespace tl
} // namespace tvm
