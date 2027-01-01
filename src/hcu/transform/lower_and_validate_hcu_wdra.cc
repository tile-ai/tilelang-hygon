/*!
 * \file lower_and_validate_hcu_wdra.cc
 * \brief Lower tx-based warp specialization to HCU WDRA form and validate.
 */
#include "hcu/op/builtin.h"
#include "hcu/target_utils.h"
#include "hcu_wdra_op_classify.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <set>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kWaveSize = 64;
// Temporary gfx946 WDRA constraint: branch allocations are encoded in groups
// of four VGPRs.
constexpr int kVgprGranularity = 4;
constexpr int kWavesPerWdraBranch = 4;
constexpr int kMaxWdraBranches = 4;

bool IsValidWavesPerTg(int waves) {
  return waves == 8 || waves == 12 || waves == 16;
}

bool PassConfigEnabled(const tvm::transform::PassContext &ctx,
                       const char *key) {
  if (auto cfg = ctx->GetConfig(key, Optional<Bool>())) {
    return cfg.value()->value;
  }
  return false;
}

bool IsThreadBindingLet(const BindNode *let, const Var &thread_x) {
  if (let->value.same_as(thread_x)) {
    return true;
  }
  if (const auto *var = let->value.as<VarNode>()) {
    return var == thread_x.get();
  }
  return false;
}

PrimExpr MakeWaveIdExpr() { return Call(DataType::Int(32), get_wave_id(), {}); }

Evaluate MakeSharedSync() {
  return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                       {StringImm("shared")}));
}

bool IsSharedSync(const Stmt &stmt) {
  if (const auto *eval = stmt.as<EvaluateNode>()) {
    if (const auto *call = eval->value.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_storage_sync()) &&
          call->args.size() == 1) {
        if (const auto *scope = call->args[0].as<StringImmNode>()) {
          return scope->value == "shared" || scope->value == "shared.dyn";
        }
      }
    }
  }
  return false;
}

bool ContainsSetMaxNreg(const Stmt &stmt) {
  struct Visitor : public StmtExprVisitor {
    bool found{false};

    void VisitStmt_(const EvaluateNode *op) final {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(hcu_set_max_nreg())) {
          found = true;
          return;
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
  } visitor;
  visitor(stmt);
  return visitor.found;
}

Optional<int> ExtractFirstSetMaxNreg(const Stmt &stmt) {
  if (const auto *eval = stmt.as<EvaluateNode>()) {
    if (const auto *call = eval->value.as<CallNode>()) {
      if (call->op.same_as(hcu_set_max_nreg())) {
        return call->args[0].as<IntImmNode>()->value;
      }
    }
    return Optional<int>();
  }

  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    if (!seq->seq.empty()) {
      return ExtractFirstSetMaxNreg(seq->seq[0]);
    }
  }
  return Optional<int>();
}

Optional<int> ParseWaveUpperBound(const PrimExpr &condition) {
  if (const auto *lt = condition.as<LTNode>()) {
    if (const auto *call = lt->a.as<CallNode>()) {
      if (call->op.same_as(get_wave_id())) {
        if (const auto *imm = lt->b.as<IntImmNode>()) {
          return imm->value;
        }
      }
    }
  }
  return Optional<int>();
}

void CollectBranchNregsFromLadder(const IfThenElse &node, int start_wave,
                                  int waves_per_tg,
                                  std::vector<int> *branch_nregs) {
  Optional<int> upper = ParseWaveUpperBound(node->condition);
  ICHECK(upper.has_value())
      << "HCU WDRA fork ladder expects `get_wave_id() < N` conditions";
  ICHECK_GT(upper.value(), start_wave)
      << "HCU WDRA fork ladder has non-increasing wave_id bounds";
  ICHECK_EQ(upper.value() - start_wave, kWavesPerWdraBranch)
      << "HCU WDRA branch must cover exactly " << kWavesPerWdraBranch
      << " waves, got [" << start_wave << ", " << upper.value() << ")";

  Optional<int> then_nreg = ExtractFirstSetMaxNreg(node->then_case);
  ICHECK(then_nreg.has_value())
      << "HCU WDRA branch must begin with tl.set_max_nreg";
  branch_nregs->push_back(then_nreg.value());

  if (node->else_case.defined()) {
    if (const auto *nested_if = node->else_case.value().as<IfThenElseNode>()) {
      if (ParseWaveUpperBound(nested_if->condition).has_value()) {
        CollectBranchNregsFromLadder(ffi::GetRef<IfThenElse>(nested_if),
                                     upper.value(), waves_per_tg, branch_nregs);
      } else {
        ICHECK_EQ(waves_per_tg - upper.value(), kWavesPerWdraBranch)
            << "HCU WDRA final branch must cover exactly "
            << kWavesPerWdraBranch << " waves, got [" << upper.value() << ", "
            << waves_per_tg << ")";
        Optional<int> else_nreg =
            ExtractFirstSetMaxNreg(node->else_case.value());
        ICHECK(else_nreg.has_value())
            << "HCU WDRA else branch must begin with tl.set_max_nreg; an "
               "ordinary else-if cannot replace the role-level setup";
        branch_nregs->push_back(else_nreg.value());
      }
    } else {
      ICHECK_EQ(waves_per_tg - upper.value(), kWavesPerWdraBranch)
          << "HCU WDRA final branch must cover exactly " << kWavesPerWdraBranch
          << " waves, got [" << upper.value() << ", " << waves_per_tg << ")";
      Optional<int> else_nreg = ExtractFirstSetMaxNreg(node->else_case.value());
      ICHECK(else_nreg.has_value())
          << "HCU WDRA else branch must begin with tl.set_max_nreg";
      branch_nregs->push_back(else_nreg.value());
    }
  }
}

Evaluate MakeWdraInit(const std::vector<int> &branch_nregs) {
  ICHECK_LE(branch_nregs.size(), kMaxWdraBranches)
      << "HCU WDRA supports at most " << kMaxWdraBranches << " branches";
  int total_nregs = 0;
  for (int nreg : branch_nregs) {
    total_nregs += nreg;
  }
  ICHECK_EQ(total_nregs % static_cast<int>(branch_nregs.size()), 0)
      << "HCU WDRA requires the sum of branch VGPR allocations to be "
         "divisible by the branch count, got sum="
      << total_nregs << " and branches=" << branch_nregs.size();
  Array<PrimExpr> args;
  args.reserve(kMaxWdraBranches);
  for (int i = 0; i < kMaxWdraBranches; ++i) {
    int nreg = i < static_cast<int>(branch_nregs.size()) ? branch_nregs[i] : 0;
    args.push_back(IntImm(DataType::Int(32), nreg));
  }
  return Evaluate(Call(DataType::Handle(), hcu_wdra_init(), args));
}

class TxConditionRewriter : public ExprMutator {
public:
  TxConditionRewriter(Optional<Var> tx_var, int wave_size)
      : tx_var_(std::move(tx_var)), wave_size_(wave_size) {}

  PrimExpr Rewrite(const PrimExpr &expr) { return VisitExpr(expr); }

private:
  Optional<Var> tx_var_;
  int wave_size_;

  PrimExpr ConvertBound(int bound) {
    ICHECK(bound % wave_size_ == 0)
        << "HCU WDRA expects tx thresholds divisible by wave size "
        << wave_size_ << ", got " << bound;
    return IntImm(DataType::Int(32), bound / wave_size_);
  }

  PrimExpr VisitExpr_(const LTNode *op) final {
    if (tx_var_.defined() && op->a.same_as(tx_var_.value())) {
      if (const auto *imm = op->b.as<IntImmNode>()) {
        return MakeWaveIdExpr() < ConvertBound(imm->value);
      }
    }
    return ExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const GENode *op) final {
    if (tx_var_.defined() && op->a.same_as(tx_var_.value())) {
      if (const auto *imm = op->b.as<IntImmNode>()) {
        return MakeWaveIdExpr() >= ConvertBound(imm->value);
      }
    }
    return ExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const GTNode *op) final {
    if (tx_var_.defined() && op->a.same_as(tx_var_.value())) {
      if (const auto *imm = op->b.as<IntImmNode>()) {
        return MakeWaveIdExpr() > ConvertBound(imm->value);
      }
    }
    return ExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const LENode *op) final {
    if (tx_var_.defined() && op->a.same_as(tx_var_.value())) {
      if (const auto *imm = op->b.as<IntImmNode>()) {
        return MakeWaveIdExpr() <= ConvertBound(imm->value);
      }
    }
    return ExprMutator::VisitExpr_(op);
  }
};

IfThenElse RewriteIfLadder(const IfThenElse &node, Optional<Var> tx_var,
                           int wave_size) {
  TxConditionRewriter cond_rewriter(tx_var, wave_size);
  PrimExpr condition = cond_rewriter.Rewrite(node->condition);

  Stmt then_case = node->then_case;
  Optional<Stmt> else_case = node->else_case;
  if (else_case.defined()) {
    if (const auto *nested_if = else_case.value().as<IfThenElseNode>()) {
      TxConditionRewriter nested_rewriter(tx_var, wave_size);
      PrimExpr nested_condition = nested_rewriter.Rewrite(nested_if->condition);
      if (ParseWaveUpperBound(nested_condition).has_value()) {
        else_case = RewriteIfLadder(ffi::GetRef<IfThenElse>(nested_if), tx_var,
                                    wave_size);
      }
    }
  }
  return IfThenElse(condition, then_case, else_case);
}

Stmt PrependBranchSetup(Stmt body, Optional<Var> tx_var, const Var &thread_x) {
  Optional<Evaluate> max_nreg_eval;

  // set_max_nreg is role setup, so only hoist it from the role's top-level
  // statement list.  Recursively finding one under ordinary control flow
  // would incorrectly turn a conditional register allocation into an
  // unconditional one.
  auto parse_set_max = [](const Stmt &stmt) -> Optional<Evaluate> {
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      if (const auto *call = eval->value.as<CallNode>()) {
        if (call->op.same_as(hcu_set_max_nreg())) {
          return ffi::GetRef<Evaluate>(eval);
        }
      }
    }
    return Optional<Evaluate>();
  };
  if (Optional<Evaluate> direct = parse_set_max(body)) {
    max_nreg_eval = direct;
    body = Evaluate(0);
  } else if (const auto *seq = body.as<SeqStmtNode>()) {
    Array<Stmt> remaining;
    bool removed = false;
    for (const Stmt &stmt : seq->seq) {
      if (!removed) {
        if (Optional<Evaluate> direct = parse_set_max(stmt)) {
          max_nreg_eval = direct;
          removed = true;
          continue;
        }
      }
      remaining.push_back(stmt);
    }
    if (removed) {
      body = remaining.empty()
                 ? Stmt(Evaluate(0))
                 : (remaining.size() == 1 ? remaining[0]
                                          : Stmt(SeqStmt(remaining)));
    }
  }

  ICHECK(!(max_nreg_eval.defined() && ContainsSetMaxNreg(body)))
      << "HCU WDRA role must contain exactly one tl.set_max_nreg at role "
         "scope; additional or nested register-allocation markers are "
         "ambiguous";

  if (max_nreg_eval.defined() && tx_var.defined() &&
      !tx_var.value().same_as(thread_x)) {
    return SeqStmt(
        {max_nreg_eval.value(), Bind(tx_var.value(), thread_x), body});
  }
  if (max_nreg_eval.defined()) {
    return SeqStmt({max_nreg_eval.value(), body});
  }
  if (tx_var.defined() && !tx_var.value().same_as(thread_x)) {
    return SeqStmt({Bind(tx_var.value(), thread_x), body});
  }
  return body;
}

IfThenElse RewriteBranchBodies(const IfThenElse &node, Optional<Var> tx_var,
                               const Var &thread_x) {
  Stmt then_case = PrependBranchSetup(node->then_case, tx_var, thread_x);
  Optional<Stmt> else_case = node->else_case;
  if (else_case.defined()) {
    if (const auto *nested_if = else_case.value().as<IfThenElseNode>()) {
      if (ParseWaveUpperBound(nested_if->condition).has_value()) {
        else_case = RewriteBranchBodies(ffi::GetRef<IfThenElse>(nested_if),
                                        tx_var, thread_x);
      } else {
        else_case = PrependBranchSetup(else_case.value(), tx_var, thread_x);
      }
    } else {
      else_case = PrependBranchSetup(else_case.value(), tx_var, thread_x);
    }
  }
  return IfThenElse(node->condition, then_case, else_case);
}

struct ForkSite {
  Array<Stmt> prologue;
  IfThenElse fork;
  Array<Stmt> epilogue;
};

bool IsTxForkCondition(const PrimExpr &condition, const Var &thread_x,
                       Optional<Var> *tx_var) {
  // TxConditionRewriter only supports an immediate upper-bound comparison.
  // Match that exact grammar here instead of accepting arbitrary expressions
  // which merely happen to mention tx/threadIdx.x.
  const auto *lt = condition.as<LTNode>();
  if (lt == nullptr || lt->b.as<IntImmNode>() == nullptr) {
    return false;
  }
  if (tx_var->defined() && lt->a.same_as(tx_var->value())) {
    return true;
  }
  if (lt->a.same_as(thread_x)) {
    if (!tx_var->defined()) {
      *tx_var = thread_x;
    }
    return true;
  }
  return false;
}

Stmt UnwrapThreadExtentBody(const Stmt &stmt) {
  if (const auto *attr = stmt.as<AttrStmtNode>()) {
    if (attr->attr_key == tirx::attr::thread_extent) {
      return UnwrapThreadExtentBody(attr->body);
    }
  }
  return stmt;
}

bool FindForkSite(const Stmt &stmt, const Var &thread_x, Optional<Var> *tx_var,
                  ForkSite *site) {
  Stmt body = UnwrapThreadExtentBody(stmt);
  const auto *seq = body.as<SeqStmtNode>();
  if (seq == nullptr) {
    if (const auto *if_node = body.as<IfThenElseNode>()) {
      if (IsTxForkCondition(if_node->condition, thread_x, tx_var)) {
        site->fork = ffi::GetRef<IfThenElse>(if_node);
        return true;
      }
    }
    return false;
  }

  bool seen_fork = false;
  site->prologue.clear();
  site->epilogue.clear();
  for (const Stmt &item : seq->seq) {
    if (!seen_fork) {
      if (const auto *let = item.as<BindNode>()) {
        if (IsThreadBindingLet(let, thread_x)) {
          *tx_var = let->var;
          continue;
        }
      }
      if (const auto *if_node = item.as<IfThenElseNode>()) {
        if (IsTxForkCondition(if_node->condition, thread_x, tx_var)) {
          site->fork = ffi::GetRef<IfThenElse>(if_node);
          seen_fork = true;
          continue;
        }
      }
      site->prologue.push_back(item);
      continue;
    }
    site->epilogue.push_back(item);
  }

  return seen_fork;
}

Stmt EnsureFinalSharedSync(Array<Stmt> seq) {
  if (seq.empty()) {
    return MakeSharedSync();
  }
  if (IsSharedSync(seq.back())) {
    return seq.size() == 1 ? seq[0] : SeqStmt(seq);
  }
  seq.push_back(MakeSharedSync());
  return SeqStmt(seq);
}

class LowerHcuWdraRewriter : public StmtExprMutator {
public:
  LowerHcuWdraRewriter(int *waves_per_tg) : waves_per_tg_(waves_per_tg) {}

private:
  int *waves_per_tg_;
  Var thread_x_;
  Optional<Var> tx_var_;

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        ICHECK(iv->dom->extent.as<IntImmNode>())
            << "HCU WDRA requires constant threadIdx.x extent";
        int threads = iv->dom->extent.as<IntImmNode>()->value;
        ICHECK(threads % kWaveSize == 0)
            << "HCU WDRA requires thread block size divisible by " << kWaveSize;
        *waves_per_tg_ = threads / kWaveSize;
        thread_x_ = iv->var;
        ForkSite site;
        tx_var_ = Optional<Var>();
        ICHECK(FindForkSite(op->body, thread_x_, &tx_var_, &site))
            << "HCU WDRA lowering expects `tx = T.get_thread_binding()` and "
               "`if tx ...` ladder inside threadIdx.x scope";

        IfThenElse fork = RewriteIfLadder(site.fork, tx_var_, kWaveSize);
        fork = RewriteBranchBodies(fork, tx_var_, thread_x_);

        std::vector<int> branch_nregs;
        CollectBranchNregsFromLadder(fork, 0, *waves_per_tg_, &branch_nregs);
        ICHECK_EQ(static_cast<int>(branch_nregs.size()),
                  *waves_per_tg_ / kWavesPerWdraBranch)
            << "HCU WDRA expects " << (*waves_per_tg_ / kWavesPerWdraBranch)
            << " branches for " << *waves_per_tg_ << " waves per TG";

        Array<Stmt> merged;
        merged.push_back(MakeWdraInit(branch_nregs));
        merged.insert(merged.end(), site.prologue.begin(), site.prologue.end());
        merged.push_back(fork);
        merged.insert(merged.end(), site.epilogue.begin(), site.epilogue.end());
        return AttrStmt(op->node, op->attr_key, op->value, SeqStmt(merged));
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }
};

template <typename Visit>
bool VisitStaticUnroll(const ForNode *op, arith::Analyzer *analyzer,
                       Visit visit) {
  PrimExpr extent = analyzer->Simplify(op->extent);
  PrimExpr step =
      analyzer->Simplify(op->step.value_or(IntImm(op->loop_var.dtype(), 1)));
  const auto *count = as_const_int(extent);
  const auto *stride = as_const_int(step);
  if (!as_const_int(analyzer->Simplify(op->min)) || !count || !stride ||
      *stride <= 0) {
    return false;
  }
  for (int64_t offset = 0; offset < *count;) {
    PrimExpr value =
        analyzer->Simplify(op->min + IntImm(op->loop_var.dtype(), offset));
    if (!visit(Substitute(op->body, {{op->loop_var, value}}))) {
      return false;
    }
    if (*count - offset <= *stride) {
      break;
    }
    offset += *stride;
  }
  return true;
}

class CollectHcuABarrierInitIds : public StmtExprVisitor {
public:
  std::set<int> ids;

private:
  void VisitStmt_(const ForNode *op) final {
    bool id_uses_loop_var = false;
    if (op->kind == ForKind::kUnrolled) {
      PostOrderVisit(op->body, [&](const ObjectRef &node) {
        const auto *call = node.as<CallNode>();
        if (call != nullptr && call->op.same_as(abarrier_init())) {
          id_uses_loop_var |= UsesVar(call->args[0], [&](const VarNode *var) {
            return var == op->loop_var.get();
          });
        }
      });
    }
    if (!id_uses_loop_var) {
      return StmtExprVisitor::VisitStmt_(op);
    }

    // Codegen may unroll this loop after the cleanup pass. Enumerate its
    // iterations only for ID collection, leaving the actual loop unchanged.
    ICHECK(VisitStaticUnroll(op, &analyzer_, [&](const Stmt &body) {
      VisitStmt(body);
      return true;
    })) << "HCU abarrier cleanup requires static abarrier_init loop bounds";
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr condition = analyzer_.Simplify(op->condition);
    if (is_one(condition)) {
      VisitStmt(op->then_case);
    } else if (is_zero(condition)) {
      if (op->else_case.defined()) {
        VisitStmt(op->else_case.value());
      }
    } else {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(abarrier_init())) {
      PrimExpr expr = analyzer_.Simplify(op->args[0]);
      const auto *id = as_const_int(expr);
      ICHECK(id != nullptr)
          << "HCU abarrier cleanup requires constant abarrier_init IDs "
             "or IDs from statically unrolled loops";
      ICHECK_GE(*id, 0);
      ICHECK_LT(*id, 16);
      ids.insert(static_cast<int>(*id));
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  arith::Analyzer analyzer_;
};

// A guard on a nonexistent wave cannot discharge a slot.
bool IsSingleWave(const PrimExpr &condition, const PrimExpr &threads) {
  const auto *eq = condition.as<EQNode>();
  const auto *extent = as_const_int(threads);
  if (!eq || !extent || *extent <= 0) {
    return false;
  }
  const bool reversed = eq->a.as<IntImmNode>() != nullptr;
  const auto *wave = as_const_int(reversed ? eq->a : eq->b);
  if (!wave || *wave < 0 || *wave > (*extent - 1) / kWaveSize) {
    return false;
  }
  const auto *call = (reversed ? eq->b : eq->a).as<CallNode>();
  if (!call) {
    return false;
  }
  if (call->op.same_as(get_wave_id())) {
    return true;
  }
  if (call->op.same_as(builtin::call_extern()) && call->args.size() == 1) {
    const auto *name = call->args[0].as<StringImmNode>();
    return name && name->value == "__builtin_hcu_get_wave_id";
  }
  return false;
}

// Recognize statements that only invalidate slots at the common CTA exit.
bool CollectExitInvalidations(const Stmt &stmt, arith::Analyzer *analyzer,
                              std::set<int> *ids) {
  if (const auto *eval = stmt.as<EvaluateNode>()) {
    const auto *call = eval->value.as<CallNode>();
    if (!call || !call->op.same_as(abarrier_inv())) {
      return false;
    }
    PrimExpr expr = analyzer->Simplify(call->args[0]);
    const auto *id = as_const_int(expr);
    if (!id || *id < 0 || *id >= 16) {
      return false;
    }
    ids->insert(static_cast<int>(*id));
    return true;
  }
  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    for (const Stmt &item : seq->seq) {
      if (!CollectExitInvalidations(item, analyzer, ids)) {
        return false;
      }
    }
    return true;
  }
  if (const auto *loop = stmt.as<ForNode>()) {
    return loop->kind == ForKind::kUnrolled &&
           VisitStaticUnroll(loop, analyzer, [&](const Stmt &body) {
             return CollectExitInvalidations(body, analyzer, ids);
           });
  }
  return false;
}

// A wave may wait on and retire several slots in sequence. Keep the whole
// protocol in place. Process only unconditional statements inside the guard:
// a conditional or a possibly empty loop cannot prove a slot was retired.
void TrackWaveCleanup(const Stmt &stmt, const PrimExpr &threads,
                      arith::Analyzer *analyzer,
                      CollectHcuABarrierInitIds *pending, bool *synced) {
  // Non-WDRA kernels may still wrap the CTA body in unit y/z axes.
  if (const auto *attr = stmt.as<AttrStmtNode>()) {
    if (attr->attr_key == tirx::attr::thread_extent && is_one(attr->value)) {
      TrackWaveCleanup(attr->body, threads, analyzer, pending, synced);
      return;
    }
  }
  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    for (const Stmt &item : seq->seq) {
      TrackWaveCleanup(item, threads, analyzer, pending, synced);
    }
    return;
  }
  const auto *branch = stmt.as<IfThenElseNode>();
  if (!branch || branch->else_case.defined() ||
      !IsSingleWave(branch->condition, threads)) {
    (*pending)(stmt);
    *synced = IsSharedSync(stmt);
    return;
  }
  Array<Stmt> local{branch->then_case};
  if (const auto *seq = branch->then_case.as<SeqStmtNode>()) {
    local = seq->seq;
  }
  for (const Stmt &item : local) {
    std::set<int> handled;
    if (CollectExitInvalidations(item, analyzer, &handled)) {
      for (int id : handled) {
        pending->ids.erase(id);
      }
    } else {
      // A wait or other work prevents reuse of a preceding CTA sync.
      *synced = false;
      (*pending)(item);
    }
  }
}

class FinalizeHcuBarriers : public StmtMutator {
public:
  FinalizeHcuBarriers(bool require_sync, bool cleanup_abarriers)
      : require_sync_(require_sync), cleanup_abarriers_(cleanup_abarriers) {}

private:
  bool require_sync_;
  bool cleanup_abarriers_;

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tirx::attr::thread_extent ||
        Downcast<IterVar>(op->node)->thread_tag != "threadIdx.x") {
      return StmtMutator::VisitStmt_(op);
    }

    CollectHcuABarrierInitIds collect;
    Array<Stmt> body{op->body};
    if (const auto *seq = op->body.as<SeqStmtNode>()) {
      body = seq->seq;
    }
    size_t exit_begin = body.size();
    arith::Analyzer analyzer;
    bool synced = false;
    if (cleanup_abarriers_) {
      // Only unguarded invalidations can be merged into CTA cleanup.
      std::set<int> unguarded;
      while (exit_begin > 0) {
        std::set<int> explicit_ids;
        if (!CollectExitInvalidations(body[exit_begin - 1], &analyzer,
                                      &explicit_ids) ||
            explicit_ids.empty()) {
          break;
        }
        unguarded.insert(explicit_ids.begin(), explicit_ids.end());
        --exit_begin;
      }
      // A later init reopens a slot retired by an earlier wave.
      for (size_t i = 0; i < exit_begin; ++i) {
        TrackWaveCleanup(body[i], op->value, &analyzer, &collect, &synced);
      }
      collect.ids.insert(unguarded.begin(), unguarded.end());
    }
    if (collect.ids.empty() && !require_sync_) {
      return ffi::GetRef<Stmt>(op);
    }

    Array<Stmt> work(body.begin(), body.begin() + exit_begin);
    Array<Stmt> cleanup;
    for (int id : collect.ids) {
      cleanup.push_back(Evaluate(Call(DataType::Void(), abarrier_inv(),
                                      {IntImm(DataType::Int(32), id)})));
    }
    // WDRA and ABarrier cleanup share the same full-CTA rendezvous.
    AttrStmt result = ffi::GetRef<AttrStmt>(op);
    result.CopyOnWrite()->body = SeqStmt::Flatten(
        synced ? SeqStmt::Flatten(work) : EnsureFinalSharedSync(work),
        SeqStmt::Flatten(cleanup));
    return result;
  }
};

class ValidateHcuWdraVisitor : public StmtExprVisitor {
public:
  explicit ValidateHcuWdraVisitor(int waves_per_tg)
      : waves_per_tg_(waves_per_tg) {}

  void ValidateFunction(const Stmt &body) {
    before_fork_ = true;
    VisitStmt(body);
    ICHECK(has_final_sync_) << "HCU WDRA kernel must end with shared sync";
  }

private:
  int waves_per_tg_;
  Var thread_x_;
  bool before_fork_{true};
  bool in_branch_{false};
  bool branch_seen_set_max_nreg_{false};
  bool has_final_sync_{false};
  int branch_depth_{0};

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        thread_x_ = iv->var;
        ICHECK(IsValidWavesPerTg(waves_per_tg_))
            << "HCU WDRA requires 8/12/16 waves per TG, got " << waves_per_tg_;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BindNode *op) final {
    if (before_fork_ && !in_branch_ && thread_x_.defined()) {
      if (IsThreadBindingLet(op, thread_x_)) {
        LOG(FATAL) << "HCU WDRA forbids thread binding let outside branches: "
                   << op->var->name_hint;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    // Only the outer threadIdx.x ladder defines WDRA register-allocation
    // branches.  Ordinary control flow nested inside a producer/consumer
    // branch does not change wave ownership and therefore must not require a
    // second set_max_nreg marker.
    if (in_branch_) {
      StmtExprVisitor::VisitStmt_(op);
      return;
    }

    // The lowered WDRA fork is the get_wave_id() upper-bound ladder.  Do not
    // mistake unrelated prologue control flow for the producer branch.
    if (!ParseWaveUpperBound(op->condition).has_value()) {
      StmtExprVisitor::VisitStmt_(op);
      return;
    }

    if (before_fork_) {
      before_fork_ = false;
    }

    branch_seen_set_max_nreg_ = false;
    in_branch_ = true;
    branch_depth_++;
    VisitStmt(op->then_case);
    branch_depth_--;
    in_branch_ = false;
    ICHECK(branch_seen_set_max_nreg_)
        << "HCU WDRA branch must begin with tl.set_max_nreg";

    if (op->else_case.defined()) {
      if (const auto *nested_if = op->else_case.value().as<IfThenElseNode>()) {
        // Continue the wave ladder only for `get_wave_id() < N`.  An ordinary
        // else-if is the final role body, not another WDRA fork.
        if (ParseWaveUpperBound(nested_if->condition).has_value()) {
          VisitStmt(op->else_case.value());
        } else {
          branch_seen_set_max_nreg_ = false;
          in_branch_ = true;
          branch_depth_++;
          VisitStmt(op->else_case.value());
          branch_depth_--;
          in_branch_ = false;
          ICHECK(branch_seen_set_max_nreg_)
              << "HCU WDRA else branch must begin with tl.set_max_nreg";
        }
      } else {
        branch_seen_set_max_nreg_ = false;
        in_branch_ = true;
        branch_depth_++;
        VisitStmt(op->else_case.value());
        branch_depth_--;
        in_branch_ = false;
        ICHECK(branch_seen_set_max_nreg_)
            << "HCU WDRA else branch must begin with tl.set_max_nreg";
      }
    }
  }

  void VisitStmt_(const SeqStmtNode *op) final {
    if (!before_fork_ && branch_depth_ == 0 && !in_branch_) {
      if (!op->seq.empty() && IsSharedSync(op->seq.back())) {
        has_final_sync_ = true;
      }
    }
    if (before_fork_) {
      bool seen_fork = false;
      for (const Stmt &stmt : op->seq) {
        if (!seen_fork) {
          const auto *if_node = stmt.as<IfThenElseNode>();
          if (if_node != nullptr &&
              ParseWaveUpperBound(if_node->condition).has_value()) {
            seen_fork = true;
            VisitStmt(stmt);
          } else {
            ICHECK(!IsHcuWdraPrologueForbiddenStmt(stmt))
                << "HCU WDRA prologue must not contain VGPR-class operations";
            VisitStmt(stmt);
          }
        } else {
          if (IsSharedSync(stmt)) {
            has_final_sync_ = true;
          }
          VisitStmt(stmt);
        }
      }
      return;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvaluateNode *op) final {
    if (in_branch_ && branch_depth_ == 1 && !branch_seen_set_max_nreg_) {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(hcu_set_max_nreg())) {
          int nreg = call->args[0].as<IntImmNode>()->value;
          ICHECK(nreg % kVgprGranularity == 0)
              << "HCU WDRA set_max_nreg must be multiple of "
              << kVgprGranularity << ", got " << nreg;
          branch_seen_set_max_nreg_ = true;
        }
      }
    }
    if (!before_fork_ && !in_branch_) {
      if (IsSharedSync(ffi::GetRef<Stmt>(op))) {
        has_final_sync_ = true;
      }
    }
    if (before_fork_) {
      ICHECK(!IsHcuWdraPrologueForbiddenStmt(ffi::GetRef<Stmt>(op)))
          << "HCU WDRA prologue must not contain VGPR-class operations";
    }
    StmtExprVisitor::VisitStmt_(op);
  }
};

bool ShouldApplyHcuWdra(const PrimFunc &f, const Target &target,
                        const tvm::transform::PassContext &ctx) {
  if (!TargetSupportsHcuWdra(target)) {
    return false;
  }
  bool enabled = PassConfigEnabled(ctx, kEnableHcuWdra);
  if (ContainsSetMaxNreg(f->body) && !enabled) {
    LOG(FATAL) << "HCU WDRA: kernel uses tl.set_max_nreg but pass config "
               << kEnableHcuWdra << " is not enabled. Set "
               << "PassConfigKey.TL_ENABLE_HCU_WDRA=True in pass_configs.";
  }
  return enabled;
}

PrimFunc ApplyLowerAndValidateHcuWdra(PrimFunc f, bool cleanup_abarriers) {
  auto target = f->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target.defined()) << "LowerAndValidateHcuWdra requires target attr";

  int waves_per_tg = 0;
  LowerHcuWdraRewriter lower(&waves_per_tg);
  f.CopyOnWrite()->body = lower(f->body);
  FinalizeHcuBarriers finalize(true, cleanup_abarriers);
  f.CopyOnWrite()->body = finalize(f->body);

  ValidateHcuWdraVisitor validator(waves_per_tg);
  validator.ValidateFunction(f->body);

  f = WithAttr(std::move(f), attr::kHcuWdra, IntImm(DataType::Int(32), 1));
  f = WithAttr(std::move(f), attr::kHcuWdraWavesPerTg,
               IntImm(DataType::Int(32), waves_per_tg));
  return f;
}

} // namespace

using namespace tirx::transform;

Pass LowerAndValidateHcuWdra() {
  auto pass_func = [](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined()) {
      return f;
    }
    // Host wrappers created by SplitHostDevice are not device kernels.
    if (!f->HasNonzeroAttr(tirx::attr::kIsGlobalFunc)) {
      return f;
    }
    bool cleanup_abarriers = TargetSupportsHcuABarrier(target.value());
    if (ShouldApplyHcuWdra(f, target.value(), ctx)) {
      return ApplyLowerAndValidateHcuWdra(f, cleanup_abarriers);
    }
    if (cleanup_abarriers) {
      FinalizeHcuBarriers finalize(false, true);
      f.CopyOnWrite()->body = finalize(f->body);
    }
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LowerAndValidateHcuWdra", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LowerAndValidateHcuWdra",
                        LowerAndValidateHcuWdra);
}

} // namespace tl
} // namespace tvm
