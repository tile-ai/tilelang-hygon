/*!
 * \file hoist_tls_resource.cc
 * \brief Hoist TLS tensor/sampler setup independently of MLS resources.
 */
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hcu/utils/extern_call_checker.h"
#include "op/builtin.h"

namespace tvm {
namespace tl {
namespace {
using namespace tirx;
using namespace ffi;

constexpr const char *kLoadPrefix = "tl::tls::img2col_load_b16<";

// address_of(BufferLoad) evaluates the index, not the pointed-to element.
// SideEffect normally includes that syntactic BufferLoad as a memory read.
class AddressIndexEffects : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      for (const auto &arg : op->args) {
        if (SideEffect(VisitExpr(arg)) > CallEffectKind::kPure)
          return GetRef<PrimExpr>(op);
      }
      return IntImm(DataType::Int(32), 0);
    }
    if (op->op.same_as(builtin::address_of()) && op->args.size() == 1) {
      if (const auto *load = op->args[0].as<BufferLoadNode>()) {
        PrimExpr indices = IntImm(DataType::Int(64), 0);
        for (const auto &index : load->indices)
          indices = indices + Cast(DataType::Int(64), VisitExpr(index));
        return indices;
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }
};

struct TlsSetup {
  std::string name;
  Call init;
  std::unordered_set<const VarNode *> dependencies;
};

struct TlsRewrite {
  Stmt stmt;
  std::vector<TlsSetup> pending;
};

// Pending constructors have no memory accesses. They can cross serial loops
// only when their source/output origins and producer wave scope are invariant.
// Destination planes, channel groups and sample indices stay on each issue.
class TlsResourceHoister {
public:
  Stmt Run(const Stmt &body) {
    auto result = Rewrite(body);
    Stmt rewritten = Flush(std::move(result));
    class Rename : public StmtExprMutator {
    public:
      explicit Rename(const std::unordered_map<std::string, std::string> &names)
          : names_(names) {}
      PrimExpr VisitExpr_(const CallNode *op) final {
        if ((IsCallExternWithPrefix(op, "tl::tls::resource_init<") ||
             IsCallExternWithPrefix(op, "tl::tls::async_load")) &&
            op->args.size() > 1) {
          const auto *name = op->args[1].as<StringImmNode>();
          ICHECK(name);
          std::string resolved = name->value;
          auto it = names_.find(resolved);
          while (it != names_.end()) {
            resolved = it->second;
            it = names_.find(resolved);
          }
          if (resolved != name->value) {
            auto args = op->args;
            args.Set(1, StringImm(resolved));
            return Call(op->dtype, op->op, args, op->annotations, op->span);
          }
        }
        return StmtExprMutator::VisitExpr_(op);
      }

    private:
      const std::unordered_map<std::string, std::string> &names_;
    };
    return Rename(renames_)(std::move(rewritten));
  }

private:
  static Stmt Prepend(const std::vector<TlsSetup> &setups, Stmt body) {
    Array<Stmt> stmts;
    for (const auto &setup : setups)
      stmts.push_back(Evaluate(setup.init));
    stmts.push_back(std::move(body));
    return SeqStmt::Flatten(stmts);
  }

  static Stmt Flush(TlsRewrite result) {
    return Prepend(result.pending, std::move(result.stmt));
  }

  // Compare actual expressions, including Var identity, rather than printed
  // variable names. Equal contexts in pipeline prologue/body can share setup.
  void Merge(std::vector<TlsSetup> *pending, std::vector<TlsSetup> incoming) {
    for (auto &setup : incoming) {
      bool found = false;
      for (const auto &existing : *pending) {
        if (!StructuralEqual()(setup.init->args[0], existing.init->args[0]))
          continue;
        bool equal = true;
        for (size_t i = 2; i < setup.init->args.size(); ++i)
          equal &=
              StructuralEqual()(setup.init->args[i], existing.init->args[i]);
        if (equal) {
          renames_[setup.name] = existing.name;
          found = true;
          break;
        }
      }
      if (!found)
        pending->push_back(std::move(setup));
    }
  }

  static std::vector<TlsSetup> TakeDependent(std::vector<TlsSetup> *pending,
                                             const VarNode *var,
                                             bool take_all = false) {
    std::vector<TlsSetup> taken, remaining;
    for (auto &setup : *pending) {
      (take_all || setup.dependencies.count(var) ? taken : remaining)
          .push_back(std::move(setup));
    }
    *pending = std::move(remaining);
    return taken;
  }

  TlsRewrite Rewrite(const Stmt &stmt) {
    if (const auto *op = stmt.as<EvaluateNode>()) {
      const auto *call = op->value.as<CallNode>();
      if (!call || !IsCallExternWithPrefix(call, kLoadPrefix))
        return {stmt, {}};
      ICHECK(call->args.size() == 9U || call->args.size() == 12U);
      Array<PrimExpr> ctor_args{call->args[1], call->args[3], call->args[4],
                                call->args[5], call->args[8]};
      // Runtime N/H/W are invariant setup operands, not per-issue operands.
      for (size_t i = 9; i < call->args.size(); ++i)
        ctor_args.push_back(call->args[i]);
      // Do not cache a pointer/origin fetched from mutable memory or another
      // effectful expression. The ordinary TLS wrapper remains a safe fallback.
      for (const auto &arg : ctor_args) {
        if (SideEffect(AddressIndexEffects()(arg)) > CallEffectKind::kPure)
          return {stmt, {}};
      }
      const std::string sym = call->args[0].as<StringImmNode>()->value;
      const std::string type = "tl::tls::img2col_load_state_b16<" +
                               sym.substr(std::strlen(kLoadPrefix));
      const std::string name = "_tl_tls_resource_" + std::to_string(counter_++);
      Array<PrimExpr> init_args{
          StringImm("tl::tls::resource_init<" + type + ">"), StringImm(name)};
      std::unordered_set<const VarNode *> dependencies;
      for (const auto &arg : ctor_args) {
        init_args.push_back(arg);
        for (const Var &var : UndefinedVars(arg))
          dependencies.insert(var.get());
      }
      TlsSetup setup{
          name, Call(DataType::Handle(), builtin::call_extern(), init_args),
          std::move(dependencies)};
      Array<PrimExpr> issue_args{StringImm("tl::tls::async_load"),
                                 StringImm(name), call->args[2], call->args[6],
                                 call->args[7]};
      return {Evaluate(Call(call->dtype, call->op, issue_args,
                            call->annotations, call->span),
                       op->span),
              {std::move(setup)}};
    }
    if (const auto *op = stmt.as<SeqStmtNode>()) {
      Stmt tail = Evaluate(0);
      std::vector<TlsSetup> pending;
      for (auto it = op->seq.rbegin(); it != op->seq.rend(); ++it) {
        const Stmt original = *it;
        auto child = Rewrite(original);
        const VarNode *defined = nullptr;
        if (const auto *bind = original.as<BindNode>())
          defined = bind->var.get();
        else if (const auto *alloc = original.as<AllocBufferNode>())
          defined = alloc->buffer->data.get();
        else if (const auto *decl = original.as<DeclBufferNode>())
          defined = decl->buffer->data.get();
        // Never move later setup across a branch/break/while or an assertion.
        // This also keeps persistent-window setup inside its valid domain.
        bool barrier = original.as<IfThenElseNode>() ||
                       original.as<WhileNode>() ||
                       original.as<AssertStmtNode>();
        if (const auto *eval = original.as<EvaluateNode>()) {
          const auto *call = eval->value.as<CallNode>();
          barrier |= call && call->op.same_as(loop_break());
        }
        auto local = TakeDependent(&pending, defined, barrier);
        tail = Prepend(local, std::move(tail));
        Merge(&pending, std::move(child.pending));
        tail = SeqStmt::Flatten(Array<Stmt>{child.stmt, tail});
      }
      return {tail, std::move(pending)};
    }
    if (const auto *op = stmt.as<ForNode>()) {
      auto body = Rewrite(op->body);
      bool boundary =
          op->thread_binding.defined() ||
          (op->kind != ForKind::kSerial && op->kind != ForKind::kUnrolled);
      auto local = TakeDependent(&body.pending, op->loop_var.get(), boundary);
      auto loop = Downcast<For>(stmt);
      loop.CopyOnWrite()->body = Prepend(local, body.stmt);
      return {loop, std::move(body.pending)};
    }
    if (const auto *op = stmt.as<IfThenElseNode>()) {
      auto branch = Downcast<IfThenElse>(stmt);
      auto *node = branch.CopyOnWrite();
      node->then_case = Flush(Rewrite(op->then_case));
      if (op->else_case.defined())
        node->else_case = Flush(Rewrite(op->else_case.value()));
      return {branch, {}};
    }
    if (const auto *op = stmt.as<WhileNode>()) {
      auto loop = Downcast<While>(stmt);
      loop.CopyOnWrite()->body = Flush(Rewrite(op->body));
      return {loop, {}};
    }
    if (const auto *op = stmt.as<AttrStmtNode>()) {
      auto body = Rewrite(op->body);
      // Thread bindings and other lexical attributes can delimit codegen or
      // active-wave scopes. Keep setup inside every attribute conservatively.
      auto attr = Downcast<AttrStmt>(stmt);
      attr.CopyOnWrite()->body = Flush(std::move(body));
      return {attr, {}};
    }
    // This pass runs on lowered device TIR, after SBlock lowering. Unknown
    // statement scopes are deliberately left intact rather than speculated.
    return {stmt, {}};
  }

  int counter_{0};
  std::unordered_map<std::string, std::string> renames_;
};
} // namespace

namespace transform {
tvm::transform::Pass HoistTlsResource() {
  auto pass_func = [](PrimFunc f, const IRModule &,
                      const tvm::transform::PassContext &) {
    bool has_tls = false;
    PostOrderVisit(f->body, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>())
        has_tls |= IsCallExternWithPrefix(call, kLoadPrefix);
    });
    if (!has_tls)
      return f;
    auto *node = f.CopyOnWrite();
    node->body = TlsResourceHoister().Run(node->body);
    return f;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.HoistTlsResource", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.HoistTlsResource", HoistTlsResource);
}
} // namespace transform
} // namespace tl
} // namespace tvm
