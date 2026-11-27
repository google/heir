#include "lib/Dialect/CeriumGPU/Transforms/LazyBarrett.h"

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_LAZYBARRETT
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

/// Rewrites a `cerium_gpu.fused_kernel` region using a forward `{R32, R64}`
/// value-range lattice, deferring `barrett_reduce` across additive modular ops
/// into 64-bit mod q^2 arithmetic (`add_lazy`, `sub_lazy`, `neg_lazy`,
/// `mad_lazy`).
void applyLazyBarrettToKernel(FusedKernelOp fk) {
  Block& block = fk.getBody().front();
  ImplicitLocOpBuilder b(fk.getLoc(), &block, block.begin());

  // `r32Map[v]` holds an i32 value in [0, q).
  // `r64Map[v]` holds an i64 value in [0, q^2).
  DenseMap<Value, Value> r32Map;
  DenseMap<Value, Value> r64Map;

  for (Value arg : block.getArguments()) {
    r32Map[arg] = arg;
  }

  auto isDeferredR64 = [&](Value v) -> bool {
    return !r32Map.contains(v) && r64Map.contains(v);
  };

  auto ensureR32 = [&](Value origVal, Operation* insertBefore) -> Value {
    if (auto it = r32Map.find(origVal); it != r32Map.end()) {
      return it->second;
    }
    auto it64 = r64Map.find(origVal);
    if (it64 == r64Map.end()) {
      return origVal;
    }
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(insertBefore);
    b.setLoc(insertBefore->getLoc());
    Value reduced = BarrettReduceOp::create(b, b.getI32Type(), it64->second);
    r32Map[origVal] = reduced;
    return reduced;
  };

  auto ensureR64 = [&](Value origVal, Operation* insertBefore) -> Value {
    if (auto it = r64Map.find(origVal); it != r64Map.end()) {
      return it->second;
    }
    Value v32 = ensureR32(origVal, insertBefore);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(insertBefore);
    b.setLoc(insertBefore->getLoc());
    Value ext = arith::ExtUIOp::create(b, b.getI64Type(), v32);
    r64Map[origVal] = ext;
    return ext;
  };

  SmallVector<Operation*> origOps;
  origOps.reserve(block.getOperations().size());
  for (Operation& op : block) {
    origOps.push_back(&op);
  }

  SmallVector<Operation*> opsToErase;
  for (Operation* op : origOps) {
    b.setLoc(op->getLoc());

    if (auto redOp = llvm::dyn_cast<BarrettReduceOp>(op)) {
      Value src = redOp.getSrc();
      if (auto it64 = r64Map.find(src); it64 != r64Map.end()) {
        r64Map[redOp.getResult()] = it64->second;
      } else {
        r64Map[redOp.getResult()] = src;
      }
      opsToErase.push_back(redOp);
      continue;
    }

    if (auto extOp = llvm::dyn_cast<arith::ExtUIOp>(op)) {
      if (extOp.getIn().getType().isInteger(32) &&
          extOp.getType().isInteger(64)) {
        Value in = extOp.getIn();
        if (auto it64 = r64Map.find(in); it64 != r64Map.end()) {
          r64Map[extOp.getResult()] = it64->second;
        } else {
          r32Map[extOp.getResult()] = ensureR32(in, extOp);
        }
        opsToErase.push_back(extOp);
        continue;
      }
    }

    if (auto addOp = llvm::dyn_cast<AddModOp>(op)) {
      Value lhs = addOp.getLhs();
      Value rhs = addOp.getRhs();
      if (isDeferredR64(lhs) || isDeferredR64(rhs)) {
        Value l64 = ensureR64(lhs, addOp);
        Value r64 = ensureR64(rhs, addOp);
        b.setInsertionPoint(addOp);
        Value lazy = AddLazyOp::create(b, b.getI64Type(), l64, r64);
        r64Map[addOp.getResult()] = lazy;
        opsToErase.push_back(addOp);
      } else {
        addOp.getLhsMutable().assign(ensureR32(lhs, addOp));
        addOp.getRhsMutable().assign(ensureR32(rhs, addOp));
        r32Map[addOp.getResult()] = addOp.getResult();
      }
      continue;
    }

    if (auto subOp = llvm::dyn_cast<SubModOp>(op)) {
      Value lhs = subOp.getLhs();
      Value rhs = subOp.getRhs();
      if (isDeferredR64(lhs) || isDeferredR64(rhs)) {
        Value l64 = ensureR64(lhs, subOp);
        Value r64 = ensureR64(rhs, subOp);
        b.setInsertionPoint(subOp);
        Value lazy = SubLazyOp::create(b, b.getI64Type(), l64, r64);
        r64Map[subOp.getResult()] = lazy;
        opsToErase.push_back(subOp);
      } else {
        subOp.getLhsMutable().assign(ensureR32(lhs, subOp));
        subOp.getRhsMutable().assign(ensureR32(rhs, subOp));
        r32Map[subOp.getResult()] = subOp.getResult();
      }
      continue;
    }

    if (auto negOp = llvm::dyn_cast<NegModOp>(op)) {
      Value src = negOp.getSrc();
      if (isDeferredR64(src)) {
        Value s64 = ensureR64(src, negOp);
        b.setInsertionPoint(negOp);
        Value lazy = NegLazyOp::create(b, b.getI64Type(), s64);
        r64Map[negOp.getResult()] = lazy;
        opsToErase.push_back(negOp);
      } else {
        negOp.getSrcMutable().assign(ensureR32(src, negOp));
        r32Map[negOp.getResult()] = negOp.getResult();
      }
      continue;
    }

    if (auto mulOp = llvm::dyn_cast<MulLazyOp>(op)) {
      mulOp.getLhsMutable().assign(ensureR32(mulOp.getLhs(), mulOp));
      mulOp.getRhsMutable().assign(ensureR32(mulOp.getRhs(), mulOp));
      r64Map[mulOp.getResult()] = mulOp.getResult();
      continue;
    }

    if (auto madOp = llvm::dyn_cast<MadLazyOp>(op)) {
      madOp.getAMutable().assign(ensureR32(madOp.getA(), madOp));
      madOp.getBMutable().assign(ensureR32(madOp.getB(), madOp));
      madOp.getAccMutable().assign(ensureR64(madOp.getAcc(), madOp));
      r64Map[madOp.getResult()] = madOp.getResult();
      continue;
    }

    if (auto pmuOp = llvm::dyn_cast<PmuLazyOp>(op)) {
      pmuOp.getPolyMutable().assign(ensureR32(pmuOp.getPoly(), pmuOp));
      pmuOp.getAccMutable().assign(ensureR64(pmuOp.getAcc(), pmuOp));
      r64Map[pmuOp.getResult()] = pmuOp.getResult();
      continue;
    }

    if (auto addLazy = llvm::dyn_cast<AddLazyOp>(op)) {
      addLazy.getLhsMutable().assign(ensureR64(addLazy.getLhs(), addLazy));
      addLazy.getRhsMutable().assign(ensureR64(addLazy.getRhs(), addLazy));
      r64Map[addLazy.getResult()] = addLazy.getResult();
      continue;
    }

    if (auto subLazy = llvm::dyn_cast<SubLazyOp>(op)) {
      subLazy.getLhsMutable().assign(ensureR64(subLazy.getLhs(), subLazy));
      subLazy.getRhsMutable().assign(ensureR64(subLazy.getRhs(), subLazy));
      r64Map[subLazy.getResult()] = subLazy.getResult();
      continue;
    }

    if (auto negLazy = llvm::dyn_cast<NegLazyOp>(op)) {
      negLazy.getSrcMutable().assign(ensureR64(negLazy.getSrc(), negLazy));
      r64Map[negLazy.getResult()] = negLazy.getResult();
      continue;
    }

    if (auto yieldOp = llvm::dyn_cast<YieldOp>(op)) {
      SmallVector<Value> newYields;
      newYields.reserve(yieldOp.getValues().size());
      for (Value v : yieldOp.getValues()) {
        newYields.push_back(ensureR32(v, yieldOp));
      }
      yieldOp.getValuesMutable().assign(newYields);
      continue;
    }

    // Fallback for any unexpected scalar op: materialize `i32` / `i64` forms.
    for (OpOperand& operand : op->getOpOperands()) {
      Value v = operand.get();
      if (v.getType().isInteger(32)) {
        operand.set(ensureR32(v, op));
      } else if (v.getType().isInteger(64)) {
        operand.set(ensureR64(v, op));
      }
    }
    for (Value res : op->getResults()) {
      if (res.getType().isInteger(32)) {
        r32Map[res] = res;
      } else if (res.getType().isInteger(64)) {
        r64Map[res] = res;
      }
    }
  }

  for (Operation* dead : llvm::reverse(opsToErase)) {
    dead->erase();
  }
}

struct LazyBarrett : public impl::LazyBarrettBase<LazyBarrett> {
  using impl::LazyBarrettBase<LazyBarrett>::LazyBarrettBase;

  void runOnOperation() override {
    getOperation()->walk([&](FusedKernelOp fk) {
      if (!fk.getBody().empty()) {
        applyLazyBarrettToKernel(fk);
      }
    });
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
