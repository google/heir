#include "lib/Dialect/CeriumGPU/Transforms/CeriumGPUBufferize.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Transforms/WorkspaceArena.h"
#include "llvm/include/llvm/ADT/DenseSet.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"         // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/Bufferization.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Pipelines/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Dominance.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CastInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/ViewLikeInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"          // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"   // from @llvm-project
#include "mlir/include/mlir/Transforms/Passes.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

struct PolySliceRows {
  Value root;
  SmallVector<int64_t> rows;  // sorted row indices in root, or empty if unknown
  SmallVector<Operation*> subviewsInChain;
};

std::optional<PolySliceRows> tracePolySlice(Value v) {
  auto vTy = llvm::dyn_cast<MemRefType>(v.getType());
  if (!vTy || vTy.getRank() != 2 || !vTy.hasStaticShape() ||
      vTy.getMemorySpace()) {
    return std::nullopt;
  }
  SmallVector<Operation*> chain;
  // Accumulate affine composition row(local) = off + local * stride from inner
  // to outer.
  int64_t size = vTy.getDimSize(0);
  int64_t off = 0;
  int64_t stride = 1;
  Value cur = v;
  while (true) {
    if (auto castOp = cur.getDefiningOp<memref::CastOp>()) {
      chain.push_back(castOp.getOperation());
      cur = castOp.getSource();
      continue;
    }
    if (auto sv = cur.getDefiningOp<memref::SubViewOp>()) {
      if (sv.isDynamicOffset(0) || sv.isDynamicOffset(1)) {
        return std::nullopt;
      }
      if (sv.isDynamicSize(0) || sv.isDynamicSize(1) || sv.isDynamicStride(0) ||
          sv.isDynamicStride(1)) {
        return std::nullopt;
      }
      ArrayRef<int64_t> offs = sv.getStaticOffsets();
      ArrayRef<int64_t> strides = sv.getStaticStrides();
      if (offs[1] != 0 || strides[1] != 1) return std::nullopt;
      off = offs[0] + off * strides[0];
      stride = stride * strides[0];
      chain.push_back(sv.getOperation());
      cur = sv.getSource();
      continue;
    }
    break;
  }
  auto [strides, offset] = vTy.getStridesAndOffset();
  (void)offset;
  if (strides[1] != 1 || strides[0] < vTy.getDimSize(1)) {
    return std::nullopt;
  }
  PolySliceRows res;
  res.root = cur;
  res.rows.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    res.rows.push_back(off + i * stride);
  }
  llvm::sort(res.rows);
  std::reverse(chain.begin(), chain.end());
  res.subviewsInChain = std::move(chain);
  return res;
}

bool rowsDisjoint(ArrayRef<int64_t> a, ArrayRef<int64_t> b) {
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] == b[j]) return false;
    if (a[i] < b[j]) {
      ++i;
    } else {
      ++j;
    }
  }
  return true;
}

void collectAliases(Value root, const BufferViewFlowAnalysis& viewFlow,
                    llvm::DenseSet<Value>& aliases) {
  SmallVector<Value> worklist = {root};
  aliases.insert(root);
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (Value v : viewFlow.resolve(cur)) {
      if (aliases.insert(v).second) {
        worklist.push_back(v);
      }
    }
    if (Operation* def = cur.getDefiningOp()) {
      if (auto view = llvm::dyn_cast<ViewLikeOpInterface>(def)) {
        if (aliases.insert(view.getViewSource()).second) {
          worklist.push_back(view.getViewSource());
        }
      } else if (auto cast = llvm::dyn_cast<CastOpInterface>(def)) {
        for (Value opnd : def->getOperands()) {
          if (llvm::isa<BaseMemRefType>(opnd.getType()) &&
              aliases.insert(opnd).second) {
            worklist.push_back(opnd);
          }
        }
      } else if (auto sel = llvm::dyn_cast<arith::SelectOp>(def)) {
        for (Value opnd : {sel.getTrueValue(), sel.getFalseValue()}) {
          if (aliases.insert(opnd).second) {
            worklist.push_back(opnd);
          }
        }
      }
    }
    for (Operation* user : cur.getUsers()) {
      if (llvm::isa<ViewLikeOpInterface, CastOpInterface, arith::SelectOp>(
              user)) {
        for (Value res : user->getResults()) {
          if (llvm::isa<BaseMemRefType>(res.getType()) &&
              aliases.insert(res).second) {
            worklist.push_back(res);
          }
        }
      }
    }
  }
}

bool requiresAllTypesMatch(Operation* op) {
  return llvm::isa<AddOp, SubOp, MulOp, NegOp, MulPlainOp, MulPeriodicOp,
                   MulScalarOp, AddScalarOp, SubScalarOp, PmuOp, MadOp,
                   RotateLimbsOp>(op);
}

bool requiresUnitRowStride(Operation* op) {
  return llvm::isa<BConvOp, RsvOp, ModReduceOp, RotateLimbsOp>(op);
}

bool isEligibleCopyWriter(Operation* op) {
  return llvm::isa<BatchedInttOp, BatchedNttOp, BatchedSudOp, BatchedBConvOp,
                   BatchedRsvOp, BatchedModReduceOp, BatchedFusedKernelOp,
                   FusedKernelOp, InttOp, NttOp, SudOp, BConvOp, RsvOp,
                   ModReduceOp, PmuOp, MulOp, MadOp, AddOp, SubOp, NegOp,
                   MulPlainOp, MulPeriodicOp, MulScalarOp, AddScalarOp,
                   SubScalarOp, RotateLimbsOp>(op);
}

void eliminateRedundantDpsCopiesInFunc(func::FuncOp fn) {
  bool progress = true;
  while (progress) {
    progress = false;
    SmallVector<memref::CopyOp> copies;
    fn.walk([&](memref::CopyOp c) { copies.push_back(c); });
    std::optional<DominanceInfo> domInfo;
    std::optional<BufferViewFlowAnalysis> viewFlow;
    for (memref::CopyOp copyOp : copies) {
      if (!copyOp || !copyOp->getBlock()) continue;
      Value src = copyOp.getSource();
      auto allocOp = src.getDefiningOp<memref::AllocOp>();
      if (!allocOp || allocOp->getBlock() != copyOp->getBlock()) continue;

      Operation* writerOp = nullptr;
      bool validUses = true;
      for (Operation* user : src.getUsers()) {
        if (user == copyOp.getOperation()) continue;
        if (isEligibleCopyWriter(user) && !writerOp &&
            user->getBlock() == copyOp->getBlock() &&
            user->isBeforeInBlock(copyOp)) {
          writerOp = user;
        } else {
          validUses = false;
          break;
        }
      }
      if (!validUses || !writerOp) continue;

      auto dstOp = llvm::cast<DestinationStyleOpInterface>(writerOp);
      OpOperand* initOperand = nullptr;
      bool multiUseInWriter = false;
      for (OpOperand& oper : writerOp->getOpOperands()) {
        if (oper.get() == src) {
          if (!dstOp.isDpsInit(&oper) || initOperand) {
            multiUseInWriter = true;
            break;
          }
          initOperand = &oper;
        }
      }
      if (multiUseInWriter || !initOperand) continue;

      std::optional<PolySliceRows> dstSlice =
          tracePolySlice(copyOp.getTarget());
      if (!dstSlice) continue;
      auto srcTy = llvm::dyn_cast<MemRefType>(src.getType());
      auto dstTy = llvm::dyn_cast<MemRefType>(copyOp.getTarget().getType());
      if (!srcTy || !dstTy || srcTy.getShape() != dstTy.getShape() ||
          srcTy.getElementType() != dstTy.getElementType()) {
        continue;
      }
      if (srcTy != dstTy && requiresAllTypesMatch(writerOp)) {
        continue;
      }
      if (requiresUnitRowStride(writerOp)) {
        auto [dstStrides, dstOffset] = dstTy.getStridesAndOffset();
        (void)dstOffset;
        if (dstTy.getDimSize(0) > 1 && dstStrides[0] != dstTy.getDimSize(1)) {
          continue;
        }
      }

      if (!domInfo) domInfo.emplace(fn);
      if (!domInfo->properlyDominates(dstSlice->root, writerOp)) continue;

      // Ensure any subviews/casts forming dst have operands dominating writerOp
      // so they can be placed before writerOp.
      bool chainMovable = true;
      for (Operation* op : dstSlice->subviewsInChain) {
        for (Value operand : op->getOperands()) {
          if (operand == dstSlice->root ||
              llvm::is_contained(dstSlice->subviewsInChain,
                                 operand.getDefiningOp())) {
            continue;
          }
          if (!domInfo->properlyDominates(operand, writerOp)) {
            chainMovable = false;
            break;
          }
        }
        if (!chainMovable) break;
      }
      if (!chainMovable) continue;

      if (!viewFlow) viewFlow.emplace(fn);
      llvm::DenseSet<Value> dstAliases;
      collectAliases(dstSlice->root, *viewFlow, dstAliases);

      bool writerConflict = false;
      for (OpOperand& oper : writerOp->getOpOperands()) {
        if (&oper == initOperand) continue;
        if (!dstAliases.contains(oper.get())) continue;
        if (!dstOp.isDpsInit(&oper)) {
          writerConflict = true;
          break;
        }
        std::optional<PolySliceRows> otherSlice = tracePolySlice(oper.get());
        if (!otherSlice || !rowsDisjoint(dstSlice->rows, otherSlice->rows)) {
          writerConflict = true;
          break;
        }
      }
      if (writerConflict) continue;

      // Ensure no op (including nested regions such as scf.for/scf.if) strictly
      // between writerOp and copyOp reads or writes overlapping rows of
      // dstRoot.
      bool midConflict = false;
      for (Operation* mid = writerOp->getNextNode();
           mid && mid != copyOp.getOperation(); mid = mid->getNextNode()) {
        WalkResult res = mid->walk([&](Operation* nested) -> WalkResult {
          bool touchesAlias = llvm::any_of(nested->getOperands(), [&](Value v) {
            return dstAliases.contains(v);
          });
          if (!touchesAlias) return WalkResult::advance();
          if (llvm::isa<memref::SubViewOp, memref::CastOp>(nested)) {
            return WalkResult::advance();
          }
          if (nested == mid) {
            if (auto otherCopy = llvm::dyn_cast<memref::CopyOp>(nested)) {
              if (!dstAliases.contains(otherCopy.getSource())) {
                std::optional<PolySliceRows> midSlice =
                    tracePolySlice(otherCopy.getTarget());
                if (midSlice && midSlice->root == dstSlice->root &&
                    rowsDisjoint(dstSlice->rows, midSlice->rows)) {
                  return WalkResult::advance();
                }
              }
            }
          }
          return WalkResult::interrupt();
        });
        if (res.wasInterrupted()) {
          midConflict = true;
          break;
        }
      }
      if (midConflict) continue;

      for (Operation* op : dstSlice->subviewsInChain) {
        if (op->getBlock() == writerOp->getBlock() &&
            !op->isBeforeInBlock(writerOp)) {
          op->moveBefore(writerOp);
        }
      }
      initOperand->set(copyOp.getTarget());
      copyOp.erase();
      if (allocOp.use_empty()) allocOp.erase();
      domInfo.reset();
      viewFlow.reset();
      progress = true;
    }
  }
}

struct EliminateDpsCopiesPass
    : public PassWrapper<EliminateDpsCopiesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EliminateDpsCopiesPass)

  StringRef getArgument() const final {
    return "cerium-gpu-eliminate-dps-copies";
  }
  StringRef getDescription() const final {
    return "Eliminate redundant post-bufferization DPS memref.copy into "
           "disjoint subviews.";
  }

  void runOnOperation() override {
    eliminateRedundantDpsCopiesInFunc(getOperation());
  }
};

void sinkAllocsToFirstUseInFunc(func::FuncOp fn) {
  DominanceInfo domInfo(fn);
  auto sinkOpBeforeFirstUserInBlock = [&](Operation* op) {
    Block* block = op->getBlock();
    if (!block) return;
    Operation* firstUser = nullptr;
    for (Operation* user : op->getUsers()) {
      if (Operation* anc = block->findAncestorOpInBlock(*user)) {
        if (!firstUser || anc->isBeforeInBlock(firstUser)) {
          firstUser = anc;
        }
      }
    }
    if (!firstUser || !op->isBeforeInBlock(firstUser)) return;
    for (Value operand : op->getOperands()) {
      if (!domInfo.properlyDominates(operand, firstUser)) return;
    }
    op->moveBefore(firstUser);
  };

  // Sink pure subviews/casts derived transitively from allocs first (in
  // reverse program order) so allocs can sink all the way to the first actual
  // compute/dealloc user.
  auto isDerivedFromAlloc = [](Value v) {
    while (true) {
      if (v.getDefiningOp<memref::AllocOp>()) return true;
      if (auto sv = v.getDefiningOp<memref::SubViewOp>()) {
        v = sv.getSource();
        continue;
      }
      if (auto castOp = v.getDefiningOp<memref::CastOp>()) {
        v = castOp.getSource();
        continue;
      }
      return false;
    }
  };
  SmallVector<Operation*> allocDerivedViews;
  fn.walk([&](Operation* op) {
    if (auto sv = llvm::dyn_cast<memref::SubViewOp>(op)) {
      if (isDerivedFromAlloc(sv.getSource())) {
        allocDerivedViews.push_back(op);
      }
    } else if (auto castOp = llvm::dyn_cast<memref::CastOp>(op)) {
      if (isDerivedFromAlloc(castOp.getSource())) {
        allocDerivedViews.push_back(op);
      }
    }
  });
  for (Operation* op : llvm::reverse(allocDerivedViews)) {
    sinkOpBeforeFirstUserInBlock(op);
  }

  SmallVector<memref::AllocOp> allocs;
  fn.walk([&](memref::AllocOp alloc) { allocs.push_back(alloc); });
  for (memref::AllocOp alloc : allocs) {
    sinkOpBeforeFirstUserInBlock(alloc.getOperation());
  }
}

struct SinkAllocsToFirstUsePass
    : public PassWrapper<SinkAllocsToFirstUsePass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SinkAllocsToFirstUsePass)

  StringRef getArgument() const final {
    return "cerium-gpu-sink-allocs-to-first-use";
  }
  StringRef getDescription() const final {
    return "Sink memref.alloc ops to immediately before their earliest user "
           "so StaticMemoryPlannerAnalysis computes tight liveness intervals.";
  }

  void runOnOperation() override { sinkAllocsToFirstUseInFunc(getOperation()); }
};

}  // namespace

void buildCeriumGPUBufferizationPipeline(
    OpPassManager& pm, const CeriumGPUBufferizeOptions& options) {
  pm.addPass(bufferization::createEmptyTensorEliminationPass());

  bufferization::OneShotBufferizePassOptions oneShot;
  oneShot.bufferizeFunctionBoundaries = true;
  oneShot.functionBoundaryTypeConversion =
      bufferization::LayoutMapOption::IdentityLayoutMap;
  pm.addPass(bufferization::createOneShotBufferizePass(oneShot));

  pm.addPass(memref::createFoldMemRefAliasOpsPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(std::make_unique<EliminateDpsCopiesPass>());
  pm.addPass(createCanonicalizerPass());

  bufferization::DropEquivalentBufferResultsPassOptions dropEquivalent;
  dropEquivalent.modifyPublicFunctions = true;
  pm.addPass(
      bufferization::createDropEquivalentBufferResultsPass(dropEquivalent));

  bufferization::BufferResultsToOutParamsPassOptions outParams;
  outParams.hoistStaticAllocs = true;
  outParams.addResultAttribute = true;
  outParams.modifyPublicFunctions = true;
  pm.addPass(bufferization::createBufferResultsToOutParamsPass(outParams));

  pm.addPass(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(bufferization::createBufferHoistingPass());
  pm.addNestedPass<func::FuncOp>(bufferization::createBufferLoopHoistingPass());

  bufferization::buildBufferDeallocationPipeline(pm);

  pm.addNestedPass<func::FuncOp>(
      bufferization::createOptimizeAllocationLivenessPass());
  pm.addNestedPass<func::FuncOp>(std::make_unique<SinkAllocsToFirstUsePass>());

  if (options.externalWorkspaceArena) {
    pm.addPass(createWorkspaceArena());
  } else {
    bufferization::StaticMemoryPlannerAnalysisPassOptions plannerOpts;
    plannerOpts.algorithm = bufferization::MemoryPlannerAlgorithm::BestFit;
    pm.addNestedPass<func::FuncOp>(
        bufferization::createStaticMemoryPlannerAnalysisPass(plannerOpts));
  }
}

void buildCeriumGPUBufferizationPipeline(OpPassManager& pm) {
  CeriumGPUBufferizeOptions defaultOptions;
  buildCeriumGPUBufferizationPipeline(pm, defaultOptions);
}

}  // namespace mlir::heir::cerium_gpu
