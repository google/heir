#include "lib/Dialect/CeriumGPU/Transforms/FuseHighLevel.h"

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/DenseMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_FUSEHIGHLEVEL
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

bool isSegmentBarrier(Operation* op) {
  return llvm::isa<CallOpInterface, RegionBranchOpInterface>(op) ||
         op->getNumRegions() > 0;
}

bool dominatesSameBlockOp(Value v, Operation* target) {
  if (v.getParentBlock() != target->getBlock()) return true;
  Operation* defOp = v.getDefiningOp();
  if (!defOp) return true;
  return defOp->isBeforeInBlock(target);
}

bool sameCipherAttrs(DenseI32ArrayAttr l1, IntegerAttr p1, IntegerAttr s1,
                     DenseI32ArrayAttr l2, IntegerAttr p2, IntegerAttr s2) {
  return l1 == l2 && p1 == p2 && s1 == s2;
}

enum class MulKind { kNone, kPlain, kPeriodic, kScalar };

struct MatchedMul {
  MulKind kind = MulKind::kNone;
  Value ct;
  Value pt;
  int32_t period = 0;
  Operation* op = nullptr;
};

MatchedMul matchMulOp(Value v, DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
                      IntegerAttr partSize) {
  if (auto mp = v.getDefiningOp<MulPlainOp>()) {
    if (sameCipherAttrs(mp.getLimbIndicesAttr(), mp.getPartitionIdAttr(),
                        mp.getPartitionSizeAttr(), limbsAttr, partId, partSize))
      return {MulKind::kPlain, mp.getCt(), mp.getPt(), 0, mp.getOperation()};
  } else if (auto mper = v.getDefiningOp<MulPeriodicOp>()) {
    if (sameCipherAttrs(mper.getLimbIndicesAttr(), mper.getPartitionIdAttr(),
                        mper.getPartitionSizeAttr(), limbsAttr, partId,
                        partSize))
      return {MulKind::kPeriodic, mper.getCt(), mper.getPt(),
              static_cast<int32_t>(mper.getPeriod()), mper.getOperation()};
  } else if (auto ms = v.getDefiningOp<MulScalarOp>()) {
    if (sameCipherAttrs(ms.getLimbIndicesAttr(), ms.getPartitionIdAttr(),
                        ms.getPartitionSizeAttr(), limbsAttr, partId, partSize))
      return {MulKind::kScalar, ms.getSrc(), ms.getScalar(), 0,
              ms.getOperation()};
  }
  return {};
}

std::optional<std::pair<MatchedMul, MatchedMul>> matchMulPair(
    Value v0, Value v1, DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
    IntegerAttr partSize, bool requireSingleUse) {
  MatchedMul m0 = matchMulOp(v0, limbsAttr, partId, partSize);
  MatchedMul m1 = matchMulOp(v1, limbsAttr, partId, partSize);
  if (m0.kind == MulKind::kNone || m0.kind != m1.kind || m0.pt != m1.pt ||
      m0.period != m1.period) {
    return std::nullopt;
  }
  if (requireSingleUse && (!v0.hasOneUse() || !v1.hasOneUse())) {
    return std::nullopt;
  }
  return std::make_pair(m0, m1);
}

RotateOp matchNonZeroRotatePair(Value v0, Value v1, DenseI32ArrayAttr limbsAttr,
                                IntegerAttr partId, IntegerAttr partSize) {
  auto rot = v0.getDefiningOp<RotateOp>();
  if (!rot || rot != v1.getDefiningOp<RotateOp>()) return nullptr;
  if (v0 != rot.getResult0() || v1 != rot.getResult1()) return nullptr;
  if (rot.getRotStep() == 0 || rot.getRescaleLevels() != 0) return nullptr;
  if (!sameCipherAttrs(rot.getLimbIndicesAttr(), rot.getPartitionIdAttr(),
                       rot.getPartitionSizeAttr(), limbsAttr, partId, partSize))
    return nullptr;
  return rot;
}

void eraseDeadOpWithEmptyInits(Operation* op,
                               llvm::DenseSet<Operation*>& erasedOps) {
  if (!op || erasedOps.contains(op) || !op->use_empty()) return;
  SmallVector<Operation*, 4> candidateInits;
  for (Value operand : op->getOperands()) {
    if (auto empty = operand.getDefiningOp<tensor::EmptyOp>()) {
      candidateInits.push_back(empty.getOperation());
    }
  }
  erasedOps.insert(op);
  op->erase();
  for (Operation* initOp : candidateInits) {
    if (!erasedOps.contains(initOp) && initOp->use_empty()) {
      erasedOps.insert(initOp);
      initOp->erase();
    }
  }
}

void collectParallelAddLeaves(Value v0, Value v1,
                              const llvm::DenseSet<Operation*>& segmentOps,
                              DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
                              IntegerAttr partSize, bool isRoot,
                              SmallVectorImpl<std::pair<Value, Value>>& leaves,
                              SmallVectorImpl<Operation*>& internalAdds) {
  auto a0 = v0.getDefiningOp<AddOp>();
  auto a1 = v1.getDefiningOp<AddOp>();
  if (a0 && a1 && a0 != a1 && segmentOps.contains(a0.getOperation()) &&
      segmentOps.contains(a1.getOperation()) &&
      (isRoot || (v0.hasOneUse() && v1.hasOneUse())) &&
      sameCipherAttrs(a0.getLimbIndicesAttr(), a0.getPartitionIdAttr(),
                      a0.getPartitionSizeAttr(), limbsAttr, partId, partSize) &&
      sameCipherAttrs(a1.getLimbIndicesAttr(), a1.getPartitionIdAttr(),
                      a1.getPartitionSizeAttr(), limbsAttr, partId, partSize)) {
    if (!isRoot) {
      internalAdds.push_back(a0.getOperation());
      internalAdds.push_back(a1.getOperation());
    }
    collectParallelAddLeaves(a0.getLhs(), a1.getLhs(), segmentOps, limbsAttr,
                             partId, partSize, /*isRoot=*/false, leaves,
                             internalAdds);
    collectParallelAddLeaves(a0.getRhs(), a1.getRhs(), segmentOps, limbsAttr,
                             partId, partSize, /*isRoot=*/false, leaves,
                             internalAdds);
    return;
  }
  leaves.emplace_back(v0, v1);
}

bool allRotUsersAreSegmentMuls(RotateOp rot,
                               const llvm::DenseSet<Operation*>& segmentOps) {
  auto checkPoly = [&](Value res) {
    for (Operation* user : res.getUsers()) {
      if (!segmentOps.contains(user)) return false;
      if (!llvm::isa<MulPlainOp, MulPeriodicOp, MulScalarOp>(user)) {
        return false;
      }
    }
    return true;
  };
  return checkPoly(rot.getResult0()) && checkPoly(rot.getResult1());
}

bool tryRewriteAsRotMulAcc(AddOp root0, AddOp root1, Operation* insertBefore,
                           ArrayRef<std::pair<Value, Value>> leaves,
                           ArrayRef<Operation*> internalAdds,
                           const llvm::DenseSet<Operation*>& segmentOps,
                           DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
                           IntegerAttr partSize,
                           llvm::DenseSet<Operation*>& erasedOps) {
  struct Term {
    Value pt;
    int32_t step = 0;
    Operation* mul0 = nullptr;
    Operation* mul1 = nullptr;
    RotateOp rot = nullptr;
  };
  SmallVector<Term> terms;
  terms.reserve(leaves.size());
  Value base0, base1;
  IntegerAttr keyLevelAttr;
  bool hasKeyLevel = false;
  bool hasNonZeroStep = false;

  // First pass: find base (c0, c1) from any rotated MulPlain(Rotate(c0, c1))
  // leaf.
  for (auto [v0, v1] : leaves) {
    auto mulPair = matchMulPair(v0, v1, limbsAttr, partId, partSize,
                                /*requireSingleUse=*/true);
    if (!mulPair) return false;
    auto rot = matchNonZeroRotatePair(mulPair->first.ct, mulPair->second.ct,
                                      limbsAttr, partId, partSize);
    if (!rot) continue;
    if (!segmentOps.contains(rot.getOperation()) ||
        !allRotUsersAreSegmentMuls(rot, segmentOps)) {
      return false;
    }
    if (!base0) {
      base0 = rot.getC0();
      base1 = rot.getC1();
      keyLevelAttr = rot.getKeyLevelAttr();
      hasKeyLevel = true;
    } else if (rot.getC0() != base0 || rot.getC1() != base1 ||
               rot.getKeyLevelAttr() != keyLevelAttr) {
      return false;
    }
    hasNonZeroStep = true;
    terms.push_back({mulPair->first.pt, static_cast<int32_t>(rot.getRotStep()),
                     mulPair->first.op, mulPair->second.op, rot});
  }
  if (!hasNonZeroStep || !hasKeyLevel) return false;

  // Second pass: validate unrotated terms share exact same (base0, base1) and
  // preserve leaf term ordering.
  terms.clear();
  for (auto [v0, v1] : leaves) {
    auto mulPair = matchMulPair(v0, v1, limbsAttr, partId, partSize,
                                /*requireSingleUse=*/true);
    if (!mulPair) return false;
    if (auto rot = matchNonZeroRotatePair(mulPair->first.ct, mulPair->second.ct,
                                          limbsAttr, partId, partSize)) {
      terms.push_back({mulPair->first.pt,
                       static_cast<int32_t>(rot.getRotStep()),
                       mulPair->first.op, mulPair->second.op, rot});
    } else if (mulPair->first.ct == base0 && mulPair->second.ct == base1) {
      terms.push_back({mulPair->first.pt, 0, mulPair->first.op,
                       mulPair->second.op, nullptr});
    } else {
      return false;
    }
  }

  if (!dominatesSameBlockOp(base0, insertBefore) ||
      !dominatesSameBlockOp(base1, insertBefore)) {
    return false;
  }
  SmallVector<Value> pts;
  SmallVector<int32_t> steps;
  pts.reserve(terms.size());
  steps.reserve(terms.size());
  for (const Term& t : terms) {
    if (!dominatesSameBlockOp(t.pt, insertBefore)) return false;
    pts.push_back(t.pt);
    steps.push_back(t.step);
  }

  OpBuilder builder(insertBefore);
  auto outTy = llvm::cast<RankedTensorType>(root0.getOut().getType());
  Location loc = root0.getLoc();
  Value out0 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  Value out1 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  auto fused = RotMulAccOp::create(
      builder, loc, TypeRange{outTy, outTy}, base0, base1, pts, out0, out1,
      builder.getDenseI32ArrayAttr(steps), builder.getI32IntegerAttr(0),
      limbsAttr, partId, partSize, keyLevelAttr);

  root0.getResult()[0].replaceAllUsesWith(fused.getResult0());
  root1.getResult()[0].replaceAllUsesWith(fused.getResult1());
  eraseDeadOpWithEmptyInits(root0.getOperation(), erasedOps);
  eraseDeadOpWithEmptyInits(root1.getOperation(), erasedOps);
  for (Operation* addOp : llvm::reverse(internalAdds)) {
    eraseDeadOpWithEmptyInits(addOp, erasedOps);
  }
  for (Term& t : terms) {
    eraseDeadOpWithEmptyInits(t.mul0, erasedOps);
    eraseDeadOpWithEmptyInits(t.mul1, erasedOps);
    if (t.rot) eraseDeadOpWithEmptyInits(t.rot.getOperation(), erasedOps);
  }
  return true;
}

bool tryRewriteAsMulRotAcc(AddOp root0, AddOp root1, Operation* insertBefore,
                           ArrayRef<std::pair<Value, Value>> leaves,
                           ArrayRef<Operation*> internalAdds,
                           const llvm::DenseSet<Operation*>& segmentOps,
                           DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
                           IntegerAttr partSize,
                           llvm::DenseSet<Operation*>& erasedOps) {
  struct Term {
    Value pt;
    int32_t step = 0;
    Operation* mul0 = nullptr;
    Operation* mul1 = nullptr;
    RotateOp rot = nullptr;
  };
  SmallVector<Term> terms;
  terms.reserve(leaves.size());
  Value base0, base1;
  IntegerAttr keyLevelAttr;
  bool hasKeyLevel = false;
  bool hasNonZeroStep = false;

  for (auto [v0, v1] : leaves) {
    if (auto rot =
            matchNonZeroRotatePair(v0, v1, limbsAttr, partId, partSize)) {
      if (!segmentOps.contains(rot.getOperation()) || !v0.hasOneUse() ||
          !v1.hasOneUse()) {
        return false;
      }
      auto mulPair = matchMulPair(rot.getC0(), rot.getC1(), limbsAttr, partId,
                                  partSize, /*requireSingleUse=*/true);
      if (!mulPair) return false;
      if (!base0) {
        base0 = mulPair->first.ct;
        base1 = mulPair->second.ct;
        keyLevelAttr = rot.getKeyLevelAttr();
        hasKeyLevel = true;
      } else if (mulPair->first.ct != base0 || mulPair->second.ct != base1 ||
                 rot.getKeyLevelAttr() != keyLevelAttr) {
        return false;
      }
      hasNonZeroStep = true;
      terms.push_back({mulPair->first.pt,
                       static_cast<int32_t>(rot.getRotStep()),
                       mulPair->first.op, mulPair->second.op, rot});
    } else {
      auto mulPair = matchMulPair(v0, v1, limbsAttr, partId, partSize,
                                  /*requireSingleUse=*/true);
      if (!mulPair) return false;
      if (!base0) {
        base0 = mulPair->first.ct;
        base1 = mulPair->second.ct;
      } else if (mulPair->first.ct != base0 || mulPair->second.ct != base1) {
        return false;
      }
      terms.push_back({mulPair->first.pt, 0, mulPair->first.op,
                       mulPair->second.op, nullptr});
    }
  }
  if (!hasNonZeroStep || !hasKeyLevel) return false;

  if (!dominatesSameBlockOp(base0, insertBefore) ||
      !dominatesSameBlockOp(base1, insertBefore)) {
    return false;
  }
  SmallVector<Value> pts;
  SmallVector<int32_t> steps;
  pts.reserve(terms.size());
  steps.reserve(terms.size());
  for (const Term& t : terms) {
    if (!dominatesSameBlockOp(t.pt, insertBefore)) return false;
    pts.push_back(t.pt);
    steps.push_back(t.step);
  }

  OpBuilder builder(insertBefore);
  auto outTy = llvm::cast<RankedTensorType>(root0.getOut().getType());
  Location loc = root0.getLoc();
  Value out0 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  Value out1 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  auto fused = MulRotAccOp::create(
      builder, loc, TypeRange{outTy, outTy}, base0, base1, pts, out0, out1,
      builder.getDenseI32ArrayAttr(steps), builder.getI32IntegerAttr(0),
      limbsAttr, partId, partSize, keyLevelAttr);

  root0.getResult()[0].replaceAllUsesWith(fused.getResult0());
  root1.getResult()[0].replaceAllUsesWith(fused.getResult1());
  eraseDeadOpWithEmptyInits(root0.getOperation(), erasedOps);
  eraseDeadOpWithEmptyInits(root1.getOperation(), erasedOps);
  for (Operation* addOp : llvm::reverse(internalAdds)) {
    eraseDeadOpWithEmptyInits(addOp, erasedOps);
  }
  for (Term& t : terms) {
    if (t.rot) eraseDeadOpWithEmptyInits(t.rot.getOperation(), erasedOps);
    eraseDeadOpWithEmptyInits(t.mul0, erasedOps);
    eraseDeadOpWithEmptyInits(t.mul1, erasedOps);
  }
  return true;
}

bool tryRewriteAsRotAcc(AddOp root0, AddOp root1, Operation* insertBefore,
                        ArrayRef<std::pair<Value, Value>> leaves,
                        ArrayRef<Operation*> internalAdds,
                        const llvm::DenseSet<Operation*>& segmentOps,
                        DenseI32ArrayAttr limbsAttr, IntegerAttr partId,
                        IntegerAttr partSize,
                        llvm::DenseSet<Operation*>& erasedOps) {
  SmallVector<Value> c0s;
  SmallVector<Value> c1s;
  SmallVector<int32_t> steps;
  SmallVector<RotateOp> rotsToErase;
  c0s.reserve(leaves.size());
  c1s.reserve(leaves.size());
  steps.reserve(leaves.size());

  IntegerAttr keyLevelAttr;
  bool hasKeyLevel = false;
  bool hasNonZeroStep = false;

  for (auto [v0, v1] : leaves) {
    if (auto rot =
            matchNonZeroRotatePair(v0, v1, limbsAttr, partId, partSize)) {
      if (!segmentOps.contains(rot.getOperation()) || !v0.hasOneUse() ||
          !v1.hasOneUse()) {
        return false;
      }
      if (!hasKeyLevel) {
        keyLevelAttr = rot.getKeyLevelAttr();
        hasKeyLevel = true;
      } else if (rot.getKeyLevelAttr() != keyLevelAttr) {
        return false;
      }
      hasNonZeroStep = true;
      c0s.push_back(rot.getC0());
      c1s.push_back(rot.getC1());
      steps.push_back(rot.getRotStep());
      rotsToErase.push_back(rot);
    } else {
      c0s.push_back(v0);
      c1s.push_back(v1);
      steps.push_back(0);
    }
  }
  if (!hasNonZeroStep || !hasKeyLevel) return false;

  for (size_t i = 0; i < c0s.size(); ++i) {
    if (!dominatesSameBlockOp(c0s[i], insertBefore) ||
        !dominatesSameBlockOp(c1s[i], insertBefore)) {
      return false;
    }
  }

  OpBuilder builder(insertBefore);
  auto outTy = llvm::cast<RankedTensorType>(root0.getOut().getType());
  Location loc = root0.getLoc();
  Value out0 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  Value out1 = tensor::EmptyOp::create(builder, loc, outTy.getShape(),
                                       outTy.getElementType());
  auto fused = RotAccOp::create(builder, loc, TypeRange{outTy, outTy}, c0s, c1s,
                                out0, out1, builder.getDenseI32ArrayAttr(steps),
                                builder.getI32IntegerAttr(0), limbsAttr, partId,
                                partSize, keyLevelAttr);

  root0.getResult()[0].replaceAllUsesWith(fused.getResult0());
  root1.getResult()[0].replaceAllUsesWith(fused.getResult1());
  eraseDeadOpWithEmptyInits(root0.getOperation(), erasedOps);
  eraseDeadOpWithEmptyInits(root1.getOperation(), erasedOps);
  for (Operation* addOp : llvm::reverse(internalAdds)) {
    eraseDeadOpWithEmptyInits(addOp, erasedOps);
  }
  for (RotateOp rot : rotsToErase) {
    eraseDeadOpWithEmptyInits(rot.getOperation(), erasedOps);
  }
  return true;
}

void collectPartnerAddCandidates(Value v1,
                                 const llvm::DenseSet<Operation*>& segmentOps,
                                 SmallVectorImpl<AddOp>& cands,
                                 llvm::DenseSet<Operation*>& visited) {
  for (Operation* user : v1.getUsers()) {
    if (!segmentOps.contains(user) || !visited.insert(user).second) continue;
    if (auto add = llvm::dyn_cast<AddOp>(user)) {
      cands.push_back(add);
      collectPartnerAddCandidates(add.getResult()[0], segmentOps, cands,
                                  visited);
    } else if (llvm::isa<MulPlainOp, MulPeriodicOp, MulScalarOp, RotateOp>(
                   user)) {
      for (Value res : user->getResults()) {
        collectPartnerAddCandidates(res, segmentOps, cands, visited);
      }
    }
  }
}

RotateOp findAnyRotatedLeaf0(Value v0,
                             const llvm::DenseSet<Operation*>& segmentOps,
                             llvm::DenseSet<Operation*>& visited) {
  Operation* defOp = v0.getDefiningOp();
  if (!defOp || !visited.insert(defOp).second) return nullptr;
  if (auto rot = llvm::dyn_cast<RotateOp>(defOp)) {
    if (rot.getRotStep() != 0 && v0 == rot.getResult0()) return rot;
    return nullptr;
  }
  if (auto add = llvm::dyn_cast<AddOp>(defOp)) {
    if (!segmentOps.contains(add.getOperation())) return nullptr;
    if (auto r = findAnyRotatedLeaf0(add.getLhs(), segmentOps, visited))
      return r;
    return findAnyRotatedLeaf0(add.getRhs(), segmentOps, visited);
  }
  if (auto mp = llvm::dyn_cast<MulPlainOp>(defOp)) {
    return findAnyRotatedLeaf0(mp.getCt(), segmentOps, visited);
  }
  if (auto mper = llvm::dyn_cast<MulPeriodicOp>(defOp)) {
    return findAnyRotatedLeaf0(mper.getCt(), segmentOps, visited);
  }
  if (auto ms = llvm::dyn_cast<MulScalarOp>(defOp)) {
    return findAnyRotatedLeaf0(ms.getSrc(), segmentOps, visited);
  }
  return nullptr;
}

bool matchLinearAccumulationsInSegment(ArrayRef<Operation*> ops) {
  if (ops.size() < 2) return false;
  llvm::DenseSet<Operation*> segmentOps(ops.begin(), ops.end());
  llvm::DenseSet<Operation*> erasedOps;
  bool changed = false;

  SmallVector<AddOp> addOps;
  for (Operation* op : ops) {
    if (auto add = llvm::dyn_cast<AddOp>(op)) {
      addOps.push_back(add);
    }
  }

  for (AddOp root0 : llvm::reverse(addOps)) {
    if (erasedOps.contains(root0.getOperation())) continue;

    llvm::DenseSet<Operation*> leafVisited;
    RotateOp anchorRot =
        findAnyRotatedLeaf0(root0.getResult()[0], segmentOps, leafVisited);
    if (!anchorRot || !segmentOps.contains(anchorRot.getOperation())) continue;

    SmallVector<AddOp> candRoot1s;
    llvm::DenseSet<Operation*> candVisited;
    collectPartnerAddCandidates(anchorRot.getResult1(), segmentOps, candRoot1s,
                                candVisited);

    DenseI32ArrayAttr limbsAttr = root0.getLimbIndicesAttr();
    IntegerAttr partId = root0.getPartitionIdAttr();
    IntegerAttr partSize = root0.getPartitionSizeAttr();

    for (AddOp root1 : candRoot1s) {
      if (root1 == root0 || erasedOps.contains(root1.getOperation())) continue;
      if (root0.getOut().getType() != root1.getOut().getType() ||
          !sameCipherAttrs(
              root1.getLimbIndicesAttr(), root1.getPartitionIdAttr(),
              root1.getPartitionSizeAttr(), limbsAttr, partId, partSize)) {
        continue;
      }

      Operation* insertBefore = root0->isBeforeInBlock(root1)
                                    ? root0.getOperation()
                                    : root1.getOperation();
      SmallVector<std::pair<Value, Value>> leaves;
      SmallVector<Operation*> internalAdds;
      collectParallelAddLeaves(root0.getResult()[0], root1.getResult()[0],
                               segmentOps, limbsAttr, partId, partSize,
                               /*isRoot=*/true, leaves, internalAdds);
      if (leaves.size() < 2) continue;

      if (tryRewriteAsRotMulAcc(root0, root1, insertBefore, leaves,
                                internalAdds, segmentOps, limbsAttr, partId,
                                partSize, erasedOps) ||
          tryRewriteAsMulRotAcc(root0, root1, insertBefore, leaves,
                                internalAdds, segmentOps, limbsAttr, partId,
                                partSize, erasedOps) ||
          tryRewriteAsRotAcc(root0, root1, insertBefore, leaves, internalAdds,
                             segmentOps, limbsAttr, partId, partSize,
                             erasedOps)) {
        changed = true;
        break;
      }
    }
  }
  return changed;
}

void matchLinearAccumulationsInBlock(Block& block, bool& changed) {
  SmallVector<Operation*> segmentOps;
  auto flush = [&]() {
    if (!segmentOps.empty()) {
      if (matchLinearAccumulationsInSegment(segmentOps)) {
        changed = true;
      }
      segmentOps.clear();
    }
  };
  for (Operation& op : block) {
    if (isSegmentBarrier(&op)) {
      flush();
    } else {
      segmentOps.push_back(&op);
    }
  }
  flush();
}

using RotationGroupKey = std::tuple<const void*, const void*, const void*,
                                    const void*, const void*, const void*>;

RotationGroupKey makeRotationGroupKey(RotateOp rot) {
  return {rot.getC0().getAsOpaquePointer(),
          rot.getC1().getAsOpaquePointer(),
          rot.getLimbIndicesAttr().getAsOpaquePointer(),
          rot.getKeyLevelAttr().getAsOpaquePointer(),
          rot.getPartitionIdAttr().getAsOpaquePointer(),
          rot.getPartitionSizeAttr().getAsOpaquePointer()};
}

/// Hoists `>= 2` non-zero rotations sharing the same `(c0, c1)` ciphertext
/// inside a barrier-free block segment into a single
/// `cerium_gpu.hoisted_rotate` (matching Cerium's `HoistInpBroadcast`
/// optimization).
void hoistRotationsInBlock(Block& block, bool& changed) {
  auto flushSegment = [&](SmallVectorImpl<RotateOp>& segmentRots) {
    if (segmentRots.size() < 2) {
      segmentRots.clear();
      return;
    }

    SmallVector<RotationGroupKey> orderedKeys;
    llvm::DenseMap<RotationGroupKey, SmallVector<RotateOp>> groups;
    for (RotateOp rot : segmentRots) {
      if (rot.getRotStep() == 0 || rot.getRescaleLevels() != 0) continue;
      RotationGroupKey key = makeRotationGroupKey(rot);
      auto it = groups.find(key);
      if (it == groups.end()) {
        orderedKeys.push_back(key);
      }
      groups[key].push_back(rot);
    }

    for (const RotationGroupKey& key : orderedKeys) {
      SmallVector<RotateOp>& ops = groups[key];
      llvm::DenseMap<int32_t, unsigned> stepToIdx;
      SmallVector<int32_t> uniqueSteps;
      for (RotateOp rot : ops) {
        int32_t step = rot.getRotStep();
        if (!stepToIdx.contains(step)) {
          stepToIdx[step] = static_cast<unsigned>(uniqueSteps.size());
          uniqueSteps.push_back(step);
        }
      }

      RotateOp first = ops.front();
      if (uniqueSteps.size() >= 2) {
        OpBuilder builder(first);
        Type polyTy = first.getResult0().getType();
        SmallVector<Type> resultTypes(uniqueSteps.size() * 2, polyTy);
        auto hoisted = HoistedRotateOp::create(
            builder, first.getLoc(), resultTypes, first.getC0(), first.getC1(),
            builder.getDenseI32ArrayAttr(uniqueSteps),
            first.getLimbIndicesAttr(), first.getKeyLevelAttr(),
            first.getPartitionIdAttr(), first.getPartitionSizeAttr());
        for (RotateOp rot : ops) {
          unsigned idx = stepToIdx[rot.getRotStep()];
          rot.getResult0().replaceAllUsesWith(hoisted.getResult(2 * idx));
          rot.getResult1().replaceAllUsesWith(hoisted.getResult(2 * idx + 1));
          rot.erase();
        }
        changed = true;
      } else if (ops.size() >= 2) {
        for (size_t i = 1; i < ops.size(); ++i) {
          ops[i].getResult0().replaceAllUsesWith(first.getResult0());
          ops[i].getResult1().replaceAllUsesWith(first.getResult1());
          ops[i].erase();
        }
        changed = true;
      }
    }

    segmentRots.clear();
  };

  SmallVector<RotateOp> segmentRots;
  for (Operation& op : llvm::make_early_inc_range(block)) {
    if (isSegmentBarrier(&op)) {
      flushSegment(segmentRots);
      continue;
    }
    if (auto rot = llvm::dyn_cast<RotateOp>(&op)) {
      segmentRots.push_back(rot);
    }
  }
  flushSegment(segmentRots);
}

Value otherAddOperand(AddOp add, Value v) {
  if (add.getLhs() == v) return add.getRhs();
  if (add.getRhs() == v) return add.getLhs();
  return Value{};
}

/// Fuses `add(x, conjugate(x))` / `add(x, rotate(x, step=0))` into
/// `cerium_gpu.conjugate {accumulate_input = true}` so `x` is folded
/// pre-ModDown via `cerium_gpu.pmu`.
template <typename ConjOpTy>
struct FuseConjugateAddPattern : public OpRewritePattern<ConjOpTy> {
  using OpRewritePattern<ConjOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConjOpTy op,
                                PatternRewriter& rewriter) const override {
    if constexpr (std::is_same_v<ConjOpTy, RotateOp>) {
      if (op.getRotStep() != 0) return failure();
    } else {
      if (op.getAccumulateInput()) return failure();
    }
    if (op.getRescaleLevels() != 0) return failure();

    Value r0 = op.getResult0();
    Value r1 = op.getResult1();
    if (!r0.hasOneUse() || !r1.hasOneUse()) return failure();

    auto add0 = llvm::dyn_cast<AddOp>(*r0.getUsers().begin());
    auto add1 = llvm::dyn_cast<AddOp>(*r1.getUsers().begin());
    if (!add0 || !add1 || add0 == add1) return failure();
    if (add0->getBlock() != op->getBlock() ||
        add1->getBlock() != op->getBlock()) {
      return failure();
    }
    if (!sameCipherAttrs(add0.getLimbIndicesAttr(), add0.getPartitionIdAttr(),
                         add0.getPartitionSizeAttr(), op.getLimbIndicesAttr(),
                         op.getPartitionIdAttr(), op.getPartitionSizeAttr()) ||
        !sameCipherAttrs(add1.getLimbIndicesAttr(), add1.getPartitionIdAttr(),
                         add1.getPartitionSizeAttr(), op.getLimbIndicesAttr(),
                         op.getPartitionIdAttr(), op.getPartitionSizeAttr())) {
      return failure();
    }
    if (otherAddOperand(add0, r0) != op.getC0() ||
        otherAddOperand(add1, r1) != op.getC1()) {
      return failure();
    }

    Operation* insertBefore =
        add0->isBeforeInBlock(add1) ? add0.getOperation() : add1.getOperation();
    if (!dominatesSameBlockOp(op.getC0(), insertBefore) ||
        !dominatesSameBlockOp(op.getC1(), insertBefore)) {
      return failure();
    }

    rewriter.setInsertionPoint(insertBefore);
    auto outTy = llvm::cast<RankedTensorType>(add0.getOut().getType());
    Location loc = op.getLoc();
    Value out0 = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                         outTy.getElementType());
    Value out1 = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                         outTy.getElementType());
    auto fused =
        ConjugateOp::create(rewriter, loc, op.getC0(), op.getC1(), out0, out1,
                            op.getLimbIndicesAttr(), op.getPartitionIdAttr(),
                            op.getPartitionSizeAttr(), op.getKeyLevelAttr(),
                            /*rescale_levels=*/0, /*accumulate_input=*/true);

    rewriter.replaceAllUsesWith(add0.getResult()[0], fused.getResult0());
    rewriter.replaceAllUsesWith(add1.getResult()[0], fused.getResult1());
    rewriter.eraseOp(add0);
    rewriter.eraseOp(add1);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename MacroOpTy>
RankedTensorType getMacroSrcType(MacroOpTy op) {
  if constexpr (std::is_same_v<MacroOpTy, RelinearizeOp>) {
    return llvm::dyn_cast<RankedTensorType>(op.getD0().getType());
  } else if constexpr (std::is_same_v<MacroOpTy, RotAccOp>) {
    if (op.getC0s().empty()) return RankedTensorType{};
    return llvm::dyn_cast<RankedTensorType>(op.getC0s().front().getType());
  } else {
    return llvm::dyn_cast<RankedTensorType>(op.getC0().getType());
  }
}

template <typename MacroOpTy>
MacroOpTy recreateWithRescaleLevels(MacroOpTy op, PatternRewriter& rewriter,
                                    Value out0, Value out1,
                                    int32_t newRescaleLevels) {
  Location loc = op.getLoc();
  if constexpr (std::is_same_v<MacroOpTy, RelinearizeOp>) {
    return RelinearizeOp::create(
        rewriter, loc, op.getD0(), op.getD1(), op.getD2(), out0, out1,
        op.getLimbIndicesAttr(), op.getPartitionIdAttr(),
        op.getPartitionSizeAttr(), newRescaleLevels, op.getKeyLevelAttr());
  } else if constexpr (std::is_same_v<MacroOpTy, RotateOp>) {
    return RotateOp::create(rewriter, loc, op.getC0(), op.getC1(), out0, out1,
                            op.getRotStep(), op.getLimbIndicesAttr(),
                            op.getPartitionIdAttr(), op.getPartitionSizeAttr(),
                            op.getKeyLevelAttr(), newRescaleLevels);
  } else if constexpr (std::is_same_v<MacroOpTy, ConjugateOp>) {
    return ConjugateOp::create(rewriter, loc, op.getC0(), op.getC1(), out0,
                               out1, op.getLimbIndicesAttr(),
                               op.getPartitionIdAttr(),
                               op.getPartitionSizeAttr(), op.getKeyLevelAttr(),
                               newRescaleLevels, op.getAccumulateInput());
  } else if constexpr (std::is_same_v<MacroOpTy, RotMulAccOp>) {
    return RotMulAccOp::create(
        rewriter, loc, TypeRange{out0.getType(), out1.getType()}, op.getC0(),
        op.getC1(), op.getPts(), out0, out1, op.getRotStepsAttr(),
        rewriter.getI32IntegerAttr(newRescaleLevels), op.getLimbIndicesAttr(),
        op.getPartitionIdAttr(), op.getPartitionSizeAttr(),
        op.getKeyLevelAttr());
  } else if constexpr (std::is_same_v<MacroOpTy, MulRotAccOp>) {
    return MulRotAccOp::create(
        rewriter, loc, TypeRange{out0.getType(), out1.getType()}, op.getC0(),
        op.getC1(), op.getPts(), out0, out1, op.getRotStepsAttr(),
        rewriter.getI32IntegerAttr(newRescaleLevels), op.getLimbIndicesAttr(),
        op.getPartitionIdAttr(), op.getPartitionSizeAttr(),
        op.getKeyLevelAttr());
  } else {
    return RotAccOp::create(
        rewriter, loc, TypeRange{out0.getType(), out1.getType()}, op.getC0s(),
        op.getC1s(), out0, out1, op.getRotStepsAttr(),
        rewriter.getI32IntegerAttr(newRescaleLevels), op.getLimbIndicesAttr(),
        op.getPartitionIdAttr(), op.getPartitionSizeAttr(),
        op.getKeyLevelAttr());
  }
}

/// Fuses any keyswitching macro op followed by matching single-use
/// `cerium_gpu.rescale` (`+1`) or `cerium_gpu.double_rescale` (`+2`) on both
/// output polynomials directly into `rescale_levels`.
template <typename MacroOpTy>
struct FuseMacroRescalePattern : public OpRewritePattern<MacroOpTy> {
  using OpRewritePattern<MacroOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(MacroOpTy op,
                                PatternRewriter& rewriter) const override {
    // Only fold a single RescaleOp into a non-rescaled macro op; never fold
    // two consecutive RescaleOps into `rescale_levels = 2`.
    if (op.getRescaleLevels() != 0) {
      return failure();
    }
    Value r0 = op.getResult0();
    Value r1 = op.getResult1();
    if (!r0.hasOneUse() || !r1.hasOneUse()) {
      return failure();
    }

    Operation* u0 = *r0.getUsers().begin();
    Operation* u1 = *r1.getUsers().begin();
    if (u0->getBlock() != op->getBlock() || u1->getBlock() != op->getBlock()) {
      return failure();
    }

    int32_t addLevels = 0;
    IntegerAttr u0PartId, u0PartSize, u1PartId, u1PartSize;
    std::optional<ArrayRef<int32_t>> u0Limbs, u1Limbs;
    Value dst0, dst1;
    if (auto rs0 = llvm::dyn_cast<RescaleOp>(u0)) {
      auto rs1 = llvm::dyn_cast<RescaleOp>(u1);
      if (!rs1) return failure();
      addLevels = 1;
      u0PartId = rs0.getPartitionIdAttr();
      u0PartSize = rs0.getPartitionSizeAttr();
      u1PartId = rs1.getPartitionIdAttr();
      u1PartSize = rs1.getPartitionSizeAttr();
      u0Limbs = rs0.getLimbIndices();
      u1Limbs = rs1.getLimbIndices();
      dst0 = rs0.getResult();
      dst1 = rs1.getResult();
    } else {
      // Do not fold DoubleRescaleOp (+2) into ModDown+Rescale: DoubleRescaleOp
      // uses exact centered 2-limb CRT (`Rsv`), whereas uncentered BConv in
      // ModDown+Rescale(r=2) introduces a ~k/2 positive bias (huge imaginary
      // error in slot 0 after `x + conj(x)` or before repeated squaring).
      return failure();
    }

    if (dst0.getType() != dst1.getType()) {
      return failure();
    }
    if (u0PartId != op.getPartitionIdAttr() ||
        u1PartId != op.getPartitionIdAttr() ||
        u0PartSize != op.getPartitionSizeAttr() ||
        u1PartSize != op.getPartitionSizeAttr()) {
      return failure();
    }

    auto srcTy = getMacroSrcType(op);
    auto outTy = llvm::dyn_cast<RankedTensorType>(dst0.getType());
    if (!srcTy || !outTy) return failure();
    int64_t outLimbs = outTy.getDimSize(0);
    if (ShapedType::isDynamic(outLimbs)) return failure();

    SmallVector<int32_t> expectedLimbs;
    if (auto macroLimbs = op.getLimbIndices()) {
      if (static_cast<int64_t>(macroLimbs->size()) < outLimbs) {
        return failure();
      }
      expectedLimbs.assign(macroLimbs->begin(), macroLimbs->begin() + outLimbs);
    } else {
      expectedLimbs.reserve(outLimbs);
      for (int32_t i = 0; i < outLimbs; ++i) {
        expectedLimbs.push_back(i);
      }
    }
    auto matchesExpectedLimbs = [&](std::optional<ArrayRef<int32_t>> limbs) {
      if (limbs) {
        return *limbs == ArrayRef<int32_t>(expectedLimbs);
      }
      for (int32_t i = 0; i < outLimbs; ++i) {
        if (expectedLimbs[i] != i) return false;
      }
      return true;
    };
    if (!matchesExpectedLimbs(u0Limbs) || !matchesExpectedLimbs(u1Limbs)) {
      return failure();
    }

    int32_t newRescaleLevels = op.getRescaleLevels() + addLevels;
    Location loc = op.getLoc();
    Value out0 = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                         outTy.getElementType());
    Value out1 = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                         outTy.getElementType());
    auto fused =
        recreateWithRescaleLevels(op, rewriter, out0, out1, newRescaleLevels);

    rewriter.replaceAllUsesWith(dst0, fused.getResult0());
    rewriter.replaceAllUsesWith(dst1, fused.getResult1());
    rewriter.eraseOp(u0);
    rewriter.eraseOp(u1);
    rewriter.eraseOp(op);
    return success();
  }
};

struct FuseHighLevel : public impl::FuseHighLevelBase<FuseHighLevel> {
  using impl::FuseHighLevelBase<FuseHighLevel>::FuseHighLevelBase;

  void runOnOperation() override {
    Operation* root = getOperation();

    // 1. Match ModDown-merging linear combinations BEFORE HoistedRotate so
    //    conv / select_one / downsample / avgpool / FC linear combinations
    //    collapse into a single ModDown instead of hoisting rotations.
    bool changed = true;
    while (changed) {
      changed = false;
      root->walk([&](Block* block) {
        matchLinearAccumulationsInBlock(*block, changed);
      });
    }

    // 2. Hoist remaining multi-use non-zero rotations sharing the same
    //    ciphertext into `hoisted_rotate`.
    root->walk([&](Block* block) {
      bool hoistChanged = false;
      hoistRotationsInBlock(*block, hoistChanged);
    });

    // 3. Fuse `x + conj(x)` / `x + rot(x, s)` into `conjugate`/`rotate` and
    //    fuse single-use trailing `cerium_gpu.rescale` (`+1`) into all
    //    keyswitching macro ops.
    MLIRContext* ctx = &getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<
        FuseConjugateAddPattern<ConjugateOp>, FuseConjugateAddPattern<RotateOp>,
        FuseMacroRescalePattern<RelinearizeOp>,
        FuseMacroRescalePattern<RotateOp>, FuseMacroRescalePattern<ConjugateOp>,
        FuseMacroRescalePattern<RotMulAccOp>,
        FuseMacroRescalePattern<MulRotAccOp>,
        FuseMacroRescalePattern<RotAccOp>>(ctx);
    if (failed(applyPatternsGreedily(root, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
