#include "lib/Dialect/CeriumGPU/Transforms/VerticalFuse.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Transforms/FusionUtils.h"
#include "llvm/include/llvm/ADT/DenseMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"            // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_VERTICALFUSE
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

bool isHoistableEmptyInit(Value v, Block* block) {
  auto emptyOp = v.getDefiningOp<tensor::EmptyOp>();
  return emptyOp && emptyOp.getOperands().empty() &&
         emptyOp->getBlock() == block;
}

Operation* findAncestorInBlock(Operation* op, Block* block) {
  return op->getBlock() == block ? op : block->findAncestorOpInBlock(*op);
}

/// Finds a valid in-block insertion point (`Operation*` to insert before) for
/// merging `producer` and `consumer`, or returns nullptr if SSA dominance
/// prevents merging.
Operation* findValidMergedInsertPoint(
    Operation* producer, Operation* consumer,
    ArrayRef<unsigned> keepProdOutputs, Block* block,
    const DenseMap<Operation*, int64_t>& posMap) {
  int64_t maxDef = -1;
  auto updateMaxDef = [&](Value v) {
    if (v.getDefiningOp() == producer) {
      return;
    }
    if (Operation* defOp = v.getDefiningOp()) {
      if (Operation* anc = findAncestorInBlock(defOp, block)) {
        maxDef = std::max(maxDef, posMap.lookup(anc));
      }
    }
  };
  auto updateMaxDefOuts = [&](Operation* op) {
    SmallVector<Value> outs;
    collectDpsInits(op, outs);
    for (Value out : outs) {
      if (isHoistableEmptyInit(out, block)) {
        continue;
      }
      updateMaxDef(out);
    }
  };

  SmallVector<Value> pInputs;
  collectDpsInputs(producer, pInputs);
  for (Value v : pInputs) {
    updateMaxDef(v);
  }
  if (!keepProdOutputs.empty()) {
    updateMaxDefOuts(producer);
  }

  SmallVector<Value> cInputs;
  collectDpsInputs(consumer, cInputs);
  for (Value v : cInputs) {
    updateMaxDef(v);
  }
  updateMaxDefOuts(consumer);

  int64_t minUser = static_cast<int64_t>(posMap.size());
  auto updateMinUser = [&](Value res) {
    for (Operation* user : res.getUsers()) {
      if (user == consumer) {
        continue;
      }
      if (Operation* anc = findAncestorInBlock(user, block)) {
        if (auto it = posMap.find(anc); it != posMap.end()) {
          minUser = std::min(minUser, it->second);
        }
      }
    }
  };

  for (unsigned idx : keepProdOutputs) {
    updateMinUser(producer->getResult(idx));
  }
  for (Value res : consumer->getResults()) {
    updateMinUser(res);
  }

  if (maxDef >= minUser) {
    return nullptr;
  }

  int64_t cPos = posMap.lookup(consumer);
  if (maxDef < cPos && cPos <= minUser) {
    return consumer;
  }
  int64_t pPos = posMap.lookup(producer);
  if (maxDef < pPos && pPos <= minUser) {
    return producer;
  }
  return nullptr;
}

bool fuseProducerConsumerPassInBlock(Block& block, unsigned maxInstructions,
                                     unsigned maxLiveValues,
                                     unsigned maxOperands) {
  SmallVector<Operation*> ops;
  ops.reserve(block.getOperations().size());
  DenseMap<Operation*, int64_t> posMap;
  SmallVector<int64_t> callEpoch;
  callEpoch.reserve(block.getOperations().size());
  int64_t epoch = 0;
  for (Operation& op : block.without_terminator()) {
    if (llvm::isa<CallOpInterface>(&op)) {
      ++epoch;
    }
    posMap[&op] = static_cast<int64_t>(ops.size());
    callEpoch.push_back(epoch);
    ops.push_back(&op);
  }

  bool anyChanged = false;
  for (int64_t idx = 0; idx < static_cast<int64_t>(ops.size()); ++idx) {
    Operation* consumer = ops[idx];
    if (!consumer) continue;
    std::optional<KernelMetadata> consMeta = extractKernelMetadata(consumer);
    if (!consMeta) continue;

    SmallVector<Value> consOuts;
    collectDpsInits(consumer, consOuts);

    SmallVector<std::pair<Value, int32_t>> consInputsWithPeriods;
    collectDpsInputsWithPeriods(consumer, consInputsWithPeriods);

    int64_t consPos = idx;
    for (const auto& [inVal, inPeriod] : consInputsWithPeriods) {
      (void)inPeriod;
      Operation* producer = inVal.getDefiningOp();
      if (!producer || producer == consumer || producer->getBlock() != &block) {
        continue;
      }
      int64_t prodPos = posMap.lookup(producer);
      if (callEpoch[prodPos] != callEpoch[consPos]) {
        continue;
      }
      // Periodic plaintext inputs (period > 0) must remain external inputs,
      // not inlined scalar intermediates from a producer op.
      bool consumesAsPeriodic = llvm::any_of(
          consInputsWithPeriods, [&](const std::pair<Value, int32_t>& kv) {
            return kv.first.getDefiningOp() == producer && kv.second > 0;
          });
      if (consumesAsPeriodic) {
        continue;
      }
      // Cerium ROT_WRITE rule: never fuse consumers past a tail-rotated output.
      // Check ALL consumer inputs from `producer` because another operand of
      // `consumer` may read a different (tail-rotated) result of `producer`.
      if (llvm::isa<RotateLimbsOp>(producer)) {
        continue;
      }
      if (auto prodFk = llvm::dyn_cast<FusedKernelOp>(producer)) {
        bool consumesAnyTailRot = llvm::any_of(
            consInputsWithPeriods, [&](const std::pair<Value, int32_t>& kv) {
              if (kv.first.getDefiningOp() != producer) return false;
              unsigned outIdx =
                  llvm::cast<OpResult>(kv.first).getResultNumber();
              return prodFk.getTailRotStepForOutput(outIdx).has_value();
            });
        if (consumesAnyTailRot) {
          continue;
        }
      }

      std::optional<KernelMetadata> prodMeta = extractKernelMetadata(producer);
      if (!prodMeta || !consMeta->isCompatibleWith(*prodMeta)) {
        continue;
      }

      // Ensure producer's result is not passed as consumer's DPS init.
      if (llvm::any_of(consOuts, [&](Value out) {
            return out.getDefiningOp() == producer;
          })) {
        continue;
      }

      if (static_cast<uint64_t>(computeWeightedCost(producer)) +
              computeWeightedCost(consumer) >
          maxInstructions) {
        continue;
      }

      SmallVector<unsigned> keepProdOutputs;
      for (auto [outIdx, res] : llvm::enumerate(producer->getResults())) {
        bool hasExternalUse = llvm::any_of(
            res.getUsers(), [&](Operation* u) { return u != consumer; });
        if (hasExternalUse) {
          keepProdOutputs.push_back(outIdx);
        }
      }

      if (countMergedOperands(producer, consumer, keepProdOutputs) >
          maxOperands) {
        continue;
      }

      Operation* insertBefore = findValidMergedInsertPoint(
          producer, consumer, keepProdOutputs, &block, posMap);
      if (!insertBefore) {
        continue;
      }

      ImplicitLocOpBuilder b(consumer->getLoc(), insertBefore);
      FusedKernelBuilder builder;

      builder.preRegisterInputs(consumer, producer);
      builder.preRegisterInputs(producer);

      DenseMap<Value, Value> prodScalarMap;
      if (auto prodFk = llvm::dyn_cast<FusedKernelOp>(producer)) {
        SmallVector<Value> prodScalars;
        builder.appendFusedKernel(prodFk, b, keepProdOutputs,
                                  /*inlineMap=*/nullptr, &prodScalars);
        for (auto [outIdx, res] : llvm::enumerate(prodFk.getResults())) {
          prodScalarMap[res] = prodScalars[outIdx];
        }
      } else {
        Value s = builder.addElementaryOp(producer, b, /*inlineMap=*/nullptr,
                                          !keepProdOutputs.empty());
        prodScalarMap[producer->getResult(0)] = s;
      }

      if (auto consFk = llvm::dyn_cast<FusedKernelOp>(consumer)) {
        SmallVector<unsigned> allConsIdx;
        allConsIdx.reserve(consFk.getNumResults());
        for (unsigned i = 0; i < consFk.getNumResults(); ++i) {
          allConsIdx.push_back(i);
        }
        builder.appendFusedKernel(consFk, b, allConsIdx, &prodScalarMap);
      } else {
        builder.addElementaryOp(consumer, b, &prodScalarMap,
                                /*appendOutput=*/true);
      }

      if (computePeakLiveValues(*builder.getBody(), builder.getYieldValues()) >
          maxLiveValues) {
        continue;
      }

      FusedKernelOp merged = builder.build(b, consumer->getLoc(), *consMeta);

      unsigned resIdx = 0;
      for (unsigned pOutIdx : keepProdOutputs) {
        producer->getResult(pOutIdx).replaceAllUsesWith(
            merged.getResult(resIdx++));
      }
      for (Value cRes : consumer->getResults()) {
        cRes.replaceAllUsesWith(merged.getResult(resIdx++));
      }

      int64_t newPos = (insertBefore == consumer) ? consPos : prodPos;
      posMap.erase(consumer);
      posMap.erase(producer);
      ops[consPos] = nullptr;
      ops[prodPos] = nullptr;
      ops[newPos] = merged.getOperation();
      posMap[merged.getOperation()] = newPos;

      consumer->erase();
      producer->erase();
      anyChanged = true;
      idx = newPos - 1;  // Revisit `merged` on the next loop iteration.
      break;
    }
  }
  return anyChanged;
}

struct VerticalFuse : public impl::VerticalFuseBase<VerticalFuse> {
  using impl::VerticalFuseBase<VerticalFuse>::VerticalFuseBase;

  void runOnOperation() override {
    getOperation()->walk([&](Block* block) {
      if (llvm::isa_and_nonnull<FusedKernelOp, BatchedFusedKernelOp>(
              block->getParentOp())) {
        return;
      }
      while (fuseProducerConsumerPassInBlock(*block, maxInstructions,
                                             maxLiveValues, maxOperands)) {
      }
    });
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
