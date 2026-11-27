#include "lib/Dialect/CeriumGPU/Transforms/HorizontalFuse.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Transforms/FusionUtils.h"
#include "llvm/include/llvm/ADT/BitVector.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/StringMap.h"              // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"            // from @llvm-project
#include "llvm/include/llvm/Support/ErrorHandling.h"      // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"               // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_HORIZONTALFUSE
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

/// Computes `(maxDefIdx, minUserIdx)` in `block` for `op` relative to `posMap`.
std::pair<int64_t, int64_t> getOpBoundsInBlock(
    Operation* op, Block* block, const DenseMap<Operation*, int64_t>& posMap) {
  int64_t maxDef = -1;
  SmallVector<Value> inputs;
  collectDpsInputs(op, inputs);
  for (Value v : inputs) {
    if (Operation* defOp = v.getDefiningOp()) {
      if (Operation* anc = findAncestorInBlock(defOp, block)) {
        maxDef = std::max(maxDef, posMap.lookup(anc));
      }
    }
  }
  SmallVector<Value> outs;
  collectDpsInits(op, outs);
  for (Value out : outs) {
    if (isHoistableEmptyInit(out, block)) {
      continue;
    }
    if (Operation* defOp = out.getDefiningOp()) {
      if (Operation* anc = findAncestorInBlock(defOp, block)) {
        maxDef = std::max(maxDef, posMap.lookup(anc));
      }
    }
  }

  int64_t minUser = static_cast<int64_t>(posMap.size());
  for (Operation* user : op->getUsers()) {
    if (Operation* anc = findAncestorInBlock(user, block)) {
      if (auto it = posMap.find(anc); it != posMap.end()) {
        minUser = std::min(minUser, it->second);
      }
    }
  }
  return {maxDef, minUser};
}

constexpr unsigned kMaxBatchedGridDimY = 1024;
constexpr unsigned kMaxBatchedFusedArgs = 160;

uint64_t computeTensorBytes(Type t) {
  auto rtt = llvm::dyn_cast<RankedTensorType>(t);
  if (!rtt || !rtt.hasStaticShape() || !rtt.getElementType().isIntOrFloat()) {
    return 0;
  }
  return static_cast<uint64_t>(
      (rtt.getNumElements() * rtt.getElementTypeBitWidth() + 7) / 8);
}

void sinkEmptyTensorsInBlock(Block& block) {
  DenseMap<Operation*, int64_t> opOrder;
  opOrder.reserve(block.getOperations().size());
  SmallVector<std::pair<tensor::EmptyOp, int64_t>> empties;
  int64_t idx = 0;
  for (Operation& op : block) {
    opOrder[&op] = idx;
    if (auto emptyOp = llvm::dyn_cast<tensor::EmptyOp>(&op);
        emptyOp && emptyOp.getOperands().empty()) {
      empties.emplace_back(emptyOp, idx);
    }
    ++idx;
  }
  for (auto [emptyOp, emptyIdx] : empties) {
    Operation* firstUser = nullptr;
    int64_t firstUserIdx = 0;
    for (Operation* user : emptyOp->getUsers()) {
      if (Operation* anc = findAncestorInBlock(user, &block)) {
        auto it = opOrder.find(anc);
        if (it != opOrder.end() && (!firstUser || it->second < firstUserIdx)) {
          firstUser = anc;
          firstUserIdx = it->second;
        }
      }
    }
    if (firstUser && emptyIdx < firstUserIdx &&
        emptyOp->getNextNode() != firstUser) {
      emptyOp->moveBefore(firstUser);
    }
  }
}

bool isScaffoldingOp(Operation* cur) {
  return llvm::isa<tensor::EmptyOp, tensor::ExtractSliceOp, LoadEvkOp,
                   LoadPlainOp>(cur);
}

int64_t findWindowEnd(ArrayRef<Operation*> ops, int64_t winStart,
                      unsigned blockSize) {
  const int64_t numOps = static_cast<int64_t>(ops.size());
  const unsigned computeCap = std::max(blockSize, 2u);
  const unsigned rawCap = computeCap * 4u;
  int64_t winEnd = winStart;
  unsigned computeCount = 0;
  while (winEnd < numOps && computeCount < computeCap &&
         static_cast<unsigned>(winEnd - winStart) < rawCap) {
    Operation* cur = ops[winEnd];
    if (llvm::isa<CallOpInterface>(cur) ||
        (cur->getNumRegions() > 0 &&
         !llvm::isa<FusedKernelOp, BatchedFusedKernelOp>(cur)) ||
        (!isMemoryEffectFree(cur) && !llvm::isa<tensor::EmptyOp>(cur))) {
      break;
    }
    if (!isScaffoldingOp(cur)) {
      ++computeCount;
    }
    ++winEnd;
  }
  return winEnd;
}

void computeWindowDependences(ArrayRef<Operation*> ops, Block* block,
                              const DenseMap<Operation*, int64_t>& posMap,
                              int64_t winStart, int64_t w,
                              SmallVectorImpl<llvm::BitVector>& dependsOn) {
  dependsOn.assign(w, llvm::BitVector(w));
  for (int64_t j = 0; j < w; ++j) {
    Operation* cur = ops[winStart + j];
    for (Value v : cur->getOperands()) {
      if (Operation* defOp = v.getDefiningOp()) {
        if (Operation* anc = findAncestorInBlock(defOp, block)) {
          int64_t d = posMap.lookup(anc) - winStart;
          if (d >= 0 && d < j) {
            dependsOn[j].set(d);
            dependsOn[j] |= dependsOn[d];
          }
        }
      }
    }
  }
}

void commitMergedGroup(Operation* newOp, int64_t insertPos, int64_t groupMaxDef,
                       int64_t seedGlobalIdx,
                       ArrayRef<int64_t> groupLocalIndices,
                       const llvm::BitVector& groupMask, int64_t winStart,
                       int64_t w, int64_t seedLocalIdx, Block* block,
                       ArrayRef<Operation*> ops,
                       MutableArrayRef<Operation*> slotTail,
                       DenseMap<Operation*, int64_t>& posMap,
                       llvm::BitVector& erased, llvm::BitVector& dirtyBounds,
                       MutableArrayRef<llvm::BitVector> dependsOn,
                       SmallVectorImpl<Operation*>& toErase) {
  posMap[newOp] = insertPos;
  if (groupMaxDef >= seedGlobalIdx) {
    slotTail[groupMaxDef] = newOp;
  }

  llvm::BitVector groupDeps(w);
  for (int64_t localIdx : groupLocalIndices) {
    erased.set(localIdx);
    groupDeps |= dependsOn[localIdx];
    Operation* member = ops[winStart + localIdx];
    for (Value v : member->getOperands()) {
      if (Operation* defOp = v.getDefiningOp()) {
        if (Operation* anc = findAncestorInBlock(defOp, block)) {
          int64_t d = posMap.lookup(anc) - winStart;
          if (d >= 0 && d < w) dirtyBounds.set(d);
        }
      }
    }
    for (Operation* user : member->getUsers()) {
      if (Operation* anc = findAncestorInBlock(user, block)) {
        int64_t d = posMap.lookup(anc) - winStart;
        if (d >= 0 && d < w) dirtyBounds.set(d);
      }
    }
  }
  for (int64_t k = seedLocalIdx + 1; k < w; ++k) {
    if (!erased.test(k) && dependsOn[k].anyCommon(groupMask)) {
      dependsOn[k] |= groupDeps;
    }
  }

  unsigned resOffset = 0;
  for (int64_t localIdx : groupLocalIndices) {
    Operation* member = ops[winStart + localIdx];
    for (Value oldRes : member->getResults()) {
      oldRes.replaceAllUsesWith(newOp->getResult(resOffset++));
    }
    toErase.push_back(member);
  }
}

using BucketKey = std::tuple<const void*, int64_t, int64_t, const void*,
                             const void*, const void*>;

BucketKey makeBucketKey(Operation* op, const KernelMetadata& meta) {
  const void* limbPtr = isIdentityLimbIndices(meta.limbIndices, meta.numLimbs)
                            ? nullptr
                            : meta.limbIndices.getAsOpaquePointer();
  return {op->getName().getAsOpaquePointer(),
          meta.numLimbs,
          meta.degree,
          limbPtr,
          meta.partitionId.getAsOpaquePointer(),
          meta.partitionSize.getAsOpaquePointer()};
}

enum class BatchKind {
  kNone,
  kIntt,
  kNtt,
  kSud,
  kBConv,
  kRsv,
  kModReduce,
  kFused,
};

struct BatchCandInfo {
  BatchKind kind = BatchKind::kNone;
  std::string key;
  unsigned limbCost = 0;  // 0 means gridDim.y is 1 per op (BConv/Rsv)
  unsigned maxOpsInGroup = 32;
  // For kFused: per-slot strided hints to bound total args (ptrs + strides) <=
  // 160.
  unsigned fusedBaseArgsPerOp = 0;
  unsigned fusedFixedArgs = 0;
  llvm::BitVector outMayBeStrided;
  llvm::BitVector polyInMayBeStrided;
  llvm::BitVector polyInMayBeRemapable;
  llvm::BitVector scalarInMayBeRemapable;
};

bool isRemapableInput(Value v) {
  while (auto castOp = v.getDefiningOp<tensor::CastOp>()) {
    v = castOp.getSource();
  }
  if (auto lp = v.getDefiningOp<LoadPlainOp>()) {
    return lp.getPool() && *lp.getPool() == "remapable";
  }
  return false;
}

bool isPossiblyStridedInput(Value v) {
  if (v.getDefiningOp<tensor::ExtractSliceOp>()) return true;
  if (auto evk = v.getDefiningOp<LoadEvkOp>()) {
    if (auto limbs = evk.getEvkLimbIndices(); limbs && limbs->size() >= 2) {
      return ((*limbs)[1] - (*limbs)[0]) != 1;
    }
  }
  return false;
}

bool isPossiblyStridedOutput(Value res) {
  return llvm::any_of(res.getUsers(), [](Operation* u) {
    return llvm::isa<tensor::InsertSliceOp>(u);
  });
}

std::optional<BatchCandInfo> extractBatchCandidate(Operation* op,
                                                   unsigned maxBatchOps);

bool sharesAnyRawInput(Operation* op, const DenseSet<Value>& groupRawInputs) {
  SmallVector<Value> inputs;
  collectDpsInputs(op, inputs);
  return llvm::any_of(inputs,
                      [&](Value v) { return groupRawInputs.contains(v); });
}

bool withinPeakLiveCap(ArrayRef<Operation*> members, unsigned maxLiveValues) {
  if (members.empty()) return true;
  OpBuilder dummyBuilder(members.front()->getContext());
  ImplicitLocOpBuilder b(members.front()->getLoc(), dummyBuilder);
  FusedKernelBuilder builder;
  for (Operation* member : members) {
    if (auto fk = llvm::dyn_cast<FusedKernelOp>(member)) {
      SmallVector<unsigned> allIdx;
      allIdx.reserve(fk.getNumResults());
      for (unsigned r = 0; r < fk.getNumResults(); ++r) {
        allIdx.push_back(r);
      }
      builder.appendFusedKernel(fk, b, allIdx);
    } else {
      builder.addElementaryOp(member, b);
    }
  }
  return computePeakLiveValues(*builder.getBody(), builder.getYieldValues()) <=
         maxLiveValues;
}

bool fuseWindowPassInBlock(Block& block, unsigned blockSize,
                           unsigned maxInstructions, unsigned maxLiveValues,
                           unsigned maxOperands, unsigned maxBatchOps,
                           bool crossBlock) {
  SmallVector<Operation*> ops;
  ops.reserve(block.getOperations().size());
  DenseMap<Operation*, int64_t> posMap;
  for (Operation& op : block.without_terminator()) {
    posMap[&op] = static_cast<int64_t>(ops.size());
    ops.push_back(&op);
  }
  const int64_t numOps = static_cast<int64_t>(ops.size());
  if (numOps < 2) {
    return false;
  }
  SmallVector<Operation*> slotTail(ops.begin(), ops.end());

  bool changed = false;
  for (int64_t winStart = 0; winStart < numOps;) {
    int64_t winEnd = findWindowEnd(ops, winStart, blockSize);
    if (winEnd == winStart) {
      ++winStart;
      continue;
    }

    const int64_t w = winEnd - winStart;
    SmallVector<std::optional<KernelMetadata>> metas(w);
    SmallVector<unsigned> weights(w, 0);
    SmallVector<std::string> fkBatchKeys(w);
    SmallVector<std::pair<int64_t, int64_t>> bounds(w);
    SmallVector<llvm::BitVector> dependsOn;
    computeWindowDependences(ops, &block, posMap, winStart, w, dependsOn);
    DenseMap<BucketKey, SmallVector<int64_t>> buckets;
    SmallVector<BucketKey> bucketKeyForOp(w);
    bool hasAnyFusible = false;
    for (int64_t j = 0; j < w; ++j) {
      Operation* cur = ops[winStart + j];
      metas[j] = extractKernelMetadata(cur);
      if (metas[j]) {
        hasAnyFusible = true;
        weights[j] = computeWeightedCost(cur);
        bounds[j] = getOpBoundsInBlock(cur, &block, posMap);
        BucketKey bk = makeBucketKey(cur, *metas[j]);
        bucketKeyForOp[j] = bk;
        buckets[bk].push_back(j);
        if (crossBlock && llvm::isa<FusedKernelOp>(cur)) {
          if (auto bc = extractBatchCandidate(cur, maxBatchOps)) {
            fkBatchKeys[j] = std::move(bc->key);
          }
        }
      }
    }
    if (!hasAnyFusible) {
      winStart = winEnd;
      continue;
    }

    llvm::BitVector erased(w, false);
    llvm::BitVector dirtyBounds(w, false);
    SmallVector<Operation*> toErase;
    for (int64_t i = 0; i < w; ++i) {
      if (erased.test(i)) {
        continue;
      }
      Operation* seed = ops[winStart + i];
      const std::optional<KernelMetadata>& seedMeta = metas[i];
      if (!seedMeta) {
        continue;
      }

      unsigned totalWeight = weights[i];
      if (totalWeight > maxInstructions) {
        continue;
      }

      SmallVector<std::pair<Value, int32_t>> seedInputs;
      collectDpsInputsWithPeriods(seed, seedInputs);
      DenseSet<std::pair<Value, int32_t>> groupTypedInputs;
      DenseSet<Value> groupRawInputs;
      for (const auto& [val, period] : seedInputs) {
        groupTypedInputs.insert({val, period});
        groupRawInputs.insert(val);
      }
      unsigned groupOutputs = seed->getNumResults();
      if (groupTypedInputs.size() + groupOutputs > maxOperands) {
        continue;
      }

      if (dirtyBounds.test(i)) {
        bounds[i] = getOpBoundsInBlock(seed, &block, posMap);
        dirtyBounds.reset(i);
      }
      auto [groupMaxDef, groupMinUser] = bounds[i];
      if (groupMaxDef >= groupMinUser) {
        continue;
      }

      llvm::BitVector groupMask(w);
      groupMask.set(i);
      SmallVector<int64_t> groupLocalIndices = {i};
      SmallVector<Operation*> groupMembers = {seed};

      auto tryAddCandidate = [&](int64_t j) -> bool {
        if (j <= i || erased.test(j) || groupMask.test(j)) {
          return false;
        }
        if (dependsOn[j].anyCommon(groupMask)) {
          return false;
        }
        unsigned candWeight = weights[j];
        if (static_cast<uint64_t>(totalWeight) + candWeight > maxInstructions) {
          return false;
        }
        Operation* cand = ops[winStart + j];
        SmallVector<std::pair<Value, int32_t>> candInputs;
        collectDpsInputsWithPeriods(cand, candInputs);
        unsigned addedInputs = 0;
        for (const auto& kv : candInputs) {
          if (!groupTypedInputs.contains(kv)) {
            ++addedInputs;
          }
        }
        unsigned nextOutputs = groupOutputs + cand->getNumResults();
        if (groupTypedInputs.size() + addedInputs + nextOutputs > maxOperands) {
          return false;
        }
        if (dirtyBounds.test(j)) {
          bounds[j] = getOpBoundsInBlock(cand, &block, posMap);
          dirtyBounds.reset(j);
        }
        auto [candMaxDef, candMinUser] = bounds[j];
        int64_t nextMaxDef = std::max(groupMaxDef, candMaxDef);
        int64_t nextMinUser = std::min(groupMinUser, candMinUser);
        if (nextMaxDef >= nextMinUser) {
          return false;
        }

        groupMembers.push_back(cand);
        if (!withinPeakLiveCap(groupMembers, maxLiveValues)) {
          groupMembers.pop_back();
          return false;
        }

        groupMask.set(j);
        groupLocalIndices.push_back(j);
        totalWeight += candWeight;
        groupMaxDef = nextMaxDef;
        groupMinUser = nextMinUser;
        groupOutputs = nextOutputs;
        for (const auto& [val, period] : candInputs) {
          groupTypedInputs.insert({val, period});
          groupRawInputs.insert(val);
        }
        return true;
      };

      const SmallVector<int64_t>& bucket = buckets[bucketKeyForOp[i]];
      // Level 1 (Cerium §4.4.1): prefer merging ops that share at least one
      // input operand on the same RNS base for register-level load reuse.
      bool addedShared = true;
      while (addedShared) {
        addedShared = false;
        for (int64_t j : bucket) {
          if (j <= i || erased.test(j) || groupMask.test(j)) continue;
          if (sharesAnyRawInput(ops[winStart + j], groupRawInputs)) {
            if (tryAddCandidate(j)) {
              addedShared = true;
            }
          }
        }
      }

      // Level 2: for disjoint-input ops, leave identical-body FusedKernelOps
      // to cross-block gridDim.y batching when crossBlock == true, while still
      // merging elementary ops or distinct-body FusedKernelOps.
      const std::string& seedBatchKey = fkBatchKeys[i];
      for (int64_t j : bucket) {
        if (j <= i || erased.test(j) || groupMask.test(j)) continue;
        if (crossBlock && !seedBatchKey.empty() &&
            fkBatchKeys[j] == seedBatchKey) {
          continue;
        }
        tryAddCandidate(j);
      }

      if (groupLocalIndices.size() < 2) {
        continue;
      }

      int64_t seedGlobalIdx = winStart + i;
      int64_t insertPos = seedGlobalIdx;
      Operation* insertBefore = seed;
      if (groupMaxDef >= seedGlobalIdx) {
        insertPos = groupMaxDef;
        insertBefore = slotTail[groupMaxDef]->getNextNode();
      }

      ImplicitLocOpBuilder b(seed->getLoc(), insertBefore);
      FusedKernelBuilder builder;
      for (int64_t localIdx : groupLocalIndices) {
        Operation* member = ops[winStart + localIdx];
        if (auto fk = llvm::dyn_cast<FusedKernelOp>(member)) {
          SmallVector<unsigned> allIdx;
          allIdx.reserve(fk.getNumResults());
          for (unsigned r = 0; r < fk.getNumResults(); ++r) {
            allIdx.push_back(r);
          }
          builder.appendFusedKernel(fk, b, allIdx);
        } else {
          builder.addElementaryOp(member, b);
        }
      }

      FusedKernelOp fused = builder.build(b, seed->getLoc(), *seedMeta);
      commitMergedGroup(fused.getOperation(), insertPos, groupMaxDef,
                        seedGlobalIdx, groupLocalIndices, groupMask, winStart,
                        w, i, &block, ops, slotTail, posMap, erased,
                        dirtyBounds, dependsOn, toErase);
      changed = true;
    }

    for (Operation* member : toErase) {
      member->erase();
    }
    winStart = winEnd;
  }
  return changed;
}

DenseI32ArrayAttr resolveLimbIndicesAttr(Builder& b, DenseI32ArrayAttr attr,
                                         int64_t numLimbs) {
  if (attr && !attr.empty()) return attr;
  SmallVector<int32_t> identity;
  identity.reserve(numLimbs);
  for (int64_t i = 0; i < numLimbs; ++i) {
    identity.push_back(static_cast<int32_t>(i));
  }
  return b.getDenseI32ArrayAttr(identity);
}

void serializeFusedBodyForBatch(llvm::raw_ostream& os, Block& bodyBlock) {
  DenseMap<Value, unsigned> slotMap;
  unsigned nextSlot = 0;
  for (BlockArgument arg : bodyBlock.getArguments()) {
    unsigned slot = nextSlot++;
    slotMap[arg] = slot;
    os << '%' << slot << ':' << arg.getType() << ',';
  }
  for (Operation& bodyOp : bodyBlock) {
    os << bodyOp.getName().getStringRef() << '(';
    for (Value operand : bodyOp.getOperands()) {
      auto it = slotMap.find(operand);
      if (it != slotMap.end()) {
        os << '%' << it->second << ',';
      } else {
        os << "ext:" << operand.getType() << ',';
      }
    }
    if (!bodyOp.getAttrs().empty()) os << bodyOp.getAttrDictionary();
    if (bodyOp.getPropertiesStorageSize() > 0) {
      os << bodyOp.getPropertiesAsAttribute();
    }
    os << ")->(";
    for (Value res : bodyOp.getResults()) {
      unsigned slot = nextSlot++;
      slotMap[res] = slot;
      os << '%' << slot << ':' << res.getType() << ',';
    }
    os << ");";
  }
}

std::optional<BatchCandInfo> extractBatchCandidate(Operation* op,
                                                   unsigned maxBatchOps) {
  if (!op || op->getNumResults() == 0) return std::nullopt;
  auto rtt0 = llvm::dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!rtt0 || rtt0.getRank() != 2 || !rtt0.hasStaticShape()) {
    return std::nullopt;
  }
  int64_t outLimbs = rtt0.getDimSize(0);
  int64_t degree = rtt0.getDimSize(1);

  auto appendPart = [&](llvm::raw_ostream& os) {
    if (auto pid = op->getAttrOfType<IntegerAttr>("partition_id")) {
      os << ";pid=" << pid.getInt();
    }
    if (auto psz = op->getAttrOfType<IntegerAttr>("partition_size")) {
      os << ";psz=" << psz.getInt();
    }
  };

  if (llvm::isa<InttOp>(op)) {
    BatchCandInfo info;
    info.kind = BatchKind::kIntt;
    info.limbCost = static_cast<unsigned>(outLimbs);
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "intt;deg=" << degree;
    appendPart(os);
    return info;
  }
  if (llvm::isa<NttOp>(op)) {
    BatchCandInfo info;
    info.kind = BatchKind::kNtt;
    info.limbCost = static_cast<unsigned>(outLimbs);
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "ntt;deg=" << degree;
    appendPart(os);
    return info;
  }
  if (auto sud = llvm::dyn_cast<SudOp>(op)) {
    if (sud.getDroppedLimbIndex().has_value() ==
        sud.getDivideLimbIndices().has_value()) {
      return std::nullopt;
    }
    BatchCandInfo info;
    info.kind = BatchKind::kSud;
    info.limbCost = static_cast<unsigned>(outLimbs);
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "sud;deg=" << degree;
    appendPart(os);
    return info;
  }
  if (auto bconv = llvm::dyn_cast<BConvOp>(op)) {
    auto srcTy = llvm::dyn_cast<RankedTensorType>(bconv.getSrc().getType());
    if (!srcTy || !srcTy.hasStaticShape()) return std::nullopt;
    BatchCandInfo info;
    info.kind = BatchKind::kBConv;
    info.limbCost = 0;  // gridDim.y = G
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "bconv;k=" << srcTy.getDimSize(0) << ";m=" << outLimbs
       << ";deg=" << degree;
    appendPart(os);
    return info;
  }
  if (llvm::isa<RsvOp>(op)) {
    BatchCandInfo info;
    info.kind = BatchKind::kRsv;
    info.limbCost = 0;  // gridDim.y = G
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "rsv;deg=" << degree;
    appendPart(os);
    return info;
  }
  if (llvm::isa<ModReduceOp>(op)) {
    BatchCandInfo info;
    info.kind = BatchKind::kModReduce;
    info.limbCost = static_cast<unsigned>(outLimbs);
    info.maxOpsInGroup = maxBatchOps;
    llvm::raw_string_ostream os(info.key);
    os << "mod;deg=" << degree;
    appendPart(os);
    return info;
  }
  if (auto fk = llvm::dyn_cast<FusedKernelOp>(op)) {
    for (Type resTy : fk.getResultTypes()) {
      auto rt = llvm::dyn_cast<RankedTensorType>(resTy);
      if (!rt || rt.getRank() != 2 || !rt.hasStaticShape() ||
          rt.getDimSize(0) != outLimbs || rt.getDimSize(1) != degree ||
          !rt.getElementType().isInteger(32)) {
        return std::nullopt;
      }
    }
    size_t numIn = fk.getInputs().size();
    size_t numOut = fk.getOuts().size();
    size_t numPolyIns = 0;
    size_t numScalarIns = 0;
    llvm::BitVector polyInMayBeStrided(numIn, false);
    llvm::BitVector polyInMayBeRemapable(numIn, false);
    llvm::BitVector scalarInMayBeRemapable(numIn, false);
    for (size_t k = 0; k < numIn; ++k) {
      auto inTy = llvm::dyn_cast<RankedTensorType>(fk.getInputs()[k].getType());
      if (!inTy || !inTy.hasStaticShape()) return std::nullopt;
      if (fk.getInputPeriod(k) > 0 || inTy.getRank() == 2) {
        if (isPossiblyStridedInput(fk.getInputs()[k])) {
          polyInMayBeStrided.set(numPolyIns);
        }
        if (isRemapableInput(fk.getInputs()[k])) {
          polyInMayBeRemapable.set(numPolyIns);
        }
        ++numPolyIns;
      } else {
        if (isRemapableInput(fk.getInputs()[k])) {
          scalarInMayBeRemapable.set(numScalarIns);
        }
        ++numScalarIns;
      }
    }
    polyInMayBeStrided.resize(numPolyIns);
    polyInMayBeRemapable.resize(numPolyIns);
    scalarInMayBeRemapable.resize(numScalarIns);
    llvm::BitVector outMayBeStrided(numOut, false);
    for (size_t o = 0; o < numOut; ++o) {
      if (isPossiblyStridedOutput(fk.getResult(o))) {
        outMayBeStrided.set(o);
      }
    }
    DenseSet<int32_t> uniqueRotSteps;
    for (unsigned o = 0; o < numOut; ++o) {
      if (auto step = fk.getTailRotStepForOutput(o)) {
        uniqueRotSteps.insert(*step);
      }
    }
    unsigned baseArgsPerOp =
        static_cast<unsigned>(numOut + numPolyIns + numScalarIns);
    unsigned fixedArgs = static_cast<unsigned>(uniqueRotSteps.size());
    unsigned singleOpArgs = baseArgsPerOp + outMayBeStrided.count() +
                            polyInMayBeStrided.count() +
                            polyInMayBeRemapable.count() +
                            scalarInMayBeRemapable.count() + fixedArgs;
    if (baseArgsPerOp == 0 || singleOpArgs > kMaxBatchedFusedArgs) {
      return std::nullopt;
    }

    BatchCandInfo info;
    info.kind = BatchKind::kFused;
    info.limbCost = static_cast<unsigned>(outLimbs);
    info.maxOpsInGroup = maxBatchOps;
    info.fusedBaseArgsPerOp = baseArgsPerOp;
    info.fusedFixedArgs = fixedArgs;
    info.outMayBeStrided = std::move(outMayBeStrided);
    info.polyInMayBeStrided = std::move(polyInMayBeStrided);
    info.polyInMayBeRemapable = std::move(polyInMayBeRemapable);
    info.scalarInMayBeRemapable = std::move(scalarInMayBeRemapable);

    llvm::raw_string_ostream os(info.key);
    os << "fused;deg=" << degree << ";in=" << numIn << ";out=" << numOut;
    appendPart(os);
    os << ";slots(";
    for (size_t k = 0; k < numIn; ++k) {
      auto inTy = llvm::dyn_cast<RankedTensorType>(fk.getInputs()[k].getType());
      if (!inTy || !inTy.hasStaticShape()) return std::nullopt;
      os << inTy.getRank() << ':' << fk.getInputPeriod(k) << ',';
    }
    os << ");rot(";
    for (unsigned o = 0; o < numOut; ++o) {
      if (auto step = fk.getTailRotStepForOutput(o)) {
        os << *step << ',';
      } else {
        os << "_,";
      }
    }
    os << ");body{";
    serializeFusedBodyForBatch(os, fk.getBody().front());
    os << '}';
    return info;
  }
  return std::nullopt;
}

Operation* buildBatchedOpFromGroup(BatchKind kind, ImplicitLocOpBuilder& b,
                                   Operation* seed,
                                   ArrayRef<Operation*> members) {
  auto getLimbAttr = [&](Operation* op, int64_t numLimbs) {
    return resolveLimbIndicesAttr(
        b, op->getAttrOfType<DenseI32ArrayAttr>("limb_indices"), numLimbs);
  };
  IntegerAttr pid = seed->getAttrOfType<IntegerAttr>("partition_id");
  IntegerAttr psz = seed->getAttrOfType<IntegerAttr>("partition_size");
  Location loc = seed->getLoc();

  switch (kind) {
    case BatchKind::kIntt: {
      SmallVector<Value> srcs, outs;
      SmallVector<Attribute> limbAttrs;
      for (Operation* m : members) {
        auto op = llvm::cast<InttOp>(m);
        srcs.push_back(op.getSrc());
        outs.push_back(op.getOut());
        int64_t limbs =
            llvm::cast<RankedTensorType>(op.getOut().getType()).getDimSize(0);
        limbAttrs.push_back(getLimbAttr(m, limbs));
      }
      return BatchedInttOp::create(b, loc, srcs, outs,
                                   b.getArrayAttr(limbAttrs), pid, psz)
          .getOperation();
    }
    case BatchKind::kNtt: {
      SmallVector<Value> srcs, outs;
      SmallVector<Attribute> limbAttrs;
      for (Operation* m : members) {
        auto op = llvm::cast<NttOp>(m);
        srcs.push_back(op.getSrc());
        outs.push_back(op.getOut());
        int64_t limbs =
            llvm::cast<RankedTensorType>(op.getOut().getType()).getDimSize(0);
        limbAttrs.push_back(getLimbAttr(m, limbs));
      }
      return BatchedNttOp::create(b, loc, srcs, outs, b.getArrayAttr(limbAttrs),
                                  pid, psz)
          .getOperation();
    }
    case BatchKind::kSud: {
      SmallVector<Value> bases, drops, outs;
      SmallVector<Attribute> limbAttrs, divAttrs;
      SmallVector<bool> bcastFlags;
      for (Operation* m : members) {
        auto op = llvm::cast<SudOp>(m);
        bases.push_back(op.getBase());
        drops.push_back(op.getDroppedIntt());
        outs.push_back(op.getOut());
        int64_t limbs =
            llvm::cast<RankedTensorType>(op.getOut().getType()).getDimSize(0);
        limbAttrs.push_back(getLimbAttr(m, limbs));
        if (auto dropIdx = op.getDroppedLimbIndex()) {
          divAttrs.push_back(
              b.getDenseI32ArrayAttr({static_cast<int32_t>(*dropIdx)}));
          bcastFlags.push_back(true);
        } else {
          divAttrs.push_back(op.getDivideLimbIndicesAttr());
          bcastFlags.push_back(false);
        }
      }
      return BatchedSudOp::create(b, loc, bases, drops, outs,
                                  b.getArrayAttr(limbAttrs),
                                  b.getArrayAttr(divAttrs),
                                  b.getDenseBoolArrayAttr(bcastFlags), pid, psz)
          .getOperation();
    }
    case BatchKind::kBConv: {
      SmallVector<Value> srcs, outs;
      SmallVector<Attribute> srcAttrs, dstAttrs;
      for (Operation* m : members) {
        auto op = llvm::cast<BConvOp>(m);
        srcs.push_back(op.getSrc());
        outs.push_back(op.getOut());
        srcAttrs.push_back(op.getSrcLimbIndicesAttr());
        dstAttrs.push_back(op.getDstLimbIndicesAttr());
      }
      return BatchedBConvOp::create(b, loc, srcs, outs,
                                    b.getArrayAttr(srcAttrs),
                                    b.getArrayAttr(dstAttrs), pid, psz)
          .getOperation();
    }
    case BatchKind::kRsv: {
      SmallVector<Value> srcs, outs;
      SmallVector<Attribute> srcAttrs;
      for (Operation* m : members) {
        auto op = llvm::cast<RsvOp>(m);
        srcs.push_back(op.getSrc());
        outs.push_back(op.getOut());
        srcAttrs.push_back(op.getSrcLimbIndicesAttr());
      }
      return BatchedRsvOp::create(b, loc, srcs, outs, b.getArrayAttr(srcAttrs),
                                  pid, psz)
          .getOperation();
    }
    case BatchKind::kModReduce: {
      SmallVector<Value> srcs, outs;
      SmallVector<Attribute> srcAttrs, dstAttrs;
      for (Operation* m : members) {
        auto op = llvm::cast<ModReduceOp>(m);
        srcs.push_back(op.getSrc());
        outs.push_back(op.getOut());
        srcAttrs.push_back(op.getSrcLimbIndicesAttr());
        dstAttrs.push_back(op.getDstLimbIndicesAttr());
      }
      return BatchedModReduceOp::create(b, loc, srcs, outs,
                                        b.getArrayAttr(srcAttrs),
                                        b.getArrayAttr(dstAttrs), pid, psz)
          .getOperation();
    }
    case BatchKind::kFused: {
      auto seedFk = llvm::cast<FusedKernelOp>(seed);
      SmallVector<Value> allInputs, allOuts;
      SmallVector<Attribute> limbAttrs;
      for (Operation* m : members) {
        auto fk = llvm::cast<FusedKernelOp>(m);
        allInputs.append(fk.getInputs().begin(), fk.getInputs().end());
        allOuts.append(fk.getOuts().begin(), fk.getOuts().end());
        int64_t limbs =
            llvm::cast<RankedTensorType>(fk.getOuts().front().getType())
                .getDimSize(0);
        limbAttrs.push_back(getLimbAttr(m, limbs));
      }
      auto batched = BatchedFusedKernelOp::create(
          b, loc, allInputs, allOuts,
          static_cast<int32_t>(seedFk.getInputs().size()),
          static_cast<int32_t>(seedFk.getOuts().size()),
          b.getArrayAttr(limbAttrs), seedFk.getInputPeriodsAttr(),
          seedFk.getHasTailRotAttr(), seedFk.getTailRotStepsAttr(), pid, psz);
      IRMapping mapping;
      seedFk.getBody().cloneInto(&batched.getBody(), mapping);
      return batched.getOperation();
    }
    case BatchKind::kNone:
      llvm_unreachable("unexpected BatchKind::kNone");
  }
}

void collectDirectAndSlicedUserAncestors(Value res, Block* block,
                                         DenseSet<Operation*>& outAncs) {
  SmallVector<Value, 4> worklist{res};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!visited.insert(v).second) continue;
    for (Operation* user : v.getUsers()) {
      if (auto sliceOp = llvm::dyn_cast<tensor::ExtractSliceOp>(user)) {
        if (sliceOp->getBlock() == block) {
          worklist.push_back(sliceOp.getResult());
          continue;
        }
      }
      if (Operation* anc = findAncestorInBlock(user, block)) {
        outAncs.insert(anc);
      }
    }
  }
}

uint64_t computeWindowLiveBytesProfile(
    ArrayRef<Operation*> ops, Block* block,
    const DenseMap<Operation*, int64_t>& posMap, int64_t winStart, int64_t w,
    int64_t numOps, uint64_t crossWinLiveBytes,
    MutableArrayRef<uint64_t> crossWinFreedBytes,
    SmallVectorImpl<uint64_t>& opOutBytes,
    SmallVectorImpl<uint64_t>& opFreedBytes,
    SmallVectorImpl<uint64_t>& liveBytesAtSlot) {
  opOutBytes.assign(w, 0);
  opFreedBytes.assign(w, 0);
  liveBytesAtSlot.assign(w, 0);
  SmallVector<int64_t> allocAt(w, 0);
  SmallVector<int64_t> freeAfter(w, 0);
  for (int64_t j = 0; j < w; ++j) {
    freeAfter[j] += static_cast<int64_t>(crossWinFreedBytes[winStart + j]);
    Operation* cur = ops[winStart + j];
    if (isScaffoldingOp(cur)) continue;
    for (Value res : cur->getResults()) {
      uint64_t bytes = computeTensorBytes(res.getType());
      if (bytes == 0) continue;
      opOutBytes[j] += bytes;
      DenseSet<Operation*> userAncs;
      collectDirectAndSlicedUserAncestors(res, block, userAncs);
      int64_t lastUsePos = winStart + j;
      for (Operation* anc : userAncs) {
        if (auto it = posMap.find(anc); it != posMap.end()) {
          lastUsePos = std::max(lastUsePos, it->second);
        } else {
          lastUsePos = numOps;
        }
      }
      allocAt[j] += static_cast<int64_t>(bytes);
      if (lastUsePos < winStart + w) {
        freeAfter[lastUsePos - winStart] += static_cast<int64_t>(bytes);
      } else {
        crossWinFreedBytes[lastUsePos] += bytes;
      }
    }
  }
  int64_t running = static_cast<int64_t>(crossWinLiveBytes);
  for (int64_t j = 0; j < w; ++j) {
    running += allocAt[j];
    liveBytesAtSlot[j] = static_cast<uint64_t>(std::max<int64_t>(0, running));
    opFreedBytes[j] = static_cast<uint64_t>(std::max<int64_t>(0, freeAfter[j]));
    running -= freeAfter[j];
  }
  return static_cast<uint64_t>(std::max<int64_t>(0, running));
}

bool batchWindowPassInBlock(Block& block, unsigned blockSize,
                            unsigned maxBatchOps, uint64_t maxLiveBytes) {
  if (maxBatchOps < 2) return false;

  SmallVector<Operation*> ops;
  ops.reserve(block.getOperations().size());
  DenseMap<Operation*, int64_t> posMap;
  for (Operation& op : block.without_terminator()) {
    posMap[&op] = static_cast<int64_t>(ops.size());
    ops.push_back(&op);
  }
  const int64_t numOps = static_cast<int64_t>(ops.size());
  if (numOps < 2) return false;
  SmallVector<Operation*> slotTail(ops.begin(), ops.end());

  const unsigned limbCap =
      std::min(std::max(blockSize, 2u), kMaxBatchedGridDimY);
  bool changed = false;

  SmallVector<uint64_t> crossWinFreedBytes;
  if (maxLiveBytes > 0) {
    crossWinFreedBytes.assign(numOps + 1, 0);
  }
  uint64_t crossWinLiveBytes = 0;

  for (int64_t winStart = 0; winStart < numOps;) {
    int64_t winEnd = findWindowEnd(ops, winStart, blockSize);
    const int64_t profileW = winEnd == winStart ? 1 : (winEnd - winStart);
    SmallVector<uint64_t> opOutBytes, opFreedBytes, liveBytesAtSlot;
    if (maxLiveBytes > 0) {
      crossWinLiveBytes = computeWindowLiveBytesProfile(
          ops, &block, posMap, winStart, profileW, numOps, crossWinLiveBytes,
          crossWinFreedBytes, opOutBytes, opFreedBytes, liveBytesAtSlot);
    }
    if (winEnd == winStart) {
      ++winStart;
      continue;
    }

    const int64_t w = winEnd - winStart;
    SmallVector<std::optional<BatchCandInfo>, 0> cands(w);
    SmallVector<std::pair<int64_t, int64_t>> bounds(w);
    SmallVector<llvm::BitVector> dependsOn;
    computeWindowDependences(ops, &block, posMap, winStart, w, dependsOn);
    llvm::StringMap<SmallVector<int64_t>> buckets;
    bool hasAnyCand = false;
    for (int64_t j = 0; j < w; ++j) {
      Operation* cur = ops[winStart + j];
      cands[j] = extractBatchCandidate(cur, maxBatchOps);
      if (cands[j]) {
        hasAnyCand = true;
        bounds[j] = getOpBoundsInBlock(cur, &block, posMap);
        buckets[cands[j]->key].push_back(j);
      }
    }
    if (!hasAnyCand) {
      winStart = winEnd;
      continue;
    }

    llvm::BitVector erased(w, false);
    llvm::BitVector dirtyBounds(w, false);
    SmallVector<Operation*> toErase;
    for (int64_t i = 0; i < w; ++i) {
      if (erased.test(i) || !cands[i]) continue;
      Operation* seed = ops[winStart + i];
      const BatchCandInfo& seedCand = *cands[i];
      if (seedCand.limbCost > limbCap) continue;

      if (dirtyBounds.test(i)) {
        bounds[i] = getOpBoundsInBlock(seed, &block, posMap);
        dirtyBounds.reset(i);
      }
      auto [groupMaxDef, groupMinUser] = bounds[i];
      if (groupMaxDef >= groupMinUser) continue;

      unsigned totalLimbs = seedCand.limbCost;
      llvm::BitVector groupOutStrided = seedCand.outMayBeStrided;
      llvm::BitVector groupPolyInStrided = seedCand.polyInMayBeStrided;
      llvm::BitVector groupPolyInRemapable = seedCand.polyInMayBeRemapable;
      llvm::BitVector groupScalarInRemapable = seedCand.scalarInMayBeRemapable;
      llvm::BitVector groupMask(w);
      groupMask.set(i);
      SmallVector<int64_t> groupLocalIndices = {i};
      SmallVector<uint64_t> groupAddedBytes;
      int64_t curInsertLocalPos = std::max(i, groupMaxDef - winStart);
      if (maxLiveBytes > 0) {
        groupAddedBytes.assign(w, 0);
      }

      const SmallVector<int64_t>& bucket = buckets[seedCand.key];
      for (int64_t j : bucket) {
        if (j <= i || erased.test(j)) continue;
        if (groupLocalIndices.size() >= seedCand.maxOpsInGroup) break;
        if (seedCand.kind == BatchKind::kFused) {
          llvm::BitVector nextOutStrided = groupOutStrided;
          nextOutStrided |= cands[j]->outMayBeStrided;
          llvm::BitVector nextPolyInStrided = groupPolyInStrided;
          nextPolyInStrided |= cands[j]->polyInMayBeStrided;
          llvm::BitVector nextPolyInRemapable = groupPolyInRemapable;
          nextPolyInRemapable |= cands[j]->polyInMayBeRemapable;
          llvm::BitVector nextScalarInRemapable = groupScalarInRemapable;
          nextScalarInRemapable |= cands[j]->scalarInMayBeRemapable;
          unsigned nextG = static_cast<unsigned>(groupLocalIndices.size() + 1);
          unsigned nextArgsPerOp =
              seedCand.fusedBaseArgsPerOp + nextOutStrided.count() +
              nextPolyInStrided.count() + nextPolyInRemapable.count() +
              nextScalarInRemapable.count();
          if (nextG * nextArgsPerOp + seedCand.fusedFixedArgs >
              kMaxBatchedFusedArgs) {
            continue;
          }
        }
        unsigned candLimbCost = cands[j]->limbCost;
        if (static_cast<uint64_t>(totalLimbs) + candLimbCost > limbCap)
          continue;
        if (dependsOn[j].anyCommon(groupMask)) continue;

        if (dirtyBounds.test(j)) {
          bounds[j] = getOpBoundsInBlock(ops[winStart + j], &block, posMap);
          dirtyBounds.reset(j);
        }
        auto [candMaxDef, candMinUser] = bounds[j];
        int64_t nextMaxDef = std::max(groupMaxDef, candMaxDef);
        int64_t nextMinUser = std::min(groupMinUser, candMinUser);
        if (nextMaxDef >= nextMinUser) continue;

        int64_t newInsertLocalPos = std::max(i, nextMaxDef - winStart);
        if (maxLiveBytes > 0) {
          SmallVector<uint64_t> delta(w, 0);
          int64_t minCheckSlot = j;
          int64_t maxCheckSlot = j;
          if (newInsertLocalPos > curInsertLocalPos) {
            for (int64_t m : groupLocalIndices) {
              if (m < newInsertLocalPos && opFreedBytes[m] > 0) {
                int64_t startK = std::max(m, curInsertLocalPos);
                minCheckSlot = std::min(minCheckSlot, startK);
                maxCheckSlot = std::max(maxCheckSlot, newInsertLocalPos);
                for (int64_t k = startK; k < newInsertLocalPos; ++k) {
                  delta[k] += opFreedBytes[m];
                }
              }
            }
          }
          if (opOutBytes[j] > 0 && newInsertLocalPos < j) {
            minCheckSlot = std::min(minCheckSlot, newInsertLocalPos);
            maxCheckSlot = std::max(maxCheckSlot, j);
            for (int64_t k = newInsertLocalPos; k < j; ++k) {
              delta[k] += opOutBytes[j];
            }
          }
          bool exceedsMem = false;
          for (int64_t k = minCheckSlot; k < maxCheckSlot; ++k) {
            if (liveBytesAtSlot[k] + groupAddedBytes[k] + delta[k] >
                maxLiveBytes) {
              exceedsMem = true;
              break;
            }
          }
          if (exceedsMem) continue;
          for (int64_t k = minCheckSlot; k < maxCheckSlot; ++k) {
            groupAddedBytes[k] += delta[k];
          }
        }

        groupMask.set(j);
        groupLocalIndices.push_back(j);
        totalLimbs += candLimbCost;
        groupMaxDef = nextMaxDef;
        groupMinUser = nextMinUser;
        curInsertLocalPos = newInsertLocalPos;
        if (seedCand.kind == BatchKind::kFused) {
          groupOutStrided |= cands[j]->outMayBeStrided;
          groupPolyInStrided |= cands[j]->polyInMayBeStrided;
          groupPolyInRemapable |= cands[j]->polyInMayBeRemapable;
          groupScalarInRemapable |= cands[j]->scalarInMayBeRemapable;
        }
      }

      if (groupLocalIndices.size() < 2) continue;

      int64_t seedGlobalIdx = winStart + i;
      int64_t insertPos = seedGlobalIdx;
      Operation* insertBefore = seed;
      if (groupMaxDef >= seedGlobalIdx) {
        insertPos = groupMaxDef;
        insertBefore = slotTail[groupMaxDef]->getNextNode();
      }

      if (maxLiveBytes > 0) {
        for (int64_t k = 0; k < w; ++k) {
          liveBytesAtSlot[k] += groupAddedBytes[k];
        }
      }

      SmallVector<Operation*> members;
      members.reserve(groupLocalIndices.size());
      for (int64_t localIdx : groupLocalIndices) {
        members.push_back(ops[winStart + localIdx]);
      }

      ImplicitLocOpBuilder b(seed->getLoc(), insertBefore);
      Operation* batched =
          buildBatchedOpFromGroup(seedCand.kind, b, seed, members);
      if (auto dpsOp = llvm::dyn_cast<DestinationStyleOpInterface>(batched)) {
        for (Value out : dpsOp.getDpsInits()) {
          if (isHoistableEmptyInit(out, &block)) {
            if (Operation* emptyOp = out.getDefiningOp();
                emptyOp && !emptyOp->isBeforeInBlock(batched)) {
              emptyOp->moveBefore(batched);
            }
          }
        }
      }
      commitMergedGroup(batched, insertPos, groupMaxDef, seedGlobalIdx,
                        groupLocalIndices, groupMask, winStart, w, i, &block,
                        ops, slotTail, posMap, erased, dirtyBounds, dependsOn,
                        toErase);
      changed = true;
    }

    for (Operation* member : toErase) {
      member->erase();
    }
    winStart = winEnd;
  }
  return changed;
}

void asapReorderBlockWindows(Block& block, unsigned blockSize,
                             uint64_t maxLiveBytes) {
  SmallVector<Operation*> ops;
  ops.reserve(block.getOperations().size());
  DenseMap<Operation*, int64_t> posMap;
  for (Operation& op : block.without_terminator()) {
    posMap[&op] = static_cast<int64_t>(ops.size());
    ops.push_back(&op);
  }
  const int64_t numOps = static_cast<int64_t>(ops.size());
  if (numOps < 2) {
    sinkEmptyTensorsInBlock(block);
    return;
  }

  DenseMap<Value, unsigned> remainingUsers;
  DenseMap<Value, uint64_t> trackedBytes;
  DenseMap<Operation*, uint64_t> opAllocBytes;
  DenseMap<Operation*, SmallVector<Value>> opTrackedOperands;
  int64_t curLiveBytes = 0;

  if (maxLiveBytes > 0) {
    for (Operation* cur : ops) {
      if (isScaffoldingOp(cur)) continue;
      for (Value res : cur->getResults()) {
        uint64_t bytes = computeTensorBytes(res.getType());
        if (bytes == 0) continue;
        DenseSet<Operation*> userAncs;
        collectDirectAndSlicedUserAncestors(res, &block, userAncs);
        if (userAncs.empty()) continue;
        opAllocBytes[cur] += bytes;
        trackedBytes[res] = bytes;
        remainingUsers[res] = static_cast<unsigned>(userAncs.size());
        for (Operation* anc : userAncs) {
          opTrackedOperands[anc].push_back(res);
        }
      }
    }
  }

  auto applyOpLiveState = [&](Operation* op) {
    if (maxLiveBytes == 0) return;
    curLiveBytes += static_cast<int64_t>(opAllocBytes.lookup(op));
    if (auto it = opTrackedOperands.find(op); it != opTrackedOperands.end()) {
      for (Value v : it->second) {
        if (--remainingUsers[v] == 0) {
          curLiveBytes -= static_cast<int64_t>(trackedBytes[v]);
        }
      }
    }
    curLiveBytes = std::max<int64_t>(0, curLiveBytes);
  };

  for (int64_t winStart = 0; winStart < numOps;) {
    int64_t winEnd = findWindowEnd(ops, winStart, blockSize);
    if (winEnd == winStart) {
      applyOpLiveState(ops[winStart]);
      ++winStart;
      continue;
    }
    const int64_t w = winEnd - winStart;
    if (w < 2) {
      applyOpLiveState(ops[winStart]);
    } else {
      SmallVector<int64_t> asapLevel(w, 0);
      SmallVector<SmallVector<int64_t>> succs(w);
      SmallVector<unsigned> inDegree(w, 0);
      for (int64_t j = 0; j < w; ++j) {
        Operation* cur = ops[winStart + j];
        bool scaffolding = isScaffoldingOp(cur);
        int64_t maxDep = -1;
        DenseSet<int64_t> seenPreds;
        for (Value v : cur->getOperands()) {
          if (Operation* defOp = v.getDefiningOp()) {
            if (Operation* anc = findAncestorInBlock(defOp, &block)) {
              int64_t d = posMap.lookup(anc) - winStart;
              if (d >= 0 && d < j) {
                maxDep = std::max(maxDep, asapLevel[d]);
                if (seenPreds.insert(d).second) {
                  succs[d].push_back(j);
                  ++inDegree[j];
                }
              }
            }
          }
        }
        if (scaffolding) {
          asapLevel[j] = maxDep < 0 ? 0 : maxDep;
        } else {
          asapLevel[j] = maxDep < 0 ? 1 : (maxDep + 1);
        }
      }

      SmallVector<int64_t> scheduledOrder;
      scheduledOrder.reserve(w);
      if (maxLiveBytes == 0) {
        SmallVector<std::pair<int64_t, int64_t>> order;
        order.reserve(w);
        for (int64_t j = 0; j < w; ++j) order.emplace_back(asapLevel[j], j);
        std::stable_sort(order.begin(), order.end());
        for (const auto& [lvl, idx] : order) scheduledOrder.push_back(idx);
      } else {
        // Memory-bounded ASAP list scheduling across the full block: prefer
        // lowest (asapLevel, idx) whenever total live bytes remain <=
        // maxLiveBytes; otherwise pick the ready op with minimum net live-byte
        // delta to drain active intermediates.
        SmallVector<int64_t> ready;
        for (int64_t j = 0; j < w; ++j) {
          if (inDegree[j] == 0) ready.push_back(j);
        }

        while (!ready.empty()) {
          auto netDelta = [&](int64_t j) -> int64_t {
            Operation* op = ops[winStart + j];
            int64_t delta = static_cast<int64_t>(opAllocBytes.lookup(op));
            if (auto it = opTrackedOperands.find(op);
                it != opTrackedOperands.end()) {
              for (Value v : it->second) {
                if (remainingUsers[v] == 1) {
                  delta -= static_cast<int64_t>(trackedBytes[v]);
                }
              }
            }
            return delta;
          };

          size_t bestIdx = 0;
          bool foundWithinBudget = false;
          for (size_t k = 0; k < ready.size(); ++k) {
            int64_t cand = ready[k];
            int64_t delta = netDelta(cand);
            if (curLiveBytes + delta <= static_cast<int64_t>(maxLiveBytes)) {
              if (!foundWithinBudget ||
                  std::make_pair(asapLevel[cand], cand) <
                      std::make_pair(asapLevel[ready[bestIdx]],
                                     ready[bestIdx])) {
                bestIdx = k;
                foundWithinBudget = true;
              }
            }
          }
          if (!foundWithinBudget) {
            int64_t bestDelta = netDelta(ready[0]);
            for (size_t k = 1; k < ready.size(); ++k) {
              int64_t cand = ready[k];
              int64_t delta = netDelta(cand);
              if (delta < bestDelta ||
                  (delta == bestDelta &&
                   std::make_pair(asapLevel[cand], cand) <
                       std::make_pair(asapLevel[ready[bestIdx]],
                                      ready[bestIdx]))) {
                bestIdx = k;
                bestDelta = delta;
              }
            }
          }

          int64_t chosen = ready[bestIdx];
          ready[bestIdx] = ready.back();
          ready.pop_back();

          applyOpLiveState(ops[winStart + chosen]);

          scheduledOrder.push_back(chosen);
          for (int64_t s : succs[chosen]) {
            if (--inDegree[s] == 0) ready.push_back(s);
          }
        }
      }

      bool alreadySorted = true;
      for (int64_t j = 0; j < w; ++j) {
        if (scheduledOrder[j] != j) {
          alreadySorted = false;
          break;
        }
      }
      if (!alreadySorted) {
        Block::iterator insertIt = std::next(ops[winEnd - 1]->getIterator());
        for (int64_t localIdx : scheduledOrder) {
          ops[winStart + localIdx]->moveBefore(&block, insertIt);
        }
      }
    }
    winStart = winEnd;
  }
  sinkEmptyTensorsInBlock(block);
}

struct HorizontalFuse : public impl::HorizontalFuseBase<HorizontalFuse> {
  using impl::HorizontalFuseBase<HorizontalFuse>::HorizontalFuseBase;

  void runOnOperation() override {
    getOperation()->walk([&](Block* block) {
      if (llvm::isa_and_nonnull<FusedKernelOp, BatchedFusedKernelOp>(
              block->getParentOp())) {
        return;
      }
      if (crossBlock) {
        // Reserve 1/3 batching headroom under maxLiveBytes so
        // batchWindowPassInBlock can still form gridDim.y batches without
        // breaching the horizontal live-memory budget.
        uint64_t asapLiveBudget = (maxLiveBytes * 2) / 3;
        asapReorderBlockWindows(*block, blockSize, asapLiveBudget);
      }
      while (fuseWindowPassInBlock(*block, blockSize, maxInstructions,
                                   maxLiveValues, maxOperands, maxBatchOps,
                                   crossBlock)) {
      }
      if (crossBlock) {
        while (batchWindowPassInBlock(*block, blockSize, maxBatchOps,
                                      maxLiveBytes)) {
        }
      }
      sinkEmptyTensorsInBlock(*block);
    });
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
