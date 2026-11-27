#include "lib/Dialect/CeriumGPU/Transforms/FusionUtils.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/DenseSet.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallPtrSet.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"              // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

bool isIdentityLimbIndices(DenseI32ArrayAttr attr, int64_t numLimbs) {
  if (!attr || attr.empty()) return true;
  if (static_cast<int64_t>(attr.size()) != numLimbs) return false;
  for (int64_t i = 0; i < numLimbs; ++i) {
    if (attr[i] != i) return false;
  }
  return true;
}

bool KernelMetadata::isCompatibleWith(const KernelMetadata& other) const {
  bool limbsMatch = limbIndices == other.limbIndices ||
                    (isIdentityLimbIndices(limbIndices, numLimbs) &&
                     isIdentityLimbIndices(other.limbIndices, other.numLimbs));
  return numLimbs == other.numLimbs && degree == other.degree && limbsMatch &&
         partitionId == other.partitionId &&
         partitionSize == other.partitionSize;
}

bool isFusibleElementwiseOp(Operation* op) {
  if (!op || op->getNumResults() == 0) {
    return false;
  }
  if (!llvm::isa<AddOp, SubOp, NegOp, MulOp, MulPlainOp, MulScalarOp,
                 AddScalarOp, SubScalarOp, MulPeriodicOp, MadOp, PmuOp,
                 RotateLimbsOp, FusedKernelOp>(op)) {
    return false;
  }
  return llvm::all_of(op->getResultTypes(), [](Type t) {
    auto rtt = llvm::dyn_cast<RankedTensorType>(t);
    return rtt && rtt.getRank() == 2 && rtt.hasStaticShape() &&
           rtt.getElementType().isInteger(32);
  });
}

std::optional<KernelMetadata> extractKernelMetadata(Operation* op) {
  if (!isFusibleElementwiseOp(op)) {
    return std::nullopt;
  }
  auto rtt = llvm::cast<RankedTensorType>(op->getResult(0).getType());
  KernelMetadata meta;
  meta.numLimbs = rtt.getDimSize(0);
  meta.degree = rtt.getDimSize(1);
  meta.limbIndices = op->getAttrOfType<DenseI32ArrayAttr>("limb_indices");
  meta.partitionId = op->getAttrOfType<IntegerAttr>("partition_id");
  meta.partitionSize = op->getAttrOfType<IntegerAttr>("partition_size");
  return meta;
}

namespace {

unsigned getBodyOpWeight(Operation* op) {
  return llvm::TypeSwitch<Operation*, unsigned>(op)
      .Case<AddModOp, SubModOp, NegModOp, AddLazyOp, SubLazyOp, NegLazyOp>(
          [](auto) { return 1; })
      .Case<MulLazyOp, MadLazyOp, PmuLazyOp>([](auto) { return 2; })
      .Case<BarrettReduceOp>([](auto) { return 4; })
      .Case<arith::ExtUIOp, arith::ConstantOp>([](auto) { return 0; })
      .Default([](Operation*) { return 1; });
}

unsigned getRegSlots(Value v) {
  if (Operation* def = v.getDefiningOp();
      def && llvm::isa<arith::ConstantOp>(def)) {
    return 0;
  }
  if (auto intTy = llvm::dyn_cast<IntegerType>(v.getType())) {
    return intTy.getWidth() > 32 ? 2 : 1;
  }
  return 1;
}

}  // namespace

unsigned computeWeightedCost(Operation* op) {
  return llvm::TypeSwitch<Operation*, unsigned>(op)
      .Case<AddOp, SubOp, NegOp>([](auto) { return 1; })
      .Case<AddScalarOp, SubScalarOp, MulScalarOp, MulOp, MulPlainOp,
            MulPeriodicOp, MadOp, PmuOp>([](auto) { return 2; })
      .Case<RotateLimbsOp>([](auto) { return 3; })
      .Case<FusedKernelOp>([](FusedKernelOp fk) {
        unsigned cost = 0;
        for (Operation& inner : fk.getBody().front().without_terminator()) {
          cost += getBodyOpWeight(&inner);
        }
        for (unsigned i = 0; i < fk.getNumResults(); ++i) {
          if (fk.getTailRotStepForOutput(i).has_value()) {
            cost += 3;
          }
        }
        return cost;
      })
      .Default([](Operation*) { return 0; });
}

unsigned countScalarOps(Operation* op) { return computeWeightedCost(op); }

unsigned computePeakLiveValues(Block& body, ValueRange yieldValues) {
  SmallVector<Value> effectiveYields(yieldValues.begin(), yieldValues.end());
  if (effectiveYields.empty() && !body.empty()) {
    if (auto y = llvm::dyn_cast<YieldOp>(&body.back())) {
      effectiveYields.assign(y.getValues().begin(), y.getValues().end());
    }
  }

  DenseMap<Value, int64_t> lastUse;
  int64_t numOps = 0;
  for (Operation& op : body.without_terminator()) {
    for (Value operand : op.getOperands()) {
      lastUse[operand] = numOps;
    }
    ++numOps;
  }
  for (Value yv : effectiveYields) {
    lastUse[yv] = numOps;
  }

  unsigned live = 0;
  for (BlockArgument arg : body.getArguments()) {
    if (lastUse.contains(arg)) {
      live += getRegSlots(arg);
    }
  }
  unsigned peak = live;

  int64_t opIdx = 0;
  for (Operation& op : body.without_terminator()) {
    for (Value res : op.getResults()) {
      if (lastUse.contains(res)) {
        live += getRegSlots(res);
      }
    }
    peak = std::max(peak, live);
    llvm::SmallPtrSet<Value, 4> freed;
    for (Value operand : op.getOperands()) {
      if (freed.insert(operand).second) {
        auto it = lastUse.find(operand);
        if (it != lastUse.end() && it->second == opIdx) {
          live -= getRegSlots(operand);
        }
      }
    }
    ++opIdx;
  }
  return peak;
}

unsigned countMergedOperands(Operation* producer, Operation* consumer,
                             ArrayRef<unsigned> keepProdOutputs) {
  llvm::DenseSet<std::pair<Value, int32_t>> uniqueInputs;
  SmallVector<std::pair<Value, int32_t>> opInputs;
  collectDpsInputsWithPeriods(producer, opInputs);
  for (const auto& [val, period] : opInputs) {
    uniqueInputs.insert({val, period});
  }
  opInputs.clear();
  collectDpsInputsWithPeriods(consumer, opInputs);
  for (const auto& [val, period] : opInputs) {
    if (val.getDefiningOp() == producer) {
      continue;
    }
    uniqueInputs.insert({val, period});
  }
  return static_cast<unsigned>(uniqueInputs.size() + keepProdOutputs.size() +
                               consumer->getNumResults());
}

void collectDpsInputsWithPeriods(
    Operation* op, SmallVectorImpl<std::pair<Value, int32_t>>& inputs) {
  if (auto mp = llvm::dyn_cast<MulPeriodicOp>(op)) {
    inputs.emplace_back(mp.getCt(), 0);
    inputs.emplace_back(mp.getPt(), mp.getPeriod());
    return;
  }
  if (auto fk = llvm::dyn_cast<FusedKernelOp>(op)) {
    for (auto [idx, val] : llvm::enumerate(fk.getInputs())) {
      inputs.emplace_back(val, fk.getInputPeriod(idx));
    }
    return;
  }
  auto dps = llvm::cast<DestinationStyleOpInterface>(op);
  for (Value val : dps.getDpsInputs()) {
    inputs.emplace_back(val, 0);
  }
}

void collectDpsInputs(Operation* op, SmallVectorImpl<Value>& inputs) {
  SmallVector<std::pair<Value, int32_t>> withPeriods;
  collectDpsInputsWithPeriods(op, withPeriods);
  inputs.reserve(inputs.size() + withPeriods.size());
  for (const auto& [val, period] : withPeriods) {
    (void)period;
    inputs.push_back(val);
  }
}

void collectDpsInits(Operation* op, SmallVectorImpl<Value>& outs) {
  auto dps = llvm::cast<DestinationStyleOpInterface>(op);
  for (OpOperand& init : dps.getDpsInitsMutable()) {
    outs.push_back(init.get());
  }
}

void hoistSafeEmptyInits(ValueRange outs, Operation* op) {
  Block* targetBlock = op->getBlock();
  for (Value out : outs) {
    auto emptyOp = out.getDefiningOp<tensor::EmptyOp>();
    if (!emptyOp || !emptyOp.getOperands().empty()) {
      continue;
    }
    if (emptyOp->getBlock() == targetBlock && !emptyOp->isBeforeInBlock(op)) {
      emptyOp->moveBefore(op);
    }
  }
}

FusedKernelBuilder::FusedKernelBuilder() {
  body_ = &bodyRegion_.emplaceBlock();
}

Value FusedKernelBuilder::addOrGetInput(Value tensorVal, int32_t period) {
  auto key = std::make_pair(tensorVal, period);
  if (auto it = inputToBlockArg_.find(key); it != inputToBlockArg_.end()) {
    return it->second;
  }
  Type i32Type = IntegerType::get(tensorVal.getContext(), 32);
  Value arg = body_->addArgument(i32Type, tensorVal.getLoc());
  inputs_.push_back(tensorVal);
  inputPeriods_.push_back(period);
  inputToBlockArg_[key] = arg;
  return arg;
}

void FusedKernelBuilder::preRegisterInputs(Operation* op, Operation* producer) {
  SmallVector<std::pair<Value, int32_t>> opInputs;
  collectDpsInputsWithPeriods(op, opInputs);
  bool splicedProducer = false;
  for (const auto& [val, period] : opInputs) {
    if (producer && val.getDefiningOp() == producer) {
      if (!splicedProducer) {
        SmallVector<std::pair<Value, int32_t>> prodInputs;
        collectDpsInputsWithPeriods(producer, prodInputs);
        for (const auto& [pVal, pPeriod] : prodInputs) {
          addOrGetInput(pVal, pPeriod);
        }
        splicedProducer = true;
      }
      continue;
    }
    addOrGetInput(val, period);
  }
}

Value FusedKernelBuilder::resolveScalar(
    Value v, int32_t period, const DenseMap<Value, Value>* inlineMap) {
  if (inlineMap) {
    if (auto it = inlineMap->find(v); it != inlineMap->end()) {
      assert(period == 0 &&
             "cannot inline producer output into a periodic input slot");
      return it->second;
    }
  }
  return addOrGetInput(v, period);
}

Value FusedKernelBuilder::addElementaryOp(
    Operation* op, ImplicitLocOpBuilder& b,
    const DenseMap<Value, Value>* inlineMap, bool appendOutput) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(body_);
  b.setLoc(op->getLoc());

  Value outInit;
  Value scalarRes;
  bool isTailRot = false;
  int32_t tailRotStep = 0;

  if (auto addOp = llvm::dyn_cast<AddOp>(op)) {
    Value lhs = resolveScalar(addOp.getLhs(), 0, inlineMap);
    Value rhs = resolveScalar(addOp.getRhs(), 0, inlineMap);
    scalarRes = AddModOp::create(b, b.getI32Type(), lhs, rhs);
    outInit = addOp.getOut();
  } else if (auto subOp = llvm::dyn_cast<SubOp>(op)) {
    Value lhs = resolveScalar(subOp.getLhs(), 0, inlineMap);
    Value rhs = resolveScalar(subOp.getRhs(), 0, inlineMap);
    scalarRes = SubModOp::create(b, b.getI32Type(), lhs, rhs);
    outInit = subOp.getOut();
  } else if (auto negOp = llvm::dyn_cast<NegOp>(op)) {
    Value src = resolveScalar(negOp.getSrc(), 0, inlineMap);
    scalarRes = NegModOp::create(b, b.getI32Type(), src);
    outInit = negOp.getOut();
  } else if (auto mulOp = llvm::dyn_cast<MulOp>(op)) {
    Value lhs = resolveScalar(mulOp.getLhs(), 0, inlineMap);
    Value rhs = resolveScalar(mulOp.getRhs(), 0, inlineMap);
    Value lazy = MulLazyOp::create(b, b.getI64Type(), lhs, rhs);
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = mulOp.getOut();
  } else if (auto mpOp = llvm::dyn_cast<MulPlainOp>(op)) {
    Value ct = resolveScalar(mpOp.getCt(), 0, inlineMap);
    Value pt = resolveScalar(mpOp.getPt(), 0, inlineMap);
    Value lazy = MulLazyOp::create(b, b.getI64Type(), ct, pt);
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = mpOp.getOut();
  } else if (auto msOp = llvm::dyn_cast<MulScalarOp>(op)) {
    Value src = resolveScalar(msOp.getSrc(), 0, inlineMap);
    Value scalar = resolveScalar(msOp.getScalar(), 0, inlineMap);
    Value lazy = MulLazyOp::create(b, b.getI64Type(), src, scalar);
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = msOp.getOut();
  } else if (auto asOp = llvm::dyn_cast<AddScalarOp>(op)) {
    Value src = resolveScalar(asOp.getSrc(), 0, inlineMap);
    Value scalar = resolveScalar(asOp.getScalar(), 0, inlineMap);
    scalarRes = AddModOp::create(b, b.getI32Type(), src, scalar);
    outInit = asOp.getOut();
  } else if (auto ssOp = llvm::dyn_cast<SubScalarOp>(op)) {
    Value src = resolveScalar(ssOp.getSrc(), 0, inlineMap);
    Value scalar = resolveScalar(ssOp.getScalar(), 0, inlineMap);
    scalarRes = SubModOp::create(b, b.getI32Type(), src, scalar);
    outInit = ssOp.getOut();
  } else if (auto mperOp = llvm::dyn_cast<MulPeriodicOp>(op)) {
    Value ct = resolveScalar(mperOp.getCt(), 0, inlineMap);
    Value pt = resolveScalar(mperOp.getPt(), mperOp.getPeriod(), inlineMap);
    Value lazy = MulLazyOp::create(b, b.getI64Type(), ct, pt);
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = mperOp.getOut();
  } else if (auto madOp = llvm::dyn_cast<MadOp>(op)) {
    Value a = resolveScalar(madOp.getA(), 0, inlineMap);
    Value bv = resolveScalar(madOp.getB(), 0, inlineMap);
    Value acc32 = resolveScalar(madOp.getAcc(), 0, inlineMap);
    Value acc64 = arith::ExtUIOp::create(b, b.getI64Type(), acc32);
    Value lazy = MadLazyOp::create(b, b.getI64Type(), a, bv, acc64);
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = madOp.getOut();
  } else if (auto pmuOp = llvm::dyn_cast<PmuOp>(op)) {
    Value acc32 = resolveScalar(pmuOp.getAcc(), 0, inlineMap);
    Value poly = resolveScalar(pmuOp.getPoly(), 0, inlineMap);
    Value acc64 = arith::ExtUIOp::create(b, b.getI64Type(), acc32);
    Value lazy = PmuLazyOp::create(b, b.getI64Type(), poly, acc64,
                                   pmuOp.getAuxLimbIndicesAttr());
    scalarRes = BarrettReduceOp::create(b, b.getI32Type(), lazy);
    outInit = pmuOp.getOut();
  } else if (auto rotOp = llvm::dyn_cast<RotateLimbsOp>(op)) {
    scalarRes = resolveScalar(rotOp.getSrc(), 0, inlineMap);
    outInit = rotOp.getOut();
    isTailRot = true;
    tailRotStep = rotOp.getRotStep();
  } else {
    llvm_unreachable("unexpected op in FusedKernelBuilder::addElementaryOp");
  }

  if (appendOutput) {
    outs_.push_back(outInit);
    hasTailRot_.push_back(isTailRot);
    tailRotSteps_.push_back(tailRotStep);
    yieldValues_.push_back(scalarRes);
  }
  return scalarRes;
}

void FusedKernelBuilder::appendFusedKernel(
    FusedKernelOp fk, ImplicitLocOpBuilder& b,
    ArrayRef<unsigned> keepOutputIndices,
    const DenseMap<Value, Value>* inlineMap,
    SmallVectorImpl<Value>* allScalarResults) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(body_);

  IRMapping mapping;
  Block& srcBlock = fk.getBody().front();
  for (auto [idx, inputVal] : llvm::enumerate(fk.getInputs())) {
    Value scalarArg =
        resolveScalar(inputVal, fk.getInputPeriod(idx), inlineMap);
    mapping.map(srcBlock.getArgument(idx), scalarArg);
  }

  for (Operation& inner : srcBlock.without_terminator()) {
    b.clone(inner, mapping);
  }

  auto yieldOp = llvm::cast<YieldOp>(srcBlock.getTerminator());
  if (allScalarResults) {
    allScalarResults->clear();
    allScalarResults->reserve(yieldOp.getValues().size());
    for (Value v : yieldOp.getValues()) {
      allScalarResults->push_back(mapping.lookupOrDefault(v));
    }
  }

  for (unsigned idx : keepOutputIndices) {
    outs_.push_back(fk.getOuts()[idx]);
    std::optional<int32_t> step = fk.getTailRotStepForOutput(idx);
    hasTailRot_.push_back(step.has_value());
    tailRotSteps_.push_back(step.value_or(0));
    yieldValues_.push_back(mapping.lookupOrDefault(yieldOp.getValues()[idx]));
  }
}

FusedKernelOp FusedKernelBuilder::build(ImplicitLocOpBuilder& b, Location loc,
                                        const KernelMetadata& meta) {
  DenseI32ArrayAttr inputPeriodsAttr;
  if (llvm::any_of(inputPeriods_, [](int32_t p) { return p > 0; })) {
    inputPeriodsAttr = b.getDenseI32ArrayAttr(inputPeriods_);
  }

  DenseBoolArrayAttr hasTailRotAttr;
  DenseI32ArrayAttr tailRotStepsAttr;
  if (llvm::any_of(hasTailRot_, [](bool flag) { return flag; })) {
    hasTailRotAttr = b.getDenseBoolArrayAttr(hasTailRot_);
    tailRotStepsAttr = b.getDenseI32ArrayAttr(tailRotSteps_);
  }

  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(body_);
    YieldOp::create(b, loc, yieldValues_);
  }

  auto fk = FusedKernelOp::create(
      b, loc, inputs_, outs_, meta.limbIndices, inputPeriodsAttr,
      hasTailRotAttr, tailRotStepsAttr, meta.partitionId, meta.partitionSize);
  fk.getBody().takeBody(bodyRegion_);
  hoistSafeEmptyInits(outs_, fk.getOperation());
  return fk;
}

void assignMissingKeyLevelsIfMultiLevel(Operation* root) {
  if (!root) return;
  llvm::DenseMap<std::pair<int32_t, int32_t>, int64_t> firstLevelByKey;
  bool needsLeveledEvks = false;

  auto getNumLimbs = [](Value v) -> int64_t {
    if (auto ty = llvm::dyn_cast<RankedTensorType>(v.getType())) {
      return ty.getDimSize(0);
    }
    return ShapedType::kDynamic;
  };

  auto recordKey = [&](int32_t kind, int32_t step, int64_t level,
                       IntegerAttr keyLevelAttr) {
    if (keyLevelAttr) {
      needsLeveledEvks = true;
      return;
    }
    auto key = std::make_pair(kind, step);
    auto it = firstLevelByKey.find(key);
    if (it == firstLevelByKey.end()) {
      firstLevelByKey.try_emplace(key, level);
    } else if (it->second != level) {
      needsLeveledEvks = true;
    }
  };

  root->walk([&](Operation* op) {
    if (needsLeveledEvks) return WalkResult::interrupt();
    if (llvm::isa<BootstrapOp, BsgsMulAccOp>(op)) {
      needsLeveledEvks = true;
      return WalkResult::interrupt();
    }
    if (auto relin = llvm::dyn_cast<RelinearizeOp>(op)) {
      recordKey(0, 0, getNumLimbs(relin.getD0()), relin.getKeyLevelAttr());
    } else if (auto rot = llvm::dyn_cast<RotateOp>(op)) {
      int32_t step = rot.getRotStep();
      recordKey(step == 0 ? 2 : 1, step, getNumLimbs(rot.getC0()),
                rot.getKeyLevelAttr());
    } else if (auto hoisted = llvm::dyn_cast<HoistedRotateOp>(op)) {
      int64_t lvl = getNumLimbs(hoisted.getC0());
      for (int32_t step : hoisted.getRotSteps()) {
        recordKey(6, -step, lvl, hoisted.getKeyLevelAttr());
      }
    } else if (auto rotMulAcc = llvm::dyn_cast<RotMulAccOp>(op)) {
      int64_t lvl = getNumLimbs(rotMulAcc.getC0());
      for (int32_t step : rotMulAcc.getRotSteps()) {
        if (step != 0) recordKey(1, step, lvl, rotMulAcc.getKeyLevelAttr());
      }
    } else if (auto mulRotAcc = llvm::dyn_cast<MulRotAccOp>(op)) {
      int64_t lvl = getNumLimbs(mulRotAcc.getC0());
      for (int32_t step : mulRotAcc.getRotSteps()) {
        if (step != 0) recordKey(1, step, lvl, mulRotAcc.getKeyLevelAttr());
      }
    } else if (auto rotAcc = llvm::dyn_cast<RotAccOp>(op)) {
      if (!rotAcc.getC0s().empty()) {
        int64_t lvl = getNumLimbs(rotAcc.getC0s().front());
        for (int32_t step : rotAcc.getRotSteps()) {
          if (step != 0) recordKey(1, step, lvl, rotAcc.getKeyLevelAttr());
        }
      }
    } else if (auto conj = llvm::dyn_cast<ConjugateOp>(op)) {
      recordKey(2, 0, getNumLimbs(conj.getC0()), conj.getKeyLevelAttr());
    } else if (auto eph = llvm::dyn_cast<ToEphemeralOp>(op)) {
      recordKey(4, 0, getNumLimbs(eph.getC0()), eph.getKeyLevelAttr());
    } else if (auto ks = llvm::dyn_cast<KeySwitchOp>(op)) {
      recordKey(ks.getKeyKind(), ks.getKeyStep(), getNumLimbs(ks.getSrc()),
                ks.getKeyLevelAttr());
    } else if (auto mul = llvm::dyn_cast<EvkMulOp>(op)) {
      if (mul.getKeyLevelAttr()) needsLeveledEvks = true;
    } else if (auto mad = llvm::dyn_cast<EvkMadOp>(op)) {
      if (mad.getKeyLevelAttr()) needsLeveledEvks = true;
    } else if (auto le = llvm::dyn_cast<LoadEvkOp>(op)) {
      if (le.getKeyLevelAttr()) needsLeveledEvks = true;
    }
    return WalkResult::advance();
  });

  if (!needsLeveledEvks) return;

  Builder builder(root->getContext());
  auto setIfMissing = [&](auto typedOp, Value src) {
    if (typedOp.getKeyLevelAttr()) return;
    int64_t lvl = getNumLimbs(src);
    if (!ShapedType::isDynamic(lvl) && lvl > 0) {
      typedOp.setKeyLevelAttr(
          builder.getI32IntegerAttr(static_cast<int32_t>(lvl)));
    }
  };
  root->walk([&](Operation* op) {
    if (auto relin = llvm::dyn_cast<RelinearizeOp>(op)) {
      setIfMissing(relin, relin.getD0());
    } else if (auto rot = llvm::dyn_cast<RotateOp>(op)) {
      setIfMissing(rot, rot.getC0());
    } else if (auto hoisted = llvm::dyn_cast<HoistedRotateOp>(op)) {
      setIfMissing(hoisted, hoisted.getC0());
    } else if (auto rotMulAcc = llvm::dyn_cast<RotMulAccOp>(op)) {
      setIfMissing(rotMulAcc, rotMulAcc.getC0());
    } else if (auto mulRotAcc = llvm::dyn_cast<MulRotAccOp>(op)) {
      setIfMissing(mulRotAcc, mulRotAcc.getC0());
    } else if (auto rotAcc = llvm::dyn_cast<RotAccOp>(op)) {
      if (!rotAcc.getC0s().empty())
        setIfMissing(rotAcc, rotAcc.getC0s().front());
    } else if (auto conj = llvm::dyn_cast<ConjugateOp>(op)) {
      setIfMissing(conj, conj.getC0());
    } else if (auto eph = llvm::dyn_cast<ToEphemeralOp>(op)) {
      setIfMissing(eph, eph.getC0());
    } else if (auto ks = llvm::dyn_cast<KeySwitchOp>(op)) {
      setIfMissing(ks, ks.getSrc());
    }
  });
}

namespace {

Value emptyLikeTensor(OpBuilder& builder, Location loc, RankedTensorType ty) {
  return tensor::EmptyOp::create(builder, loc, ty.getShape(),
                                 ty.getElementType());
}

std::optional<int64_t> getUniformStride(ArrayRef<int32_t> indices) {
  if (indices.size() <= 1) {
    return int64_t{1};
  }
  int64_t stride = static_cast<int64_t>(indices[1]) - indices[0];
  if (stride <= 0) {
    return std::nullopt;
  }
  for (size_t i = 2; i < indices.size(); ++i) {
    if (static_cast<int64_t>(indices[i]) - indices[i - 1] != stride) {
      return std::nullopt;
    }
  }
  return stride;
}

}  // namespace

SmallVector<KeySwitchSubPart> buildKeySwitchSubParts(
    ArrayRef<std::vector<int32_t>> digits, ArrayRef<int32_t> mainLimbs,
    int64_t degree, Type elemTy, int32_t rescaleLevels, Builder& builder) {
  int64_t outLimbs = static_cast<int64_t>(mainLimbs.size()) - rescaleLevels;
  SmallVector<KeySwitchSubPart> subParts;
  for (size_t origIdx = 0; origIdx < digits.size(); ++origIdx) {
    SmallVector<int32_t> parLocal;
    SmallVector<int32_t> dropLocal;
    for (int32_t localIdx : digits[origIdx]) {
      if (localIdx < outLimbs) {
        parLocal.push_back(localIdx);
      } else {
        dropLocal.push_back(localIdx);
      }
    }
    auto pushPart = [&](ArrayRef<int32_t> local, int64_t offsetInOrig,
                        bool inDrop) {
      if (local.empty()) return;
      KeySwitchSubPart sp;
      sp.origPartIdx = origIdx;
      sp.offsetInOrigPart = offsetInOrig;
      sp.inDrop = inDrop;
      sp.localIndices.assign(local.begin(), local.end());
      sp.globalLimbs.reserve(local.size());
      for (int32_t l : local) {
        sp.globalLimbs.push_back(mainLimbs[l]);
      }
      sp.type = RankedTensorType::get(
          {static_cast<int64_t>(local.size()), degree}, elemTy);
      sp.localAttr = builder.getDenseI32ArrayAttr(sp.localIndices);
      sp.globalAttr = builder.getDenseI32ArrayAttr(sp.globalLimbs);
      subParts.push_back(std::move(sp));
    };
    pushPart(parLocal, /*offsetInOrig=*/0, /*inDrop=*/false);
    pushPart(dropLocal, /*offsetInOrig=*/static_cast<int64_t>(parLocal.size()),
             /*inDrop=*/true);
  }
  return subParts;
}

Value extractPartitionFromMain(OpBuilder& builder, Location loc,
                               Value mainTensor, int64_t degree,
                               ArrayRef<int32_t> localIndices) {
  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult degAttr = builder.getIndexAttr(degree);
  OpFoldResult one = builder.getIndexAttr(1);
  auto mainTy = llvm::cast<RankedTensorType>(mainTensor.getType());
  int64_t numRows = static_cast<int64_t>(localIndices.size());
  auto partTy =
      RankedTensorType::get({numRows, degree}, mainTy.getElementType());
  if (std::optional<int64_t> stride = getUniformStride(localIndices)) {
    return tensor::ExtractSliceOp::create(
        builder, loc, partTy, mainTensor,
        SmallVector<OpFoldResult>{builder.getIndexAttr(localIndices.front()),
                                  zero},
        SmallVector<OpFoldResult>{builder.getIndexAttr(numRows), degAttr},
        SmallVector<OpFoldResult>{builder.getIndexAttr(*stride), one});
  }
  Value slice = emptyLikeTensor(builder, loc, partTy);
  auto rowTy = RankedTensorType::get({1, degree}, mainTy.getElementType());
  for (int64_t idx = 0; idx < numRows; ++idx) {
    Value row = tensor::ExtractSliceOp::create(
        builder, loc, rowTy, mainTensor,
        SmallVector<OpFoldResult>{builder.getIndexAttr(localIndices[idx]),
                                  zero},
        SmallVector<OpFoldResult>{one, degAttr},
        SmallVector<OpFoldResult>{one, one});
    slice = tensor::InsertSliceOp::create(
        builder, loc, row, slice,
        SmallVector<OpFoldResult>{builder.getIndexAttr(idx), zero},
        SmallVector<OpFoldResult>{one, degAttr},
        SmallVector<OpFoldResult>{one, one});
  }
  return slice;
}

Value insertPartitionIntoMain(OpBuilder& builder, Location loc, Value sliceVal,
                              Value mainTensor, int64_t degree,
                              ArrayRef<int32_t> localIndices) {
  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult degAttr = builder.getIndexAttr(degree);
  OpFoldResult one = builder.getIndexAttr(1);
  int64_t numRows = static_cast<int64_t>(localIndices.size());
  if (std::optional<int64_t> stride = getUniformStride(localIndices)) {
    return tensor::InsertSliceOp::create(
        builder, loc, sliceVal, mainTensor,
        SmallVector<OpFoldResult>{builder.getIndexAttr(localIndices.front()),
                                  zero},
        SmallVector<OpFoldResult>{builder.getIndexAttr(numRows), degAttr},
        SmallVector<OpFoldResult>{builder.getIndexAttr(*stride), one});
  }
  auto elemTy =
      llvm::cast<RankedTensorType>(mainTensor.getType()).getElementType();
  auto rowTy = RankedTensorType::get({1, degree}, elemTy);
  for (int64_t idx = 0; idx < numRows; ++idx) {
    Value row = tensor::ExtractSliceOp::create(
        builder, loc, rowTy, sliceVal,
        SmallVector<OpFoldResult>{builder.getIndexAttr(idx), zero},
        SmallVector<OpFoldResult>{one, degAttr},
        SmallVector<OpFoldResult>{one, one});
    mainTensor = tensor::InsertSliceOp::create(
        builder, loc, row, mainTensor,
        SmallVector<OpFoldResult>{builder.getIndexAttr(localIndices[idx]),
                                  zero},
        SmallVector<OpFoldResult>{one, degAttr},
        SmallVector<OpFoldResult>{one, one});
  }
  return mainTensor;
}

void emitKeySwitchModDownAndRescale(
    OpBuilder& builder, Location loc, RankedTensorType srcTy,
    ArrayRef<int32_t> mainLimbs, ArrayRef<int32_t> auxLimbs,
    ArrayRef<KeySwitchSubPart> subParts, ArrayRef<Value> accSub0,
    ArrayRef<Value> accSub1, Value accAux0, Value accAux1, Value foldPoly0,
    Value foldPoly1, Value out0, Value out1, int32_t rescaleLevels,
    IntegerAttr partId, IntegerAttr partSize, SmallVectorImpl<Value>& results) {
  int64_t degree = srcTy.getDimSize(1);
  Type elemTy = srcTy.getElementType();
  int64_t totalMain = static_cast<int64_t>(mainLimbs.size());
  int64_t outLimbs = totalMain - rescaleLevels;
  auto outTy = RankedTensorType::get({outLimbs, degree}, elemTy);

  SmallVector<int32_t> parOutLimbs(mainLimbs.begin(),
                                   mainLimbs.begin() + outLimbs);
  SmallVector<int32_t> dropLimbs(mainLimbs.begin() + outLimbs, mainLimbs.end());
  DenseI32ArrayAttr parOutLimbsAttr = builder.getDenseI32ArrayAttr(parOutLimbs);
  DenseI32ArrayAttr auxLimbsAttr = builder.getDenseI32ArrayAttr(auxLimbs);

  SmallVector<int32_t> mdAuxLimbs;
  mdAuxLimbs.reserve(dropLimbs.size() + auxLimbs.size());
  mdAuxLimbs.append(dropLimbs.begin(), dropLimbs.end());
  mdAuxLimbs.append(auxLimbs.begin(), auxLimbs.end());
  int64_t extSize = static_cast<int64_t>(auxLimbs.size());
  int64_t mdExtSize = static_cast<int64_t>(mdAuxLimbs.size());
  auto mdAuxTy = RankedTensorType::get({mdExtSize, degree}, elemTy);
  DenseI32ArrayAttr mdAuxLimbsAttr = builder.getDenseI32ArrayAttr(mdAuxLimbs);

  size_t parSubCount = 0;
  size_t singleParIdx = 0;
  for (size_t i = 0; i < subParts.size(); ++i) {
    if (!subParts[i].inDrop) {
      ++parSubCount;
      singleParIdx = i;
    }
  }

  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult degAttr = builder.getIndexAttr(degree);
  OpFoldResult one = builder.getIndexAttr(1);

  results.clear();
  results.reserve(2);
  for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
    ArrayRef<Value> accSub = (polyIdx == 0) ? accSub0 : accSub1;
    Value accAux = (polyIdx == 0) ? accAux0 : accAux1;
    Value foldPoly = (polyIdx == 0) ? foldPoly0 : foldPoly1;
    Value finalOut = (polyIdx == 0) ? out0 : out1;

    SmallVector<Value> foldedSub(subParts.size());
    for (size_t i = 0; i < subParts.size(); ++i) {
      const KeySwitchSubPart& sp = subParts[i];
      if (!foldPoly) {
        foldedSub[i] = accSub[i];
        continue;
      }
      Value foldSlice = (subParts.size() == 1)
                            ? foldPoly
                            : extractPartitionFromMain(builder, loc, foldPoly,
                                                       degree, sp.localIndices);
      foldedSub[i] =
          PmuOp::create(builder, loc, accSub[i], foldSlice,
                        emptyLikeTensor(builder, loc, sp.type), auxLimbsAttr,
                        sp.globalAttr, partId, partSize)
              .getResult()[0];
    }

    Value accParOut;
    if (parSubCount == 1) {
      accParOut = foldedSub[singleParIdx];
    } else {
      accParOut = emptyLikeTensor(builder, loc, outTy);
      for (size_t i = 0; i < subParts.size(); ++i) {
        if (!subParts[i].inDrop) {
          accParOut =
              insertPartitionIntoMain(builder, loc, foldedSub[i], accParOut,
                                      degree, subParts[i].localIndices);
        }
      }
    }

    Value mdExtSrc;
    if (rescaleLevels == 0) {
      mdExtSrc = accAux;
    } else {
      Value extBuf = emptyLikeTensor(builder, loc, mdAuxTy);
      for (size_t i = 0; i < subParts.size(); ++i) {
        if (!subParts[i].inDrop) continue;
        SmallVector<int32_t> shiftedLocal;
        shiftedLocal.reserve(subParts[i].localIndices.size());
        for (int32_t l : subParts[i].localIndices) {
          shiftedLocal.push_back(static_cast<int32_t>(l - outLimbs));
        }
        extBuf = insertPartitionIntoMain(builder, loc, foldedSub[i], extBuf,
                                         degree, shiftedLocal);
      }
      mdExtSrc = tensor::InsertSliceOp::create(
          builder, loc, accAux, extBuf,
          SmallVector<OpFoldResult>{builder.getIndexAttr(rescaleLevels), zero},
          SmallVector<OpFoldResult>{builder.getIndexAttr(extSize), degAttr},
          SmallVector<OpFoldResult>{one, one});
    }

    Value mdIntt = InttOp::create(builder, loc, mdExtSrc,
                                  emptyLikeTensor(builder, loc, mdAuxTy),
                                  mdAuxLimbsAttr, partId, partSize)
                       .getResult()[0];
    Value mdBconv =
        BConvOp::create(builder, loc, mdIntt,
                        emptyLikeTensor(builder, loc, outTy), mdAuxLimbsAttr,
                        parOutLimbsAttr, partId, partSize)
            .getResult()[0];
    Value moddown =
        SudOp::create(builder, loc, accParOut, mdBconv, finalOut,
                      mdAuxLimbsAttr, parOutLimbsAttr, partId, partSize)
            .getResult()[0];
    results.push_back(moddown);
  }
}

}  // namespace mlir::heir::cerium_gpu
