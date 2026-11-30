#include "lib/Dialect/CeriumGPU/Transforms/ExpandBootstrap.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Transforms/FusionUtils.h"
#include "lib/Dialect/CeriumGPU/Utils/BootstrapSchedule.h"
#include "lib/Dialect/CeriumGPU/Utils/KeySwitchDigits.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"             // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"           // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_EXPANDBOOTSTRAP
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

Value emptyLike(PatternRewriter& rewriter, Location loc, RankedTensorType ty) {
  return tensor::EmptyOp::create(rewriter, loc, ty.getShape(),
                                 ty.getElementType())
      .getResult();
}

Value emptyPoly(PatternRewriter& rewriter, Location loc, int64_t limbs,
                int64_t degree, Type elemTy) {
  return emptyLike(rewriter, loc,
                   RankedTensorType::get({limbs, degree}, elemTy));
}

SmallVector<int32_t> resolveMainLimbs(std::optional<ArrayRef<int32_t>> attr,
                                      int64_t count) {
  if (attr) return SmallVector<int32_t>(attr->begin(), attr->end());
  SmallVector<int32_t> out;
  out.reserve(count);
  for (int64_t i = 0; i < count; ++i) out.push_back(static_cast<int32_t>(i));
  return out;
}

DenseI32ArrayAttr makeLimbsAttr(PatternRewriter& rewriter, int64_t count) {
  SmallVector<int32_t> limbs;
  limbs.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    limbs.push_back(static_cast<int32_t>(i));
  }
  return rewriter.getDenseI32ArrayAttr(limbs);
}

std::optional<int64_t> getUniformStride(ArrayRef<int32_t> indices) {
  if (indices.size() <= 1) return int64_t{1};
  int64_t stride = static_cast<int64_t>(indices[1]) - indices[0];
  if (stride <= 0) return std::nullopt;
  for (size_t i = 2; i < indices.size(); ++i) {
    if (static_cast<int64_t>(indices[i]) - indices[i - 1] != stride) {
      return std::nullopt;
    }
  }
  return stride;
}

struct ModUpPartitionInfo {
  SmallVector<int32_t> localIndices;
  SmallVector<int32_t> globalLimbs;
  RankedTensorType type;
  DenseI32ArrayAttr localIndicesAttr;
  DenseI32ArrayAttr globalLimbsAttr;
};

struct ModUpDigit {
  SmallVector<Value> partEvals;
  Value auxEval;
};

struct ModUpResult {
  std::vector<std::vector<int32_t>> rawDigits;
  SmallVector<ModUpPartitionInfo> partitions;
  SmallVector<ModUpDigit> digits;
  SmallVector<int32_t> auxLimbs;
  SmallVector<int32_t> evkAuxLimbs;
};

// Computes ModUp (INTT + BConv + NTT) for each digit of `src`, hoisting
// partition-grouped evaluation slices so EVK accumulations are zero-copy.
FailureOr<ModUpResult> emitModUpDigits(PatternRewriter& rewriter, Location loc,
                                       Operation* diagOp, ParamsAttr params,
                                       Value src, RankedTensorType srcTy,
                                       ArrayRef<int32_t> mainLimbs,
                                       bool aggregation, IntegerAttr partId,
                                       IntegerAttr partSize) {
  int64_t level = srcTy.getDimSize(0);
  int64_t degree = srcTy.getDimSize(1);
  auto plan =
      computeKeySwitchPlan(static_cast<uint32_t>(level), params.getAuxStart(),
                           static_cast<uint32_t>(params.getNumLimbs()),
                           params.getDigitPolicy().getValue(),
                           /*singleLimbDigits=*/false, aggregation);
  if (!plan || plan->dnumLoc == 0 || plan->digits.empty()) {
    return rewriter.notifyMatchFailure(
        diagOp, "failed to compute Cerium keyswitch digit plan");
  }

  ModUpResult modUp;
  modUp.rawDigits = plan->digits;
  modUp.auxLimbs.assign(plan->auxLimbIndices.begin(),
                        plan->auxLimbIndices.end());
  int64_t extSize = static_cast<int64_t>(modUp.auxLimbs.size());
  modUp.evkAuxLimbs.reserve(extSize);
  for (int64_t idx = 0; idx < extSize; ++idx) {
    modUp.evkAuxLimbs.push_back(static_cast<int32_t>(level + idx));
  }

  size_t dnum = plan->digits.size();
  modUp.partitions.resize(dnum);
  for (size_t k = 0; k < dnum; ++k) {
    ModUpPartitionInfo& p = modUp.partitions[k];
    p.localIndices.assign(plan->digits[k].begin(), plan->digits[k].end());
    p.globalLimbs.reserve(p.localIndices.size());
    for (int32_t localIdx : p.localIndices) {
      p.globalLimbs.push_back(mainLimbs[localIdx]);
    }
    p.type = RankedTensorType::get(
        {static_cast<int64_t>(p.localIndices.size()), degree},
        srcTy.getElementType());
    p.localIndicesAttr = rewriter.getDenseI32ArrayAttr(p.localIndices);
    p.globalLimbsAttr = rewriter.getDenseI32ArrayAttr(p.globalLimbs);
  }

  auto auxTy = RankedTensorType::get({extSize, degree}, srcTy.getElementType());
  DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
  DenseI32ArrayAttr auxLimbsAttr =
      rewriter.getDenseI32ArrayAttr(modUp.auxLimbs);

  modUp.digits.reserve(dnum);

  if (plan->dnumLoc == 1 && dnum == 1) {
    Value digitIntt =
        InttOp::create(rewriter, loc, src, emptyLike(rewriter, loc, srcTy),
                       mainLimbsAttr, partId, partSize)
            .getResult()[0];
    Value auxBconv =
        BConvOp::create(rewriter, loc, digitIntt,
                        emptyLike(rewriter, loc, auxTy), mainLimbsAttr,
                        auxLimbsAttr, partId, partSize)
            .getResult()[0];
    Value auxEval =
        NttOp::create(rewriter, loc, auxBconv, emptyLike(rewriter, loc, auxTy),
                      auxLimbsAttr, partId, partSize)
            .getResult()[0];
    ModUpDigit d0;
    d0.partEvals.push_back(src);
    d0.auxEval = auxEval;
    modUp.digits.push_back(std::move(d0));
    return modUp;
  }

  OpFoldResult zero = rewriter.getIndexAttr(0);
  OpFoldResult degAttr = rewriter.getIndexAttr(degree);
  OpFoldResult one = rewriter.getIndexAttr(1);

  for (size_t d = 0; d < dnum; ++d) {
    const ModUpPartitionInfo& digitPart = modUp.partitions[d];
    int64_t digitRows = static_cast<int64_t>(digitPart.localIndices.size());

    SmallVector<int32_t> extLimbs;
    SmallVector<int64_t> compSliceOffsets(dnum, -1);
    int64_t compRows = 0;
    for (size_t k = 0; k < dnum; ++k) {
      if (k == d) continue;
      compSliceOffsets[k] = compRows;
      extLimbs.append(modUp.partitions[k].globalLimbs.begin(),
                      modUp.partitions[k].globalLimbs.end());
      compRows += static_cast<int64_t>(modUp.partitions[k].globalLimbs.size());
    }
    extLimbs.append(modUp.auxLimbs.begin(), modUp.auxLimbs.end());

    auto extTy =
        RankedTensorType::get({static_cast<int64_t>(extLimbs.size()), degree},
                              srcTy.getElementType());
    DenseI32ArrayAttr extLimbsAttr = rewriter.getDenseI32ArrayAttr(extLimbs);

    Value digitEval;
    if (std::optional<int64_t> stride =
            getUniformStride(digitPart.localIndices)) {
      digitEval = tensor::ExtractSliceOp::create(
          rewriter, loc, digitPart.type, src,
          SmallVector<OpFoldResult>{
              rewriter.getIndexAttr(digitPart.localIndices.front()), zero},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(digitRows), degAttr},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(*stride), one});
    } else {
      digitEval = emptyLike(rewriter, loc, digitPart.type);
      auto rowTy = RankedTensorType::get({1, degree}, srcTy.getElementType());
      for (int64_t idx = 0; idx < digitRows; ++idx) {
        Value row = tensor::ExtractSliceOp::create(
            rewriter, loc, rowTy, src,
            SmallVector<OpFoldResult>{
                rewriter.getIndexAttr(digitPart.localIndices[idx]), zero},
            SmallVector<OpFoldResult>{one, degAttr},
            SmallVector<OpFoldResult>{one, one});
        digitEval = tensor::InsertSliceOp::create(
            rewriter, loc, row, digitEval,
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(idx), zero},
            SmallVector<OpFoldResult>{one, degAttr},
            SmallVector<OpFoldResult>{one, one});
      }
    }

    Value digitIntt =
        InttOp::create(rewriter, loc, digitEval,
                       emptyLike(rewriter, loc, digitPart.type),
                       digitPart.globalLimbsAttr, partId, partSize)
            .getResult()[0];
    Value extBconv = BConvOp::create(rewriter, loc, digitIntt,
                                     emptyLike(rewriter, loc, extTy),
                                     digitPart.globalLimbsAttr, extLimbsAttr,
                                     partId, partSize)
                         .getResult()[0];
    Value extEval =
        NttOp::create(rewriter, loc, extBconv, emptyLike(rewriter, loc, extTy),
                      extLimbsAttr, partId, partSize)
            .getResult()[0];

    ModUpDigit modUpDigit;
    modUpDigit.partEvals.resize(dnum);
    for (size_t k = 0; k < dnum; ++k) {
      if (k == d) {
        modUpDigit.partEvals[k] = digitEval;
      } else {
        modUpDigit.partEvals[k] = tensor::ExtractSliceOp::create(
            rewriter, loc, modUp.partitions[k].type, extEval,
            SmallVector<OpFoldResult>{
                rewriter.getIndexAttr(compSliceOffsets[k]), zero},
            SmallVector<OpFoldResult>{
                rewriter.getIndexAttr(modUp.partitions[k].localIndices.size()),
                degAttr},
            SmallVector<OpFoldResult>{one, one});
      }
    }
    modUpDigit.auxEval = tensor::ExtractSliceOp::create(
        rewriter, loc, auxTy, extEval,
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(compRows), zero},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(extSize), degAttr},
        SmallVector<OpFoldResult>{one, one});

    modUp.digits.push_back(std::move(modUpDigit));
  }
  return modUp;
}

struct ExpandHoistedRotateOp : public OpRewritePattern<HoistedRotateOp> {
  using OpRewritePattern<HoistedRotateOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(HoistedRotateOp op,
                                PatternRewriter& rewriter) const override {
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    if (!mod)
      return rewriter.notifyMatchFailure(op, "expected parent ModuleOp");
    auto params =
        mod->getAttrOfType<ParamsAttr>(CeriumGPUDialect::kCeriumGpuParamsAttr);
    if (!params) {
      return rewriter.notifyMatchFailure(
          op, "module missing cerium_gpu.params attribute");
    }

    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree) ||
        level <= 0) {
      return rewriter.notifyMatchFailure(
          op, "hoisted_rotate requires static polynomial shapes");
    }

    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    IntegerAttr keyLevelAttr = op.getKeyLevelAttr();
    Location loc = op.getLoc();

    auto modUpOr = emitModUpDigits(rewriter, loc, op.getOperation(), params,
                                   op.getC1(), srcTy, mainLimbs,
                                   /*aggregation=*/false, partId, partSize);
    if (failed(modUpOr)) return failure();

    DenseI32ArrayAttr auxLimbsAttr =
        rewriter.getDenseI32ArrayAttr(modUpOr->auxLimbs);
    DenseI32ArrayAttr evkAuxLimbsAttr =
        rewriter.getDenseI32ArrayAttr(modUpOr->evkAuxLimbs);
    auto auxTy = RankedTensorType::get(
        {static_cast<int64_t>(modUpOr->auxLimbs.size()), degree},
        srcTy.getElementType());
    size_t dnum = modUpOr->partitions.size();

    SmallVector<Value> replacements;
    replacements.reserve(op.getRotSteps().size() * 2);

    SmallVector<KeySwitchSubPart> subParts = buildKeySwitchSubParts(
        modUpOr->rawDigits, mainLimbs, degree, srcTy.getElementType(),
        /*rescaleLevels=*/0, rewriter);

    // Cerium EvalKeyType::RotationInv = 6 with key_step = -step, folding c0
    // pre-ModDown via cerium_gpu.pmu -> ModDown -> RotateLimbs(+step).
    constexpr int32_t kRotationInvKeyKind = 6;
    for (int32_t step : op.getRotSteps()) {
      int32_t keyStep = -step;
      SmallVector<Value> accPart[2];
      accPart[0].assign(dnum, Value{});
      accPart[1].assign(dnum, Value{});
      SmallVector<Value, 2> accAux(2, Value{});

      for (size_t d = 0; d < dnum; ++d) {
        int32_t digitIdx = static_cast<int32_t>(d);
        const ModUpDigit& digit = modUpOr->digits[d];
        for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
          for (size_t k = 0; k < dnum; ++k) {
            const ModUpPartitionInfo& part = modUpOr->partitions[k];
            Value evkPart =
                LoadEvkOp::create(rewriter, loc, part.type, kRotationInvKeyKind,
                                  keyStep, digitIdx, polyIdx,
                                  part.localIndicesAttr, keyLevelAttr)
                    .getResult();
            if (d == 0) {
              accPart[polyIdx][k] =
                  MulOp::create(rewriter, loc, digit.partEvals[k], evkPart,
                                emptyLike(rewriter, loc, part.type),
                                part.globalLimbsAttr, partId, partSize)
                      .getResult()[0];
            } else {
              accPart[polyIdx][k] =
                  MadOp::create(rewriter, loc, digit.partEvals[k], evkPart,
                                accPart[polyIdx][k],
                                emptyLike(rewriter, loc, part.type),
                                part.globalLimbsAttr, partId, partSize)
                      .getResult()[0];
            }
          }
          Value evkAux = LoadEvkOp::create(
                             rewriter, loc, auxTy, kRotationInvKeyKind, keyStep,
                             digitIdx, polyIdx, evkAuxLimbsAttr, keyLevelAttr)
                             .getResult();
          if (d == 0) {
            accAux[polyIdx] =
                MulOp::create(rewriter, loc, digit.auxEval, evkAux,
                              emptyLike(rewriter, loc, auxTy), auxLimbsAttr,
                              partId, partSize)
                    .getResult()[0];
          } else {
            accAux[polyIdx] =
                MadOp::create(rewriter, loc, digit.auxEval, evkAux,
                              accAux[polyIdx], emptyLike(rewriter, loc, auxTy),
                              auxLimbsAttr, partId, partSize)
                    .getResult()[0];
          }
        }
      }

      SmallVector<Value, 2> md;
      emitKeySwitchModDownAndRescale(
          rewriter, loc, srcTy, mainLimbs, modUpOr->auxLimbs, subParts,
          accPart[0], accPart[1], accAux[0], accAux[1], op.getC0(), Value{},
          emptyLike(rewriter, loc, srcTy), emptyLike(rewriter, loc, srcTy),
          /*rescaleLevels=*/0, partId, partSize, md);
      Value r0 = RotateLimbsOp::create(rewriter, loc, md[0],
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      Value r1 = RotateLimbsOp::create(rewriter, loc, md[1],
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      replacements.push_back(r0);
      replacements.push_back(r1);
    }

    rewriter.replaceOp(op, replacements);
    return success();
  }
};

struct ExpandBsgsMulAccOp : public OpRewritePattern<BsgsMulAccOp> {
  using OpRewritePattern<BsgsMulAccOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BsgsMulAccOp op,
                                PatternRewriter& rewriter) const override {
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    if (!mod)
      return rewriter.notifyMatchFailure(op, "expected parent ModuleOp");
    auto params =
        mod->getAttrOfType<ParamsAttr>(CeriumGPUDialect::kCeriumGpuParamsAttr);
    if (!params) {
      return rewriter.notifyMatchFailure(
          op, "module missing cerium_gpu.params attribute");
    }

    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree) ||
        level <= 0) {
      return rewriter.notifyMatchFailure(
          op, "bsgs_mul_acc requires static polynomial shapes");
    }

    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    IntegerAttr keyLevelAttr =
        rewriter.getI32IntegerAttr(static_cast<int32_t>(level));
    Location loc = op.getLoc();

    // 1. Hoisted baby-step rotations (`baby_step != 0`).
    ArrayRef<int32_t> babySteps = op.getBabySteps();
    ArrayRef<int32_t> giantSteps = op.getGiantSteps();
    SmallVector<int32_t> nonZeroBabies;
    for (int32_t step : babySteps) {
      if (step != 0) nonZeroBabies.push_back(step);
    }

    llvm::DenseMap<int32_t, std::pair<Value, Value>> babyRotated;
    babyRotated[0] = {op.getC0(), op.getC1()};
    if (!nonZeroBabies.empty()) {
      SmallVector<Type> rotTypes(nonZeroBabies.size() * 2, srcTy);
      auto hoisted = HoistedRotateOp::create(
          rewriter, loc, rotTypes, op.getC0(), op.getC1(),
          rewriter.getDenseI32ArrayAttr(nonZeroBabies), mainLimbsAttr,
          keyLevelAttr, partId, partSize);
      for (auto [idx, step] : llvm::enumerate(nonZeroBabies)) {
        babyRotated[step] = {hoisted.getResults()[2 * idx],
                             hoisted.getResults()[2 * idx + 1]};
      }
    }

    // 2. Per-giant-step inner product across baby steps with host-registered
    // periodic or full plaintexts.
    int32_t period = static_cast<int32_t>(op.getPeriod());
    StringRef prefix = op.getStagePrefix();
    RankedTensorType ptTy = period > 0
                                ? RankedTensorType::get({level, 2LL * period},
                                                        srcTy.getElementType())
                                : srcTy;

    SmallVector<Value> giantC0(giantSteps.size());
    SmallVector<Value> giantC1(giantSteps.size());
    for (auto [gIdx, giant] : llvm::enumerate(giantSteps)) {
      Value sum0, sum1;
      for (int32_t baby : babySteps) {
        std::string ptName = (prefix + std::to_string(baby + giant)).str();
        std::optional<BootstrapPlainEntry> entry =
            findBootstrap32kPlainByName(ptName);
        if (!entry) {
          return rewriter.notifyMatchFailure(
              op,
              "unknown BSGS plaintext name in bootstrap manifest: " + ptName);
        }
        Value pt = LoadPlainOp::create(rewriter, loc, ptTy,
                                       rewriter.getI32IntegerAttr(entry->id),
                                       rewriter.getStringAttr(ptName))
                       .getResult();
        auto [b0, b1] = babyRotated.lookup(baby);
        Value prod0, prod1;
        if (period > 0) {
          prod0 = MulPeriodicOp::create(rewriter, loc, b0, pt,
                                        emptyLike(rewriter, loc, srcTy), period,
                                        mainLimbsAttr, partId, partSize)
                      .getResult()[0];
          prod1 = MulPeriodicOp::create(rewriter, loc, b1, pt,
                                        emptyLike(rewriter, loc, srcTy), period,
                                        mainLimbsAttr, partId, partSize)
                      .getResult()[0];
        } else {
          prod0 = MulPlainOp::create(rewriter, loc, b0, pt,
                                     emptyLike(rewriter, loc, srcTy),
                                     mainLimbsAttr, partId, partSize)
                      .getResult()[0];
          prod1 = MulPlainOp::create(rewriter, loc, b1, pt,
                                     emptyLike(rewriter, loc, srcTy),
                                     mainLimbsAttr, partId, partSize)
                      .getResult()[0];
        }
        if (!sum0) {
          sum0 = prod0;
          sum1 = prod1;
        } else {
          sum0 = AddOp::create(rewriter, loc, prod0, sum0,
                               emptyLike(rewriter, loc, srcTy), mainLimbsAttr,
                               partId, partSize)
                     .getResult()[0];
          sum1 = AddOp::create(rewriter, loc, prod1, sum1,
                               emptyLike(rewriter, loc, srcTy), mainLimbsAttr,
                               partId, partSize)
                     .getResult()[0];
        }
      }
      giantC0[gIdx] = sum0;
      giantC1[gIdx] = sum1;
    }

    // 3. Accumulate giant-step rotations with shared extended-basis EVK MADs
    // (Cerium's Aggregation digit plan K:1), pre-ModDown Pmu folding, and ONE
    // combined ModDown (+Rescale when rescale_levels > 0).
    constexpr int32_t kRotationKeyKind = 1;
    int32_t rescaleLevels = static_cast<int32_t>(op.getRescaleLevels());
    Value c0Sum;
    Value zeroRotC1Sum;
    SmallVector<KeySwitchSubPart> subParts;
    SmallVector<Value> accSub[2];
    SmallVector<Value, 2> accAux(2, Value{});
    SmallVector<int32_t> auxLimbs;
    DenseI32ArrayAttr auxLimbsAttr;
    RankedTensorType auxTy;
    bool hasKeySwitchAcc = false;

    OpFoldResult zeroIdx = rewriter.getIndexAttr(0);
    OpFoldResult degIdx = rewriter.getIndexAttr(degree);
    OpFoldResult oneIdx = rewriter.getIndexAttr(1);

    for (auto [gIdx, giant] : llvm::enumerate(giantSteps)) {
      Value r0 = giantC0[gIdx];
      Value r1 = giantC1[gIdx];
      if (giant != 0) {
        r0 = RotateLimbsOp::create(rewriter, loc, r0,
                                   emptyLike(rewriter, loc, srcTy), giant,
                                   mainLimbsAttr, partId, partSize)
                 .getResult()[0];
        r1 = RotateLimbsOp::create(rewriter, loc, r1,
                                   emptyLike(rewriter, loc, srcTy), giant,
                                   mainLimbsAttr, partId, partSize)
                 .getResult()[0];
      }

      if (!c0Sum) {
        c0Sum = r0;
      } else {
        c0Sum = AddOp::create(rewriter, loc, r0, c0Sum,
                              emptyLike(rewriter, loc, srcTy), mainLimbsAttr,
                              partId, partSize)
                    .getResult()[0];
      }

      if (giant == 0) {
        if (!zeroRotC1Sum) {
          zeroRotC1Sum = r1;
        } else {
          zeroRotC1Sum = AddOp::create(rewriter, loc, r1, zeroRotC1Sum,
                                       emptyLike(rewriter, loc, srcTy),
                                       mainLimbsAttr, partId, partSize)
                             .getResult()[0];
        }
        continue;
      }

      auto modUpOr = emitModUpDigits(rewriter, loc, op.getOperation(), params,
                                     r1, srcTy, mainLimbs,
                                     /*aggregation=*/true, partId, partSize);
      if (failed(modUpOr)) return failure();

      auxLimbs = std::move(modUpOr->auxLimbs);
      auxLimbsAttr = rewriter.getDenseI32ArrayAttr(auxLimbs);
      DenseI32ArrayAttr evkAuxLimbsAttr =
          rewriter.getDenseI32ArrayAttr(modUpOr->evkAuxLimbs);
      auxTy =
          RankedTensorType::get({static_cast<int64_t>(auxLimbs.size()), degree},
                                srcTy.getElementType());
      size_t dnum = modUpOr->partitions.size();
      if (!hasKeySwitchAcc) {
        subParts = buildKeySwitchSubParts(modUpOr->rawDigits, mainLimbs, degree,
                                          srcTy.getElementType(), rescaleLevels,
                                          rewriter);
        accSub[0].assign(subParts.size(), Value{});
        accSub[1].assign(subParts.size(), Value{});
      }

      for (size_t d = 0; d < dnum; ++d) {
        int32_t digitIdx = static_cast<int32_t>(d);
        const ModUpDigit& digit = modUpOr->digits[d];
        SmallVector<Value> subEvals(subParts.size());
        for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
          const KeySwitchSubPart& sp = subParts[sIdx];
          Value origVal = digit.partEvals[sp.origPartIdx];
          if (sp.localIndices.size() ==
              modUpOr->partitions[sp.origPartIdx].localIndices.size()) {
            subEvals[sIdx] = origVal;
          } else {
            subEvals[sIdx] = tensor::ExtractSliceOp::create(
                rewriter, loc, sp.type, origVal,
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(sp.offsetInOrigPart), zeroIdx},
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(sp.localIndices.size()), degIdx},
                SmallVector<OpFoldResult>{oneIdx, oneIdx});
          }
        }
        for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
          for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
            const KeySwitchSubPart& sp = subParts[sIdx];
            Value evkPart = LoadEvkOp::create(
                                rewriter, loc, sp.type, kRotationKeyKind, giant,
                                digitIdx, polyIdx, sp.localAttr, keyLevelAttr)
                                .getResult();
            if (!hasKeySwitchAcc) {
              accSub[polyIdx][sIdx] =
                  MulOp::create(rewriter, loc, subEvals[sIdx], evkPart,
                                emptyLike(rewriter, loc, sp.type),
                                sp.globalAttr, partId, partSize)
                      .getResult()[0];
            } else {
              accSub[polyIdx][sIdx] =
                  MadOp::create(rewriter, loc, subEvals[sIdx], evkPart,
                                accSub[polyIdx][sIdx],
                                emptyLike(rewriter, loc, sp.type),
                                sp.globalAttr, partId, partSize)
                      .getResult()[0];
            }
          }
          Value evkAux = LoadEvkOp::create(
                             rewriter, loc, auxTy, kRotationKeyKind, giant,
                             digitIdx, polyIdx, evkAuxLimbsAttr, keyLevelAttr)
                             .getResult();
          if (!hasKeySwitchAcc) {
            accAux[polyIdx] =
                MulOp::create(rewriter, loc, digit.auxEval, evkAux,
                              emptyLike(rewriter, loc, auxTy), auxLimbsAttr,
                              partId, partSize)
                    .getResult()[0];
          } else {
            accAux[polyIdx] =
                MadOp::create(rewriter, loc, digit.auxEval, evkAux,
                              accAux[polyIdx], emptyLike(rewriter, loc, auxTy),
                              auxLimbsAttr, partId, partSize)
                    .getResult()[0];
          }
        }
        hasKeySwitchAcc = true;
      }
    }

    if (hasKeySwitchAcc) {
      SmallVector<Value, 2> results;
      emitKeySwitchModDownAndRescale(
          rewriter, loc, srcTy, mainLimbs, auxLimbs, subParts, accSub[0],
          accSub[1], accAux[0], accAux[1], c0Sum, zeroRotC1Sum, op.getOut0(),
          op.getOut1(), rescaleLevels, partId, partSize, results);
      rewriter.replaceOp(op, results);
      return success();
    }

    // Fallback when no non-zero giant steps exist (rescale-only).
    Value res0 = c0Sum;
    Value res1 = zeroRotC1Sum;
    if (rescaleLevels == 2) {
      DenseI32ArrayAttr rsLimbs = makeLimbsAttr(rewriter, level - 2);
      res0 = DoubleRescaleOp::create(rewriter, loc, res0, op.getOut0(), rsLimbs,
                                     partId, partSize)
                 .getResult();
      res1 = DoubleRescaleOp::create(rewriter, loc, res1, op.getOut1(), rsLimbs,
                                     partId, partSize)
                 .getResult();
    } else {
      int64_t curLimbs = level;
      for (int32_t r = 0; r < rescaleLevels; ++r) {
        --curLimbs;
        bool isLast = (r == rescaleLevels - 1);
        Value dst0 = isLast ? op.getOut0()
                            : emptyPoly(rewriter, loc, curLimbs, degree,
                                        srcTy.getElementType());
        Value dst1 = isLast ? op.getOut1()
                            : emptyPoly(rewriter, loc, curLimbs, degree,
                                        srcTy.getElementType());
        DenseI32ArrayAttr rsLimbs = makeLimbsAttr(rewriter, curLimbs);
        res0 = RescaleOp::create(rewriter, loc, res0, dst0, rsLimbs, partId,
                                 partSize)
                   .getResult();
        res1 = RescaleOp::create(rewriter, loc, res1, dst1, rsLimbs, partId,
                                 partSize)
                   .getResult();
      }
    }

    rewriter.replaceOp(op, {res0, res1});
    return success();
  }
};

struct CiphertextPoly {
  SmallVector<Value, 3> polys;
  int32_t limbs = 0;
};

struct ExpandBootstrapOp : public OpRewritePattern<BootstrapOp> {
  using OpRewritePattern<BootstrapOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BootstrapOp op,
                                PatternRewriter& rewriter) const override {
    BootstrapParamsAttr bp = op.getBootstrapParams();
    std::optional<BootstrapScheduleSpec> spec =
        getBootstrapSchedule(bp.getPreset().getValue());
    if (!spec) {
      return rewriter.notifyMatchFailure(op, "unknown bootstrap_params preset");
    }

    auto inTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t degree = inTy.getDimSize(1);
    if (ShapedType::isDynamic(degree) || degree != spec->degree ||
        inTy.getDimSize(0) != spec->inLimbs) {
      return rewriter.notifyMatchFailure(
          op, "bootstrap input shape does not match bootstrap schedule");
    }
    if (static_cast<int32_t>(bp.getOutLimbs()) != spec->outLimbs ||
        static_cast<int32_t>(bp.getEvalLimbs()) != spec->evalLimbs) {
      return rewriter.notifyMatchFailure(
          op, "bootstrap_params counts do not match schedule spec");
    }

    ModuleOp mod = op->getParentOfType<ModuleOp>();
    auto modParams = mod ? mod->getAttrOfType<ParamsAttr>(
                               CeriumGPUDialect::kCeriumGpuParamsAttr)
                         : ParamsAttr();
    if (!modParams ||
        static_cast<int64_t>(modParams.getNumLimbs()) < spec->totalPrimes) {
      return rewriter.notifyMatchFailure(
          op, "module missing full 64-prime cerium_gpu.params for bootstrap");
    }

    Type elemTy = inTy.getElementType();
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    Location loc = op.getLoc();
    StringRef cfg = spec->plainPrefix;

    auto loadPlain = [&](StringRef name, int32_t expectedLimbs) -> Value {
      auto entry = findBootstrap32kPlainByName(name);
      assert(entry.has_value() && entry->numLimbs == expectedLimbs);
      RankedTensorType ty;
      if (entry->kind == BootstrapPlainKind::Scalar) {
        ty = RankedTensorType::get({expectedLimbs}, elemTy);
      } else if (entry->kind == BootstrapPlainKind::PeriodicPlain) {
        ty =
            RankedTensorType::get({expectedLimbs, 2LL * entry->period}, elemTy);
      } else {
        ty = RankedTensorType::get({expectedLimbs, degree}, elemTy);
      }
      return LoadPlainOp::create(rewriter, loc, ty,
                                 rewriter.getI32IntegerAttr(entry->id),
                                 rewriter.getStringAttr(name))
          .getResult();
    };

    auto makeModSwitch = [&](const CiphertextPoly& ct,
                             int32_t targetLimbs) -> CiphertextPoly {
      if (ct.limbs == targetLimbs) return ct;
      assert(ct.limbs > targetLimbs && "modswitch target exceeds source");
      CiphertextPoly out;
      out.limbs = targetLimbs;
      OpFoldResult zero = rewriter.getIndexAttr(0);
      OpFoldResult one = rewriter.getIndexAttr(1);
      OpFoldResult degAttr = rewriter.getIndexAttr(degree);
      OpFoldResult rows = rewriter.getIndexAttr(targetLimbs);
      auto dstTy = RankedTensorType::get({targetLimbs, degree}, elemTy);
      for (Value p : ct.polys) {
        out.polys.push_back(tensor::ExtractSliceOp::create(
            rewriter, loc, dstTy, p, SmallVector<OpFoldResult>{zero, zero},
            SmallVector<OpFoldResult>{rows, degAttr},
            SmallVector<OpFoldResult>{one, one}));
      }
      return out;
    };

    auto makeMulCt = [&](const CiphertextPoly& a,
                         const CiphertextPoly& b) -> CiphertextPoly {
      assert(a.limbs == b.limbs && a.polys.size() == 2 && b.polys.size() == 2);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, a.limbs);
      auto empty = [&]() {
        return emptyPoly(rewriter, loc, a.limbs, degree, elemTy);
      };
      Value d0 = MulOp::create(rewriter, loc, a.polys[0], b.polys[0], empty(),
                               limbsAttr, partId, partSize)
                     .getResult()[0];
      Value t01 = MulOp::create(rewriter, loc, a.polys[0], b.polys[1], empty(),
                                limbsAttr, partId, partSize)
                      .getResult()[0];
      Value t10 = MulOp::create(rewriter, loc, a.polys[1], b.polys[0], empty(),
                                limbsAttr, partId, partSize)
                      .getResult()[0];
      Value d1 = AddOp::create(rewriter, loc, t01, t10, empty(), limbsAttr,
                               partId, partSize)
                     .getResult()[0];
      Value d2 = MulOp::create(rewriter, loc, a.polys[1], b.polys[1], empty(),
                               limbsAttr, partId, partSize)
                     .getResult()[0];
      return {{d0, d1, d2}, a.limbs};
    };

    auto makeMulPlain = [&](const CiphertextPoly& ct, StringRef ptName) {
      Value pt = loadPlain(ptName, ct.limbs);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, ct.limbs);
      CiphertextPoly out;
      out.limbs = ct.limbs;
      for (Value p : ct.polys) {
        out.polys.push_back(
            MulPlainOp::create(
                rewriter, loc, p, pt,
                emptyPoly(rewriter, loc, ct.limbs, degree, elemTy), limbsAttr,
                partId, partSize)
                .getResult()[0]);
      }
      return out;
    };

    auto makeMulScalar = [&](const CiphertextPoly& ct, StringRef scalarName) {
      Value sc = loadPlain(scalarName, ct.limbs);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, ct.limbs);
      CiphertextPoly out;
      out.limbs = ct.limbs;
      for (Value p : ct.polys) {
        out.polys.push_back(
            MulScalarOp::create(
                rewriter, loc, p, sc,
                emptyPoly(rewriter, loc, ct.limbs, degree, elemTy), limbsAttr,
                partId, partSize)
                .getResult()[0]);
      }
      return out;
    };

    auto makeAddScalar = [&](const CiphertextPoly& ct, StringRef scalarName) {
      Value sc = loadPlain(scalarName, ct.limbs);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, ct.limbs);
      CiphertextPoly out = ct;
      out.polys[0] = AddScalarOp::create(
                         rewriter, loc, ct.polys[0], sc,
                         emptyPoly(rewriter, loc, ct.limbs, degree, elemTy),
                         limbsAttr, partId, partSize)
                         .getResult()[0];
      return out;
    };

    auto makeAddCt = [&](const CiphertextPoly& a,
                         const CiphertextPoly& b) -> CiphertextPoly {
      assert(a.limbs == b.limbs);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, a.limbs);
      auto empty = [&]() {
        return emptyPoly(rewriter, loc, a.limbs, degree, elemTy);
      };
      CiphertextPoly out;
      out.limbs = a.limbs;
      out.polys.push_back(AddOp::create(rewriter, loc, a.polys[0], b.polys[0],
                                        empty(), limbsAttr, partId, partSize)
                              .getResult()[0]);
      out.polys.push_back(AddOp::create(rewriter, loc, a.polys[1], b.polys[1],
                                        empty(), limbsAttr, partId, partSize)
                              .getResult()[0]);
      if (a.polys.size() == 3 && b.polys.size() == 3) {
        out.polys.push_back(AddOp::create(rewriter, loc, a.polys[2], b.polys[2],
                                          empty(), limbsAttr, partId, partSize)
                                .getResult()[0]);
      } else if (a.polys.size() == 3) {
        out.polys.push_back(a.polys[2]);
      } else if (b.polys.size() == 3) {
        out.polys.push_back(b.polys[2]);
      }
      return out;
    };

    auto makeSubCt = [&](const CiphertextPoly& a,
                         const CiphertextPoly& b) -> CiphertextPoly {
      assert(a.limbs == b.limbs);
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, a.limbs);
      auto empty = [&]() {
        return emptyPoly(rewriter, loc, a.limbs, degree, elemTy);
      };
      CiphertextPoly out;
      out.limbs = a.limbs;
      out.polys.push_back(SubOp::create(rewriter, loc, a.polys[0], b.polys[0],
                                        empty(), limbsAttr, partId, partSize)
                              .getResult()[0]);
      out.polys.push_back(SubOp::create(rewriter, loc, a.polys[1], b.polys[1],
                                        empty(), limbsAttr, partId, partSize)
                              .getResult()[0]);
      if (a.polys.size() == 3 && b.polys.size() == 3) {
        out.polys.push_back(SubOp::create(rewriter, loc, a.polys[2], b.polys[2],
                                          empty(), limbsAttr, partId, partSize)
                                .getResult()[0]);
      } else if (a.polys.size() == 3) {
        out.polys.push_back(a.polys[2]);
      } else if (b.polys.size() == 3) {
        out.polys.push_back(NegOp::create(rewriter, loc, b.polys[2], empty(),
                                          limbsAttr, partId, partSize)
                                .getResult()[0]);
      }
      return out;
    };

    auto makeRelinRescale = [&](const CiphertextPoly& ct,
                                int32_t rescaleLevels) -> CiphertextPoly {
      assert(ct.polys.size() == 3);
      int32_t outLimbs = ct.limbs - rescaleLevels;
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, ct.limbs);
      IntegerAttr keyLvlAttr = rewriter.getI32IntegerAttr(ct.limbs);
      auto relin = RelinearizeOp::create(
          rewriter, loc, ct.polys[0], ct.polys[1], ct.polys[2],
          emptyPoly(rewriter, loc, outLimbs, degree, elemTy),
          emptyPoly(rewriter, loc, outLimbs, degree, elemTy), limbsAttr, partId,
          partSize, rescaleLevels, keyLvlAttr);
      return {{relin.getResult0(), relin.getResult1()}, outLimbs};
    };

    auto makeDoubleRescale = [&](const CiphertextPoly& ct, Value dst0 = Value(),
                                 Value dst1 = Value()) -> CiphertextPoly {
      int32_t outLimbs = ct.limbs - 2;
      DenseI32ArrayAttr rsLimbs = makeLimbsAttr(rewriter, outLimbs);
      Value d0 =
          dst0 ? dst0 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      Value d1 =
          dst1 ? dst1 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      Value r0 = DoubleRescaleOp::create(rewriter, loc, ct.polys[0], d0,
                                         rsLimbs, partId, partSize)
                     .getResult();
      Value r1 = DoubleRescaleOp::create(rewriter, loc, ct.polys[1], d1,
                                         rsLimbs, partId, partSize)
                     .getResult();
      return {{r0, r1}, outLimbs};
    };

    auto makeRescale = [&](const CiphertextPoly& ct, Value dst0 = Value(),
                           Value dst1 = Value()) -> CiphertextPoly {
      int32_t outLimbs = ct.limbs - 1;
      DenseI32ArrayAttr rsLimbs = makeLimbsAttr(rewriter, outLimbs);
      Value d0 =
          dst0 ? dst0 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      Value d1 =
          dst1 ? dst1 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      Value r0 = RescaleOp::create(rewriter, loc, ct.polys[0], d0, rsLimbs,
                                   partId, partSize)
                     .getResult();
      Value r1 = RescaleOp::create(rewriter, loc, ct.polys[1], d1, rsLimbs,
                                   partId, partSize)
                     .getResult();
      return {{r0, r1}, outLimbs};
    };

    auto makeConjugate = [&](const CiphertextPoly& ct,
                             int32_t rescaleLevels = 0,
                             bool accumulateInput = false, Value dst0 = Value(),
                             Value dst1 = Value()) -> CiphertextPoly {
      assert(ct.polys.size() == 2);
      int32_t outLimbs = ct.limbs - rescaleLevels;
      DenseI32ArrayAttr limbsAttr = makeLimbsAttr(rewriter, ct.limbs);
      IntegerAttr keyLvlAttr = rewriter.getI32IntegerAttr(ct.limbs);
      Value d0 =
          dst0 ? dst0 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      Value d1 =
          dst1 ? dst1 : emptyPoly(rewriter, loc, outLimbs, degree, elemTy);
      auto conj = ConjugateOp::create(
          rewriter, loc, ct.polys[0], ct.polys[1], d0, d1, limbsAttr, partId,
          partSize, keyLvlAttr, rescaleLevels, accumulateInput);
      return {{conj.getResult0(), conj.getResult1()}, outLimbs};
    };

    // 1. ToEphemeral (2 limbs, key_level = 2) -> BootstrapModRaise (51 limbs,
    // use_ephemeral_key = true, key_level = 52).
    DenseI32ArrayAttr inLimbsAttr = makeLimbsAttr(rewriter, spec->inLimbs);
    auto eph = ToEphemeralOp::create(
        rewriter, loc, op.getC0(), op.getC1(),
        emptyPoly(rewriter, loc, spec->inLimbs, degree, elemTy),
        emptyPoly(rewriter, loc, spec->inLimbs, degree, elemTy), inLimbsAttr,
        partId, partSize, rewriter.getI32IntegerAttr(spec->inLimbs));

    RankedTensorType evalTy =
        RankedTensorType::get({spec->evalLimbs, degree}, elemTy);
    auto raised = BootstrapModRaiseOp::create(
        rewriter, loc, TypeRange{evalTy, evalTy}, eph.getResult0(),
        eph.getResult1(), emptyLike(rewriter, loc, evalTy),
        emptyLike(rewriter, loc, evalTy),
        static_cast<uint32_t>(spec->evalLimbs), /*use_ephemeral_key=*/true,
        inLimbsAttr, partId, partSize,
        rewriter.getI32IntegerAttr(spec->evalLimbs + 1));

    // 2. Scaling factor b33_18_sf (scalar at evalLimbs = 51).
    CiphertextPoly cur = {{raised.getResult0(), raised.getResult1()},
                          spec->evalLimbs};
    cur = makeMulScalar(cur, (cfg + "_sf").str());

    // 3. CoeffsToSlots BSGS (au -> bu -> cu -> du) + final Rescale (43 -> 42).
    for (const BsgsStageSpec& stage : spec->c2sStages) {
      DenseI32ArrayAttr stageLimbsAttr = makeLimbsAttr(rewriter, stage.inLimbs);
      RankedTensorType stageOutTy =
          RankedTensorType::get({stage.outLimbs, degree}, elemTy);
      auto bsgs = BsgsMulAccOp::create(
          rewriter, loc, TypeRange{stageOutTy, stageOutTy}, cur.polys[0],
          cur.polys[1], emptyLike(rewriter, loc, stageOutTy),
          emptyLike(rewriter, loc, stageOutTy),
          rewriter.getStringAttr(stage.stagePrefix),
          rewriter.getDenseI32ArrayAttr(stage.babySteps),
          rewriter.getDenseI32ArrayAttr(stage.giantSteps),
          rewriter.getI32IntegerAttr(stage.period),
          rewriter.getI32IntegerAttr(stage.rescaleLevels), stageLimbsAttr,
          partId, partSize);
      cur = {{bsgs.getResult0(), bsgs.getResult1()}, stage.outLimbs};
    }
    cur = makeRescale(cur);  // 43 -> 42

    // 4. EvalMod: (X * f0, X * f1) -> conj + add -> doubleRescale -> +f1_4K ->
    // Paterson-Stockmeyer Chebyshev (deg 16) -> 3x double-angle -> piqx blend.
    std::array<CiphertextPoly, 2> xBranches;
    {
      CiphertextPoly xf0 = makeMulPlain(cur, (cfg + "_f0").str());
      CiphertextPoly xf1 = makeMulPlain(cur, (cfg + "_f1").str());
      xBranches[0] = makeDoubleRescale(
          makeConjugate(xf0, /*rescaleLevels=*/0, /*accumulateInput=*/true));
      xBranches[1] = makeDoubleRescale(
          makeConjugate(xf1, /*rescaleLevels=*/0, /*accumulateInput=*/true));
      xBranches[0] = makeAddScalar(xBranches[0], (cfg + "_f1_4K").str());
      xBranches[1] = makeAddScalar(xBranches[1], (cfg + "_f1_4K").str());
    }

    // Replicate bootstrap.py:35-145 per EvalMod branch identically.
    std::array<CiphertextPoly, 2> evalModOut;
    for (int branch = 0; branch < 2; ++branch) {
      constexpr int kHkDeg = 16;
      static_assert(kHkDeg == 16,
                    "relinReq[i/2] quirk is only safe for kHkDeg == 16");
      std::array<CiphertextPoly, kHkDeg + 1> cheby;
      std::array<CiphertextPoly, kHkDeg + 1> chebyPr;
      std::array<bool, kHkDeg + 1> relinReq;
      relinReq.fill(true);
      relinReq[1] = false;

      cheby[1] = xBranches[branch];
      chebyPr[1] = xBranches[branch];
      CiphertextPoly val0 = makeMulScalar(chebyPr[1], (cfg + "_c0_1").str());
      CiphertextPoly val1 = makeMulScalar(chebyPr[1], (cfg + "_c1_1").str());

      for (int i = 2; i <= 16; i += 2) {
        if (i == 2 || i % 4 == 0) {
          int h = i / 2;
          if (relinReq[h]) {
            cheby[h] = makeDoubleRescale(makeRelinRescale(cheby[h], 0));
            relinReq[h] = false;
          }
          CiphertextPoly prod = makeMulCt(cheby[h], cheby[h]);
          CiphertextPoly doubled = makeAddCt(prod, prod);
          cheby[i] = makeAddScalar(doubled,
                                   (cfg + "_m_one_" + std::to_string(i)).str());
        } else {
          int lo = i / 2 - 1;
          int hi = i / 2 + 1;
          if (relinReq[lo]) {
            cheby[lo] = makeDoubleRescale(makeRelinRescale(cheby[lo], 0));
            relinReq[i / 2] = false;  // Matches bootstrap.py:61 identically.
          }
          if (relinReq[hi]) {
            cheby[hi] = makeDoubleRescale(makeRelinRescale(cheby[hi], 0));
            relinReq[hi] = false;
          }
          CiphertextPoly c0 = makeModSwitch(cheby[lo], cheby[hi].limbs);
          CiphertextPoly prod = makeMulCt(c0, cheby[hi]);
          CiphertextPoly c0x = makeModSwitch(cheby[2], prod.limbs);
          c0x = makeMulScalar(c0x, (cfg + "_rf" + std::to_string(i)).str());
          cheby[i] = makeSubCt(makeAddCt(prod, prod), c0x);
        }
        chebyPr[i] = cheby[i];
      }

      for (int i = 2; i <= 14; i += 2) {
        CiphertextPoly prod0 =
            makeMulScalar(chebyPr[i], (cfg + "_c0_" + std::to_string(i)).str());
        CiphertextPoly prod1 =
            makeMulScalar(chebyPr[i], (cfg + "_c1_" + std::to_string(i)).str());
        val0 = makeModSwitch(val0, chebyPr[i].limbs);
        val1 = makeModSwitch(val1, chebyPr[i].limbs);
        val0 = makeAddCt(prod0, val0);
        val1 = makeAddCt(prod1, val1);
      }

      val0 = makeRelinRescale(val0, 2);
      val1 = makeRelinRescale(val1, 2);
      val0 = makeAddScalar(val0, (cfg + "_c0_0").str());
      val1 = makeAddScalar(val1, (cfg + "_c1_0").str());

      cheby[16] = makeDoubleRescale(makeRelinRescale(cheby[16], 0));
      val1 = makeMulCt(cheby[16], val1);
      val1 = makeRelinRescale(val1, 2);
      val0 = makeModSwitch(val0, val1.limbs);
      CiphertextPoly val = makeDoubleRescale(makeAddCt(val0, val1));

      for (int r = 0; r < 3; ++r) {
        val = makeMulCt(val, val);
        val = makeDoubleRescale(makeRelinRescale(val, 0));
        CiphertextPoly doubled = makeAddCt(val, val);
        val = makeAddScalar(doubled,
                            (cfg + "_m_one_r_" + std::to_string(r)).str());
      }
      evalModOut[branch] = val;
    }

    CiphertextPoly z =
        makeAddCt(makeMulPlain(evalModOut[0], (cfg + "_piqx0").str()),
                  makeMulPlain(evalModOut[1], (cfg + "_piqx1").str()));

    // 5. SlotsToCoeffs BSGS (ap -> bp -> cp) + final Rescale (19 -> 18).
    for (const BsgsStageSpec& stage : spec->s2cStages) {
      DenseI32ArrayAttr stageLimbsAttr = makeLimbsAttr(rewriter, stage.inLimbs);
      RankedTensorType stageOutTy =
          RankedTensorType::get({stage.outLimbs, degree}, elemTy);
      auto bsgs = BsgsMulAccOp::create(
          rewriter, loc, TypeRange{stageOutTy, stageOutTy}, z.polys[0],
          z.polys[1], emptyLike(rewriter, loc, stageOutTy),
          emptyLike(rewriter, loc, stageOutTy),
          rewriter.getStringAttr(stage.stagePrefix),
          rewriter.getDenseI32ArrayAttr(stage.babySteps),
          rewriter.getDenseI32ArrayAttr(stage.giantSteps),
          rewriter.getI32IntegerAttr(stage.period),
          rewriter.getI32IntegerAttr(stage.rescaleLevels), stageLimbsAttr,
          partId, partSize);
      z = {{bsgs.getResult0(), bsgs.getResult1()}, stage.outLimbs};
    }
    if (spec->finalConjugateAdd) {
      z = makeConjugate(z, /*rescaleLevels=*/1, /*accumulateInput=*/true,
                        op.getOut0(), op.getOut1());
    } else {
      z = makeRescale(z, op.getOut0(), op.getOut1());
    }
    rewriter.replaceOp(op, {z.polys[0], z.polys[1]});
    return success();
  }
};

struct ExpandBootstrap : public impl::ExpandBootstrapBase<ExpandBootstrap> {
  using impl::ExpandBootstrapBase<ExpandBootstrap>::ExpandBootstrapBase;

  void runOnOperation() override {
    assignMissingKeyLevelsIfMultiLevel(getOperation());
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<ExpandBootstrapOp, ExpandBsgsMulAccOp, ExpandHoistedRotateOp>(
        context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
