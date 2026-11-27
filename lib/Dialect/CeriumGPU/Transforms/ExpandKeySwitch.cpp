#include "lib/Dialect/CeriumGPU/Transforms/ExpandKeySwitch.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Transforms/FusionUtils.h"
#include "lib/Dialect/CeriumGPU/Utils/KeySwitchDigits.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_EXPANDKEYSWITCH
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

struct KeySwitchTerm {
  Value src;
  int32_t keyKind = 0;
  int32_t keyStep = 0;
};

SmallVector<int32_t> resolveMainLimbs(std::optional<ArrayRef<int32_t>> attr,
                                      int64_t level) {
  if (attr) {
    return SmallVector<int32_t>(attr->begin(), attr->end());
  }
  SmallVector<int32_t> limbs;
  limbs.reserve(level);
  for (int32_t i = 0; i < level; ++i) {
    limbs.push_back(i);
  }
  return limbs;
}

Value emptyLike(OpBuilder& builder, Location loc, RankedTensorType ty) {
  return tensor::EmptyOp::create(builder, loc, ty.getShape(),
                                 ty.getElementType());
}

Value accumulateAdd(OpBuilder& builder, Location loc, Value lhs, Value acc,
                    RankedTensorType ty, DenseI32ArrayAttr limbsAttr,
                    IntegerAttr partId, IntegerAttr partSize) {
  if (!acc) return lhs;
  return AddOp::create(builder, loc, lhs, acc, emptyLike(builder, loc, ty),
                       limbsAttr, partId, partSize)
      .getResult()[0];
}

Value mulAnyPlain(OpBuilder& builder, Location loc, Value poly, Value pt,
                  RankedTensorType polyTy, DenseI32ArrayAttr limbsAttr,
                  IntegerAttr partId, IntegerAttr partSize) {
  auto ptTy = llvm::cast<RankedTensorType>(pt.getType());
  int64_t degree = polyTy.getDimSize(1);
  Value out = emptyLike(builder, loc, polyTy);
  if (ptTy.getRank() == 1) {
    return MulScalarOp::create(builder, loc, poly, pt, out, limbsAttr, partId,
                               partSize)
        .getResult()[0];
  }
  if (ptTy.getDimSize(1) == degree) {
    return MulPlainOp::create(builder, loc, poly, pt, out, limbsAttr, partId,
                              partSize)
        .getResult()[0];
  }
  int32_t period = static_cast<int32_t>(ptTy.getDimSize(1) / 2);
  return MulPeriodicOp::create(builder, loc, poly, pt, out, period, limbsAttr,
                               partId, partSize)
      .getResult()[0];
}

void emitFallbackRescale(OpBuilder& builder, Location loc, Value c0, Value c1,
                         Value out0, Value out1, ArrayRef<int32_t> mainLimbs,
                         int64_t degree, Type elemTy, int32_t rescaleLevels,
                         IntegerAttr partId, IntegerAttr partSize,
                         SmallVectorImpl<Value>& results) {
  int64_t curLimbs = static_cast<int64_t>(mainLimbs.size());
  int32_t remaining = rescaleLevels;
  while (remaining > 0) {
    int32_t step = (remaining >= 2) ? 2 : 1;
    curLimbs -= step;
    remaining -= step;
    auto outTy = RankedTensorType::get({curLimbs, degree}, elemTy);
    DenseI32ArrayAttr rsLimbs =
        builder.getDenseI32ArrayAttr(mainLimbs.take_front(curLimbs));
    bool isLast = (remaining == 0);
    Value dst0 = isLast ? out0 : emptyLike(builder, loc, outTy);
    Value dst1 = isLast ? out1 : emptyLike(builder, loc, outTy);
    if (step == 2) {
      c0 = DoubleRescaleOp::create(builder, loc, c0, dst0, rsLimbs, partId,
                                   partSize)
               .getResult();
      c1 = DoubleRescaleOp::create(builder, loc, c1, dst1, rsLimbs, partId,
                                   partSize)
               .getResult();
    } else {
      c0 = RescaleOp::create(builder, loc, c0, dst0, rsLimbs, partId, partSize)
               .getResult();
      c1 = RescaleOp::create(builder, loc, c1, dst1, rsLimbs, partId, partSize)
               .getResult();
    }
  }
  results.assign({c0, c1});
}

LogicalResult emitKeySwitchSequence(
    Operation* op, PatternRewriter& rewriter, Location loc,
    RankedTensorType srcTy, ArrayRef<int32_t> mainLimbs,
    ArrayRef<KeySwitchTerm> terms, Value foldPoly0, Value foldPoly1, Value out0,
    Value out1, int32_t rescaleLevels, IntegerAttr partId, IntegerAttr partSize,
    IntegerAttr keyLevelAttr, bool singleLimbDigits, bool aggregation,
    SmallVectorImpl<Value>& results) {
  ModuleOp mod = op->getParentOfType<ModuleOp>();
  if (!mod) {
    return rewriter.notifyMatchFailure(op, "expected parent ModuleOp");
  }
  auto params =
      mod->getAttrOfType<ParamsAttr>(CeriumGPUDialect::kCeriumGpuParamsAttr);
  if (!params) {
    return rewriter.notifyMatchFailure(
        op, "module missing cerium_gpu.params attribute");
  }

  int64_t level = srcTy.getDimSize(0);
  int64_t degree = srcTy.getDimSize(1);
  if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree) ||
      level <= 0) {
    return rewriter.notifyMatchFailure(
        op, "keyswitch expansion requires positive static polynomial shape");
  }

  auto plan = computeKeySwitchPlan(
      static_cast<uint32_t>(level), params.getAuxStart(),
      static_cast<uint32_t>(params.getNumLimbs()),
      params.getDigitPolicy().getValue(), singleLimbDigits, aggregation);
  if (!plan || plan->dnumLoc == 0 || plan->digits.empty()) {
    return rewriter.notifyMatchFailure(
        op, "failed to compute Cerium keyswitch digit plan");
  }

  SmallVector<KeySwitchSubPart> subParts =
      buildKeySwitchSubParts(plan->digits, mainLimbs, degree,
                             srcTy.getElementType(), rescaleLevels, rewriter);
  int64_t extSize = static_cast<int64_t>(plan->auxLimbIndices.size());
  auto auxTy = RankedTensorType::get({extSize, degree}, srcTy.getElementType());
  DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
  DenseI32ArrayAttr auxLimbsAttr =
      rewriter.getDenseI32ArrayAttr(plan->auxLimbIndices);
  SmallVector<int32_t> evkAuxLimbs;
  evkAuxLimbs.reserve(extSize);
  for (int64_t idx = 0; idx < extSize; ++idx) {
    evkAuxLimbs.push_back(static_cast<int32_t>(level + idx));
  }
  DenseI32ArrayAttr evkAuxLimbsAttr =
      rewriter.getDenseI32ArrayAttr(evkAuxLimbs);

  size_t dnum = plan->digits.size();
  SmallVector<Value> accSub[2];
  accSub[0].assign(subParts.size(), Value{});
  accSub[1].assign(subParts.size(), Value{});
  Value accAux[2] = {Value{}, Value{}};
  bool hasAcc = false;

  OpFoldResult zero = rewriter.getIndexAttr(0);
  OpFoldResult degAttr = rewriter.getIndexAttr(degree);
  OpFoldResult one = rewriter.getIndexAttr(1);

  if (plan->dnumLoc == 1 && dnum == 1) {
    for (const KeySwitchTerm& term : terms) {
      Value digitIntt = InttOp::create(rewriter, loc, term.src,
                                       emptyLike(rewriter, loc, srcTy),
                                       mainLimbsAttr, partId, partSize)
                            .getResult()[0];
      Value auxBconv =
          BConvOp::create(rewriter, loc, digitIntt,
                          emptyLike(rewriter, loc, auxTy), mainLimbsAttr,
                          auxLimbsAttr, partId, partSize)
              .getResult()[0];
      Value auxEval = NttOp::create(rewriter, loc, auxBconv,
                                    emptyLike(rewriter, loc, auxTy),
                                    auxLimbsAttr, partId, partSize)
                          .getResult()[0];

      SmallVector<Value> subEvals(subParts.size());
      for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
        const KeySwitchSubPart& sp = subParts[sIdx];
        subEvals[sIdx] = (subParts.size() == 1) ? term.src
                                                : extractPartitionFromMain(
                                                      rewriter, loc, term.src,
                                                      degree, sp.localIndices);
      }

      for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
        for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
          const KeySwitchSubPart& sp = subParts[sIdx];
          Value evkPart =
              LoadEvkOp::create(rewriter, loc, sp.type, term.keyKind,
                                term.keyStep, /*digit_idx=*/0, polyIdx,
                                sp.localAttr, keyLevelAttr)
                  .getResult();
          if (!hasAcc) {
            accSub[polyIdx][sIdx] =
                MulOp::create(rewriter, loc, subEvals[sIdx], evkPart,
                              emptyLike(rewriter, loc, sp.type), sp.globalAttr,
                              partId, partSize)
                    .getResult()[0];
          } else {
            accSub[polyIdx][sIdx] =
                MadOp::create(rewriter, loc, subEvals[sIdx], evkPart,
                              accSub[polyIdx][sIdx],
                              emptyLike(rewriter, loc, sp.type), sp.globalAttr,
                              partId, partSize)
                    .getResult()[0];
          }
        }
        Value evkAux =
            LoadEvkOp::create(rewriter, loc, auxTy, term.keyKind, term.keyStep,
                              /*digit_idx=*/0, polyIdx, evkAuxLimbsAttr,
                              keyLevelAttr)
                .getResult();
        if (!hasAcc) {
          accAux[polyIdx] = MulOp::create(rewriter, loc, auxEval, evkAux,
                                          emptyLike(rewriter, loc, auxTy),
                                          auxLimbsAttr, partId, partSize)
                                .getResult()[0];
        } else {
          accAux[polyIdx] =
              MadOp::create(rewriter, loc, auxEval, evkAux, accAux[polyIdx],
                            emptyLike(rewriter, loc, auxTy), auxLimbsAttr,
                            partId, partSize)
                  .getResult()[0];
        }
      }
      hasAcc = true;
    }
  } else {
    SmallVector<SmallVector<int32_t>> partLocalIndices(dnum);
    SmallVector<SmallVector<int32_t>> partGlobalLimbs(dnum);
    SmallVector<RankedTensorType> partTypes(dnum);
    SmallVector<DenseI32ArrayAttr> partGlobalAttrs(dnum);
    for (size_t k = 0; k < dnum; ++k) {
      partLocalIndices[k].assign(plan->digits[k].begin(),
                                 plan->digits[k].end());
      partGlobalLimbs[k].reserve(partLocalIndices[k].size());
      for (int32_t localIdx : partLocalIndices[k]) {
        partGlobalLimbs[k].push_back(mainLimbs[localIdx]);
      }
      partTypes[k] = RankedTensorType::get(
          {static_cast<int64_t>(partLocalIndices[k].size()), degree},
          srcTy.getElementType());
      partGlobalAttrs[k] = rewriter.getDenseI32ArrayAttr(partGlobalLimbs[k]);
    }

    for (const KeySwitchTerm& term : terms) {
      for (size_t d = 0; d < dnum; ++d) {
        RankedTensorType digitTy = partTypes[d];

        SmallVector<int32_t> extLimbs;
        SmallVector<int64_t> compSliceOffsets(dnum, -1);
        int64_t compRows = 0;
        for (size_t k = 0; k < dnum; ++k) {
          if (k == d) continue;
          compSliceOffsets[k] = compRows;
          extLimbs.append(partGlobalLimbs[k].begin(), partGlobalLimbs[k].end());
          compRows += static_cast<int64_t>(partGlobalLimbs[k].size());
        }
        extLimbs.append(plan->auxLimbIndices.begin(),
                        plan->auxLimbIndices.end());
        DenseI32ArrayAttr extLimbsAttr =
            rewriter.getDenseI32ArrayAttr(extLimbs);
        auto extTy = RankedTensorType::get({compRows + extSize, degree},
                                           srcTy.getElementType());

        Value digitEval = extractPartitionFromMain(rewriter, loc, term.src,
                                                   degree, partLocalIndices[d]);
        Value digitIntt = InttOp::create(rewriter, loc, digitEval,
                                         emptyLike(rewriter, loc, digitTy),
                                         partGlobalAttrs[d], partId, partSize)
                              .getResult()[0];
        Value extBconv =
            BConvOp::create(rewriter, loc, digitIntt,
                            emptyLike(rewriter, loc, extTy), partGlobalAttrs[d],
                            extLimbsAttr, partId, partSize)
                .getResult()[0];
        Value extEval = NttOp::create(rewriter, loc, extBconv,
                                      emptyLike(rewriter, loc, extTy),
                                      extLimbsAttr, partId, partSize)
                            .getResult()[0];

        SmallVector<Value> origPartEval(dnum);
        for (size_t k = 0; k < dnum; ++k) {
          if (k == d) {
            origPartEval[k] = digitEval;
          } else {
            origPartEval[k] = tensor::ExtractSliceOp::create(
                rewriter, loc, partTypes[k], extEval,
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(compSliceOffsets[k]), zero},
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(partLocalIndices[k].size()), degAttr},
                SmallVector<OpFoldResult>{one, one});
          }
        }
        Value auxEval = tensor::ExtractSliceOp::create(
            rewriter, loc, auxTy, extEval,
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(compRows), zero},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(extSize), degAttr},
            SmallVector<OpFoldResult>{one, one});

        SmallVector<Value> subEvals(subParts.size());
        for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
          const KeySwitchSubPart& sp = subParts[sIdx];
          Value origVal = origPartEval[sp.origPartIdx];
          if (sp.localIndices.size() ==
              partLocalIndices[sp.origPartIdx].size()) {
            subEvals[sIdx] = origVal;
          } else {
            subEvals[sIdx] = tensor::ExtractSliceOp::create(
                rewriter, loc, sp.type, origVal,
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(sp.offsetInOrigPart), zero},
                SmallVector<OpFoldResult>{
                    rewriter.getIndexAttr(sp.localIndices.size()), degAttr},
                SmallVector<OpFoldResult>{one, one});
          }
        }

        int32_t digitIdx = static_cast<int32_t>(d);
        for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
          for (size_t sIdx = 0; sIdx < subParts.size(); ++sIdx) {
            const KeySwitchSubPart& sp = subParts[sIdx];
            Value evkPart =
                LoadEvkOp::create(rewriter, loc, sp.type, term.keyKind,
                                  term.keyStep, digitIdx, polyIdx, sp.localAttr,
                                  keyLevelAttr)
                    .getResult();
            if (!hasAcc && d == 0) {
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
          Value evkAux = LoadEvkOp::create(rewriter, loc, auxTy, term.keyKind,
                                           term.keyStep, digitIdx, polyIdx,
                                           evkAuxLimbsAttr, keyLevelAttr)
                             .getResult();
          if (!hasAcc && d == 0) {
            accAux[polyIdx] = MulOp::create(rewriter, loc, auxEval, evkAux,
                                            emptyLike(rewriter, loc, auxTy),
                                            auxLimbsAttr, partId, partSize)
                                  .getResult()[0];
          } else {
            accAux[polyIdx] =
                MadOp::create(rewriter, loc, auxEval, evkAux, accAux[polyIdx],
                              emptyLike(rewriter, loc, auxTy), auxLimbsAttr,
                              partId, partSize)
                    .getResult()[0];
          }
        }
      }
      hasAcc = true;
    }
  }

  emitKeySwitchModDownAndRescale(
      rewriter, loc, srcTy, mainLimbs, plan->auxLimbIndices, subParts,
      accSub[0], accSub[1], accAux[0], accAux[1], foldPoly0, foldPoly1, out0,
      out1, rescaleLevels, partId, partSize, results);
  return success();
}

struct ExpandRelinearizeOp : public OpRewritePattern<RelinearizeOp> {
  using OpRewritePattern<RelinearizeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RelinearizeOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getD0().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "relinearize expansion requires static polynomial shapes");
    }
    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), srcLimbs);
    KeySwitchTerm term{op.getD2(), /*keyKind=*/0, /*keyStep=*/0};
    SmallVector<Value, 2> results;
    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, op.getLoc(), srcTy, mainLimbs, {term},
            op.getD0(), op.getD1(), op.getOut0(), op.getOut1(),
            op.getRescaleLevels(), op.getPartitionIdAttr(),
            op.getPartitionSizeAttr(), op.getKeyLevelAttr(),
            /*singleLimbDigits=*/false, /*aggregation=*/false, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandRotateOp : public OpRewritePattern<RotateOp> {
  using OpRewritePattern<RotateOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RotateOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "rotate expansion requires static polynomial shapes");
    }

    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), srcLimbs);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    int32_t rotStep = static_cast<int32_t>(op.getRotStep());
    // Cerium EvalKeyType: 0=Relinearize, 1=Rotation, 2=Conjugation (step == 0).
    int32_t keyKind = (rotStep == 0) ? 2 : 1;

    Location loc = op.getLoc();
    Value rot0 = RotateLimbsOp::create(rewriter, loc, op.getC0(),
                                       emptyLike(rewriter, loc, srcTy), rotStep,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
    Value rot1 = RotateLimbsOp::create(rewriter, loc, op.getC1(),
                                       emptyLike(rewriter, loc, srcTy), rotStep,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];

    KeySwitchTerm term{rot1, keyKind, rotStep};
    SmallVector<Value, 2> results;
    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, loc, srcTy, mainLimbs, {term}, rot0,
            Value{}, op.getOut0(), op.getOut1(), op.getRescaleLevels(), partId,
            partSize, op.getKeyLevelAttr(), /*singleLimbDigits=*/false,
            /*aggregation=*/false, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandConjugateOp : public OpRewritePattern<ConjugateOp> {
  using OpRewritePattern<ConjugateOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConjugateOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "conjugate expansion requires static polynomial shapes");
    }

    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), srcLimbs);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();

    Location loc = op.getLoc();
    Value rot0 = RotateLimbsOp::create(
                     rewriter, loc, op.getC0(), emptyLike(rewriter, loc, srcTy),
                     /*rot_step=*/0, mainLimbsAttr, partId, partSize)
                     .getResult()[0];
    Value rot1 = RotateLimbsOp::create(
                     rewriter, loc, op.getC1(), emptyLike(rewriter, loc, srcTy),
                     /*rot_step=*/0, mainLimbsAttr, partId, partSize)
                     .getResult()[0];

    Value fold0 = rot0;
    Value fold1 = Value{};
    if (op.getAccumulateInput()) {
      fold0 = AddOp::create(rewriter, loc, op.getC0(), rot0,
                            emptyLike(rewriter, loc, srcTy), mainLimbsAttr,
                            partId, partSize)
                  .getResult()[0];
      fold1 = op.getC1();
    }

    // Cerium EvalKeyType::Conjugation = 2, key_step = 0.
    KeySwitchTerm term{rot1, /*keyKind=*/2, /*keyStep=*/0};
    SmallVector<Value, 2> results;
    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, loc, srcTy, mainLimbs, {term}, fold0,
            fold1, op.getOut0(), op.getOut1(), op.getRescaleLevels(), partId,
            partSize, op.getKeyLevelAttr(), /*singleLimbDigits=*/false,
            /*aggregation=*/false, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandToEphemeralOp : public OpRewritePattern<ToEphemeralOp> {
  using OpRewritePattern<ToEphemeralOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ToEphemeralOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "to_ephemeral expansion requires static polynomial shapes");
    }

    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), srcLimbs);
    // Cerium EvalKeyType::Ephemeral = 4, single-limb digits (keyswitch2).
    KeySwitchTerm term{op.getC1(), /*keyKind=*/4, /*keyStep=*/0};
    SmallVector<Value, 2> results;
    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, op.getLoc(), srcTy, mainLimbs, {term},
            op.getC0(), Value{}, op.getOut0(), op.getOut1(),
            /*rescaleLevels=*/0, op.getPartitionIdAttr(),
            op.getPartitionSizeAttr(), op.getKeyLevelAttr(),
            /*singleLimbDigits=*/true, /*aggregation=*/false, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandKeySwitchOp : public OpRewritePattern<KeySwitchOp> {
  using OpRewritePattern<KeySwitchOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(KeySwitchOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getSrc().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree) ||
        level <= 0) {
      return rewriter.notifyMatchFailure(
          op, "keyswitch expansion requires positive static polynomial shape");
    }
    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    KeySwitchTerm term{op.getSrc(), static_cast<int32_t>(op.getKeyKind()),
                       static_cast<int32_t>(op.getKeyStep())};
    SmallVector<Value, 2> results;
    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, op.getLoc(), srcTy, mainLimbs, {term},
            Value{}, Value{}, op.getOut0(), op.getOut1(), /*rescaleLevels=*/0,
            op.getPartitionIdAttr(), op.getPartitionSizeAttr(),
            op.getKeyLevelAttr(), op.getSingleLimbDigits(),
            op.getAggregationDigits(), results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandRotMulAccOp : public OpRewritePattern<RotMulAccOp> {
  using OpRewritePattern<RotMulAccOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RotMulAccOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "rot_mul_acc expansion requires static polynomial shapes");
    }
    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    Location loc = op.getLoc();

    Value ct0Sum;
    Value zeroRotC1Sum;
    SmallVector<KeySwitchTerm> terms;
    for (auto [pt, step] : llvm::zip(op.getPts(), op.getRotSteps())) {
      if (step == 0) {
        Value m0 = mulAnyPlain(rewriter, loc, op.getC0(), pt, srcTy,
                               mainLimbsAttr, partId, partSize);
        Value m1 = mulAnyPlain(rewriter, loc, op.getC1(), pt, srcTy,
                               mainLimbsAttr, partId, partSize);
        ct0Sum = accumulateAdd(rewriter, loc, m0, ct0Sum, srcTy, mainLimbsAttr,
                               partId, partSize);
        zeroRotC1Sum = accumulateAdd(rewriter, loc, m1, zeroRotC1Sum, srcTy,
                                     mainLimbsAttr, partId, partSize);
        continue;
      }
      Value r0 = RotateLimbsOp::create(rewriter, loc, op.getC0(),
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      Value r1 = RotateLimbsOp::create(rewriter, loc, op.getC1(),
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      Value t0 = mulAnyPlain(rewriter, loc, r0, pt, srcTy, mainLimbsAttr,
                             partId, partSize);
      Value t1 = mulAnyPlain(rewriter, loc, r1, pt, srcTy, mainLimbsAttr,
                             partId, partSize);
      ct0Sum = accumulateAdd(rewriter, loc, t0, ct0Sum, srcTy, mainLimbsAttr,
                             partId, partSize);
      terms.push_back({t1, /*keyKind=*/1, step});
    }

    SmallVector<Value, 2> results;
    if (terms.empty()) {
      emitFallbackRescale(rewriter, loc, ct0Sum, zeroRotC1Sum, op.getOut0(),
                          op.getOut1(), mainLimbs, degree,
                          srcTy.getElementType(), op.getRescaleLevels(), partId,
                          partSize, results);
      rewriter.replaceOp(op, results);
      return success();
    }

    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, loc, srcTy, mainLimbs, terms, ct0Sum,
            zeroRotC1Sum, op.getOut0(), op.getOut1(), op.getRescaleLevels(),
            partId, partSize, op.getKeyLevelAttr(), /*singleLimbDigits=*/false,
            /*aggregation=*/true, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandMulRotAccOp : public OpRewritePattern<MulRotAccOp> {
  using OpRewritePattern<MulRotAccOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulRotAccOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "mul_rot_acc expansion requires static polynomial shapes");
    }
    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    Location loc = op.getLoc();

    Value ct0Sum;
    Value zeroRotC1Sum;
    SmallVector<KeySwitchTerm> terms;
    for (auto [pt, step] : llvm::zip(op.getPts(), op.getRotSteps())) {
      Value m0 = mulAnyPlain(rewriter, loc, op.getC0(), pt, srcTy,
                             mainLimbsAttr, partId, partSize);
      Value m1 = mulAnyPlain(rewriter, loc, op.getC1(), pt, srcTy,
                             mainLimbsAttr, partId, partSize);
      if (step == 0) {
        ct0Sum = accumulateAdd(rewriter, loc, m0, ct0Sum, srcTy, mainLimbsAttr,
                               partId, partSize);
        zeroRotC1Sum = accumulateAdd(rewriter, loc, m1, zeroRotC1Sum, srcTy,
                                     mainLimbsAttr, partId, partSize);
        continue;
      }
      Value r0 = RotateLimbsOp::create(rewriter, loc, m0,
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      Value r1 = RotateLimbsOp::create(rewriter, loc, m1,
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      ct0Sum = accumulateAdd(rewriter, loc, r0, ct0Sum, srcTy, mainLimbsAttr,
                             partId, partSize);
      terms.push_back({r1, /*keyKind=*/1, step});
    }

    SmallVector<Value, 2> results;
    if (terms.empty()) {
      emitFallbackRescale(rewriter, loc, ct0Sum, zeroRotC1Sum, op.getOut0(),
                          op.getOut1(), mainLimbs, degree,
                          srcTy.getElementType(), op.getRescaleLevels(), partId,
                          partSize, results);
      rewriter.replaceOp(op, results);
      return success();
    }

    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, loc, srcTy, mainLimbs, terms, ct0Sum,
            zeroRotC1Sum, op.getOut0(), op.getOut1(), op.getRescaleLevels(),
            partId, partSize, op.getKeyLevelAttr(), /*singleLimbDigits=*/false,
            /*aggregation=*/true, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandRotAccOp : public OpRewritePattern<RotAccOp> {
  using OpRewritePattern<RotAccOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RotAccOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getC0s().front().getType());
    int64_t level = srcTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(level) || ShapedType::isDynamic(degree)) {
      return rewriter.notifyMatchFailure(
          op, "rot_acc expansion requires static polynomial shapes");
    }
    SmallVector<int32_t> mainLimbs =
        resolveMainLimbs(op.getLimbIndices(), level);
    DenseI32ArrayAttr mainLimbsAttr = rewriter.getDenseI32ArrayAttr(mainLimbs);
    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    Location loc = op.getLoc();

    Value ct0Sum;
    Value zeroRotC1Sum;
    SmallVector<KeySwitchTerm> terms;
    for (auto [c0, c1, step] :
         llvm::zip(op.getC0s(), op.getC1s(), op.getRotSteps())) {
      if (step == 0) {
        ct0Sum = accumulateAdd(rewriter, loc, c0, ct0Sum, srcTy, mainLimbsAttr,
                               partId, partSize);
        zeroRotC1Sum = accumulateAdd(rewriter, loc, c1, zeroRotC1Sum, srcTy,
                                     mainLimbsAttr, partId, partSize);
        continue;
      }
      Value r0 = RotateLimbsOp::create(rewriter, loc, c0,
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      Value r1 = RotateLimbsOp::create(rewriter, loc, c1,
                                       emptyLike(rewriter, loc, srcTy), step,
                                       mainLimbsAttr, partId, partSize)
                     .getResult()[0];
      ct0Sum = accumulateAdd(rewriter, loc, r0, ct0Sum, srcTy, mainLimbsAttr,
                             partId, partSize);
      terms.push_back({r1, /*keyKind=*/1, step});
    }

    SmallVector<Value, 2> results;
    if (terms.empty()) {
      emitFallbackRescale(rewriter, loc, ct0Sum, zeroRotC1Sum, op.getOut0(),
                          op.getOut1(), mainLimbs, degree,
                          srcTy.getElementType(), op.getRescaleLevels(), partId,
                          partSize, results);
      rewriter.replaceOp(op, results);
      return success();
    }

    if (failed(emitKeySwitchSequence(
            op.getOperation(), rewriter, loc, srcTy, mainLimbs, terms, ct0Sum,
            zeroRotC1Sum, op.getOut0(), op.getOut1(), op.getRescaleLevels(),
            partId, partSize, op.getKeyLevelAttr(), /*singleLimbDigits=*/false,
            /*aggregation=*/true, results))) {
      return failure();
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ExpandKeySwitch : public impl::ExpandKeySwitchBase<ExpandKeySwitch> {
  using impl::ExpandKeySwitchBase<ExpandKeySwitch>::ExpandKeySwitchBase;

  void runOnOperation() override {
    assignMissingKeyLevelsIfMultiLevel(getOperation());
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<ExpandRelinearizeOp, ExpandRotateOp, ExpandConjugateOp,
                 ExpandToEphemeralOp, ExpandKeySwitchOp, ExpandRotMulAccOp,
                 ExpandMulRotAccOp, ExpandRotAccOp>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
