#include "lib/Dialect/CeriumGPU/Transforms/ExpandModSwitch.h"

#include <cstdint>
#include <utility>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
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

#define GEN_PASS_DEF_EXPANDMODSWITCH
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

struct ExpandRescaleOp : public OpRewritePattern<RescaleOp> {
  using OpRewritePattern<RescaleOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RescaleOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getSrc().getType());
    auto outTy = llvm::cast<RankedTensorType>(op.getOut().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t outLimbs = outTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(outLimbs) ||
        srcLimbs < 2 || outLimbs != srcLimbs - 1) {
      return rewriter.notifyMatchFailure(
          op, "requires static L -> L - 1 polynomial shapes");
    }

    int32_t droppedLimbIdx = static_cast<int32_t>(srcLimbs - 1);
    DenseI32ArrayAttr outLimbIndices = op.getLimbIndicesAttr();
    if (!outLimbIndices) {
      SmallVector<int32_t> indices;
      indices.reserve(outLimbs);
      for (int32_t i = 0; i < outLimbs; ++i) {
        indices.push_back(i);
      }
      outLimbIndices = rewriter.getDenseI32ArrayAttr(indices);
    }

    Location loc = op.getLoc();
    auto dropTy = RankedTensorType::get({1, degree}, srcTy.getElementType());

    SmallVector<OpFoldResult> dropOffsets = {
        rewriter.getIndexAttr(droppedLimbIdx), rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> dropSizes = {rewriter.getIndexAttr(1),
                                           rewriter.getIndexAttr(degree)};
    SmallVector<OpFoldResult> unitStrides = {rewriter.getIndexAttr(1),
                                             rewriter.getIndexAttr(1)};
    Value droppedSlice =
        tensor::ExtractSliceOp::create(rewriter, loc, dropTy, op.getSrc(),
                                       dropOffsets, dropSizes, unitStrides);

    Value emptyDrop = tensor::EmptyOp::create(rewriter, loc, dropTy.getShape(),
                                              dropTy.getElementType());
    auto dropLimbAttr = rewriter.getDenseI32ArrayAttr({droppedLimbIdx});
    Value droppedIntt =
        InttOp::create(rewriter, loc, droppedSlice, emptyDrop, dropLimbAttr,
                       op.getPartitionIdAttr(), op.getPartitionSizeAttr())
            .getResult()[0];

    SmallVector<OpFoldResult> baseOffsets = {rewriter.getIndexAttr(0),
                                             rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> baseSizes = {rewriter.getIndexAttr(outLimbs),
                                           rewriter.getIndexAttr(degree)};
    Value baseSlice = tensor::ExtractSliceOp::create(
        rewriter, loc, outTy, op.getSrc(), baseOffsets, baseSizes, unitStrides);

    Value sud =
        SudOp::create(rewriter, loc, baseSlice, droppedIntt, op.getOut(),
                      droppedLimbIdx, outLimbIndices, op.getPartitionIdAttr(),
                      op.getPartitionSizeAttr())
            .getResult()[0];

    rewriter.replaceOp(op, sud);
    return success();
  }
};

struct ExpandDoubleRescaleOp : public OpRewritePattern<DoubleRescaleOp> {
  using OpRewritePattern<DoubleRescaleOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(DoubleRescaleOp op,
                                PatternRewriter& rewriter) const override {
    auto srcTy = llvm::cast<RankedTensorType>(op.getSrc().getType());
    auto outTy = llvm::cast<RankedTensorType>(op.getOut().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t outLimbs = outTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(outLimbs) ||
        ShapedType::isDynamic(degree) || srcLimbs < 3 ||
        outLimbs != srcLimbs - 2) {
      return rewriter.notifyMatchFailure(
          op, "requires static L -> L - 2 polynomial shapes with L >= 3");
    }

    SmallVector<int32_t> baseLimbs;
    if (auto attr = op.getLimbIndices()) {
      baseLimbs.assign(attr->begin(), attr->end());
    } else {
      baseLimbs.reserve(outLimbs);
      for (int32_t i = 0; i < outLimbs; ++i) baseLimbs.push_back(i);
    }
    SmallVector<int32_t> dropLimbs = {static_cast<int32_t>(srcLimbs - 2),
                                      static_cast<int32_t>(srcLimbs - 1)};
    DenseI32ArrayAttr baseLimbsAttr = rewriter.getDenseI32ArrayAttr(baseLimbs);
    DenseI32ArrayAttr dropLimbsAttr = rewriter.getDenseI32ArrayAttr(dropLimbs);

    Location loc = op.getLoc();
    auto dropTy = RankedTensorType::get({2, degree}, srcTy.getElementType());
    auto wideTy = RankedTensorType::get({1, degree}, rewriter.getI64Type());

    SmallVector<OpFoldResult> dropOffsets = {
        rewriter.getIndexAttr(srcLimbs - 2), rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> dropSizes = {rewriter.getIndexAttr(2),
                                           rewriter.getIndexAttr(degree)};
    SmallVector<OpFoldResult> unitStrides = {rewriter.getIndexAttr(1),
                                             rewriter.getIndexAttr(1)};
    Value droppedSlice =
        tensor::ExtractSliceOp::create(rewriter, loc, dropTy, op.getSrc(),
                                       dropOffsets, dropSizes, unitStrides);

    Value emptyDrop = tensor::EmptyOp::create(rewriter, loc, dropTy.getShape(),
                                              dropTy.getElementType());
    Value droppedIntt =
        InttOp::create(rewriter, loc, droppedSlice, emptyDrop, dropLimbsAttr,
                       op.getPartitionIdAttr(), op.getPartitionSizeAttr())
            .getResult()[0];

    Value emptyWide = tensor::EmptyOp::create(rewriter, loc, wideTy.getShape(),
                                              wideTy.getElementType());
    Value rsvWide =
        RsvOp::create(rewriter, loc, droppedIntt, emptyWide, dropLimbsAttr,
                      op.getPartitionIdAttr(), op.getPartitionSizeAttr())
            .getResult()[0];

    Value emptyMod = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                             outTy.getElementType());
    Value modOut =
        ModReduceOp::create(rewriter, loc, rsvWide, emptyMod, dropLimbsAttr,
                            baseLimbsAttr, op.getPartitionIdAttr(),
                            op.getPartitionSizeAttr())
            .getResult()[0];

    SmallVector<OpFoldResult> baseOffsets = {rewriter.getIndexAttr(0),
                                             rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> baseSizes = {rewriter.getIndexAttr(outLimbs),
                                           rewriter.getIndexAttr(degree)};
    Value baseSlice = tensor::ExtractSliceOp::create(
        rewriter, loc, outTy, op.getSrc(), baseOffsets, baseSizes, unitStrides);

    Value sud =
        SudOp::create(rewriter, loc, baseSlice, modOut, op.getOut(),
                      dropLimbsAttr, baseLimbsAttr, op.getPartitionIdAttr(),
                      op.getPartitionSizeAttr())
            .getResult()[0];

    rewriter.replaceOp(op, sud);
    return success();
  }
};

struct ExpandBootstrapModRaiseOp
    : public OpRewritePattern<BootstrapModRaiseOp> {
  using OpRewritePattern<BootstrapModRaiseOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BootstrapModRaiseOp op,
                                PatternRewriter& rewriter) const override {
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    if (!mod) {
      return rewriter.notifyMatchFailure(op, "expected parent ModuleOp");
    }
    auto params =
        mod->getAttrOfType<ParamsAttr>(CeriumGPUDialect::kCeriumGpuParamsAttr);
    if (!params) {
      return rewriter.notifyMatchFailure(
          op,
          "bootstrap_mod_raise expansion requires module cerium_gpu.params");
    }

    auto srcTy = llvm::cast<RankedTensorType>(op.getC0().getType());
    auto outTy = llvm::cast<RankedTensorType>(op.getOut0().getType());
    int64_t srcLimbs = srcTy.getDimSize(0);
    int64_t outLimbs = outTy.getDimSize(0);
    int64_t degree = srcTy.getDimSize(1);
    int32_t targetLimbs = static_cast<int32_t>(op.getTargetLimbs());
    if (ShapedType::isDynamic(srcLimbs) || ShapedType::isDynamic(outLimbs) ||
        ShapedType::isDynamic(degree) || srcLimbs != 2 ||
        outLimbs != targetLimbs) {
      return rewriter.notifyMatchFailure(
          op, "requires static 2 x N -> target_limbs x N polynomial shapes");
    }

    int64_t totalPrimes = static_cast<int64_t>(params.getNumLimbs());
    int64_t auxStart = static_cast<int64_t>(params.getAuxStart());
    int64_t raisedLimbs = outLimbs + 1;
    if (outLimbs > auxStart || raisedLimbs > totalPrimes - 2 ||
        totalPrimes - auxStart < 2) {
      return rewriter.notifyMatchFailure(
          op, "insufficient main/aux primes in cerium_gpu.params");
    }

    SmallVector<int32_t> srcLimbsVec;
    if (auto srcAttr = op.getSrcLimbIndices()) {
      srcLimbsVec.assign(srcAttr->begin(), srcAttr->end());
    } else {
      srcLimbsVec = {0, 1};
    }
    SmallVector<int32_t> outLimbsVec;
    outLimbsVec.reserve(outLimbs);
    for (int32_t i = 0; i < outLimbs; ++i) outLimbsVec.push_back(i);

    SmallVector<int32_t> parLimbsVec;
    parLimbsVec.reserve(raisedLimbs);
    for (int32_t i = 0; i < raisedLimbs; ++i) parLimbsVec.push_back(i);

    SmallVector<int32_t> auxLimbsVec = {static_cast<int32_t>(totalPrimes - 2),
                                        static_cast<int32_t>(totalPrimes - 1)};
    SmallVector<int32_t> evkAuxLimbsVec = {
        static_cast<int32_t>(raisedLimbs),
        static_cast<int32_t>(raisedLimbs + 1)};

    DenseI32ArrayAttr srcLimbsAttr = rewriter.getDenseI32ArrayAttr(srcLimbsVec);
    DenseI32ArrayAttr outLimbsAttr = rewriter.getDenseI32ArrayAttr(outLimbsVec);
    DenseI32ArrayAttr parLimbsAttr = rewriter.getDenseI32ArrayAttr(parLimbsVec);
    DenseI32ArrayAttr auxLimbsAttr = rewriter.getDenseI32ArrayAttr(auxLimbsVec);
    DenseI32ArrayAttr evkAuxLimbsAttr =
        rewriter.getDenseI32ArrayAttr(evkAuxLimbsVec);

    IntegerAttr partId = op.getPartitionIdAttr();
    IntegerAttr partSize = op.getPartitionSizeAttr();
    IntegerAttr keyLevelAttr = op.getKeyLevelAttr();
    // Cerium EvalKeyType: Bootstrap = 3, Bootstrap2 (ephemeral) = 5.
    int32_t keyKind = op.getUseEphemeralKey() ? 5 : 3;

    Location loc = op.getLoc();
    auto emptyOf = [&](RankedTensorType ty) {
      return tensor::EmptyOp::create(rewriter, loc, ty.getShape(),
                                     ty.getElementType())
          .getResult();
    };
    auto wideTy = RankedTensorType::get({1, degree}, rewriter.getI64Type());
    auto raisedTy =
        RankedTensorType::get({raisedLimbs, degree}, srcTy.getElementType());
    auto extTy = srcTy;  // 2 x N x i32

    // 1. INTT + RSV on c0 and c1.
    Value c0Intt = InttOp::create(rewriter, loc, op.getC0(), emptyOf(srcTy),
                                  srcLimbsAttr, partId, partSize)
                       .getResult()[0];
    Value c1Intt = InttOp::create(rewriter, loc, op.getC1(), emptyOf(srcTy),
                                  srcLimbsAttr, partId, partSize)
                       .getResult()[0];
    Value c0Rsv = RsvOp::create(rewriter, loc, c0Intt, emptyOf(wideTy),
                                srcLimbsAttr, partId, partSize)
                      .getResult()[0];
    Value c1Rsv = RsvOp::create(rewriter, loc, c1Intt, emptyOf(wideTy),
                                srcLimbsAttr, partId, partSize)
                      .getResult()[0];

    // 2. c0 mod-raise path: ModReduce -> NTT -> t6 (L_out limbs).
    Value c0Mod =
        ModReduceOp::create(rewriter, loc, c0Rsv, emptyOf(outTy), srcLimbsAttr,
                            outLimbsAttr, partId, partSize)
            .getResult()[0];
    Value c0Ntt = NttOp::create(rewriter, loc, c0Mod, emptyOf(outTy),
                                outLimbsAttr, partId, partSize)
                      .getResult()[0];

    // 3. c1 mod-raise to Par [0..L_out] and Ext [aux0, aux1], then NTT.
    Value c1ModPar =
        ModReduceOp::create(rewriter, loc, c1Rsv, emptyOf(raisedTy),
                            srcLimbsAttr, parLimbsAttr, partId, partSize)
            .getResult()[0];
    Value c1ModExt =
        ModReduceOp::create(rewriter, loc, c1Rsv, emptyOf(extTy), srcLimbsAttr,
                            auxLimbsAttr, partId, partSize)
            .getResult()[0];
    Value t7Par = NttOp::create(rewriter, loc, c1ModPar, emptyOf(raisedTy),
                                parLimbsAttr, partId, partSize)
                      .getResult()[0];
    Value t7Ext = NttOp::create(rewriter, loc, c1ModExt, emptyOf(extTy),
                                auxLimbsAttr, partId, partSize)
                      .getResult()[0];

    // 4. Single-digit zero-copy EVK lookup + multiply + ModDown + single-limb
    // rescale by p.
    Value rescaled[2];
    for (int32_t polyIdx = 0; polyIdx < 2; ++polyIdx) {
      Value evkPar = LoadEvkOp::create(rewriter, loc, raisedTy, keyKind,
                                       /*key_step=*/0, /*digit_idx=*/0, polyIdx,
                                       parLimbsAttr, keyLevelAttr)
                         .getResult();
      Value tPar =
          MulOp::create(rewriter, loc, t7Par, evkPar, emptyOf(raisedTy),
                        parLimbsAttr, partId, partSize)
              .getResult()[0];
      Value evkExt = LoadEvkOp::create(rewriter, loc, extTy, keyKind,
                                       /*key_step=*/0, /*digit_idx=*/0, polyIdx,
                                       evkAuxLimbsAttr, keyLevelAttr)
                         .getResult();
      Value tExt = MulOp::create(rewriter, loc, t7Ext, evkExt, emptyOf(extTy),
                                 auxLimbsAttr, partId, partSize)
                       .getResult()[0];
      Value bIn = InttOp::create(rewriter, loc, tExt, emptyOf(extTy),
                                 auxLimbsAttr, partId, partSize)
                      .getResult()[0];
      Value bPar = BConvOp::create(rewriter, loc, bIn, emptyOf(raisedTy),
                                   auxLimbsAttr, parLimbsAttr, partId, partSize)
                       .getResult()[0];
      Value temp = SudOp::create(rewriter, loc, tPar, bPar, emptyOf(raisedTy),
                                 auxLimbsAttr, parLimbsAttr, partId, partSize)
                       .getResult()[0];
      Value rsOutInit = (polyIdx == 1) ? op.getOut1() : emptyOf(outTy);
      rescaled[polyIdx] = RescaleOp::create(rewriter, loc, temp, rsOutInit,
                                            outLimbsAttr, partId, partSize)
                              .getResult();
    }

    // 5. Add c0_ntt to rescaled[0].
    Value out0 = AddOp::create(rewriter, loc, c0Ntt, rescaled[0], op.getOut0(),
                               outLimbsAttr, partId, partSize)
                     .getResult()[0];
    rewriter.replaceOp(op, {out0, rescaled[1]});
    return success();
  }
};

struct ExpandModSwitch : public impl::ExpandModSwitchBase<ExpandModSwitch> {
  using impl::ExpandModSwitchBase<ExpandModSwitch>::ExpandModSwitchBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);
    patterns
        .add<ExpandRescaleOp, ExpandDoubleRescaleOp, ExpandBootstrapModRaiseOp>(
            context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
