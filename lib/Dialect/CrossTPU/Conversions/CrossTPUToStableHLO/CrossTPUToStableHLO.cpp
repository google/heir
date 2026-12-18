#include "lib/Dialect/CrossTPU/Conversions/CrossTPUToStableHLO/CrossTPUToStableHLO.h"

#include <cstdint>
#include <utility>

#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.h"
#include "lib/Dialect/CrossTPU/Utils/CrossLib/FiniteField.h"
#include "lib/Utils/ConversionUtils.h"
#include "lib/Utils/Utils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/Transforms/FuncConversions.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"                  // from @stablehlo

namespace mlir::heir::cross_tpu {

#define GEN_PASS_DEF_CROSSTPUTOSTABLEHLO
#include "lib/Dialect/CrossTPU/Conversions/CrossTPUToStableHLO/CrossTPUToStableHLO.h.inc"

namespace {

bool isCrossTPUTensor(Type type) {
  auto tensorTy = dyn_cast<RankedTensorType>(type);
  return tensorTy &&
         isa_and_nonnull<cross_tpu::EncodingAttr>(tensorTy.getEncoding());
}

FailureOr<std::pair<int64_t, int64_t>> factorRingDegree(
    int64_t degree, int rOpt, int cOpt, Operation* diagOp = nullptr) {
  if (degree <= 0 || !llvm::isPowerOf2_64(static_cast<uint64_t>(degree))) {
    if (diagOp) {
      diagOp->emitError() << "polynomial degree must be a power of two, got "
                          << degree;
    }
    return failure();
  }

  int64_t rDim = rOpt;
  int64_t cDim = cOpt;
  if (rOpt == 0 && cOpt == 0) {
    rDim = int64_t{1} << (llvm::Log2_64(static_cast<uint64_t>(degree)) / 2);
    cDim = degree / rDim;
  } else if (rOpt > 0 && cOpt == 0) {
    cDim = degree / rDim;
  } else if (rOpt == 0 && cOpt > 0) {
    rDim = degree / cDim;
  }

  if (rDim <= 0 || cDim <= 0 || rDim * cDim != degree) {
    if (diagOp) {
      diagOp->emitError() << "degree layout (r=" << rOpt << ", c=" << cOpt
                          << ") does not multiply to ring degree " << degree;
    }
    return failure();
  }
  return std::make_pair(rDim, cDim);
}

// Tensor<batch, n, degree, numModuli> -> Tensor<batch, n, r, c, numModuli>
FailureOr<RankedTensorType> convertRank4ToCanonicalRank5(
    RankedTensorType tensorTy, int64_t maxModuli, int rOpt, int cOpt,
    Operation* diagOp = nullptr) {
  int64_t batch = tensorTy.getDimSize(0);
  int64_t size = tensorTy.getDimSize(1);
  int64_t degree = tensorTy.getDimSize(2);
  int64_t numModuli = tensorTy.getDimSize(3);

  if (numModuli <= 0 || numModuli > maxModuli) {
    if (diagOp) {
      diagOp->emitError() << "num_moduli (" << numModuli
                          << ") must be in [1, qtower.size()] (" << maxModuli
                          << ")";
    }
    return failure();
  }

  FailureOr<std::pair<int64_t, int64_t>> layout =
      factorRingDegree(degree, rOpt, cOpt, diagOp);
  if (failed(layout)) return failure();

  return RankedTensorType::get(
      {batch, size, layout->first, layout->second, numModuli},
      tensorTy.getElementType());
}

class CanonicalRank5TensorTypeConverter : public TypeConverter {
 public:
  CanonicalRank5TensorTypeConverter(int64_t maxModuli, int rOpt, int cOpt) {
    addConversion([](Type type) { return type; });
    addConversion([maxModuli, rOpt, cOpt](RankedTensorType type) -> Type {
      if (!isCrossTPUTensor(type)) return type;
      FailureOr<RankedTensorType> converted =
          convertRank4ToCanonicalRank5(type, maxModuli, rOpt, cOpt);
      if (failed(converted)) return Type();
      return *converted;
    });
  }
};

// Broadcasts the first `num_moduli` primes of `qtower` onto dim 4 of
// `u64TensorTy`.
Value broadcastModuliToRank5(ImplicitLocOpBuilder& b,
                             RankedTensorType u64TensorTy,
                             ArrayRef<int64_t> qtower) {
  int64_t numModuli = u64TensorTy.getDimSize(4);
  auto ui64Ty = IntegerType::get(b.getContext(), 64, IntegerType::Unsigned);
  auto q1DTy = RankedTensorType::get({numModuli}, ui64Ty);
  SmallVector<APInt> qVals;
  qVals.reserve(numModuli);
  for (int64_t q : qtower.take_front(numModuli)) {
    qVals.emplace_back(/*numBits=*/64, static_cast<uint64_t>(q),
                       /*isSigned=*/false);
  }
  Value q1D =
      stablehlo::ConstantOp::create(b, DenseElementsAttr::get(q1DTy, qVals));
  return stablehlo::BroadcastInDimOp::create(b, u64TensorTy, q1D,
                                             b.getDenseI64ArrayAttr({4}));
}

// Returns failure or the canonical rank-5 tensor type of the given operands.
FailureOr<RankedTensorType> validateRank5BinaryOperands(
    Operation* op, Value lhs, Value rhs, Type expectedResultTy,
    int64_t maxModuli, ConversionPatternRewriter& rewriter) {
  auto u32TensorTy = dyn_cast<RankedTensorType>(lhs.getType());
  if (!u32TensorTy || u32TensorTy != rhs.getType() ||
      u32TensorTy != expectedResultTy || u32TensorTy.getRank() != 5 ||
      !u32TensorTy.getElementType().isUnsignedInteger(32) ||
      u32TensorTy.getDimSize(4) > maxModuli) {
    return rewriter.notifyMatchFailure(
        op, "expected matching rank-5 ui32 ciphertext tensors");
  }
  return u32TensorTy;
}

struct ConvertAddOp : public OpConversionPattern<cross_tpu::AddOp> {
  ConvertAddOp(TypeConverter& converter, MLIRContext* ctx,
               ArrayRef<int64_t> qtower)
      : OpConversionPattern<cross_tpu::AddOp>(converter, ctx), qtower(qtower) {}

  LogicalResult matchAndRewrite(
      cross_tpu::AddOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type expectedResultTy =
        getTypeConverter()->convertType(op.getResult().getType());
    FailureOr<RankedTensorType> u32TensorTy = validateRank5BinaryOperands(
        op, adaptor.getLhs(), adaptor.getRhs(), expectedResultTy,
        static_cast<int64_t>(qtower.size()), rewriter);
    if (failed(u32TensorTy)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto ui64Ty = IntegerType::get(b.getContext(), 64, IntegerType::Unsigned);
    auto u64TensorTy = RankedTensorType::get(u32TensorTy->getShape(), ui64Ty);

    Value lhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getLhs());
    Value rhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getRhs());
    Value sum64 = stablehlo::AddOp::create(b, lhs64, rhs64);
    Value q5D = broadcastModuliToRank5(b, u64TensorTy, qtower);

    // (lhs + rhs >= q) ? (lhs + rhs - q) : (lhs + rhs)
    Value geMask = stablehlo::CompareOp::create(
        b, sum64, q5D, stablehlo::ComparisonDirection::GE,
        stablehlo::ComparisonType::UNSIGNED);
    Value diff64 = stablehlo::SubtractOp::create(b, sum64, q5D);
    Value reduced64 = stablehlo::SelectOp::create(b, geMask, diff64, sum64);
    Value res32 = stablehlo::ConvertOp::create(b, *u32TensorTy, reduced64);

    rewriter.replaceOp(op, res32);
    return success();
  }

 private:
  ArrayRef<int64_t> qtower;
};

struct ConvertSubOp : public OpConversionPattern<cross_tpu::SubOp> {
  ConvertSubOp(TypeConverter& converter, MLIRContext* ctx,
               ArrayRef<int64_t> qtower)
      : OpConversionPattern<cross_tpu::SubOp>(converter, ctx), qtower(qtower) {}

  LogicalResult matchAndRewrite(
      cross_tpu::SubOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type expectedResultTy =
        getTypeConverter()->convertType(op.getResult().getType());
    FailureOr<RankedTensorType> u32TensorTy = validateRank5BinaryOperands(
        op, adaptor.getLhs(), adaptor.getRhs(), expectedResultTy,
        static_cast<int64_t>(qtower.size()), rewriter);
    if (failed(u32TensorTy)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto ui64Ty = IntegerType::get(b.getContext(), 64, IntegerType::Unsigned);
    auto u64TensorTy = RankedTensorType::get(u32TensorTy->getShape(), ui64Ty);

    Value lhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getLhs());
    Value rhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getRhs());
    Value q5D = broadcastModuliToRank5(b, u64TensorTy, qtower);

    // ((lhs < rhs) ? (lhs + q) : lhs) - rhs
    Value ltMask = stablehlo::CompareOp::create(
        b, lhs64, rhs64, stablehlo::ComparisonDirection::LT,
        stablehlo::ComparisonType::UNSIGNED);
    Value lhsPlusQ = stablehlo::AddOp::create(b, lhs64, q5D);
    Value adjLhs = stablehlo::SelectOp::create(b, ltMask, lhsPlusQ, lhs64);
    Value diff64 = stablehlo::SubtractOp::create(b, adjLhs, rhs64);
    Value res32 = stablehlo::ConvertOp::create(b, *u32TensorTy, diff64);

    rewriter.replaceOp(op, res32);
    return success();
  }

 private:
  ArrayRef<int64_t> qtower;
};

struct ConvertMulOp : public OpConversionPattern<cross_tpu::MulOp> {
  ConvertMulOp(TypeConverter& converter, MLIRContext* ctx,
               ArrayRef<int64_t> qtower)
      : OpConversionPattern<cross_tpu::MulOp>(converter, ctx), qtower(qtower) {}

  LogicalResult matchAndRewrite(
      cross_tpu::MulOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type expectedResultTy =
        getTypeConverter()->convertType(op.getResult().getType());
    FailureOr<RankedTensorType> u32TensorTy = validateRank5BinaryOperands(
        op, adaptor.getLhs(), adaptor.getRhs(), expectedResultTy,
        static_cast<int64_t>(qtower.size()), rewriter);
    if (failed(u32TensorTy)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto ui64Ty = IntegerType::get(b.getContext(), 64, IntegerType::Unsigned);
    auto u64TensorTy = RankedTensorType::get(u32TensorTy->getShape(), ui64Ty);

    Value lhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getLhs());
    Value rhs64 =
        stablehlo::ConvertOp::create(b, u64TensorTy, adaptor.getRhs());
    Value prod64 = stablehlo::MulOp::create(b, lhs64, rhs64);

    int64_t numModuli = u32TensorTy->getDimSize(4);
    Value res32 = barrettReduce(b, prod64, qtower.take_front(numModuli));
    rewriter.replaceOp(op, res32);
    return success();
  }

 private:
  ArrayRef<int64_t> qtower;
};

struct ConvertExtractSliceOp
    : public OpConversionPattern<tensor::ExtractSliceOp> {
  using OpConversionPattern<tensor::ExtractSliceOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      tensor::ExtractSliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!isCrossTPUTensor(op.getSourceType()) ||
        !isCrossTPUTensor(op.getType())) {
      return rewriter.notifyMatchFailure(
          op, "expected cross_tpu-encoded source and result tensors");
    }

    ArrayRef<int64_t> offsets = op.getStaticOffsets();
    ArrayRef<int64_t> sizes = op.getStaticSizes();
    ArrayRef<int64_t> strides = op.getStaticStrides();
    if (llvm::any_of(offsets, ShapedType::isDynamic) ||
        llvm::any_of(sizes, ShapedType::isDynamic) ||
        llvm::any_of(strides, ShapedType::isDynamic)) {
      return rewriter.notifyMatchFailure(
          op, "expected static offsets, sizes, and strides");
    }

    RankedTensorType srcTy = op.getSourceType();
    for (int64_t dim : {0, 2, 3}) {
      if (offsets[dim] != 0 || sizes[dim] != srcTy.getDimSize(dim) ||
          strides[dim] != 1) {
        return rewriter.notifyMatchFailure(
            op, "only unit-stride slicing along dimension 1 is supported");
      }
    }
    if (strides[1] != 1) {
      return rewriter.notifyMatchFailure(
          op, "only unit-stride slicing along dimension 1 is supported");
    }

    auto convertedSrcTy =
        dyn_cast<RankedTensorType>(adaptor.getSource().getType());
    auto convertedResTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!convertedSrcTy || !convertedResTy || convertedSrcTy.getRank() != 5 ||
        convertedResTy.getRank() != 5) {
      return rewriter.notifyMatchFailure(
          op, "expected rank-5 converted source and result tensors");
    }

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    Value slice = stablehlo::SliceOp::create(
        b, convertedResTy, adaptor.getSource(),
        b.getDenseI64ArrayAttr({0, offsets[1], 0, 0, 0}),
        b.getDenseI64ArrayAttr(
            {convertedSrcTy.getDimSize(0), offsets[1] + sizes[1],
             convertedSrcTy.getDimSize(2), convertedSrcTy.getDimSize(3),
             convertedSrcTy.getDimSize(4)}),
        b.getDenseI64ArrayAttr({1, 1, 1, 1, 1}));
    rewriter.replaceOp(op, slice);
    return success();
  }
};

struct ConvertConcatOp : public OpConversionPattern<tensor::ConcatOp> {
  using OpConversionPattern<tensor::ConcatOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      tensor::ConcatOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!isCrossTPUTensor(op.getResultType()) ||
        !llvm::all_of(op.getInputs().getTypes(), isCrossTPUTensor)) {
      return rewriter.notifyMatchFailure(
          op, "expected all concat inputs and result to be cross_tpu-encoded");
    }
    if (op.getDim() != 1) {
      return rewriter.notifyMatchFailure(
          op, "only concatenation along dimension 1 is supported");
    }

    auto convertedResTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResultType()));
    if (!convertedResTy || convertedResTy.getRank() != 5 ||
        !llvm::all_of(adaptor.getInputs().getTypes(), [](Type ty) {
          auto ranked = dyn_cast<RankedTensorType>(ty);
          return ranked && ranked.getRank() == 5;
        })) {
      return rewriter.notifyMatchFailure(
          op, "expected rank-5 converted concat inputs and result");
    }

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    Value concat = stablehlo::ConcatenateOp::create(
        b, convertedResTy, adaptor.getInputs(), b.getI64IntegerAttr(1));
    rewriter.replaceOp(op, concat);
    return success();
  }
};

LogicalResult validateRank4Types(ModuleOp module, int64_t maxModuli, int rOpt,
                                 int cOpt) {
  auto checkType = [&](Type ty, Operation* diagOp) -> LogicalResult {
    if (!isCrossTPUTensor(ty)) return success();
    return failure(failed(convertRank4ToCanonicalRank5(
        cast<RankedTensorType>(ty), maxModuli, rOpt, cOpt, diagOp)));
  };

  for (auto funcOp : module.getOps<func::FuncOp>()) {
    for (Type inTy : funcOp.getFunctionType().getInputs()) {
      if (failed(checkType(inTy, funcOp))) return failure();
    }
    for (Type resTy : funcOp.getFunctionType().getResults()) {
      if (failed(checkType(resTy, funcOp))) return failure();
    }
  }

  LogicalResult res = success();
  walkValues(module, [&](Value value) {
    if (failed(res)) return;
    Operation* diagOp = value.getDefiningOp();
    if (!diagOp) diagOp = value.getParentRegion()->getParentOp();
    res = checkType(value.getType(), diagOp);
  });
  return res;
}

struct CrossTPUToStableHLO
    : public impl::CrossTPUToStableHLOBase<CrossTPUToStableHLO> {
  using CrossTPUToStableHLOBase::CrossTPUToStableHLOBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (r < 0 || c < 0 || (r > 0 && !llvm::isPowerOf2_64(r)) ||
        (c > 0 && !llvm::isPowerOf2_64(c))) {
      module.emitError()
          << "r and c must be powers of two (or 0 for auto), got r=" << r
          << ", c=" << c;
      return signalPassFailure();
    }

    auto params =
        module->getAttrOfType<cross_tpu::ParamsAttr>("cross_tpu.params");
    if (!params) {
      module.emitError(
          "cross-tpu-to-stablehlo requires cross_tpu.params attribute on "
          "module");
      return signalPassFailure();
    }
    ArrayRef<int64_t> qtower = params.getQtower().asArrayRef();
    int64_t maxModuli = static_cast<int64_t>(qtower.size());

    if (failed(validateRank4Types(module, maxModuli, r, c))) {
      return signalPassFailure();
    }

    MLIRContext* ctx = &getContext();
    CanonicalRank5TensorTypeConverter typeConverter(maxModuli, r, c);

    ConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<stablehlo::StablehloDialect>();
    target.addIllegalDialect<cross_tpu::CrossTPUDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<ConvertAddOp, ConvertSubOp, ConvertMulOp>(typeConverter, ctx,
                                                           qtower);
    patterns.add<ConvertExtractSliceOp, ConvertConcatOp>(typeConverter, ctx);
    addStructuralConversionPatterns(typeConverter, patterns, target);
    target.markUnknownOpDynamicallyLegal([&](Operation* op) {
      return typeConverter.isLegal(op) &&
             (isNotBranchOpInterfaceOrReturnLikeOp(op) ||
              isLegalForBranchOpInterfaceTypeConversionPattern(op,
                                                               typeConverter) ||
              isLegalForReturnOpTypeConversionPattern(op, typeConverter));
    });

    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(
            applyFullConversion(module, target, std::move(patterns), config))) {
      return signalPassFailure();
    }

    module->removeAttr("cross_tpu.params");
  }
};

}  // namespace

}  // namespace mlir::heir::cross_tpu
