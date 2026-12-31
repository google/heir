#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "lib/Dialect/BGV/IR/BGVAttributes.h"
#include "lib/Dialect/BGV/IR/BGVDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.h"
#include "lib/Dialect/LWE/IR/LWEDialect.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialAttributes.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "lib/Utils/ConversionUtils.h"
#include "llvm/include/llvm/ADT/APInt.h"                 // from @llvm-project
#include "llvm/include/llvm/ADT/ArrayRef.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"           // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

namespace mlir::heir::lwe {

#define GEN_PASS_DEF_LWETOCROSSTPU
#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h.inc"

namespace {

// Fetches modulus from a mod_arith::ModArithType.
FailureOr<int64_t> extractUi32Modulus(mod_arith::ModArithType modType) {
  APInt mod = modType.getModulus().getValue();
  if (mod.isNegative() || mod.getActiveBits() > 32) return failure();

  int64_t val = static_cast<int64_t>(mod.getZExtValue());

  if (val <= 1) return failure();
  return val;
}

// Fetches the dynamic qtower moduli from a LWECiphertextType.
FailureOr<SmallVector<int64_t>> extractModuli(lwe::LWECiphertextType ctType) {
  auto ring = ctType.getCiphertextSpace().getRing();
  Type coeffType = ring.getCoefficientType();
  SmallVector<int64_t> moduli;

  if (auto rnsType = dyn_cast<rns::RNSType>(coeffType)) {
    if (rnsType.getBasisTypes().empty()) return failure();
    moduli.reserve(rnsType.getBasisTypes().size());

    for (Type basis : rnsType.getBasisTypes()) {
      mod_arith::ModArithType modType =
          dyn_cast<mod_arith::ModArithType>(basis);
      if (!modType) return failure();

      FailureOr<int64_t> q = extractUi32Modulus(modType);

      if (failed(q)) return failure();
      moduli.push_back(*q);
    }

    return moduli;
  }
  // Single modulus type.
  mod_arith::ModArithType modType =
      dyn_cast<mod_arith::ModArithType>(coeffType);
  if (!modType) return failure();

  FailureOr<int64_t> q = extractUi32Modulus(modType);
  if (failed(q)) return failure();

  moduli.push_back(*q);
  return moduli;
}

class LWEToCrossTPUTypeConverter : public TypeConverter {
 public:
  LWEToCrossTPUTypeConverter(MLIRContext* ctx, ArrayRef<int64_t> qtower) {
    addConversion([ctx, qtower](Type type) -> Type {
      auto ctType =
          dyn_cast<lwe::LWECiphertextType>(getElementTypeOrSelf(type));
      if (!ctType) return type;

      int64_t batchSize = 1;
      if (auto shapedTy = dyn_cast<ShapedType>(type)) {
        auto tensorTy = dyn_cast<RankedTensorType>(shapedTy);
        if (!tensorTy || tensorTy.getRank() != 1 || tensorTy.isDynamicDim(0))
          return Type();
        batchSize = tensorTy.getDimSize(0);
      }

      auto ctSpace = ctType.getCiphertextSpace();
      int64_t size = ctSpace.getSize();
      polynomial::IntPolynomialAttr polyMod =
          ctSpace.getRing().getPolynomialModulus();
      if (!polyMod) return Type();

      int64_t degree = polyMod.getPolynomial().getDegree();
      FailureOr<SmallVector<int64_t>> moduli = extractModuli(ctType);
      if (failed(moduli) || batchSize <= 0 || size <= 0 || degree <= 0)
        return Type();
      if (moduli->size() > qtower.size() ||
          !std::equal(moduli->begin(), moduli->end(), qtower.begin())) {
        return Type();
      }

      auto ui32 = IntegerType::get(ctx, 32, IntegerType::Unsigned);
      auto encoding = cross_tpu::EncodingAttr::get(ctx);
      return RankedTensorType::get(
          {batchSize, size, degree, static_cast<int64_t>(moduli->size())}, ui32,
          encoding);
    });
  }
};

template <typename SourceOp, typename TargetOp>
struct ConvertBinOp : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      SourceOp op, typename SourceOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type resultType =
        this->getTypeConverter()->convertType(op.getOutput().getType());
    if (!resultType) return failure();
    if (adaptor.getLhs().getType() != resultType ||
        adaptor.getRhs().getType() != resultType) {
      return rewriter.notifyMatchFailure(
          op, "expected matching converted operand and result types");
    }

    rewriter.replaceOpWithNewOp<TargetOp>(op, resultType, adaptor.getLhs(),
                                          adaptor.getRhs());
    return success();
  }
};

struct ConvertRMulOp : public OpConversionPattern<lwe::RMulOp> {
  using OpConversionPattern<lwe::RMulOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      lwe::RMulOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto lhsTy = dyn_cast<RankedTensorType>(adaptor.getLhs().getType());
    auto rhsTy = dyn_cast<RankedTensorType>(adaptor.getRhs().getType());
    auto resultTy = dyn_cast_if_present<RankedTensorType>(
        getTypeConverter()->convertType(op.getOutput().getType()));
    if (!lhsTy || !rhsTy || !resultTy || lhsTy.getRank() != 4 ||
        rhsTy.getRank() != 4 || resultTy.getRank() != 4) {
      return rewriter.notifyMatchFailure(
          op, "expected rank-4 tensor converted operand and result types");
    }

    auto areCompatibleTypes = [&]() {
      int64_t lhsBatch = lhsTy.getDimSize(0);
      int64_t lhsSize = lhsTy.getDimSize(1);
      int64_t lhsDegree = lhsTy.getDimSize(2);
      int64_t lhsNumModuli = lhsTy.getDimSize(3);

      int64_t rhsBatch = rhsTy.getDimSize(0);
      int64_t rhsSize = rhsTy.getDimSize(1);
      int64_t rhsDegree = rhsTy.getDimSize(2);
      int64_t rhsNumModuli = rhsTy.getDimSize(3);

      int64_t resultBatch = resultTy.getDimSize(0);
      int64_t resultSize = resultTy.getDimSize(1);
      int64_t resultDegree = resultTy.getDimSize(2);
      int64_t resultNumModuli = resultTy.getDimSize(3);

      return lhsBatch == rhsBatch && lhsBatch == resultBatch &&
             lhsDegree == rhsDegree && lhsDegree == resultDegree &&
             lhsNumModuli == rhsNumModuli && lhsNumModuli == resultNumModuli &&
             resultSize == lhsSize + rhsSize - 1 &&
             lhsTy.getElementType() == resultTy.getElementType() &&
             rhsTy.getElementType() == resultTy.getElementType() &&
             lhsTy.getEncoding() == resultTy.getEncoding() &&
             rhsTy.getEncoding() == resultTy.getEncoding();
    };
    if (!areCompatibleTypes()) {
      return rewriter.notifyMatchFailure(
          op, "expected compatible converted operand and result shapes");
    }

    int64_t batch = resultTy.getDimSize(0);
    int64_t lhsSize = lhsTy.getDimSize(1);
    int64_t rhsSize = rhsTy.getDimSize(1);
    int64_t outSize = resultTy.getDimSize(1);
    int64_t degree = resultTy.getDimSize(2);
    int64_t numModuli = resultTy.getDimSize(3);

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto sliceTy = RankedTensorType::get({batch, 1, degree, numModuli},
                                         resultTy.getElementType(),
                                         resultTy.getEncoding());
    auto extractParts = [&](Value ct, int64_t size) {
      SmallVector<Value> parts;
      parts.reserve(size);
      if (size == 1) {
        parts.push_back(ct);
        return parts;
      }
      SmallVector<OpFoldResult> sizes = {
          b.getIndexAttr(batch), b.getIndexAttr(1), b.getIndexAttr(degree),
          b.getIndexAttr(numModuli)};
      SmallVector<OpFoldResult> strides(4, b.getIndexAttr(1));
      for (int64_t i = 0; i < size; ++i) {
        SmallVector<OpFoldResult> offsets = {
            b.getIndexAttr(0), b.getIndexAttr(i), b.getIndexAttr(0),
            b.getIndexAttr(0)};
        parts.push_back(tensor::ExtractSliceOp::create(b, sliceTy, ct, offsets,
                                                       sizes, strides));
      }
      return parts;
    };

    SmallVector<Value> lhsParts = extractParts(adaptor.getLhs(), lhsSize);
    SmallVector<Value> rhsParts = extractParts(adaptor.getRhs(), rhsSize);

    // Ciphertext polynomial-vector convolution in NTT domain:
    // out[i + j] += lhs[i] * rhs[j].
    SmallVector<Value> outParts(outSize);
    for (int64_t i = 0; i < lhsSize; ++i) {
      for (int64_t j = 0; j < rhsSize; ++j) {
        Value prod = cross_tpu::MulOp::create(b, lhsParts[i], rhsParts[j]);
        int64_t k = i + j;
        outParts[k] =
            outParts[k] ? Value(cross_tpu::AddOp::create(b, outParts[k], prod))
                        : prod;
      }
    }

    if (outSize == 1) {
      rewriter.replaceOp(op, outParts[0]);
      return success();
    }
    // Pass resultTy explicitly so #cross_tpu.encoding is preserved since the
    // type-inferring builder drops tensor encodings.
    Value concat = tensor::ConcatOp::create(b, resultTy, /*dim=*/1, outParts);
    rewriter.replaceOp(op, concat);
    return success();
  }
};

bool isValidUi32ModulusArray(DenseI64ArrayAttr attr) {
  constexpr int64_t kMaxUi32Modulus = int64_t{1} << 32;
  if (!attr || attr.empty()) return false;
  for (int64_t modulus : attr.asArrayRef()) {
    if (modulus <= 1 || modulus >= kMaxUi32Modulus) return false;
  }
  return true;
}

}  // namespace

struct LWEToCrossTPU : public impl::LWEToCrossTPUBase<LWEToCrossTPU> {
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    Attribute schemeParam = getSchemeParamAttr(module);
    DenseI64ArrayAttr qtower;
    DenseI64ArrayAttr ptower;
    StringRef schemeAttrName;
    if (auto ckksParam = dyn_cast<ckks::SchemeParamAttr>(schemeParam)) {
      qtower = ckksParam.getQ();
      ptower = ckksParam.getP();
      schemeAttrName = ckks::CKKSDialect::kSchemeParamAttrName;
    } else if (auto bgvParam = dyn_cast<bgv::SchemeParamAttr>(schemeParam)) {
      qtower = bgvParam.getQ();
      ptower = bgvParam.getP();
      schemeAttrName = bgv::BGVDialect::kSchemeParamAttrName;
    } else {
      module.emitError(
          "lwe-to-cross-tpu requires ckks.schemeParam or bgv.schemeParam "
          "attribute on module");
      return signalPassFailure();
    }

    if (!isValidUi32ModulusArray(qtower)) {
      module.emitError(
          "lwe-to-cross-tpu requires non-empty schemeParam Q moduli in "
          "(1, 2^32)");
      return signalPassFailure();
    }
    if (!isValidUi32ModulusArray(ptower)) {
      module.emitError(
          "lwe-to-cross-tpu requires non-empty schemeParam P moduli in "
          "(1, 2^32)");
      return signalPassFailure();
    }

    LWEToCrossTPUTypeConverter typeConverter(context, qtower.asArrayRef());
    ConversionTarget target(*context);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<cross_tpu::CrossTPUDialect, tensor::TensorDialect>();
    target.addIllegalDialect<lwe::LWEDialect>();

    RewritePatternSet patterns(context);
    patterns.add<ConvertBinOp<lwe::RAddOp, cross_tpu::AddOp>,
                 ConvertBinOp<lwe::RSubOp, cross_tpu::SubOp>, ConvertRMulOp>(
        typeConverter, context);
    addStructuralConversionPatterns(typeConverter, patterns, target);

    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(applyPartialConversion(module, target, std::move(patterns),
                                      config))) {
      return signalPassFailure();
    }

    auto params = cross_tpu::ParamsAttr::get(context, qtower, ptower);
    module->setAttr("cross_tpu.params", params);
    module->removeAttr(schemeAttrName);
  }
};

}  // namespace mlir::heir::lwe
