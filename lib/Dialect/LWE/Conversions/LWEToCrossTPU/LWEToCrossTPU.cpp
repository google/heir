#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialAttributes.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "lib/Utils/ConversionUtils.h"
#include "llvm/include/llvm/ADT/APInt.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project
#include "mlir/include/mlir/Support/WalkResult.h"       // from @llvm-project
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
  explicit LWEToCrossTPUTypeConverter(MLIRContext* ctx) {
    addConversion([](Type type) { return type; });
    addConversion([ctx](lwe::LWECiphertextType ctType) -> Type {
      auto ctSpace = ctType.getCiphertextSpace();
      int64_t size = ctSpace.getSize();
      polynomial::IntPolynomialAttr polyMod =
          ctSpace.getRing().getPolynomialModulus();
      if (!polyMod) return Type();
      int64_t degree = polyMod.getPolynomial().getDegree();
      FailureOr<SmallVector<int64_t>> moduli = extractModuli(ctType);
      if (failed(moduli) || size <= 0 || degree <= 0) return Type();
      auto ui32 = IntegerType::get(ctx, 32, IntegerType::Unsigned);
      return RankedTensorType::get(
          {1, size, degree, static_cast<int64_t>(moduli->size())}, ui32);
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
    rewriter.replaceOpWithNewOp<TargetOp>(op, resultType, adaptor.getLhs(),
                                          adaptor.getRhs());
    return success();
  }
};

// Collects the longest common qtower across all LWE ciphertexts in `module`,
// verifying that every ciphertext's moduli are a prefix of it.
FailureOr<SmallVector<int64_t>> collectModuleQTower(ModuleOp module) {
  SmallVector<int64_t> qtower;
  auto recordType = [&](Operation* op, Type type) -> LogicalResult {
    auto ctType = dyn_cast<lwe::LWECiphertextType>(type);
    if (!ctType) return success();
    auto ctSpace = ctType.getCiphertextSpace();
    polynomial::IntPolynomialAttr polyMod =
        ctSpace.getRing().getPolynomialModulus();
    if (!polyMod || ctSpace.getSize() <= 0 ||
        polyMod.getPolynomial().getDegree() <= 0) {
      return op->emitError(
          "lwe-to-cross-tpu requires a positive ciphertext size and "
          "polynomial modulus degree");
    }
    FailureOr<SmallVector<int64_t>> moduli = extractModuli(ctType);
    if (failed(moduli)) {
      return op->emitError(
          "lwe-to-cross-tpu requires RNS or mod_arith ciphertext moduli in "
          "(1, 2^32)");
    }
    size_t minLen = std::min(qtower.size(), moduli->size());
    if (!std::equal(qtower.begin(), qtower.begin() + minLen, moduli->begin())) {
      return op->emitError("incompatible RNS prime towers in module");
    }
    if (moduli->size() > qtower.size()) {
      qtower = std::move(*moduli);
    }
    return success();
  };

  WalkResult res = module.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
      for (Type t : funcOp.getArgumentTypes()) {
        if (failed(recordType(op, t))) return WalkResult::interrupt();
      }
      for (Type t : funcOp.getResultTypes()) {
        if (failed(recordType(op, t))) return WalkResult::interrupt();
      }
    }
    for (Type t : op->getOperandTypes()) {
      if (failed(recordType(op, t))) return WalkResult::interrupt();
    }
    for (Type t : op->getResultTypes()) {
      if (failed(recordType(op, t))) return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  if (res.wasInterrupted()) return failure();
  return qtower;
}

}  // namespace

struct LWEToCrossTPU : public impl::LWEToCrossTPUBase<LWEToCrossTPU> {
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    FailureOr<SmallVector<int64_t>> qtower = collectModuleQTower(module);
    if (failed(qtower)) return signalPassFailure();

    LWEToCrossTPUTypeConverter typeConverter(context);
    ConversionTarget target(*context);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<cross_tpu::CrossTPUDialect>();
    target.addIllegalOp<lwe::RAddOp, lwe::RSubOp>();

    RewritePatternSet patterns(context);
    patterns.add<ConvertBinOp<lwe::RAddOp, cross_tpu::AddOp>,
                 ConvertBinOp<lwe::RSubOp, cross_tpu::SubOp>>(typeConverter,
                                                              context);
    addStructuralConversionPatterns(typeConverter, patterns, target);

    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(
            applyFullConversion(module, target, std::move(patterns), config))) {
      return signalPassFailure();
    }

    if (!qtower->empty()) {
      auto params = cross_tpu::ParamsAttr::get(
          context, DenseI64ArrayAttr::get(context, *qtower), nullptr);
      module->setAttr("cross_tpu.params", params);
    }
  }
};

}  // namespace mlir::heir::lwe
