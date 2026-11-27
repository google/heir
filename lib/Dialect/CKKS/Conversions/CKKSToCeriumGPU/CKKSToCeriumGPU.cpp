#include "lib/Dialect/CKKS/Conversions/CKKSToCeriumGPU/CKKSToCeriumGPU.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/BootstrapSchedule.h"
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialAttributes.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"          // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/Transforms/FuncConversions.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/TypeRange.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

namespace mlir::heir::ckks {

#define GEN_PASS_DEF_CKKSTOCERIUMGPU
#include "lib/Dialect/CKKS/Conversions/CKKSToCeriumGPU/CKKSToCeriumGPU.h.inc"

namespace {

constexpr int64_t kMax28BitPrimeExclusive = int64_t{1} << 28;

struct ExtractedRingInfo {
  uint32_t logN = 0;
  int64_t degree = 0;
  SmallVector<int64_t> rnsPrimes;
};

struct ExtractedCiphertextInfo {
  uint32_t logN = 0;
  int64_t degree = 0;
  unsigned numPolys = 0;
  SmallVector<int64_t> rnsPrimes;
  SmallVector<int64_t> chainPrimes;
};

InFlightDiagnostic emitDiagnostic(MLIRContext* ctx, Operation* diagOp) {
  if (diagOp) return diagOp->emitOpError();
  return mlir::emitError(UnknownLoc::get(ctx));
}

FailureOr<ExtractedRingInfo> extractRingInfo(polynomial::RingAttr ring,
                                             bool requireRns, MLIRContext* ctx,
                                             Operation* diagOp = nullptr) {
  if (!ring || !ring.getPolynomialModulus()) {
    emitDiagnostic(ctx, diagOp) << "ring missing polynomialModulus";
    return failure();
  }

  int64_t degree = ring.getPolynomialModulus().getPolynomial().getDegree();
  if (degree < 2 || !llvm::isPowerOf2_64(static_cast<uint64_t>(degree))) {
    emitDiagnostic(ctx, diagOp)
        << "polynomial degree must be a power of 2 >= 2, got " << degree;
    return failure();
  }

  ExtractedRingInfo info;
  info.logN = llvm::Log2_64(static_cast<uint64_t>(degree));
  info.degree = degree;

  auto rnsType = llvm::dyn_cast<rns::RNSType>(ring.getCoefficientType());
  if (!rnsType) {
    if (requireRns) {
      emitDiagnostic(ctx, diagOp)
          << "expected non-empty !rns.rns coefficientType, got "
          << ring.getCoefficientType();
      return failure();
    }
    return info;
  }

  if (rnsType.getBasisTypes().empty()) {
    emitDiagnostic(ctx, diagOp)
        << "expected non-empty !rns.rns coefficientType";
    return failure();
  }

  for (Type basisTy : rnsType.getBasisTypes()) {
    auto modArithTy = llvm::dyn_cast<mod_arith::ModArithType>(basisTy);
    if (!modArithTy) {
      emitDiagnostic(ctx, diagOp)
          << "expected !mod_arith.int basis type in RNS chain, got " << basisTy;
      return failure();
    }
    uint64_t q = modArithTy.getModulus().getValue().getZExtValue();
    if (q <= 1 || q >= static_cast<uint64_t>(kMax28BitPrimeExclusive)) {
      emitDiagnostic(ctx, diagOp)
          << "RNS prime " << q << " must be in (1, 2^28) for CeriumGPU";
      return failure();
    }
    info.rnsPrimes.push_back(static_cast<int64_t>(q));
  }

  return info;
}

FailureOr<ExtractedCiphertextInfo> extractCiphertextInfo(
    lwe::LWECiphertextType ctType, Operation* diagOp = nullptr) {
  MLIRContext* ctx = ctType.getContext();
  lwe::CiphertextSpaceAttr ctSpace = ctType.getCiphertextSpace();
  if (!ctSpace) {
    emitDiagnostic(ctx, diagOp)
        << "ciphertext type missing ciphertext_space: " << ctType;
    return failure();
  }
  unsigned numPolys = ctSpace.getSize();
  if (numPolys < 1) {
    emitDiagnostic(ctx, diagOp)
        << "ciphertext size must be >= 1, got " << numPolys;
    return failure();
  }

  auto ringOr =
      extractRingInfo(ctSpace.getRing(), /*requireRns=*/true, ctx, diagOp);
  if (failed(ringOr)) return failure();

  ExtractedCiphertextInfo info;
  info.logN = ringOr->logN;
  info.degree = ringOr->degree;
  info.numPolys = numPolys;
  info.rnsPrimes = std::move(ringOr->rnsPrimes);

  if (lwe::ModulusChainAttr mc = ctType.getModulusChain()) {
    for (IntegerAttr elem : mc.getElements()) {
      uint64_t q = elem.getValue().getZExtValue();
      if (q <= 1 || q >= static_cast<uint64_t>(kMax28BitPrimeExclusive)) {
        emitDiagnostic(ctx, diagOp) << "modulus_chain prime " << q
                                    << " must be in (1, 2^28) for CeriumGPU";
        return failure();
      }
      info.chainPrimes.push_back(static_cast<int64_t>(q));
    }
    if (info.chainPrimes.size() < info.rnsPrimes.size()) {
      emitDiagnostic(ctx, diagOp)
          << "modulus_chain shorter than active RNS limbs";
      return failure();
    }
    for (size_t i = 0; i < info.rnsPrimes.size(); ++i) {
      if (info.chainPrimes[i] != info.rnsPrimes[i]) {
        emitDiagnostic(ctx, diagOp)
            << "active RNS primes do not match prefix of modulus_chain";
        return failure();
      }
    }
  } else {
    info.chainPrimes = info.rnsPrimes;
  }

  return info;
}

FailureOr<RankedTensorType> extractPlaintextTensorType(
    lwe::LWEPlaintextType ptType, std::optional<int64_t> defaultMainLimbs,
    Operation* diagOp = nullptr) {
  MLIRContext* ctx = ptType.getContext();
  lwe::PlaintextSpaceAttr ptSpace = ptType.getPlaintextSpace();
  if (!ptSpace) {
    emitDiagnostic(ctx, diagOp)
        << "plaintext type missing plaintext_space: " << ptType;
    return failure();
  }
  auto ringOr =
      extractRingInfo(ptSpace.getRing(), /*requireRns=*/false, ctx, diagOp);
  if (failed(ringOr)) return failure();

  int64_t numLimbs = 0;
  if (!ringOr->rnsPrimes.empty()) {
    numLimbs = static_cast<int64_t>(ringOr->rnsPrimes.size());
  } else if (defaultMainLimbs && *defaultMainLimbs > 0) {
    numLimbs = *defaultMainLimbs;
  } else {
    emitDiagnostic(ctx, diagOp)
        << "cannot infer RNS limb count for non-RNS plaintext type " << ptType;
    return failure();
  }

  return RankedTensorType::get({numLimbs, ringOr->degree},
                               IntegerType::get(ctx, 32));
}

LogicalResult attachModuleParamsIfAbsent(ModuleOp module,
                                         ArrayRef<int64_t> auxPrimes,
                                         StringRef digitPolicy) {
  if (module->hasAttr(cerium_gpu::CeriumGPUDialect::kCeriumGpuParamsAttr)) {
    return success();
  }

  std::optional<uint32_t> moduleLogN;
  SmallVector<int64_t> mainPrimes;

  auto recordPrimes = [&](uint32_t logN, ArrayRef<int64_t> candidate,
                          Operation* op) -> LogicalResult {
    if (!moduleLogN) {
      moduleLogN = logN;
    } else if (*moduleLogN != logN) {
      return op->emitOpError("inconsistent ring degree log_n across module: ")
             << *moduleLogN << " vs " << logN;
    }

    size_t common = std::min(mainPrimes.size(), candidate.size());
    for (size_t i = 0; i < common; ++i) {
      if (mainPrimes[i] != candidate[i]) {
        return op->emitOpError("inconsistent RNS prime at limb ")
               << i << ": " << mainPrimes[i] << " vs " << candidate[i];
      }
    }
    if (candidate.size() > mainPrimes.size()) {
      mainPrimes.assign(candidate.begin(), candidate.end());
    }
    return success();
  };

  auto recordType = [&](Type ty, Operation* op) -> LogicalResult {
    if (auto ct = llvm::dyn_cast<lwe::LWECiphertextType>(ty)) {
      auto infoOr = extractCiphertextInfo(ct, op);
      if (failed(infoOr)) return failure();
      return recordPrimes(infoOr->logN, infoOr->chainPrimes, op);
    }
    if (auto pt = llvm::dyn_cast<lwe::LWEPlaintextType>(ty)) {
      if (!pt.getPlaintextSpace()) return success();
      auto ringOr = extractRingInfo(pt.getPlaintextSpace().getRing(),
                                    /*requireRns=*/false, op->getContext(), op);
      if (failed(ringOr)) return failure();
      if (!ringOr->rnsPrimes.empty()) {
        return recordPrimes(ringOr->logN, ringOr->rnsPrimes, op);
      }
    }
    return success();
  };

  bool hasBootstrap = false;
  uint32_t bootstrapAuxStart = 51u;
  WalkResult walkRes = module.walk([&](Operation* op) -> WalkResult {
    if (auto bootOp = llvm::dyn_cast<ckks::BootstrapOp>(op)) {
      hasBootstrap = true;
      if (auto bp = bootOp->getAttrOfType<cerium_gpu::BootstrapParamsAttr>(
              "bootstrap_params")) {
        if (auto sched =
                cerium_gpu::getBootstrapSchedule(bp.getPreset().getValue())) {
          bootstrapAuxStart = std::max<uint32_t>(
              bootstrapAuxStart, static_cast<uint32_t>(sched->auxStart));
        }
      } else if (auto outCtTy = llvm::dyn_cast<lwe::LWECiphertextType>(
                     bootOp.getResult().getType())) {
        if (auto mcAttr = outCtTy.getModulusChain()) {
          if (mcAttr.getElements().size() == 21) {
            bootstrapAuxStart = std::max<uint32_t>(bootstrapAuxStart, 52u);
          }
        }
      }
    }
    if (auto funcOp = llvm::dyn_cast<func::FuncOp>(op)) {
      FunctionType ft = funcOp.getFunctionType();
      for (Type ty : ft.getInputs()) {
        if (failed(recordType(ty, op))) return WalkResult::interrupt();
      }
      for (Type ty : ft.getResults()) {
        if (failed(recordType(ty, op))) return WalkResult::interrupt();
      }
    }
    for (Type ty : op->getOperandTypes()) {
      if (failed(recordType(ty, op))) return WalkResult::interrupt();
    }
    for (Type ty : op->getResultTypes()) {
      if (failed(recordType(ty, op))) return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  if (walkRes.wasInterrupted()) return failure();
  if (!moduleLogN) return success();

  if (hasBootstrap && auxPrimes.empty() && *moduleLogN == 16 &&
      mainPrimes.size() <= cerium_gpu::kBootstrap32kPrimes.size()) {
    bool matchesPrefix = true;
    for (size_t i = 0; i < mainPrimes.size(); ++i) {
      if (static_cast<uint32_t>(mainPrimes[i]) !=
          cerium_gpu::kBootstrap32kPrimes[i]) {
        matchesPrefix = false;
        break;
      }
    }
    if (matchesPrefix) {
      SmallVector<int64_t> allPrimes;
      allPrimes.reserve(cerium_gpu::kBootstrap32kPrimes.size());
      for (uint32_t p : cerium_gpu::kBootstrap32kPrimes) {
        allPrimes.push_back(static_cast<int64_t>(p));
      }
      MLIRContext* ctx = module.getContext();
      auto paramsAttr = cerium_gpu::ParamsAttr::get(
          ctx, *moduleLogN, DenseI64ArrayAttr::get(ctx, allPrimes),
          bootstrapAuxStart, StringAttr::get(ctx, digitPolicy));
      module->setAttr(cerium_gpu::CeriumGPUDialect::kCeriumGpuParamsAttr,
                      paramsAttr);
      return success();
    }
  }

  SmallVector<int64_t> allPrimes(mainPrimes);
  for (int64_t aux : auxPrimes) {
    if (aux <= 1 || aux >= kMax28BitPrimeExclusive) {
      return module.emitError()
             << "aux-primes entry " << aux << " must be in (1, 2^28)";
    }
    allPrimes.push_back(aux);
  }
  if (allPrimes.size() > 64) {
    return module.emitError()
           << "total primes (" << allPrimes.size() << ") exceeds 64";
  }

  MLIRContext* ctx = module.getContext();
  auto paramsAttr = cerium_gpu::ParamsAttr::get(
      ctx, *moduleLogN, DenseI64ArrayAttr::get(ctx, allPrimes),
      static_cast<uint32_t>(mainPrimes.size()),
      StringAttr::get(ctx, digitPolicy));
  module->setAttr(cerium_gpu::CeriumGPUDialect::kCeriumGpuParamsAttr,
                  paramsAttr);
  return success();
}

class CeriumGPUTypeConverter : public TypeConverter {
 public:
  CeriumGPUTypeConverter(MLIRContext* ctx,
                         std::optional<int64_t> defaultMainLimbs) {
    addConversion([](Type type) { return type; });
    addConversion(
        [ctx](lwe::LWECiphertextType ctType,
              SmallVectorImpl<Type>& results) -> std::optional<LogicalResult> {
          auto infoOr = extractCiphertextInfo(ctType);
          if (failed(infoOr)) return failure();
          auto tensorTy = RankedTensorType::get(
              {static_cast<int64_t>(infoOr->rnsPrimes.size()), infoOr->degree},
              IntegerType::get(ctx, 32));
          results.append(infoOr->numPolys, tensorTy);
          return success();
        });
    addConversion([defaultMainLimbs](
                      lwe::LWEPlaintextType ptType) -> std::optional<Type> {
      auto tensorTyOr = extractPlaintextTensorType(ptType, defaultMainLimbs);
      if (failed(tensorTyOr)) return std::nullopt;
      return *tensorTyOr;
    });
  }
};

Value createEmptyLike(ConversionPatternRewriter& rewriter, Location loc,
                      RankedTensorType ty) {
  return tensor::EmptyOp::create(rewriter, loc, ty.getShape(),
                                 ty.getElementType());
}

template <typename CKKSOpTy, typename CeriumGPUOpTy>
struct ConvertCKKSBinaryOp : public OpConversionPattern<CKKSOpTy> {
  using OpConversionPattern<CKKSOpTy>::OpConversionPattern;
  using OneToNOpAdaptor =
      typename OpConversionPattern<CKKSOpTy>::OneToNOpAdaptor;

  LogicalResult matchAndRewrite(
      CKKSOpTy op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ValueRange lhsPolys = adaptor.getLhs();
    ValueRange rhsPolys = adaptor.getRhs();
    if (lhsPolys.empty() || rhsPolys.empty()) {
      return rewriter.notifyMatchFailure(
          op, "empty decomposed ciphertext operands");
    }

    Location loc = op.getLoc();
    size_t commonSize = std::min(lhsPolys.size(), rhsPolys.size());
    size_t maxSize = std::max(lhsPolys.size(), rhsPolys.size());
    SmallVector<Value> results;
    results.reserve(maxSize);
    for (size_t i = 0; i < commonSize; ++i) {
      auto polyTy = llvm::dyn_cast<RankedTensorType>(lhsPolys[i].getType());
      if (!polyTy || lhsPolys[i].getType() != rhsPolys[i].getType()) {
        return rewriter.notifyMatchFailure(
            op, "expected matching RankedTensorType polynomial components");
      }
      Value empty = createEmptyLike(rewriter, loc, polyTy);
      Value res =
          CeriumGPUOpTy::create(rewriter, loc, lhsPolys[i], rhsPolys[i], empty)
              .getResult()[0];
      results.push_back(res);
    }
    for (size_t i = commonSize; i < lhsPolys.size(); ++i) {
      results.push_back(lhsPolys[i]);
    }
    for (size_t i = commonSize; i < rhsPolys.size(); ++i) {
      if constexpr (std::is_same_v<CKKSOpTy, ckks::SubOp>) {
        auto polyTy = llvm::dyn_cast<RankedTensorType>(rhsPolys[i].getType());
        if (!polyTy) {
          return rewriter.notifyMatchFailure(
              op, "expected RankedTensorType polynomial component");
        }
        Value empty = createEmptyLike(rewriter, loc, polyTy);
        results.push_back(
            cerium_gpu::NegOp::create(rewriter, loc, rhsPolys[i], empty)
                .getResult()[0]);
      } else {
        results.push_back(rhsPolys[i]);
      }
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct ConvertCKKSNegateOp : public OpConversionPattern<ckks::NegateOp> {
  using OpConversionPattern<ckks::NegateOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::NegateOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ValueRange inPolys = adaptor.getInput();
    if (inPolys.empty()) {
      return rewriter.notifyMatchFailure(op,
                                         "empty decomposed ciphertext operand");
    }

    Location loc = op.getLoc();
    SmallVector<Value> results;
    results.reserve(inPolys.size());
    for (Value poly : inPolys) {
      auto polyTy = llvm::dyn_cast<RankedTensorType>(poly.getType());
      if (!polyTy) {
        return rewriter.notifyMatchFailure(
            op, "expected RankedTensorType polynomial component");
      }
      Value empty = createEmptyLike(rewriter, loc, polyTy);
      Value neg =
          cerium_gpu::NegOp::create(rewriter, loc, poly, empty).getResult()[0];
      results.push_back(neg);
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct PlainOpDecomposedOperands {
  bool lhsIsCiphertext = true;
  bool isScalar = false;
  ValueRange ctPolys;
  Value ptPoly;
  RankedTensorType ctPolyTy;
};

template <typename PlainOpTy>
FailureOr<PlainOpDecomposedOperands> extractPlainOpOperands(
    PlainOpTy op, ValueRange lhsVals, ValueRange rhsVals,
    ConversionPatternRewriter& rewriter, bool allowPeriodic = false) {
  bool lhsIsCt = llvm::isa<lwe::LWECiphertextType>(op.getLhs().getType());
  ValueRange ctPolys = lhsIsCt ? lhsVals : rhsVals;
  if (ctPolys.empty()) {
    return rewriter.notifyMatchFailure(op, "expected non-empty ciphertext");
  }
  auto ctPolyTy = llvm::dyn_cast<RankedTensorType>(ctPolys[0].getType());
  if (!ctPolyTy || ctPolyTy.getRank() != 2) {
    return rewriter.notifyMatchFailure(
        op, "expected 2D RankedTensorType ciphertext polynomial");
  }
  for (Value c : ctPolys) {
    if (c.getType() != ctPolyTy) {
      return rewriter.notifyMatchFailure(
          op, "all ciphertext polynomials must share the same shape");
    }
  }

  IntegerAttr periodAttr =
      op->template getAttrOfType<IntegerAttr>("cerium_gpu.period");
  if (periodAttr && !allowPeriodic) {
    return rewriter.notifyMatchFailure(
        op, "cerium_gpu.period is only supported on ckks.mul_plain");
  }

  bool isScalar = op->hasAttr("cerium_gpu.is_scalar");
  if (IntegerAttr plainId =
          op->template getAttrOfType<IntegerAttr>("cerium_gpu.plain_id")) {
    RankedTensorType ptTy = ctPolyTy;
    if (isScalar) {
      ptTy = RankedTensorType::get({ctPolyTy.getDimSize(0)},
                                   ctPolyTy.getElementType());
    } else if (periodAttr) {
      ptTy = RankedTensorType::get(
          {ctPolyTy.getDimSize(0), 2 * periodAttr.getInt()},
          ctPolyTy.getElementType());
    }
    StringAttr plainName =
        op->template getAttrOfType<StringAttr>("cerium_gpu.plain_name");
    StringAttr poolAttr =
        op->template getAttrOfType<StringAttr>("cerium_gpu.pool");
    Value ptPoly = cerium_gpu::LoadPlainOp::create(rewriter, op.getLoc(), ptTy,
                                                   plainId, plainName, poolAttr)
                       .getResult();
    return PlainOpDecomposedOperands{lhsIsCt, isScalar, ctPolys, ptPoly,
                                     ctPolyTy};
  }

  ValueRange ptVals = lhsIsCt ? rhsVals : lhsVals;
  if (ptVals.size() != 1) {
    return rewriter.notifyMatchFailure(op,
                                       "expected single-polynomial plaintext");
  }
  Value ptPoly = ptVals[0];
  auto ptPolyTy = llvm::dyn_cast<RankedTensorType>(ptPoly.getType());
  if (!ptPolyTy) {
    return rewriter.notifyMatchFailure(op,
                                       "expected RankedTensorType plaintext");
  }
  if (!isScalar && ptPolyTy != ctPolyTy) {
    return rewriter.notifyMatchFailure(
        op, "ciphertext and plaintext polynomial shapes must match");
  }
  if (isScalar && (ptPolyTy.getRank() != 1 ||
                   ptPolyTy.getDimSize(0) != ctPolyTy.getDimSize(0) ||
                   ptPolyTy.getElementType() != ctPolyTy.getElementType())) {
    return rewriter.notifyMatchFailure(
        op, "scalar plaintext shape must match ciphertext limb count");
  }
  return PlainOpDecomposedOperands{lhsIsCt, isScalar, ctPolys, ptPoly,
                                   ctPolyTy};
}

struct ConvertCKKSMulPlainOp : public OpConversionPattern<ckks::MulPlainOp> {
  using OpConversionPattern<ckks::MulPlainOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::MulPlainOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto operandsOr =
        extractPlainOpOperands(op, adaptor.getLhs(), adaptor.getRhs(), rewriter,
                               /*allowPeriodic=*/true);
    if (failed(operandsOr)) return failure();

    Location loc = op.getLoc();
    IntegerAttr periodAttr =
        op->getAttrOfType<IntegerAttr>("cerium_gpu.period");
    SmallVector<Value> results;
    results.reserve(operandsOr->ctPolys.size());
    for (Value ctPoly : operandsOr->ctPolys) {
      Value empty = createEmptyLike(rewriter, loc, operandsOr->ctPolyTy);
      if (operandsOr->isScalar) {
        auto mulScalar = cerium_gpu::MulScalarOp::create(
            rewriter, loc, ctPoly, operandsOr->ptPoly, empty);
        results.push_back(mulScalar.getResult()[0]);
      } else if (periodAttr && op->hasAttr("cerium_gpu.plain_id")) {
        auto mulPer = cerium_gpu::MulPeriodicOp::create(
            rewriter, loc, ctPoly, operandsOr->ptPoly, empty,
            static_cast<int32_t>(periodAttr.getInt()));
        results.push_back(mulPer.getResult()[0]);
      } else {
        auto mulPlain = cerium_gpu::MulPlainOp::create(
            rewriter, loc, ctPoly, operandsOr->ptPoly, empty);
        if (periodAttr) {
          mulPlain->setAttr("cerium_gpu.period", periodAttr);
        }
        results.push_back(mulPlain.getResult()[0]);
      }
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct ConvertCKKSAddPlainOp : public OpConversionPattern<ckks::AddPlainOp> {
  using OpConversionPattern<ckks::AddPlainOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::AddPlainOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto operandsOr = extractPlainOpOperands(op, adaptor.getLhs(),
                                             adaptor.getRhs(), rewriter);
    if (failed(operandsOr)) return failure();

    Location loc = op.getLoc();
    SmallVector<Value> results;
    results.reserve(operandsOr->ctPolys.size());
    Value empty = createEmptyLike(rewriter, loc, operandsOr->ctPolyTy);
    Value c0 =
        operandsOr->isScalar
            ? cerium_gpu::AddScalarOp::create(rewriter, loc,
                                              operandsOr->ctPolys[0],
                                              operandsOr->ptPoly, empty)
                  .getResult()[0]
            : cerium_gpu::AddOp::create(rewriter, loc, operandsOr->ctPolys[0],
                                        operandsOr->ptPoly, empty)
                  .getResult()[0];
    results.push_back(c0);
    for (size_t i = 1; i < operandsOr->ctPolys.size(); ++i) {
      results.push_back(operandsOr->ctPolys[i]);
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct ConvertCKKSSubPlainOp : public OpConversionPattern<ckks::SubPlainOp> {
  using OpConversionPattern<ckks::SubPlainOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::SubPlainOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto operandsOr = extractPlainOpOperands(op, adaptor.getLhs(),
                                             adaptor.getRhs(), rewriter);
    if (failed(operandsOr)) return failure();

    Location loc = op.getLoc();
    SmallVector<Value> results;
    results.reserve(operandsOr->ctPolys.size());
    Value empty0 = createEmptyLike(rewriter, loc, operandsOr->ctPolyTy);
    if (operandsOr->lhsIsCiphertext) {
      Value c0 =
          operandsOr->isScalar
              ? cerium_gpu::SubScalarOp::create(rewriter, loc,
                                                operandsOr->ctPolys[0],
                                                operandsOr->ptPoly, empty0)
                    .getResult()[0]
              : cerium_gpu::SubOp::create(rewriter, loc, operandsOr->ctPolys[0],
                                          operandsOr->ptPoly, empty0)
                    .getResult()[0];
      results.push_back(c0);
      for (size_t i = 1; i < operandsOr->ctPolys.size(); ++i) {
        results.push_back(operandsOr->ctPolys[i]);
      }
    } else {
      Value c0;
      if (operandsOr->isScalar) {
        Value neg0 = cerium_gpu::NegOp::create(rewriter, loc,
                                               operandsOr->ctPolys[0], empty0)
                         .getResult()[0];
        Value emptyAdd = createEmptyLike(rewriter, loc, operandsOr->ctPolyTy);
        c0 = cerium_gpu::AddScalarOp::create(rewriter, loc, neg0,
                                             operandsOr->ptPoly, emptyAdd)
                 .getResult()[0];
      } else {
        c0 = cerium_gpu::SubOp::create(rewriter, loc, operandsOr->ptPoly,
                                       operandsOr->ctPolys[0], empty0)
                 .getResult()[0];
      }
      results.push_back(c0);
      for (size_t i = 1; i < operandsOr->ctPolys.size(); ++i) {
        Value emptyI = createEmptyLike(rewriter, loc, operandsOr->ctPolyTy);
        Value ci = cerium_gpu::NegOp::create(rewriter, loc,
                                             operandsOr->ctPolys[i], emptyI)
                       .getResult()[0];
        results.push_back(ci);
      }
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct ConvertCKKSMulOp : public OpConversionPattern<ckks::MulOp> {
  using OpConversionPattern<ckks::MulOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::MulOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ValueRange a = adaptor.getLhs();
    ValueRange b = adaptor.getRhs();
    if (a.size() != 2 || b.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected 2-poly ciphertext operands for ckks.mul");
    }

    auto polyTy = llvm::dyn_cast<RankedTensorType>(a[0].getType());
    if (!polyTy || a[1].getType() != polyTy || b[0].getType() != polyTy ||
        b[1].getType() != polyTy) {
      return rewriter.notifyMatchFailure(
          op, "expected matching RankedTensorType polynomial components");
    }

    Location loc = op.getLoc();
    Value d0 = cerium_gpu::MulOp::create(rewriter, loc, a[0], b[0],
                                         createEmptyLike(rewriter, loc, polyTy))
                   .getResult()[0];
    Value t01 =
        cerium_gpu::MulOp::create(rewriter, loc, a[0], b[1],
                                  createEmptyLike(rewriter, loc, polyTy))
            .getResult()[0];
    Value t10 =
        cerium_gpu::MulOp::create(rewriter, loc, a[1], b[0],
                                  createEmptyLike(rewriter, loc, polyTy))
            .getResult()[0];
    Value d1 = cerium_gpu::AddOp::create(rewriter, loc, t01, t10,
                                         createEmptyLike(rewriter, loc, polyTy))
                   .getResult()[0];
    Value d2 = cerium_gpu::MulOp::create(rewriter, loc, a[1], b[1],
                                         createEmptyLike(rewriter, loc, polyTy))
                   .getResult()[0];

    rewriter.replaceOpWithMultiple(
        op, SmallVector<SmallVector<Value>>{{d0, d1, d2}});
    return success();
  }
};

struct ConvertCKKSRelinearizeOp
    : public OpConversionPattern<ckks::RelinearizeOp> {
  using OpConversionPattern<ckks::RelinearizeOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::RelinearizeOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (op.getKeySwitchingKey()) {
      return rewriter.notifyMatchFailure(
          op, "explicit keySwitchingKey operand is not supported");
    }
    ArrayRef<int32_t> fromBasis = op.getFromBasis();
    ArrayRef<int32_t> toBasis = op.getToBasis();
    if (fromBasis != ArrayRef<int32_t>({0, 1, 2}) ||
        toBasis != ArrayRef<int32_t>({0, 1})) {
      return rewriter.notifyMatchFailure(
          op, "only [0, 1, 2] -> [0, 1] relinearization is supported");
    }

    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != 3) {
      return rewriter.notifyMatchFailure(
          op, "expected 3-poly ciphertext input for ckks.relinearize");
    }
    auto polyTy = llvm::dyn_cast<RankedTensorType>(inPolys[0].getType());
    if (!polyTy || inPolys[1].getType() != polyTy ||
        inPolys[2].getType() != polyTy) {
      return rewriter.notifyMatchFailure(
          op, "expected matching RankedTensorType polynomial components");
    }

    Location loc = op.getLoc();
    Value out0 = createEmptyLike(rewriter, loc, polyTy);
    Value out1 = createEmptyLike(rewriter, loc, polyTy);
    auto relin = cerium_gpu::RelinearizeOp::create(
        rewriter, loc, inPolys[0], inPolys[1], inPolys[2], out0, out1);
    rewriter.replaceOpWithMultiple(
        op, SmallVector<SmallVector<Value>>{
                {relin.getResult0(), relin.getResult1()}});
    return success();
  }
};

struct ConvertCKKSRotateOp : public OpConversionPattern<ckks::RotateOp> {
  using OpConversionPattern<ckks::RotateOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::RotateOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (op.getDynamicShift()) {
      return rewriter.notifyMatchFailure(
          op, "dynamic_shift is not supported in ckks-to-cerium-gpu");
    }
    std::optional<IntegerAttr> staticShift = op.getStaticShift();
    if (!staticShift) {
      return rewriter.notifyMatchFailure(
          op, "expected static_shift attribute on ckks.rotate");
    }
    int64_t shift64 = staticShift->getValue().getSExtValue();
    if (shift64 < std::numeric_limits<int32_t>::min() ||
        shift64 > std::numeric_limits<int32_t>::max()) {
      return rewriter.notifyMatchFailure(op, "static_shift overflows i32");
    }
    int32_t rotStep = static_cast<int32_t>(shift64);

    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected 2-poly ciphertext input for ckks.rotate");
    }
    auto polyTy = llvm::dyn_cast<RankedTensorType>(inPolys[0].getType());
    if (!polyTy || inPolys[1].getType() != polyTy) {
      return rewriter.notifyMatchFailure(
          op, "expected matching RankedTensorType polynomial components");
    }

    if (rotStep == 0) {
      rewriter.replaceOpWithMultiple(
          op, SmallVector<SmallVector<Value>>{{inPolys[0], inPolys[1]}});
      return success();
    }

    Location loc = op.getLoc();
    Value out0 = createEmptyLike(rewriter, loc, polyTy);
    Value out1 = createEmptyLike(rewriter, loc, polyTy);
    auto rot = cerium_gpu::RotateOp::create(rewriter, loc, inPolys[0],
                                            inPolys[1], out0, out1, rotStep);
    rewriter.replaceOpWithMultiple(
        op,
        SmallVector<SmallVector<Value>>{{rot.getResult0(), rot.getResult1()}});
    return success();
  }
};

struct ConvertCKKSConjugateOp : public OpConversionPattern<ckks::ConjugateOp> {
  using OpConversionPattern<ckks::ConjugateOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::ConjugateOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected 2-poly ciphertext input for ckks.conjugate");
    }
    auto polyTy = llvm::dyn_cast<RankedTensorType>(inPolys[0].getType());
    if (!polyTy || inPolys[1].getType() != polyTy) {
      return rewriter.notifyMatchFailure(
          op, "expected matching RankedTensorType polynomial components");
    }

    Location loc = op.getLoc();
    Value out0 = createEmptyLike(rewriter, loc, polyTy);
    Value out1 = createEmptyLike(rewriter, loc, polyTy);
    auto conj = cerium_gpu::ConjugateOp::create(rewriter, loc, inPolys[0],
                                                inPolys[1], out0, out1);
    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{
                                       {conj.getResult0(), conj.getResult1()}});
    return success();
  }
};

struct ConvertCKKSBootstrapOp : public OpConversionPattern<ckks::BootstrapOp> {
  using OpConversionPattern<ckks::BootstrapOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::BootstrapOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected 2-poly ciphertext input for ckks.bootstrap");
    }
    auto inTy = llvm::dyn_cast<RankedTensorType>(inPolys[0].getType());
    if (!inTy || inPolys[1].getType() != inTy) {
      return rewriter.notifyMatchFailure(
          op, "expected matching RankedTensorType polynomial components");
    }

    auto outCtTy =
        llvm::dyn_cast<lwe::LWECiphertextType>(op.getOutput().getType());
    if (!outCtTy) {
      return rewriter.notifyMatchFailure(op,
                                         "expected scalar LWECiphertextType");
    }
    auto outInfoOr = extractCiphertextInfo(outCtTy, op);
    if (failed(outInfoOr)) return failure();
    if (outInfoOr->numPolys != 2 || outInfoOr->degree != inTy.getDimSize(1)) {
      return rewriter.notifyMatchFailure(
          op, "mismatched output ciphertext poly count or degree in bootstrap");
    }

    int64_t inLimbs = inTy.getDimSize(0);
    int64_t outLimbs = static_cast<int64_t>(outInfoOr->rnsPrimes.size());
    auto bp =
        op->getAttrOfType<cerium_gpu::BootstrapParamsAttr>("bootstrap_params");
    if (!bp) {
      if (inLimbs == 2 && outLimbs == 18 && inTy.getDimSize(1) == 65536) {
        bp = cerium_gpu::BootstrapParamsAttr::get(
            getContext(),
            StringAttr::get(getContext(), cerium_gpu::kBootstrap32kPreset),
            /*inLimbs=*/2, /*outLimbs=*/18, /*evalLimbs=*/51,
            /*numC2sStages=*/4, /*numS2cStages=*/3);
      } else if (inLimbs == 2 && outLimbs == 21 &&
                 inTy.getDimSize(1) == 65536) {
        bp = cerium_gpu::BootstrapParamsAttr::get(
            getContext(),
            StringAttr::get(getContext(), cerium_gpu::kBootstrapResnet20Preset),
            /*inLimbs=*/2, /*outLimbs=*/21, /*evalLimbs=*/52,
            /*numC2sStages=*/3, /*numS2cStages=*/3);
      } else {
        return rewriter.notifyMatchFailure(
            op,
            "missing bootstrap_params attribute for non-32K ckks.bootstrap");
      }
    }

    auto outTy = RankedTensorType::get({outLimbs, outInfoOr->degree},
                                       inTy.getElementType());
    Location loc = op.getLoc();
    Value out0 = createEmptyLike(rewriter, loc, outTy);
    Value out1 = createEmptyLike(rewriter, loc, outTy);
    auto boot = cerium_gpu::BootstrapOp::create(rewriter, loc, inPolys[0],
                                                inPolys[1], out0, out1, bp);
    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{
                                       {boot.getResult0(), boot.getResult1()}});
    return success();
  }
};

struct ConvertCKKSRescaleOp : public OpConversionPattern<ckks::RescaleOp> {
  using OpConversionPattern<ckks::RescaleOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::RescaleOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto inCtTy =
        llvm::dyn_cast<lwe::LWECiphertextType>(op.getInput().getType());
    auto outCtTy =
        llvm::dyn_cast<lwe::LWECiphertextType>(op.getOutput().getType());
    if (!inCtTy || !outCtTy) {
      return rewriter.notifyMatchFailure(op,
                                         "expected scalar LWECiphertextType");
    }
    auto inInfoOr = extractCiphertextInfo(inCtTy, op);
    auto outInfoOr = extractCiphertextInfo(outCtTy, op);
    if (failed(inInfoOr) || failed(outInfoOr)) return failure();

    if (inInfoOr->numPolys != outInfoOr->numPolys ||
        inInfoOr->degree != outInfoOr->degree) {
      return rewriter.notifyMatchFailure(
          op, "mismatched ciphertext poly count or degree across rescale");
    }
    size_t inCount = inInfoOr->rnsPrimes.size();
    size_t outCount = outInfoOr->rnsPrimes.size();
    if (inCount != outCount + 1 && inCount != outCount + 2) {
      return rewriter.notifyMatchFailure(
          op,
          "only single-prime and two-prime rescale are currently supported");
    }
    bool isDoubleRescale = (inCount == outCount + 2);
    for (size_t i = 0; i < outInfoOr->rnsPrimes.size(); ++i) {
      if (inInfoOr->rnsPrimes[i] != outInfoOr->rnsPrimes[i]) {
        return rewriter.notifyMatchFailure(
            op, "output RNS primes must be a prefix of input RNS primes");
      }
    }

    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != inInfoOr->numPolys) {
      return rewriter.notifyMatchFailure(op, "decomposed poly count mismatch");
    }

    auto outPolyTy = RankedTensorType::get(
        {static_cast<int64_t>(outInfoOr->rnsPrimes.size()), outInfoOr->degree},
        rewriter.getI32Type());

    Location loc = op.getLoc();
    SmallVector<Value> results;
    results.reserve(inPolys.size());
    for (Value poly : inPolys) {
      Value empty = createEmptyLike(rewriter, loc, outPolyTy);
      Value rescaled =
          isDoubleRescale
              ? cerium_gpu::DoubleRescaleOp::create(rewriter, loc, poly, empty)
                    .getResult()
              : cerium_gpu::RescaleOp::create(rewriter, loc, poly, empty)
                    .getResult();
      results.push_back(rescaled);
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

struct ConvertCKKSLevelReduceOp
    : public OpConversionPattern<ckks::LevelReduceOp> {
  using OpConversionPattern<ckks::LevelReduceOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ckks::LevelReduceOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto inCtTy =
        llvm::dyn_cast<lwe::LWECiphertextType>(op.getInput().getType());
    auto outCtTy =
        llvm::dyn_cast<lwe::LWECiphertextType>(op.getOutput().getType());
    if (!inCtTy || !outCtTy) {
      return rewriter.notifyMatchFailure(op,
                                         "expected scalar LWECiphertextType");
    }
    auto inInfoOr = extractCiphertextInfo(inCtTy, op);
    auto outInfoOr = extractCiphertextInfo(outCtTy, op);
    if (failed(inInfoOr) || failed(outInfoOr)) return failure();

    if (inInfoOr->numPolys != outInfoOr->numPolys ||
        inInfoOr->degree != outInfoOr->degree || outInfoOr->rnsPrimes.empty() ||
        outInfoOr->rnsPrimes.size() >= inInfoOr->rnsPrimes.size()) {
      return rewriter.notifyMatchFailure(
          op, "invalid limb drop in ckks.level_reduce");
    }

    ValueRange inPolys = adaptor.getInput();
    if (inPolys.size() != inInfoOr->numPolys) {
      return rewriter.notifyMatchFailure(op, "decomposed poly count mismatch");
    }

    int64_t outLimbs = static_cast<int64_t>(outInfoOr->rnsPrimes.size());
    int64_t degree = outInfoOr->degree;
    auto outPolyTy =
        RankedTensorType::get({outLimbs, degree}, rewriter.getI32Type());

    Location loc = op.getLoc();
    SmallVector<OpFoldResult> offsets = {rewriter.getIndexAttr(0),
                                         rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes = {rewriter.getIndexAttr(outLimbs),
                                       rewriter.getIndexAttr(degree)};
    SmallVector<OpFoldResult> strides = {rewriter.getIndexAttr(1),
                                         rewriter.getIndexAttr(1)};

    SmallVector<Value> results;
    results.reserve(inPolys.size());
    for (Value poly : inPolys) {
      Value slice = tensor::ExtractSliceOp::create(
          rewriter, loc, outPolyTy, poly, offsets, sizes, strides);
      results.push_back(slice);
    }

    rewriter.replaceOpWithMultiple(op,
                                   SmallVector<SmallVector<Value>>{results});
    return success();
  }
};

constexpr StringLiteral kCeriumGpuPeriodAttr = "cerium_gpu.period";

LogicalResult validatePeriodValue(Operation* diagOp, int64_t period,
                                  int64_t degree) {
  if (period < 1 || !llvm::isPowerOf2_64(static_cast<uint64_t>(period)) ||
      period > degree / 2) {
    return diagOp->emitOpError("cerium_gpu.period (")
           << period << ") must be a power of 2 in [1, " << (degree / 2) << "]";
  }
  return success();
}

struct PendingPeriodicArg {
  StringAttr funcName;
  unsigned convertedArgIdx;
  int32_t period;
};

LogicalResult preparePeriodicPlaintexts(
    ModuleOp module, const TypeConverter& typeConverter,
    SmallVectorImpl<PendingPeriodicArg>& pendingArgs) {
  for (auto funcOp : module.getOps<func::FuncOp>()) {
    FunctionType ft = funcOp.getFunctionType();
    DenseMap<Value, int32_t> argPeriodMap;
    SmallVector<unsigned> convertedOffset(ft.getNumInputs(), 0);
    unsigned runningOffset = 0;

    for (unsigned i = 0; i < ft.getNumInputs(); ++i) {
      convertedOffset[i] = runningOffset;
      SmallVector<Type> expanded;
      if (failed(typeConverter.convertType(ft.getInput(i), expanded))) {
        return funcOp.emitOpError("failed to convert input type at arg ") << i;
      }
      runningOffset += expanded.size();

      if (auto periodAttr =
              funcOp.getArgAttrOfType<IntegerAttr>(i, kCeriumGpuPeriodAttr)) {
        auto ptTy = llvm::dyn_cast<lwe::LWEPlaintextType>(ft.getInput(i));
        if (!ptTy) {
          return funcOp.emitOpError(
              "cerium_gpu.period is only valid on !lwe.lwe_plaintext "
              "arguments");
        }
        auto ringOr =
            extractRingInfo(ptTy.getPlaintextSpace().getRing(),
                            /*requireRns=*/false, funcOp.getContext(), funcOp);
        if (failed(ringOr)) return failure();
        int64_t p = periodAttr.getValue().getSExtValue();
        if (failed(validatePeriodValue(funcOp, p, ringOr->degree))) {
          return failure();
        }
        int32_t period32 = static_cast<int32_t>(p);
        argPeriodMap[funcOp.getArgument(i)] = period32;
        pendingArgs.push_back(
            {funcOp.getSymNameAttr(), convertedOffset[i], period32});
        // Strip before DialectConversion so 1-to-N FuncOp signature conversion
        // does not attach arg attrs to the wrong expanded argument slot.
        funcOp.removeArgAttr(i, kCeriumGpuPeriodAttr);
      }
    }

    WalkResult walkRes = funcOp.walk([&](ckks::MulPlainOp mp) -> WalkResult {
      bool lhsIsCt = llvm::isa<lwe::LWECiphertextType>(mp.getLhs().getType());
      Value ptVal = lhsIsCt ? mp.getRhs() : mp.getLhs();

      std::optional<int32_t> opPeriod;
      if (auto attr = mp->getAttrOfType<IntegerAttr>(kCeriumGpuPeriodAttr)) {
        auto ptTy = llvm::cast<lwe::LWEPlaintextType>(ptVal.getType());
        auto ringOr =
            extractRingInfo(ptTy.getPlaintextSpace().getRing(),
                            /*requireRns=*/false, mp.getContext(), mp);
        if (failed(ringOr)) return WalkResult::interrupt();
        int64_t p = attr.getValue().getSExtValue();
        if (failed(validatePeriodValue(mp, p, ringOr->degree))) {
          return WalkResult::interrupt();
        }
        opPeriod = static_cast<int32_t>(p);
      }

      if (auto blockArg = llvm::dyn_cast<BlockArgument>(ptVal)) {
        if (blockArg.getOwner() == &funcOp.front()) {
          auto it = argPeriodMap.find(blockArg);
          if (it != argPeriodMap.end()) {
            if (opPeriod && *opPeriod != it->second) {
              mp.emitOpError("conflicting cerium_gpu.period attributes (")
                  << *opPeriod << " vs " << it->second << ")";
              return WalkResult::interrupt();
            }
            if (!opPeriod) {
              mp->setAttr(
                  kCeriumGpuPeriodAttr,
                  IntegerAttr::get(IntegerType::get(mp.getContext(), 32),
                                   it->second));
            }
          } else if (opPeriod) {
            argPeriodMap[blockArg] = *opPeriod;
            pendingArgs.push_back({funcOp.getSymNameAttr(),
                                   convertedOffset[blockArg.getArgNumber()],
                                   *opPeriod});
          }
        }
      }
      return WalkResult::advance();
    });
    if (walkRes.wasInterrupted()) return failure();

    for (auto [argVal, period] : argPeriodMap) {
      for (OpOperand& use : argVal.getUses()) {
        if (!llvm::isa<ckks::MulPlainOp>(use.getOwner())) {
          return use.getOwner()->emitOpError(
              "periodic plaintext argument can only be used by ckks.mul_plain");
        }
      }
    }
  }
  return success();
}

LogicalResult finalizePeriodicPlaintexts(
    ModuleOp module, ArrayRef<PendingPeriodicArg> pendingArgs) {
  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);

  for (const PendingPeriodicArg& entry : pendingArgs) {
    auto funcOp = module.lookupSymbol<func::FuncOp>(entry.funcName);
    if (!funcOp || funcOp.isExternal()) continue;
    Block& block = funcOp.front();
    if (entry.convertedArgIdx >= block.getNumArguments()) {
      return funcOp.emitOpError(
          "periodic plaintext argument index out of range");
    }
    BlockArgument arg = block.getArgument(entry.convertedArgIdx);
    auto tensorTy = llvm::dyn_cast<RankedTensorType>(arg.getType());
    if (!tensorTy || tensorTy.getRank() != 2) {
      return funcOp.emitOpError(
          "expected rank-2 tensor for periodic plaintext");
    }
    auto periodicTy = RankedTensorType::get(
        {tensorTy.getDimSize(0), int64_t{2} * entry.period}, i32Type);
    arg.setType(periodicTy);

    FunctionType ft = funcOp.getFunctionType();
    SmallVector<Type> newInputs(ft.getInputs().begin(), ft.getInputs().end());
    newInputs[entry.convertedArgIdx] = periodicTy;
    funcOp.setType(FunctionType::get(ctx, newInputs, ft.getResults()));
    funcOp.setArgAttr(entry.convertedArgIdx, kCeriumGpuPeriodAttr,
                      IntegerAttr::get(i32Type, entry.period));
  }

  SmallVector<cerium_gpu::MulPlainOp> toReplace;
  module.walk([&](cerium_gpu::MulPlainOp op) {
    if (op->hasAttr(kCeriumGpuPeriodAttr)) {
      toReplace.push_back(op);
    }
  });
  for (cerium_gpu::MulPlainOp op : toReplace) {
    auto periodAttr = op->getAttrOfType<IntegerAttr>(kCeriumGpuPeriodAttr);
    int32_t period = static_cast<int32_t>(periodAttr.getValue().getSExtValue());
    OpBuilder b(op);
    auto mulPeriodic = cerium_gpu::MulPeriodicOp::create(
        b, op.getLoc(), op.getCt(), op.getPt(), op.getOut(), period,
        op.getLimbIndicesAttr(), op.getPartitionIdAttr(),
        op.getPartitionSizeAttr());
    op.replaceAllUsesWith(mulPeriodic.getResult());
    op.erase();
  }
  return success();
}

struct PendingExpandedArgAttr {
  StringAttr funcName;
  unsigned convertedOffset = 0;
  unsigned expandedCount = 0;
  DictionaryAttr attrs;
};

LogicalResult prepareExpandedArgAttrs(
    ModuleOp module, const TypeConverter& typeConverter,
    SmallVectorImpl<PendingExpandedArgAttr>& pendingArgAttrs) {
  for (auto funcOp : module.getOps<func::FuncOp>()) {
    FunctionType ft = funcOp.getFunctionType();
    unsigned runningOffset = 0;
    bool hasAnyAttr = false;
    for (unsigned i = 0; i < ft.getNumInputs(); ++i) {
      SmallVector<Type> expanded;
      if (failed(typeConverter.convertType(ft.getInput(i), expanded))) {
        return funcOp.emitOpError("failed to convert input type at arg ") << i;
      }
      if (DictionaryAttr dict = funcOp.getArgAttrDict(i);
          dict && !dict.empty()) {
        pendingArgAttrs.push_back({funcOp.getSymNameAttr(), runningOffset,
                                   static_cast<unsigned>(expanded.size()),
                                   dict});
        hasAnyAttr = true;
      }
      runningOffset += expanded.size();
    }
    if (hasAnyAttr) {
      funcOp.removeArgAttrsAttr();
    }
  }
  return success();
}

void restoreExpandedArgAttrs(ModuleOp module,
                             ArrayRef<PendingExpandedArgAttr> pendingArgAttrs) {
  for (const PendingExpandedArgAttr& entry : pendingArgAttrs) {
    auto funcOp = module.lookupSymbol<func::FuncOp>(entry.funcName);
    if (!funcOp) continue;
    for (unsigned k = 0; k < entry.expandedCount; ++k) {
      unsigned slot = entry.convertedOffset + k;
      if (slot >= funcOp.getNumArguments()) continue;
      for (NamedAttribute na : entry.attrs) {
        funcOp.setArgAttr(slot, na.getName(), na.getValue());
      }
    }
  }
}

struct CKKSToCeriumGPU : public impl::CKKSToCeriumGPUBase<CKKSToCeriumGPU> {
  using impl::CKKSToCeriumGPUBase<CKKSToCeriumGPU>::CKKSToCeriumGPUBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    if (failed(attachModuleParamsIfAbsent(module, auxPrimes, digitPolicy))) {
      signalPassFailure();
      return;
    }

    std::optional<int64_t> defaultMainLimbs;
    if (auto params = module->getAttrOfType<cerium_gpu::ParamsAttr>(
            cerium_gpu::CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      defaultMainLimbs = static_cast<int64_t>(params.getNumMain());
    }

    CeriumGPUTypeConverter typeConverter(context, defaultMainLimbs);
    SmallVector<PendingPeriodicArg> pendingPeriodicArgs;
    if (failed(preparePeriodicPlaintexts(module, typeConverter,
                                         pendingPeriodicArgs))) {
      signalPassFailure();
      return;
    }

    SmallVector<PendingExpandedArgAttr> pendingArgAttrs;
    if (failed(
            prepareExpandedArgAttrs(module, typeConverter, pendingArgAttrs))) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(context);
    ConversionTarget target(*context);

    target
        .addLegalDialect<cerium_gpu::CeriumGPUDialect, tensor::TensorDialect>();
    target.addIllegalOp<ckks::AddOp, ckks::SubOp, ckks::NegateOp,
                        ckks::MulPlainOp, ckks::AddPlainOp, ckks::SubPlainOp,
                        ckks::MulOp, ckks::RelinearizeOp, ckks::RotateOp,
                        ckks::ConjugateOp, ckks::RescaleOp, ckks::LevelReduceOp,
                        ckks::BootstrapOp>();

    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>(
        [&](func::ReturnOp op) { return typeConverter.isLegal(op); });
    target.addDynamicallyLegalOp<func::CallOp>(
        [&](func::CallOp op) { return typeConverter.isLegal(op); });

    patterns
        .add<ConvertCKKSBinaryOp<ckks::AddOp, cerium_gpu::AddOp>,
             ConvertCKKSBinaryOp<ckks::SubOp, cerium_gpu::SubOp>,
             ConvertCKKSNegateOp, ConvertCKKSMulPlainOp, ConvertCKKSAddPlainOp,
             ConvertCKKSSubPlainOp, ConvertCKKSMulOp, ConvertCKKSRelinearizeOp,
             ConvertCKKSRotateOp, ConvertCKKSConjugateOp, ConvertCKKSRescaleOp,
             ConvertCKKSLevelReduceOp, ConvertCKKSBootstrapOp>(typeConverter,
                                                               context);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    restoreExpandedArgAttrs(module, pendingArgAttrs);

    if (failed(finalizePeriodicPlaintexts(module, pendingPeriodicArgs))) {
      signalPassFailure();
      return;
    }

    // Remove dead unrealized_conversion_cast ops left behind by host-loaded
    // plaintext placeholders or type-converter target materializations.
    bool erasedAny = true;
    while (erasedAny) {
      erasedAny = false;
      module.walk([&](UnrealizedConversionCastOp castOp) {
        if (castOp.use_empty()) {
          castOp.erase();
          erasedAny = true;
        }
      });
    }
  }
};

}  // namespace

}  // namespace mlir::heir::ckks
