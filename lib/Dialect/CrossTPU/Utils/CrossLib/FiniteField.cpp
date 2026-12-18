#include "lib/Dialect/CrossTPU/Utils/CrossLib/FiniteField.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "llvm/include/llvm/ADT/APInt.h"             // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"          // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"          // from @stablehlo

namespace mlir::heir::cross_tpu {
namespace {

constexpr uint64_t kMask32 = 0xFFFFFFFFULL;
constexpr int64_t kMaxUi32Modulus = int64_t{1} << 32;

Value makeSplatUi64(ImplicitLocOpBuilder& b, RankedTensorType u64TensorTy,
                    uint64_t value) {
  APInt apVal(/*numBits=*/64, value, /*isSigned=*/false);
  return stablehlo::ConstantOp::create(
      b, DenseElementsAttr::get(u64TensorTy, apVal));
}

Value broadcastToLastDimUi64(ImplicitLocOpBuilder& b,
                             RankedTensorType u64TensorTy,
                             ArrayRef<uint64_t> values) {
  int64_t lastDim = u64TensorTy.getRank() - 1;
  auto ui64Ty = IntegerType::get(b.getContext(), 64, IntegerType::Unsigned);
  auto vecTy =
      RankedTensorType::get({static_cast<int64_t>(values.size())}, ui64Ty);
  SmallVector<APInt> apVals;
  apVals.reserve(values.size());
  for (uint64_t v : values) {
    apVals.emplace_back(/*numBits=*/64, v, /*isSigned=*/false);
  }
  Value vec =
      stablehlo::ConstantOp::create(b, DenseElementsAttr::get(vecTy, apVals));
  return stablehlo::BroadcastInDimOp::create(b, u64TensorTy, vec,
                                             b.getDenseI64ArrayAttr({lastDim}));
}

// Returns floor(lhs * rhs / 2^64) without overflowing ui64, splitting both
// operands into 32-bit limbs (matching CROSS's _mul_high_u64_from_u32_limbs).
// Every partial product and carry addition stays strictly below 2^64.
Value mulHighU64FromU32Limbs(ImplicitLocOpBuilder& b,
                             RankedTensorType u64TensorTy, Value lhs,
                             Value rhs) {
  Value mask32 = makeSplatUi64(b, u64TensorTy, kMask32);
  Value shift32 = makeSplatUi64(b, u64TensorTy, 32);

  Value lhsLow = stablehlo::AndOp::create(b, lhs, mask32);
  Value lhsHigh = stablehlo::ShiftRightLogicalOp::create(b, lhs, shift32);
  Value rhsLow = stablehlo::AndOp::create(b, rhs, mask32);
  Value rhsHigh = stablehlo::ShiftRightLogicalOp::create(b, rhs, shift32);

  Value lowProduct = stablehlo::MulOp::create(b, lhsLow, rhsLow);
  Value lowCarry =
      stablehlo::ShiftRightLogicalOp::create(b, lowProduct, shift32);
  Value cross = stablehlo::AddOp::create(
      b, stablehlo::MulOp::create(b, lhsHigh, rhsLow), lowCarry);
  Value crossLow = stablehlo::AndOp::create(b, cross, mask32);
  Value crossHigh = stablehlo::ShiftRightLogicalOp::create(b, cross, shift32);

  Value otherCross = stablehlo::AddOp::create(
      b, stablehlo::MulOp::create(b, lhsLow, rhsHigh), crossLow);
  Value otherCrossHigh =
      stablehlo::ShiftRightLogicalOp::create(b, otherCross, shift32);

  Value highProduct = stablehlo::MulOp::create(b, lhsHigh, rhsHigh);
  return stablehlo::AddOp::create(
      b, stablehlo::AddOp::create(b, highProduct, crossHigh), otherCrossHigh);
}

}  // namespace

Value barrettReduce(ImplicitLocOpBuilder& b, Value z,
                    ArrayRef<int64_t> moduli) {
  auto u64TensorTy = cast<RankedTensorType>(z.getType());
  assert(!moduli.empty() && "barrettReduce requires non-empty moduli");
  assert(u64TensorTy.hasStaticShape() &&
         "barrettReduce requires a statically shaped tensor");
  assert(u64TensorTy.getElementType().isUnsignedInteger(64) &&
         "barrettReduce requires a ui64 tensor");
  assert(u64TensorTy.getRank() >= 1 &&
         u64TensorTy.getDimSize(u64TensorTy.getRank() - 1) ==
             static_cast<int64_t>(moduli.size()) &&
         "moduli length must match the last dimension of z");

  size_t numModuli = moduli.size();
  SmallVector<uint64_t> qVals;
  SmallVector<uint64_t> mVals;
  SmallVector<uint64_t> wVals;
  SmallVector<uint64_t> swVals;
  SmallVector<uint64_t> maskVals;
  SmallVector<bool> isFullWidthVals;
  qVals.reserve(numModuli);
  mVals.reserve(numModuli);
  wVals.reserve(numModuli);
  swVals.reserve(numModuli);
  maskVals.reserve(numModuli);
  isFullWidthVals.reserve(numModuli);

  bool allSAtLeast32 = true;
  bool anyS64 = false;
  bool allS64 = true;

  for (int64_t qSigned : moduli) {
    assert(qSigned > 1 && qSigned < kMaxUi32Modulus &&
           "barrettReduce requires moduli in (1, 2^32)");
    uint64_t q = static_cast<uint64_t>(qSigned);
    unsigned s = 2U * llvm::Log2_64_Ceil(q);
    uint64_t w = std::min<uint64_t>(s, 32ULL);
    uint64_t sw = static_cast<uint64_t>(s) - w;
    // Compute floor(2^s / q) in 65-bit APInt because s == 64 overflows uint64.
    uint64_t m = APInt::getOneBitSet(/*numBits=*/65, s)
                     .udiv(APInt(/*numBits=*/65, q))
                     .getZExtValue();
    uint64_t mask = (uint64_t{1} << w) - 1ULL;

    qVals.push_back(q);
    mVals.push_back(m);
    wVals.push_back(w);
    swVals.push_back(sw);
    maskVals.push_back(mask);
    isFullWidthVals.push_back(s == 64U);

    allSAtLeast32 &= (s >= 32U);
    anyS64 |= (s == 64U);
    allS64 &= (s == 64U);
  }

  Value qTensor = broadcastToLastDimUi64(b, u64TensorTy, qVals);
  Value mTensor = broadcastToLastDimUi64(b, u64TensorTy, mVals);

  auto buildFastQuotient = [&]() {
    Value maskTensor = allSAtLeast32
                           ? makeSplatUi64(b, u64TensorTy, kMask32)
                           : broadcastToLastDimUi64(b, u64TensorTy, maskVals);
    Value wTensor = allSAtLeast32
                        ? makeSplatUi64(b, u64TensorTy, 32)
                        : broadcastToLastDimUi64(b, u64TensorTy, wVals);
    Value swTensor = broadcastToLastDimUi64(b, u64TensorTy, swVals);

    Value z1 = stablehlo::AndOp::create(b, z, maskTensor);
    Value z2 = stablehlo::ShiftRightLogicalOp::create(b, z, wTensor);
    Value lowTerm = stablehlo::ShiftRightLogicalOp::create(
        b, stablehlo::MulOp::create(b, z1, mTensor), wTensor);
    Value highTerm = stablehlo::MulOp::create(b, z2, mTensor);
    return stablehlo::ShiftRightLogicalOp::create(
        b, stablehlo::AddOp::create(b, lowTerm, highTerm), swTensor);
  };

  Value quotient;
  if (allS64) {
    quotient = mulHighU64FromU32Limbs(b, u64TensorTy, z, mTensor);
  } else if (!anyS64) {
    quotient = buildFastQuotient();
  } else {
    // Mixed qtower: select the 32-bit-limb multiply-high path on s == 64 lanes.
    Value fastQuotient = buildFastQuotient();
    Value fullQuotient = mulHighU64FromU32Limbs(b, u64TensorTy, z, mTensor);
    int64_t lastDim = u64TensorTy.getRank() - 1;
    auto i1Ty = b.getI1Type();
    auto i1VecTy =
        RankedTensorType::get({static_cast<int64_t>(numModuli)}, i1Ty);
    auto i1TensorTy = RankedTensorType::get(u64TensorTy.getShape(), i1Ty);
    Value mask1D = stablehlo::ConstantOp::create(
        b, DenseElementsAttr::get(i1VecTy, isFullWidthVals));
    Value isFullWidth = stablehlo::BroadcastInDimOp::create(
        b, i1TensorTy, mask1D, b.getDenseI64ArrayAttr({lastDim}));
    quotient =
        stablehlo::SelectOp::create(b, isFullWidth, fullQuotient, fastQuotient);
  }

  Value remainder = stablehlo::SubtractOp::create(
      b, z, stablehlo::MulOp::create(b, quotient, qTensor));
  Value geMask = stablehlo::CompareOp::create(
      b, remainder, qTensor, stablehlo::ComparisonDirection::GE,
      stablehlo::ComparisonType::UNSIGNED);
  Value adjusted = stablehlo::SubtractOp::create(b, remainder, qTensor);
  Value reduced64 = stablehlo::SelectOp::create(b, geMask, adjusted, remainder);

  auto ui32Ty = IntegerType::get(b.getContext(), 32, IntegerType::Unsigned);
  auto u32TensorTy = RankedTensorType::get(u64TensorTy.getShape(), ui32Ty);
  return stablehlo::ConvertOp::create(b, u32TensorTy, reduced64);
}

}  // namespace mlir::heir::cross_tpu
