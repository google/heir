#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CrossTPU/Conversions/CrossTPUToStableHLO/CrossTPUToStableHLO.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h"
#include "lib/Dialect/LWE/IR/LWEDialect.h"
#include "lib/Dialect/ModArith/IR/ModArithDialect.h"
#include "lib/Dialect/Polynomial/IR/PolynomialDialect.h"
#include "lib/Dialect/RNS/IR/RNSDialect.h"
#include "llvm/include/llvm/ADT/APInt.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncDialect.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"   // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"          // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"     // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"         // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"         // from @llvm-project
#include "mlir/include/mlir/Parser/Parser.h"          // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"       // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"           // from @stablehlo
#include "stablehlo/reference/Api.h"                  // from @stablehlo
#include "stablehlo/reference/Configuration.h"        // from @stablehlo

namespace mlir::heir::cross_tpu {
namespace {

constexpr uint64_t kQ0 = 2147473409ULL;
constexpr uint64_t kQ1 = 4294967291ULL;  // Largest 32-bit prime (< 2^32)

DenseElementsAttr makeRank5Ui32Attr(MLIRContext* context,
                                    const std::vector<uint32_t>& raw) {
  auto ui32Ty = IntegerType::get(context, 32, IntegerType::Unsigned);
  auto tensorTy = RankedTensorType::get({1, 2, 2, 2, 2}, ui32Ty);
  SmallVector<APInt> apVals;
  apVals.reserve(raw.size());
  for (uint32_t v : raw) {
    apVals.emplace_back(32, v, /*isSigned=*/false);
  }
  return DenseElementsAttr::get(tensorTy, apVals);
}

TEST(CrossTPUToStableHLOTest,
     EvaluatesAddOnCanonicalRank5TensorWithBoundaryWraparound) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, cross_tpu::CrossTPUDialect,
                  stablehlo::StablehloDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr const char* kIr = R"mlir(
    module attributes {
      cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 4294967291], ptower = [163841]>
    } {
      func.func @main(
          %lhs: tensor<1x2x4x2xui32, #cross_tpu.encoding>,
          %rhs: tensor<1x2x4x2xui32, #cross_tpu.encoding>)
          -> tensor<1x2x4x2xui32, #cross_tpu.encoding> {
        %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x4x2xui32, #cross_tpu.encoding>
        return %sum : tensor<1x2x4x2xui32, #cross_tpu.encoding>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(kIr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.addPass(createCrossTPUToStableHLO());
  ASSERT_TRUE(succeeded(pm.run(*module)));

  // Shape: (batch=1, size=2, r=2, c=2, num_moduli=2) -> 16 ui32 elements
  const std::vector<uint32_t> lhsRaw = {
      0U,          0U,           // 0 + 0
      2147473408U, 4294967290U,  // (q - 1) + 1 -> 0
      2147473408U, 4294967290U,  // (q - 1) + (q - 1) -> q - 2
      1000000000U, 3000000000U,  // mid-range wrap on limb 1
      123456789U,  987654321U,   // no wrap
      2147473400U, 4294967200U,  // wrap on both
      1U,          2U,           // small values
      500000000U,  2147483648U,  // > 2^31 on limb 1
  };
  const std::vector<uint32_t> rhsRaw = {
      0U,          0U,          1U,          1U,
      2147473408U, 4294967290U, 1000000000U, 2000000000U,
      111111111U,  222222222U,  100U,        200U,
      3U,          4U,          500000000U,  2147483648U,
  };

  stablehlo::InterpreterConfiguration config;
  FailureOr<SmallVector<DenseElementsAttr>> results =
      stablehlo::evalModule(*module,
                            {makeRank5Ui32Attr(&context, lhsRaw),
                             makeRank5Ui32Attr(&context, rhsRaw)},
                            config);
  ASSERT_TRUE(succeeded(results));
  ASSERT_EQ(results->size(), 1U);

  auto outValues = (*results)[0].getValues<APInt>();
  ASSERT_EQ(outValues.size(), lhsRaw.size());
  for (size_t i = 0; i < lhsRaw.size(); ++i) {
    uint64_t q = (i % 2 == 0) ? kQ0 : kQ1;
    uint64_t expected =
        (static_cast<uint64_t>(lhsRaw[i]) + static_cast<uint64_t>(rhsRaw[i])) %
        q;
    EXPECT_EQ(outValues[i].getZExtValue(), expected) << "at flat index " << i;
  }
}

TEST(CrossTPUToStableHLOTest,
     EvaluatesSubOnCanonicalRank5TensorWithBoundaryUnderflow) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, cross_tpu::CrossTPUDialect,
                  stablehlo::StablehloDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr const char* kIr = R"mlir(
    module attributes {
      cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 4294967291], ptower = [163841]>
    } {
      func.func @main(
          %lhs: tensor<1x2x4x2xui32, #cross_tpu.encoding>,
          %rhs: tensor<1x2x4x2xui32, #cross_tpu.encoding>)
          -> tensor<1x2x4x2xui32, #cross_tpu.encoding> {
        %diff = cross_tpu.sub %lhs, %rhs : tensor<1x2x4x2xui32, #cross_tpu.encoding>
        return %diff : tensor<1x2x4x2xui32, #cross_tpu.encoding>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(kIr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.addPass(createCrossTPUToStableHLO());
  ASSERT_TRUE(succeeded(pm.run(*module)));

  const std::vector<uint32_t> lhsRaw = {
      0U,          0U,           // 0 - 0 -> 0
      0U,          0U,           // 0 - 1 -> q - 1
      0U,          0U,           // 0 - (q - 1) -> 1
      2147473408U, 4294967290U,  // (q - 1) - 0 -> q - 1
      2147473408U, 4294967290U,  // (q - 1) - (q - 1) -> 0
      1U,          1U,           // 1 - (q - 1) -> 2
      500U,        3000000000U,  // a > b (no wrap)
      100U,        2147483648U,  // a < b (> 2^31 on limb 1)
  };
  const std::vector<uint32_t> rhsRaw = {
      0U,   0U,          1U,          1U,          2147473408U, 4294967290U,
      0U,   0U,          2147473408U, 4294967290U, 2147473408U, 4294967290U,
      123U, 1000000000U, 200U,        4000000000U,
  };

  stablehlo::InterpreterConfiguration config;
  FailureOr<SmallVector<DenseElementsAttr>> results =
      stablehlo::evalModule(*module,
                            {makeRank5Ui32Attr(&context, lhsRaw),
                             makeRank5Ui32Attr(&context, rhsRaw)},
                            config);
  ASSERT_TRUE(succeeded(results));
  ASSERT_EQ(results->size(), 1U);

  auto outValues = (*results)[0].getValues<APInt>();
  ASSERT_EQ(outValues.size(), lhsRaw.size());
  for (size_t i = 0; i < lhsRaw.size(); ++i) {
    uint64_t q = (i % 2 == 0) ? kQ0 : kQ1;
    uint64_t a = lhsRaw[i];
    uint64_t b = rhsRaw[i];
    uint64_t expected = (a >= b) ? (a - b) : (a + q - b);
    EXPECT_EQ(outValues[i].getZExtValue(), expected) << "at flat index " << i;
  }
}

TEST(CrossTPUToStableHLOTest, EvaluatesEndToEndLWEToCrossTPUToStableHLO) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, ckks::CKKSDialect, lwe::LWEDialect,
                  mod_arith::ModArithDialect, polynomial::PolynomialDialect,
                  rns::RNSDialect, cross_tpu::CrossTPUDialect,
                  stablehlo::StablehloDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr const char* kIr = R"mlir(
    !Z2147473409 = !mod_arith.int<2147473409 : i64>
    !Z4294967291 = !mod_arith.int<4294967291 : i64>
    !rns_ty = !rns.rns<!Z2147473409, !Z4294967291>
    #encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
    #key = #lwe.key<>
    #ring = #polynomial.ring<coefficientType = !rns_ty, polynomialModulus = <1 + x**4>>
    #ct_space = #lwe.ciphertext_space<ring = #ring, encryption_type = ckks>
    !ct = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space, key = #key>

    module attributes {
      ckks.schemeParam = #ckks.scheme_param<logN = 2, Q = [2147473409, 4294967291], P = [163841], logDefaultScale = 45>
    } {
      func.func @main(%a: !ct, %b: !ct, %c: !ct) -> !ct {
        %sum = lwe.radd %a, %b : (!ct, !ct) -> !ct
        %diff = lwe.rsub %sum, %c : (!ct, !ct) -> !ct
        return %diff : !ct
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(kIr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.addPass(lwe::createLWEToCrossTPU());
  pm.addPass(createCrossTPUToStableHLO());
  ASSERT_TRUE(succeeded(pm.run(*module)));

  const std::vector<uint32_t> aRaw(16, 2000000000U);
  const std::vector<uint32_t> bRaw(16, 1000000000U);
  const std::vector<uint32_t> cRaw(16, 2147473400U);

  stablehlo::InterpreterConfiguration config;
  FailureOr<SmallVector<DenseElementsAttr>> results = stablehlo::evalModule(
      *module,
      {makeRank5Ui32Attr(&context, aRaw), makeRank5Ui32Attr(&context, bRaw),
       makeRank5Ui32Attr(&context, cRaw)},
      config);
  ASSERT_TRUE(succeeded(results));
  ASSERT_EQ(results->size(), 1U);

  auto outValues = (*results)[0].getValues<APInt>();
  ASSERT_EQ(outValues.size(), aRaw.size());
  for (size_t i = 0; i < aRaw.size(); ++i) {
    uint64_t q = (i % 2 == 0) ? kQ0 : kQ1;
    uint64_t sum =
        (static_cast<uint64_t>(aRaw[i]) + static_cast<uint64_t>(bRaw[i])) % q;
    uint64_t c = cRaw[i];
    uint64_t expected = (sum >= c) ? (sum - c) : (sum + q - c);
    EXPECT_EQ(outValues[i].getZExtValue(), expected) << "at flat index " << i;
  }
}

}  // namespace
}  // namespace mlir::heir::cross_tpu
