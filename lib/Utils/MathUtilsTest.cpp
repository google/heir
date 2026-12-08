#include <cstdint>
#include <optional>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Utils/APIntUtils.h"
#include "lib/Utils/MathUtils.h"
#include "llvm/include/llvm/ADT/APInt.h"  // from @llvm-project

// copybara hack: avoid reordering include
#include "fuzztest/fuzztest.h"               // from @fuzztest
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace {

TEST(MathUtilsTest, FindPrimitiveRoot7) {
  auto root = findPrimitiveRoot(APInt(64, 7));
  ASSERT_TRUE(root.has_value());
  // Primitive roots of 7 are 3 and 5.
  EXPECT_TRUE(*root == 3 || *root == 5);
}

TEST(MathUtilsTest, FindPrimitiveRoot114689) {
  auto root = findPrimitiveRoot(APInt(64, 114689));
  ASSERT_TRUE(root.has_value());
  // 114689 is prime. Check that root^(q-1) == 1 mod q and root^((q-1)/p) != 1
  // mod q
  APInt q(64, 114689);
  APInt phi = q - 1;
  EXPECT_EQ(modularExponentiation(*root, phi, q), 1);
  auto factors = factorize(phi);
  for (const auto& p : factors) {
    EXPECT_NE(modularExponentiation(*root, phi.udiv(p), q), 1);
  }
}

TEST(MathUtilsTest, FindPrimitiveRootNonPrime) {
  auto root = findPrimitiveRoot(APInt(64, 18));
  ASSERT_FALSE(root.has_value());
}

TEST(MathUtilsTest, FindPrimitive2nthRoot) {
  // q = 114689, n = 1024, 2n = 2048. 114689 - 1 = 114688. 114688 / 2048 = 56.
  auto root = findPrimitive2nthRoot(APInt(64, 114689), 1024);
  ASSERT_TRUE(root.has_value());
  APInt q(64, 114689);
  uint64_t two_n = 2048;
  APInt two_n_ap(64, two_n);
  EXPECT_EQ(modularExponentiation(*root, two_n_ap, q), 1);

  // Check it's PRIMITIVE 2n-th root
  auto factors = factorize(two_n_ap);
  for (const auto& p : factors) {
    EXPECT_NE(modularExponentiation(*root, two_n_ap.udiv(p), q), 1);
  }
}

// A regression test for a bug
TEST(MathUtilsTest, FindPrimitive2nthRootZeroRegression) {
  // q = 1095233372161, n = 1024
  auto root = findPrimitive2nthRoot(APInt(64, 1095233372161), 1024);
  ASSERT_TRUE(root.has_value());
  APInt q(64, 1095233372161);
  APInt two_n_ap(64, 2048);
  EXPECT_EQ(modularExponentiation(*root, two_n_ap, q), 1);

  // Check it's PRIMITIVE 2n-th root
  auto factors = factorize(two_n_ap);
  for (const auto& p : factors) {
    EXPECT_NE(modularExponentiation(*root, two_n_ap.udiv(p), q), 1);
  }
}

void Primitive2nthRootProperty(uint64_t q_val, uint64_t n) {
  APInt q(64, q_val);
  if (!isPrime(q)) return;
  if ((q_val - 1) % (2 * n) != 0) return;

  auto root = findPrimitive2nthRoot(q, n);
  ASSERT_TRUE(root.has_value());

  APInt two_n_ap(64, 2 * n);
  // root^(2n) == 1 mod q
  EXPECT_EQ(modularExponentiation(*root, two_n_ap, q), 1);

  // root^(2n/p) != 1 mod q for all prime factors p of 2n
  auto factors = factorize(two_n_ap);
  for (const auto& p : factors) {
    EXPECT_NE(modularExponentiation(*root, two_n_ap.udiv(p), q), 1);
  }
}

// Fuzz test with a set of known NTT-friendly primes and various degrees
std::vector<uint64_t> ntt_primes = {
    65537,      114689,       147457,     163841,     557057,     638977,
    737281,     786433,       1032193,    1179649,    1769473,    1785857,
    2277377,    2424833,      2572289,    2654209,    2752513,    2768897,
    8380417,    2147565569,   2148155393, 2148384769, 3221225473, 3221241857,
    3758161921, 1095233372161};

FUZZ_TEST(MathUtilsTest, Primitive2nthRootProperty)
    .WithDomains(fuzztest::ElementOf(ntt_primes),
                 fuzztest::ElementOf({256, 512, 1024, 2048, 4096, 8192}));

TEST(MathUtilsTest, ChebyshevRangeBoundEmpty) {
  EXPECT_DOUBLE_EQ(chebyshevRangeBound({}), 0.0);
}

TEST(MathUtilsTest, ChebyshevRangeBoundMixedSigns) {
  EXPECT_DOUBLE_EQ(chebyshevRangeBound({-512.0, 512.0, 256.0}), 1280.0);
  EXPECT_DOUBLE_EQ(chebyshevRangeBound({-1.5, 0.0, 2.25, -0.25}), 4.0);
}

TEST(MathUtilsTest, DiagonalMatrixInfNormEmpty) {
  EXPECT_DOUBLE_EQ(diagonalMatrixInfNorm({}, 0, 0), 0.0);
  std::vector<int64_t> emptySourceRows = {};
  EXPECT_DOUBLE_EQ(diagonalMatrixInfNorm({1.0, 2.0}, 1, 2,
                                         ArrayRef<int64_t>(emptySourceRows)),
                   0.0);
}

TEST(MathUtilsTest, DiagonalMatrixInfNormWorked3x3Example) {
  // Worked-out 3x3 example from MathUtils.h:
  //   M = [[2, -3, 0], [0, 4, -1], [5, 0, -2]]
  //   Nonzero diagonals (d = 0, d = 1):
  //     row 0: [ 2,  4, -2]
  //     row 1: [-3, -1,  5]
  //   Column L1 norms: [5, 5, 7] -> ||M||_inf = 7.
  std::vector<double> diags = {2.0, 4.0, -2.0, -3.0, -1.0, 5.0};
  EXPECT_DOUBLE_EQ(diagonalMatrixInfNorm(diags, 2, 3), 7.0);
}

TEST(MathUtilsTest, DiagonalMatrixInfNormBasic) {
  // 2 diagonals x 3 slots:
  //   row 0: [ 1.0, -2.0,  3.0]
  //   row 1: [-4.0,  0.5, -1.0]
  // Column L1 norms: [5.0, 2.5, 4.0] -> max = 5.0
  std::vector<double> diags = {1.0, -2.0, 3.0, -4.0, 0.5, -1.0};
  EXPECT_DOUBLE_EQ(diagonalMatrixInfNorm(diags, 2, 3), 5.0);
}

TEST(MathUtilsTest, DiagonalMatrixInfNormSourceRowIndicesSkipUnused) {
  // Row 2 has huge values but is not referenced by sourceRowIndices.
  std::vector<double> diags = {100.0, 1.0, -100.0, 2.0, 99999.0, 99999.0};
  std::vector<int64_t> sourceRows = {0, 1};
  EXPECT_DOUBLE_EQ(
      diagonalMatrixInfNorm(diags, 3, 2, ArrayRef<int64_t>(sourceRows)), 200.0);
}

TEST(MathUtilsTest, DiagonalMatrixInfNormSourceRowIndicesRepeatedRow) {
  // Row 0 is referenced twice, row 1 once.
  // Column 0: 2*|3.0| + 1*|-1.0| = 7.0
  // Column 1: 2*|-2.0| + 1*|4.0| = 8.0
  std::vector<double> diags = {3.0, -2.0, -1.0, 4.0};
  std::vector<int64_t> sourceRows = {0, 0, 1};
  EXPECT_DOUBLE_EQ(
      diagonalMatrixInfNorm(diags, 2, 2, ArrayRef<int64_t>(sourceRows)), 8.0);
}

}  // namespace
}  // namespace heir
}  // namespace mlir
