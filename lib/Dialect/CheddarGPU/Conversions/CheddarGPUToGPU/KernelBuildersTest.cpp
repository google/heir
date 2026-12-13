#include <cstdint>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/KernelBuilders.h"

// copybara hack: avoid reordering include
#include "fuzztest/fuzztest.h"  // from @fuzztest

namespace mlir {
namespace heir {
namespace cheddar_gpu {
namespace {

void computeQInvSatisfiesModularInverse(uint64_t q, uint32_t word) {
  uint64_t qInv = computeQInv(q, word);
  if (word == 32) {
    EXPECT_EQ(qInv >> 32, 0ULL);
    EXPECT_EQ(static_cast<uint32_t>(q) * static_cast<uint32_t>(qInv), 1U);
  } else {
    EXPECT_EQ(q * qInv, 1ULL);
  }
}

FUZZ_TEST(ComputeQInvFuzzTest, computeQInvSatisfiesModularInverse)
    .WithDomains(fuzztest::Filter([](uint64_t q) { return (q & 1ULL) == 1ULL; },
                                  fuzztest::Arbitrary<uint64_t>()),
                 fuzztest::ElementOf<uint32_t>({32U, 64U}))
    .WithSeeds({{1ULL, 32U},
                {17ULL, 32U},
                {65537ULL, 32U},
                {1073741789ULL, 32U},
                {2147483629ULL, 32U},
                {0xffffffffULL, 32U},
                {1ULL, 64U},
                {65537ULL, 64U},
                {1099511627779ULL, 64U},
                {1152921504606846883ULL, 64U},
                {9223372036854775783ULL, 64U},
                {~uint64_t{0}, 64U}});

}  // namespace
}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir
