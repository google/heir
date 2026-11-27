#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Dialect/CeriumGPU/Utils/KeySwitchDigits.h"

namespace mlir::heir::cerium_gpu {
namespace {

TEST(KeySwitchDigitsTest, DnumBroadcast1GpuAllLevels1To63) {
  for (uint16_t level = 1; level <= 63; ++level) {
    auto dnum = getKeySwitchDnumBroadcast28Bit(level, 1, 1);
    ASSERT_TRUE(dnum.has_value()) << "level=" << level;
    EXPECT_EQ(dnum->first, 1u) << "level=" << level;
    EXPECT_GE(dnum->second, 1u) << "level=" << level;
  }

  // Spot-check every regime boundary in Cerium's keyswitch_digits.cc.
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(1, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 1}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(12, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 1}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(13, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 1}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(14, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 2}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(22, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 2}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(23, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 1}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(30, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 1}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(31, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 2}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(42, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 2}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(48, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 3}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(51, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 4}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(53, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 5}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(54, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 6}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(56, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 7}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(57, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 9}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(58, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 10}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(59, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 12}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(60, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 19}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(61, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 30}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(62, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 61}));
  EXPECT_EQ(getKeySwitchDnumBroadcast28Bit(63, 1, 1),
            (std::pair<uint16_t, uint16_t>{1, 63}));

  EXPECT_FALSE(getKeySwitchDnumBroadcast28Bit(0, 1, 1).has_value());
  EXPECT_FALSE(getKeySwitchDnumBroadcast28Bit(64, 1, 1).has_value());
}

TEST(KeySwitchDigitsTest, ComputePlanRelinearizationLevel12) {
  auto plan = computeKeySwitchPlan(/*level=*/12, /*auxStart=*/12,
                                   /*totalPrimes=*/24);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->dnumGlo, 1u);
  EXPECT_EQ(plan->dnumLoc, 1u);
  EXPECT_EQ(plan->extensionSize, 12u);
  ASSERT_EQ(plan->digits.size(), 1u);
  EXPECT_EQ(plan->digits[0],
            (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
  EXPECT_EQ(
      plan->auxLimbIndices,
      (std::vector<int32_t>{12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}));
}

TEST(KeySwitchDigitsTest, ComputePlanStridedDigitsAndPartitionInvariant) {
  for (uint32_t level = 1; level <= 63; ++level) {
    auto dnum = getKeySwitchDnumBroadcast28Bit(level, 1, 1);
    ASSERT_TRUE(dnum.has_value());
    uint32_t dnumLoc = dnum->second;
    uint32_t extSize = (level + dnumLoc - 1) / dnumLoc;
    if (level + extSize > 64) continue;

    auto plan = computeKeySwitchPlan(level, /*auxStart=*/level,
                                     /*totalPrimes=*/level + extSize);
    ASSERT_TRUE(plan.has_value()) << "level=" << level;
    EXPECT_EQ(plan->extensionSize, extSize);
    EXPECT_EQ(plan->digits.size(), dnumLoc);
    EXPECT_EQ(plan->auxLimbIndices.size(), extSize);

    std::set<int32_t> covered;
    for (const auto& digit : plan->digits) {
      EXPECT_LE(digit.size(), extSize);
      EXPECT_FALSE(digit.empty());
      for (int32_t limb : digit) {
        EXPECT_GE(limb, 0);
        EXPECT_LT(limb, static_cast<int32_t>(level));
        EXPECT_TRUE(covered.insert(limb).second)
            << "duplicate limb " << limb << " at level=" << level;
      }
    }
    EXPECT_EQ(covered.size(), level) << "level=" << level;
  }
}

TEST(KeySwitchDigitsTest, ComputePlanTrailingAuxAndKeyswitch2) {
  // Level 11 with 12 aux primes [12..23] takes trailing 11 aux primes [13..23].
  auto plan = computeKeySwitchPlan(/*level=*/11, /*auxStart=*/12,
                                   /*totalPrimes=*/24);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->extensionSize, 11u);
  EXPECT_EQ(plan->auxLimbIndices,
            (std::vector<int32_t>{13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}));

  // Single-limb keyswitch2 plan.
  auto plan2 = computeKeySwitchPlan(/*level=*/4, /*auxStart=*/4,
                                    /*totalPrimes=*/5, "cerium_28b_1gpu",
                                    /*singleLimbDigits=*/true);
  ASSERT_TRUE(plan2.has_value());
  EXPECT_EQ(plan2->dnumLoc, 4u);
  EXPECT_EQ(plan2->extensionSize, 1u);
  EXPECT_EQ(plan2->digits,
            (std::vector<std::vector<int32_t>>{{0}, {1}, {2}, {3}}));
  EXPECT_EQ(plan2->auxLimbIndices, (std::vector<int32_t>{4}));

  // Insufficient aux primes fails cleanly.
  EXPECT_FALSE(
      computeKeySwitchPlan(/*level=*/12, /*auxStart=*/12, /*totalPrimes=*/20)
          .has_value());
}

TEST(KeySwitchDigitsTest, ComputePlanBootstrap32kLevelsBroadcastAndAgg) {
  // Broadcast at level 47 borrows [48..50] alongside aux [51..63] (ext = 16).
  auto plan47b = computeKeySwitchPlan(/*level=*/47, /*auxStart=*/51,
                                      /*totalPrimes=*/64, "cerium_28b_1gpu",
                                      /*singleLimbDigits=*/false,
                                      /*aggregation=*/false);
  ASSERT_TRUE(plan47b.has_value());
  EXPECT_EQ(plan47b->dnumLoc, 3u);
  EXPECT_EQ(plan47b->extensionSize, 16u);
  EXPECT_EQ(plan47b->auxLimbIndices.front(), 48);
  EXPECT_EQ(plan47b->auxLimbIndices.back(), 63);

  // Aggregation at levels 51, 47, 22 matches Cerium K:1:51/47/22 contiguous
  // digit partitioning and ext sizes (13, 16, 22).
  auto plan51a = computeKeySwitchPlan(/*level=*/51, /*auxStart=*/51,
                                      /*totalPrimes=*/64, "cerium_28b_1gpu",
                                      /*singleLimbDigits=*/false,
                                      /*aggregation=*/true);
  ASSERT_TRUE(plan51a.has_value());
  EXPECT_EQ(plan51a->dnumLoc, 4u);
  EXPECT_EQ(plan51a->extensionSize, 13u);
  EXPECT_EQ(plan51a->digits[0].front(), 0);
  EXPECT_EQ(plan51a->digits[0].back(), 12);
  EXPECT_EQ(plan51a->digits[3].front(), 39);
  EXPECT_EQ(plan51a->digits[3].back(), 50);

  auto plan22a = computeKeySwitchPlan(/*level=*/22, /*auxStart=*/51,
                                      /*totalPrimes=*/64, "cerium_28b_1gpu",
                                      /*singleLimbDigits=*/false,
                                      /*aggregation=*/true);
  ASSERT_TRUE(plan22a.has_value());
  EXPECT_EQ(plan22a->dnumLoc, 1u);
  EXPECT_EQ(plan22a->extensionSize, 22u);
  EXPECT_EQ(plan22a->auxLimbIndices.front(), 42);
  EXPECT_EQ(plan22a->auxLimbIndices.back(), 63);
}

}  // namespace
}  // namespace mlir::heir::cerium_gpu
