#include <cstdint>
#include <set>
#include <string>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Dialect/CeriumGPU/Utils/BootstrapSchedule.h"

namespace mlir::heir::cerium_gpu {
namespace {

TEST(BootstrapScheduleTest, PrimesMatch28BitConstraints) {
  EXPECT_EQ(kBootstrap32kPrimes.size(), 64u);
  std::set<uint32_t> uniquePrimes;
  for (uint32_t p : kBootstrap32kPrimes) {
    EXPECT_GT(p, 1u << 26);
    EXPECT_LT(p, 1u << 28);
    EXPECT_EQ((p - 1) % (1u << 17), 0u) << "NTT prime constraint failed: " << p;
    uniquePrimes.insert(p);
  }
  EXPECT_EQ(uniquePrimes.size(), 64u);
}

TEST(BootstrapScheduleTest, ScheduleAndManifestMatchCeriumSpec) {
  auto sched = getBootstrapSchedule("cerium_32k_33levels");
  ASSERT_TRUE(sched.has_value());
  EXPECT_EQ(sched->logN, 16u);
  EXPECT_EQ(sched->degree, 65536);
  EXPECT_EQ(sched->inLimbs, 2);
  EXPECT_EQ(sched->evalLimbs, 51);
  EXPECT_EQ(sched->outLimbs, 18);
  EXPECT_EQ(sched->auxStart, 51);
  EXPECT_EQ(sched->totalPrimes, 64);
  EXPECT_EQ(sched->c2sStages.size(), 4u);
  EXPECT_EQ(sched->s2cStages.size(), 3u);

  auto manifest = getBootstrap32kPlainManifest();
  // 31 scalars + 52 full plaintexts + 207 periodic plaintexts = 290 entries.
  EXPECT_EQ(manifest.size(), 290u);

  int scalarCount = 0;
  int fullCount = 0;
  int periodicCount = 0;
  std::set<std::string> uniqueNames;
  for (size_t i = 0; i < manifest.size(); ++i) {
    const auto& entry = manifest[i];
    EXPECT_EQ(entry.id, static_cast<int32_t>(i));
    EXPECT_TRUE(uniqueNames.insert(entry.name).second)
        << "Duplicate plain name: " << entry.name;
    auto byId = findBootstrap32kPlainById(entry.id);
    ASSERT_TRUE(byId.has_value());
    EXPECT_STREQ(byId->name, entry.name);
    auto byName = findBootstrap32kPlainByName(entry.name);
    ASSERT_TRUE(byName.has_value());
    EXPECT_EQ(byName->id, entry.id);

    switch (entry.kind) {
      case BootstrapPlainKind::Scalar:
        ++scalarCount;
        EXPECT_EQ(entry.period, 0);
        break;
      case BootstrapPlainKind::FullPlain:
        ++fullCount;
        EXPECT_EQ(entry.period, 0);
        break;
      case BootstrapPlainKind::PeriodicPlain:
        ++periodicCount;
        EXPECT_GT(entry.period, 0);
        break;
    }
  }
  EXPECT_EQ(scalarCount, 31);
  EXPECT_EQ(fullCount, 52);
  EXPECT_EQ(periodicCount, 207);

  auto sf = findBootstrap32kPlainByName("b33_18_sf");
  ASSERT_TRUE(sf.has_value());
  EXPECT_EQ(sf->numLimbs, 51);
  EXPECT_EQ(sf->kind, BootstrapPlainKind::Scalar);

  auto au0 = findBootstrap32kPlainByName("b33_18_au0");
  ASSERT_TRUE(au0.has_value());
  EXPECT_EQ(au0->numLimbs, 51);
  EXPECT_EQ(au0->kind, BootstrapPlainKind::FullPlain);

  auto bu = findBootstrap32kPlainByName("b33_18_bu-1920");
  ASSERT_TRUE(bu.has_value());
  EXPECT_EQ(bu->numLimbs, 49);
  EXPECT_EQ(bu->period, 2048);
  EXPECT_EQ(bu->kind, BootstrapPlainKind::PeriodicPlain);

  auto cp = findBootstrap32kPlainByName("b33_18_cp15360");
  ASSERT_TRUE(cp.has_value());
  EXPECT_EQ(cp->numLimbs, 20);
  EXPECT_EQ(cp->kind, BootstrapPlainKind::FullPlain);
}

TEST(BootstrapScheduleTest, ScheduleAndManifestMatchResnet20BootstrapSpec) {
  auto sched = getBootstrapSchedule(kBootstrapResnet20Preset);
  ASSERT_TRUE(sched.has_value());
  EXPECT_EQ(sched->logN, 16u);
  EXPECT_EQ(sched->degree, 65536);
  EXPECT_EQ(sched->inLimbs, 2);
  EXPECT_EQ(sched->evalLimbs, 52);
  EXPECT_EQ(sched->outLimbs, 21);
  EXPECT_EQ(sched->auxStart, 52);
  EXPECT_EQ(sched->totalPrimes, 64);
  EXPECT_EQ(sched->plainPrefix, "b33_19");
  EXPECT_TRUE(sched->finalConjugateAdd);
  EXPECT_EQ(sched->c2sStages.size(), 3u);
  EXPECT_EQ(sched->s2cStages.size(), 3u);

  auto manifest = getBootstrapResnet20PlainManifest();
  // 31 scalars + 68 full plaintexts + 256 periodic plaintexts = 355 entries.
  EXPECT_EQ(manifest.size(), 355u);

  int scalarCount = 0;
  int fullCount = 0;
  int periodicCount = 0;
  std::set<std::string> uniqueNames;
  for (const auto& entry : manifest) {
    EXPECT_TRUE(uniqueNames.insert(entry.name).second)
        << "Duplicate plain name: " << entry.name;
    auto byId = findBootstrap32kPlainById(entry.id);
    ASSERT_TRUE(byId.has_value());
    EXPECT_STREQ(byId->name, entry.name);
    auto byName = findBootstrap32kPlainByName(entry.name);
    ASSERT_TRUE(byName.has_value());
    EXPECT_EQ(byName->id, entry.id);

    switch (entry.kind) {
      case BootstrapPlainKind::Scalar:
        ++scalarCount;
        EXPECT_EQ(entry.period, 0);
        break;
      case BootstrapPlainKind::FullPlain:
        ++fullCount;
        EXPECT_EQ(entry.period, 0);
        break;
      case BootstrapPlainKind::PeriodicPlain:
        ++periodicCount;
        EXPECT_GT(entry.period, 0);
        break;
    }
  }
  EXPECT_EQ(scalarCount, 31);
  EXPECT_EQ(fullCount, 68);
  EXPECT_EQ(periodicCount, 256);

  auto sf = findBootstrap32kPlainByName("b33_19_sf");
  ASSERT_TRUE(sf.has_value());
  EXPECT_EQ(sf->numLimbs, 52);
  EXPECT_EQ(sf->kind, BootstrapPlainKind::Scalar);

  auto au = findBootstrap32kPlainByName("b33_19_au-16384");
  ASSERT_TRUE(au.has_value());
  EXPECT_EQ(au->numLimbs, 52);
  EXPECT_EQ(au->kind, BootstrapPlainKind::FullPlain);

  auto bu = findBootstrap32kPlainByName("b33_19_bu-1024");
  ASSERT_TRUE(bu.has_value());
  EXPECT_EQ(bu->numLimbs, 50);
  EXPECT_EQ(bu->period, 1024);
  EXPECT_EQ(bu->kind, BootstrapPlainKind::PeriodicPlain);

  auto cp = findBootstrap32kPlainByName("b33_19_cp15360");
  ASSERT_TRUE(cp.has_value());
  EXPECT_EQ(cp->numLimbs, 23);
  EXPECT_EQ(cp->kind, BootstrapPlainKind::FullPlain);
}

}  // namespace
}  // namespace mlir::heir::cerium_gpu
