#include <array>
#include <cstdint>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

TEST(ConstantTablesTest, CeriumPrimeCountAndBounds) {
  llvm::ArrayRef<uint32_t> primes = getCerium28BitPrimes();
  ASSERT_EQ(primes.size(), 64u);
  for (uint32_t q : primes) {
    EXPECT_TRUE(isValidBarrett28BitPrime(q)) << "prime=" << q;
    EXPECT_GT(q, uint32_t{1} << 27);
    EXPECT_LT(q, uint32_t{1} << 28);
  }
  EXPECT_FALSE(isValidBarrett28BitPrime(0));
  EXPECT_FALSE(isValidBarrett28BitPrime(17));
  EXPECT_FALSE(isValidBarrett28BitPrime(uint32_t{1} << 26));
  EXPECT_TRUE(isValidBarrett28BitPrime((uint32_t{1} << 26) + 1));
  EXPECT_FALSE(isValidBarrett28BitPrime(uint32_t{1} << 28));
}

TEST(ConstantTablesTest, ComputeBarrettMuAndPrimeSquared) {
  constexpr uint32_t q0 = 204865537u;
  EXPECT_EQ(computeBarrettMu(q0),
            static_cast<uint32_t>((uint64_t{1} << 58) / q0));
  EXPECT_EQ(computePrimeSquared(q0), static_cast<uint64_t>(q0) * q0);

  for (uint32_t q : getCerium28BitPrimes()) {
    uint64_t expectedMu = (uint64_t{1} << 58) / q;
    EXPECT_LE(expectedMu, 0xFFFFFFFFULL);
    EXPECT_EQ(computeBarrettMu(q), static_cast<uint32_t>(expectedMu));
    EXPECT_EQ(computePrimeSquared(q), static_cast<uint64_t>(q) * q);
  }
}

TEST(ConstantTablesTest, BarrettReduceU64U32EdgeCasesAcrossAllCeriumPrimes) {
  for (uint32_t q : getCerium28BitPrimes()) {
    uint32_t mu = computeBarrettMu(q);
    uint64_t q64 = q;
    uint64_t qSq = computePrimeSquared(q);

    const std::array<uint64_t, 12> inputs = {
        0ULL,        1ULL,    2ULL,
        q64 - 1,     q64,     q64 + 1,
        2 * q64 - 1, 2 * q64, (q64 - 1) * (q64 - 1),
        qSq - 1,     qSq,     2 * qSq - 1,
    };

    for (uint64_t x : inputs) {
      uint32_t actual = barrettReduceU64U32(x, q, mu);
      uint32_t expected = static_cast<uint32_t>(x % q64);
      EXPECT_EQ(actual, expected) << "q=" << q << " mu=" << mu << " x=" << x;
    }
  }
}

TEST(ConstantTablesTest, BarrettMulModDeterministicPairsAllCeriumPrimes) {
  for (uint32_t q : getCerium28BitPrimes()) {
    uint32_t mu = computeBarrettMu(q);
    const std::array<uint32_t, 7> residues = {
        0u, 1u, 2u, q / 3, q / 2, q - 2, q - 1,
    };
    for (uint32_t a : residues) {
      for (uint32_t b : residues) {
        uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
        uint32_t actual = barrettReduceU64U32(prod, q, mu);
        uint32_t expected = static_cast<uint32_t>(prod % q);
        EXPECT_EQ(actual, expected) << "q=" << q << " a=" << a << " b=" << b;
      }
    }
  }
}

uint32_t cpuShoupMultiplyReduce(uint32_t x, ShoupTwiddle tw, uint32_t mod) {
  uint32_t q = static_cast<uint32_t>(
      (static_cast<uint64_t>(tw.w_shoup) * static_cast<uint64_t>(x)) >> 32);
  uint32_t wx = x * tw.w;
  return wx - q * mod;
}

TEST(ConstantTablesTest, ShoupMultiplyIdentityAcrossAllCeriumPrimes) {
  for (uint32_t q : getCerium28BitPrimes()) {
    const std::array<uint32_t, 6> ws = {0u, 1u, 2u, q / 3, q - 2, q - 1};
    const std::array<uint32_t, 6> xs = {0u, 1u, 7u, q / 2, q - 1, 2 * q - 1};
    for (uint32_t w : ws) {
      ShoupTwiddle tw{w, computeShoup(w, q)};
      for (uint32_t x : xs) {
        uint32_t res = cpuShoupMultiplyReduce(x, tw, q);
        EXPECT_LT(res, 2 * q);
        uint32_t expected = static_cast<uint32_t>(
            (static_cast<uint64_t>(x) * static_cast<uint64_t>(w)) % q);
        EXPECT_EQ(res % q, expected) << "q=" << q << " w=" << w << " x=" << x;
      }
    }
  }
}

TEST(ConstantTablesTest, MinimalPrimitive2NthRootProperties) {
  constexpr size_t kN = 65536;
  for (uint32_t q : getCerium28BitPrimes().take_front(16)) {
    uint32_t r = findMinimalPrimitive2NthRoot(q, kN);
    ASSERT_GT(r, 1u);
    ASSERT_LT(r, q);
    // r^N == q - 1 (mod q)
    uint64_t pow = 1;
    uint64_t base = r;
    for (size_t e = kN; e > 0; e >>= 1) {
      if (e & 1) pow = (pow * base) % q;
      base = (base * base) % q;
    }
    EXPECT_EQ(pow, q - 1) << "q=" << q << " r=" << r;
    // Check minimality: no smaller primitive 2N-th root exists.
    uint64_t rSq = (static_cast<uint64_t>(r) * r) % q;
    uint64_t cur = r;
    for (size_t i = 0; i < kN; ++i) {
      EXPECT_GE(cur, r) << "found smaller 2N-th root for q=" << q;
      cur = (cur * rSq) % q;
    }
  }
}

TEST(ConstantTablesTest, ComputeSudFactorsMatchesInverseIdentity) {
  auto primes = getCerium28BitPrimes().take_front(13);
  for (size_t dropIdx : {size_t{0}, size_t{5}, size_t{11}, size_t{12}}) {
    std::vector<uint32_t> factors = computeSudFactors(primes, dropIdx);
    ASSERT_EQ(factors.size(), primes.size());
    uint64_t qDrop = primes[dropIdx];
    for (size_t i = 0; i < primes.size(); ++i) {
      if (i == dropIdx) {
        EXPECT_EQ(factors[i], 0u);
      } else {
        uint64_t prod = (qDrop % primes[i]) * factors[i] % primes[i];
        EXPECT_EQ(prod, 1ULL) << "i=" << i << " dropIdx=" << dropIdx;
      }
    }
  }
}

TEST(ConstantTablesTest, ForwardAndInverseNttCpuRoundtrip65536) {
  constexpr size_t kN = 65536;
  uint32_t q = getCerium28BitPrimes()[0];
  uint32_t q2 = 2 * q;
  auto fwd = buildForwardNttTable(q, kN);
  auto inv = buildInverseNttTable(q, kN);
  ASSERT_EQ(fwd.size(), kN);
  ASSERT_EQ(inv.size(), kN);
  // Spot-check inv[0] == 2^{-1} mod q
  EXPECT_EQ((2ULL * inv[0].w) % q, 1ULL);

  // Deterministic input polynomial in [0, q).
  std::vector<uint32_t> orig(kN);
  for (size_t i = 0; i < kN; ++i) {
    orig[i] = static_cast<uint32_t>((i * 1337ULL + 42ULL) % q);
  }
  std::vector<uint32_t> buf(orig);

  // Simulate Cerium's forward NTT0 (radix-4 x 4 stages, m = 1, 4, 16, 64)
  // and NTT1 (radix-4 x 4 stages, m = 256, 1024, 4096, 16384), then INTT0 +
  // INTT1 directly in flat array using Cerium's exact twiddle indices.
  auto nttPair = [&](uint32_t& a, uint32_t& b, ShoupTwiddle tw) {
    uint32_t t = cpuShoupMultiplyReduce(b, tw, q);
    uint32_t lo = a;
    if (lo >= q2) lo -= q2;
    uint32_t hi = q2 - t;
    b = lo + hi;
    a = lo + t;
  };
  auto inttPair = [&](uint32_t& x, uint32_t& y, ShoupTwiddle tw) {
    uint32_t diff = q2 + x - y;
    uint32_t sum = x + y;
    if (sum >= q2) sum -= q2;
    sum += (diff & 1u) * q;
    x = sum >> 1;
    y = cpuShoupMultiplyReduce(diff, tw, q);
  };

  // Forward NTT stages: m = 1, 4, 16, 64, 256, 1024, 4096, 16384 (radix-4 each)
  for (size_t m = 1; m < kN; m *= 4) {
    size_t t = kN / (4 * m);
    for (size_t m_idx = 0; m_idx < m; ++m_idx) {
      size_t base = m_idx * 4 * t;
      for (size_t k = 0; k < t; ++k) {
        uint32_t local[4] = {buf[base + k], buf[base + t + k],
                             buf[base + 2 * t + k], buf[base + 3 * t + k]};
        for (int j = 0; j < 2; ++j) {
          nttPair(local[j], local[j + 2], fwd[m + m_idx]);
        }
        for (int j = 0; j < 2; ++j) {
          nttPair(local[2 * j], local[2 * j + 1], fwd[(2 + j) * m + m_idx]);
        }
        buf[base + k] = local[0];
        buf[base + t + k] = local[1];
        buf[base + 2 * t + k] = local[2];
        buf[base + 3 * t + k] = local[3];
      }
    }
  }
  for (uint32_t& v : buf) {
    if (v >= q) v -= q;
    if (v >= q) v -= q;
  }

  // Inverse NTT stages matching Cerium's INTT:
  // Stage A: m = 8192, 1024, 128 (radix-8 each)
  for (size_t m : {size_t{8192}, size_t{1024}, size_t{128}}) {
    size_t t = kN / (8 * m);
    for (size_t m_idx = 0; m_idx < m; ++m_idx) {
      size_t base = m_idx * 8 * t;
      for (size_t k = 0; k < t; ++k) {
        uint32_t local[8];
        for (int j = 0; j < 8; ++j) local[j] = buf[base + j * t + k];
        for (int j = 0; j < 4; ++j) {
          inttPair(local[2 * j], local[2 * j + 1], inv[(4 + j) * m + m_idx]);
        }
        for (int j = 0; j < 2; ++j) {
          ShoupTwiddle tw = inv[(2 + j) * m + m_idx];
          inttPair(local[4 * j], local[4 * j + 2], tw);
          inttPair(local[4 * j + 1], local[4 * j + 3], tw);
        }
        for (int j = 0; j < 4; ++j) {
          inttPair(local[j], local[j + 4], inv[m + m_idx]);
        }
        for (int j = 0; j < 8; ++j) buf[base + j * t + k] = local[j];
      }
    }
  }
  // Stage B: radix-16 (m = 8..15 -> tw_idx = 8..15) then radix-8 (tw_idx = 1)
  for (size_t tw_idx3 = 8; tw_idx3 < 16; ++tw_idx3) {
    size_t m_idx = tw_idx3 - 8;
    size_t t = kN / 128;
    size_t base = m_idx * 16 * t;
    for (size_t k = 0; k < t; ++k) {
      uint32_t local[16];
      for (int j = 0; j < 16; ++j) local[j] = buf[base + j * t + k];
      for (int j = 0; j < 8; ++j) {
        inttPair(local[2 * j], local[2 * j + 1], inv[8 * tw_idx3 + j]);
      }
      for (int j = 0; j < 4; ++j) {
        ShoupTwiddle tw = inv[4 * tw_idx3 + j];
        inttPair(local[4 * j], local[4 * j + 2], tw);
        inttPair(local[4 * j + 1], local[4 * j + 3], tw);
      }
      for (int j = 0; j < 2; ++j) {
        ShoupTwiddle tw = inv[2 * tw_idx3 + j];
        for (int r = 0; r < 4; ++r) {
          inttPair(local[8 * j + r], local[8 * j + 4 + r], tw);
        }
      }
      for (int j = 0; j < 8; ++j) {
        inttPair(local[j], local[j + 8], inv[tw_idx3]);
      }
      for (int j = 0; j < 16; ++j) buf[base + j * t + k] = local[j];
    }
  }
  // Final 3 stages (m = 4, 2, 1) matching intt_butterfly_8x2(tw_idx = 1):
  // pairs (0,2),(1,3)... in two interleaved 8-element groups (stride 2 in l).
  {
    size_t t = kN / 16;
    for (size_t k = 0; k < t; ++k) {
      uint32_t local[16];
      for (int j = 0; j < 16; ++j) local[j] = buf[j * t + k];
      for (int j = 0; j < 4; ++j) {
        ShoupTwiddle tw = inv[4 + j];
        inttPair(local[4 * j + 0], local[4 * j + 2], tw);
        inttPair(local[4 * j + 1], local[4 * j + 3], tw);
      }
      for (int j = 0; j < 2; ++j) {
        ShoupTwiddle tw = inv[2 + j];
        for (int r = 0; r < 4; ++r) {
          inttPair(local[8 * j + r], local[8 * j + 4 + r], tw);
        }
      }
      for (int j = 0; j < 8; ++j) {
        inttPair(local[j], local[j + 8], inv[1]);
      }
      for (int j = 0; j < 16; ++j) {
        if (local[j] >= q) local[j] -= q;
        buf[j * t + k] = local[j];
      }
    }
  }
  EXPECT_EQ(buf, orig);
}

TEST(ConstantTablesTest, ComputeBConvFactorsExactSmallAnd12Limb) {
  auto allPrimes = getCerium28BitPrimes();
  // Small 2 -> 2 exact CRT check: x mod q0, q1 -> reconstruct mod p0, p1.
  llvm::ArrayRef<uint32_t> src2 = allPrimes.take_front(2);
  llvm::ArrayRef<uint32_t> dst2 = allPrimes.slice(2, 2);
  auto f2 = computeBConvFactors(src2, dst2);
  ASSERT_EQ(f2.size(), 4u);
  // Test x = 123456789012ULL (< q0 * q1)
  uint64_t x = 123456789012ULL;
  uint32_t x0 = static_cast<uint32_t>(x % src2[0]);
  uint32_t x1 = static_cast<uint32_t>(x % src2[1]);
  for (size_t j = 0; j < 2; ++j) {
    uint64_t pj = dst2[j];
    // Note: Cerium's bconv computes sum_i x_i * M_{j, i} mod p_j, which equals
    // x + k * (q0 * q1) mod p_j for a small integer k.
    uint64_t qProdModPj = (static_cast<uint64_t>(src2[0]) * src2[1]) % pj;
    uint64_t got = (static_cast<uint64_t>(x0) * f2[j * 2 + 0] +
                    static_cast<uint64_t>(x1) * f2[j * 2 + 1]) %
                   pj;
    uint64_t inv0 = modInverseU32(src2[1] % src2[0], src2[0]);
    uint64_t inv1 = modInverseU32(src2[0] % src2[1], src2[1]);
    uint64_t k = (static_cast<uint64_t>(x0) * inv0) / src2[0] +
                 (static_cast<uint64_t>(x1) * inv1) / src2[1];
    uint64_t c0 = (static_cast<uint64_t>(x0) * inv0) % src2[0];
    uint64_t c1 = (static_cast<uint64_t>(x1) * inv1) % src2[1];
    __uint128_t crtSum = static_cast<__uint128_t>(c0) * src2[1] +
                         static_cast<__uint128_t>(c1) * src2[0];
    __uint128_t qProd = static_cast<__uint128_t>(src2[0]) * src2[1];
    uint64_t r = static_cast<uint64_t>((crtSum - x) / qProd);
    uint64_t expected = (x % pj + ((k + r) % pj) * qProdModPj) % pj;
    EXPECT_EQ(got, expected) << "j=" << j;
  }

  // 12 main -> 12 aux (Primes[0..11] -> Primes[52..63])
  auto main12 = allPrimes.take_front(12);
  auto aux12 = allPrimes.slice(52, 12);
  auto f12 = computeBConvFactors(main12, aux12);
  ASSERT_EQ(f12.size(), 144u);
  for (size_t j = 0; j < 12; ++j) {
    for (size_t i = 0; i < 12; ++i) {
      EXPECT_LT(f12[j * 12 + i], aux12[j]);
    }
  }
}

TEST(ConstantTablesTest, ComputeBehzBConvFactorsExactSmallAnd12Limb) {
  auto allPrimes = getCerium28BitPrimes();
  llvm::ArrayRef<uint32_t> src2 = allPrimes.take_front(2);
  llvm::ArrayRef<uint32_t> dst2 = allPrimes.slice(2, 2);
  auto inv2 = computeBehzBConvInvFactors(src2);
  auto m2 = computeBehzBConvFactors(src2, dst2);
  ASSERT_EQ(inv2.size(), 2u);
  ASSERT_EQ(m2.size(), 4u);

  uint64_t x = 123456789012ULL;
  uint32_t x0 = static_cast<uint32_t>(x % src2[0]);
  uint32_t x1 = static_cast<uint32_t>(x % src2[1]);
  uint64_t y0 = (static_cast<uint64_t>(x0) * inv2[0]) % src2[0];
  uint64_t y1 = (static_cast<uint64_t>(x1) * inv2[1]) % src2[1];
  __uint128_t crtSum = static_cast<__uint128_t>(y0) * src2[1] +
                       static_cast<__uint128_t>(y1) * src2[0];
  __uint128_t qProd = static_cast<__uint128_t>(src2[0]) * src2[1];
  uint64_t u = static_cast<uint64_t>((crtSum - x) / qProd);
  EXPECT_LE(u, 1u);
  for (size_t j = 0; j < 2; ++j) {
    uint64_t pj = dst2[j];
    uint64_t got = (y0 * m2[j * 2 + 0] + y1 * m2[j * 2 + 1]) % pj;
    uint64_t expected = (x % pj + (u * (qProd % pj)) % pj) % pj;
    EXPECT_EQ(got, expected) << "j=" << j;
  }

  auto main12 = allPrimes.take_front(12);
  auto aux12 = allPrimes.slice(52, 12);
  auto inv12 = computeBehzBConvInvFactors(main12);
  auto m12 = computeBehzBConvFactors(main12, aux12);
  ASSERT_EQ(inv12.size(), 12u);
  ASSERT_EQ(m12.size(), 144u);
  for (size_t i = 0; i < 12; ++i) {
    EXPECT_LT(inv12[i], main12[i]);
    for (size_t j = 0; j < 12; ++j) {
      EXPECT_LT(m12[j * 12 + i], aux12[j]);
    }
  }
}

TEST(ConstantTablesTest, ComputePmuAndMultiSudFactors12Limb) {
  auto allPrimes = getCerium28BitPrimes();
  auto main12 = allPrimes.take_front(12);
  auto aux12 = allPrimes.slice(52, 12);
  auto p24 = [&]() {
    std::vector<uint32_t> v(main12.begin(), main12.end());
    v.insert(v.end(), aux12.begin(), aux12.end());
    return v;
  }();

  auto pmu = computePmuFactors(aux12, p24);
  auto sud = computeMultiSudFactors(aux12, p24);
  ASSERT_EQ(pmu.size(), 24u);
  ASSERT_EQ(sud.size(), 24u);

  for (size_t i = 0; i < 12; ++i) {
    uint64_t q = p24[i];
    uint64_t expectedP = 1;
    for (uint32_t p : aux12) {
      expectedP = (expectedP * (p % q)) % q;
    }
    EXPECT_EQ(pmu[i], static_cast<uint32_t>(expectedP));
    EXPECT_EQ((static_cast<uint64_t>(pmu[i]) * sud[i]) % q, 1ULL);
  }
  for (size_t i = 12; i < 24; ++i) {
    EXPECT_EQ(pmu[i], 0u);
    EXPECT_EQ(sud[i], 0u);
  }
}

TEST(ConstantTablesTest, ComputeGaloisEltAndMapProperties) {
  // Small logN = 4 (N = 16, 2N = 32, slots = 8).
  EXPECT_EQ(computeGaloisElt(4, 0), 31u);
  EXPECT_EQ(computeGaloisElt(4, 1), 5u);
  EXPECT_EQ(computeGaloisElt(4, 2), 25u);
  EXPECT_EQ(computeGaloisElt(4, -1), 13u);  // 5^7 mod 32 = 13, 5*13 = 65 = 1
  EXPECT_EQ((static_cast<uint64_t>(computeGaloisElt(4, 1)) *
             computeGaloisElt(4, -1)) %
                32ULL,
            1ULL);

  for (uint32_t logN : {uint32_t{4}, uint32_t{16}}) {
    uint32_t n = uint32_t{1} << logN;
    for (int32_t step : {-3, -1, 0, 1, 2, 3}) {
      auto scatterMap = computeGaloisMap(logN, step, /*inverse=*/true);
      auto gatherMap = computeGaloisMap(logN, step, /*inverse=*/false);
      ASSERT_EQ(scatterMap.size(), n);
      ASSERT_EQ(gatherMap.size(), n);

      std::vector<uint8_t> seenScatter(n, 0);
      std::vector<uint8_t> seenGather(n, 0);
      for (uint32_t i = 0; i < n; ++i) {
        ASSERT_LT(scatterMap[i], n);
        ASSERT_LT(gatherMap[i], n);
        EXPECT_EQ(seenScatter[scatterMap[i]], 0u);
        EXPECT_EQ(seenGather[gatherMap[i]], 0u);
        seenScatter[scatterMap[i]] = 1;
        seenGather[gatherMap[i]] = 1;
        // scatterMap and gatherMap are exact inverses.
        EXPECT_EQ(scatterMap[gatherMap[i]], i);
        EXPECT_EQ(gatherMap[scatterMap[i]], i);
      }
    }

    // Group composition: map(a)[map(b)[i]] == map(a + b)[i] for non-zero steps.
    auto map1 = computeGaloisMap(logN, 1);
    auto map2 = computeGaloisMap(logN, 2);
    auto map3 = computeGaloisMap(logN, 3);
    auto mapNeg1 = computeGaloisMap(logN, -1);
    auto mapConj = computeGaloisMap(logN, 0);
    for (uint32_t i = 0; i < n; ++i) {
      EXPECT_EQ(map1[map2[i]], map3[i]);
      EXPECT_EQ(map2[mapNeg1[i]], map1[i]);
      // +1 followed by -1 is identity.
      EXPECT_EQ(mapNeg1[map1[i]], i);
      // Conjugation is an involution.
      EXPECT_EQ(mapConj[mapConj[i]], i);
    }
  }
}

TEST(ConstantTablesTest, ComputeRsvParamsAndReconstruction) {
  auto primes = getCerium28BitPrimes();
  ASSERT_GE(primes.size(), 64u);

  const std::vector<std::pair<int32_t, int32_t>> kPairs = {
      {0, 1}, {10, 11}, {62, 63}};
  for (auto [i0, i1] : kPairs) {
    uint32_t q0 = primes[i0];
    uint32_t q1 = primes[i1];
    RsvParams params = computeRsvParams(primes, {i0, i1});

    uint64_t expectedProd = static_cast<uint64_t>(q0) * q1;
    EXPECT_EQ(params.rnsBaseProd, expectedProd);
    EXPECT_EQ(params.factors[0] % q0, 1ULL);
    EXPECT_EQ(params.factors[0] % q1, 0ULL);
    EXPECT_EQ(params.factors[1] % q0, 0ULL);
    EXPECT_EQ(params.factors[1] % q1, 1ULL);
    EXPECT_LT(params.factors[0], expectedProd);
    EXPECT_LT(params.factors[1], expectedProd);

    uint32_t log2Q = 63 - static_cast<uint32_t>(__builtin_clzll(expectedProd));
    EXPECT_EQ(params.barrettK, log2Q + 63);
    ASSERT_GE(params.barrettK, 64u);
    ASSERT_LT(params.barrettK, 128u);
    __uint128_t expectedRatio =
        (static_cast<__uint128_t>(1) << params.barrettK) / expectedProd;
    EXPECT_EQ(params.barrettRatio, static_cast<uint64_t>(expectedRatio));

    // Edge cases + deterministic sweep in [0, Q).
    std::vector<uint64_t> values = {
        0ULL,
        1ULL,
        static_cast<uint64_t>(q0 - 1),
        static_cast<uint64_t>(q0),
        static_cast<uint64_t>(q1 - 1),
        static_cast<uint64_t>(q1),
        expectedProd / 2 - 1,
        expectedProd / 2,
        expectedProd / 2 + 1,
        expectedProd - 2,
        expectedProd - 1,
    };
    uint64_t state = 0x9e3779b97f4a7c15ULL ^ expectedProd;
    for (int k = 0; k < 256; ++k) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      uint64_t rnd = state * 0x2545F4914F6CDD1DULL;
      values.push_back(rnd % expectedProd);
    }

    for (uint64_t x : values) {
      uint32_t s0 = static_cast<uint32_t>(x % q0);
      uint32_t s1 = static_cast<uint32_t>(x % q1);
      uint64_t rec = rsvReconstruct2(s0, s1, params);
      ASSERT_EQ(rec, x) << "i0=" << i0 << " i1=" << i1 << " x=" << x;

      // Verify downstream 58-bit unsigned mod_reduce recovers rec % q_l
      // exactly.
      for (size_t l = 0; l < 14; ++l) {
        if (static_cast<int32_t>(l) == i0 || static_cast<int32_t>(l) == i1) {
          continue;
        }
        uint32_t ql = primes[l];
        uint32_t mul = computeBarrettMu(ql);
        EXPECT_EQ(barrettReduceU64U32(rec, ql, mul),
                  static_cast<uint32_t>(x % ql));
      }
    }
  }
}

}  // namespace
}  // namespace mlir::heir::cerium_gpu
