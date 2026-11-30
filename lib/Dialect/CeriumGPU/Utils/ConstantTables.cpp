#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/ArrayRef.h"        // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

constexpr std::array<uint32_t, 64> kCerium28BitPrimes = {
    204865537u, 205651969u, 206307329u, 207880193u, 209059841u, 210370561u,
    211025921u, 211812353u, 214171649u, 215482369u, 215744513u, 216137729u,
    216924161u, 217317377u, 218628097u, 219676673u, 220594177u, 221249537u,
    222035969u, 222167041u, 222953473u, 223215617u, 224002049u, 224133121u,
    225574913u, 228065281u, 228458497u, 228720641u, 230424577u, 230686721u,
    230817793u, 231473153u, 232390657u, 232652801u, 234356737u, 235798529u,
    236584961u, 236716033u, 239337473u, 239861761u, 240648193u, 241827841u,
    244842497u, 244973569u, 245235713u, 245760001u, 246415361u, 249561089u,
    253100033u, 253493249u, 254279681u, 256376833u, 256770049u, 257949697u,
    258605057u, 260571137u, 260702209u, 261488641u, 261881857u, 263323649u,
    263454721u, 264634369u, 265420801u, 268042241u,
};

uint64_t mulMod64(uint64_t a, uint64_t b, uint64_t mod) {
  return (a * b) % mod;
}

uint64_t powMod64(uint64_t base, uint64_t exp, uint64_t mod) {
  uint64_t res = 1;
  base %= mod;
  while (exp > 0) {
    if (exp & 1ULL) res = mulMod64(res, base, mod);
    base = mulMod64(base, base, mod);
    exp >>= 1;
  }
  return res;
}

// Mirrors Cerium's `EvaluatorContext::permute_root_powers` for a single prime.
void permuteRootPowers(std::vector<uint32_t>& table, uint32_t mStart,
                       uint32_t mEnd, size_t perThread) {
  std::vector<uint32_t> tmp(table);
  for (size_t mm = mStart; mm < mEnd; mm *= perThread) {
    for (size_t tt = 1; tt < perThread; tt *= 2) {
      for (size_t k = 0; k < tt; ++k) {
        for (size_t i = 0; i < mm; ++i) {
          tmp[mm * (tt + k) + i] = table[(mm + i) * tt + k];
        }
      }
    }
  }
  table = std::move(tmp);
}

}  // namespace

bool isValidBarrett28BitPrime(uint32_t prime) {
  return prime >= kMinBarrettPrimeInclusive && prime < kMax28BitPrimeExclusive;
}

uint32_t computeBarrettMu(uint32_t prime) {
  assert(isValidBarrett28BitPrime(prime) &&
         "prime must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett mu");
  return static_cast<uint32_t>((uint64_t{1} << kBarrettK) / prime);
}

uint64_t computePrimeSquared(uint32_t prime) {
  return static_cast<uint64_t>(prime) * static_cast<uint64_t>(prime);
}

uint32_t barrettReduceU64U32(uint64_t x, uint32_t prime, uint32_t mu) {
  const uint32_t lo = static_cast<uint32_t>(x);
  const uint32_t hi = static_cast<uint32_t>(x >> 32);

  const uint32_t q0 =
      static_cast<uint32_t>((static_cast<uint64_t>(lo) * mu) >> 32);
  const uint64_t q1 = static_cast<uint64_t>(hi) * mu;

  uint32_t q1_hi = static_cast<uint32_t>(q1 >> 32);
  const uint32_t q1_lo = static_cast<uint32_t>(q1);

  const uint32_t folded = q0 + q1_lo;
  q1_hi += (folded < q0) ? 1u : 0u;

  constexpr uint32_t kShift = 64u - kBarrettK;
  const uint32_t quotient = (q1_hi << kShift) | (folded >> (32u - kShift));

  uint32_t reduced = lo - quotient * prime;
  if (reduced >= prime) {
    reduced -= prime;
  }
  return reduced;
}

uint32_t computeShoup(uint32_t w, uint32_t prime) {
  assert(prime > 0 && "prime must be non-zero");
  uint64_t temp = static_cast<uint64_t>(w) << 32;
  return static_cast<uint32_t>(temp / prime);
}

size_t reverseBits(size_t x, unsigned bitWidth) {
  size_t rev = 0;
  for (unsigned i = 0; i < bitWidth; ++i) {
    rev = (rev << 1) | (x & size_t{1});
    x >>= 1;
  }
  return rev;
}

uint32_t modInverseU32(uint32_t a, uint32_t prime) {
  if (prime <= 1) return 0;
  int64_t r0 = prime;
  int64_t r1 = a % prime;
  int64_t t0 = 0;
  int64_t t1 = 1;
  while (r1 != 0) {
    int64_t q = r0 / r1;
    int64_t r2 = r0 - q * r1;
    r0 = r1;
    r1 = r2;
    int64_t t2 = t0 - q * t1;
    t0 = t1;
    t1 = t2;
  }
  if (r0 != 1) return 0;
  if (t0 < 0) t0 += prime;
  return static_cast<uint32_t>(t0);
}

uint32_t findMinimalPrimitive2NthRoot(uint32_t prime, size_t n) {
  assert(n >= 2 && llvm::isPowerOf2_64(n) && "n must be a power of 2 >= 2");
  uint64_t twoN = 2ULL * n;
  assert(prime > 2 && ((prime - 1) % twoN == 0) && "2*n must divide prime - 1");

  uint64_t exp = (prime - 1) / twoN;
  uint64_t root = 0;
  for (uint64_t cand = 2; cand < prime; ++cand) {
    uint64_t r = powMod64(cand, exp, prime);
    if (powMod64(r, n, prime) == prime - 1) {
      root = r;
      break;
    }
  }
  assert(root != 0 && "failed to find primitive 2n-th root");

  uint64_t rootSq = mulMod64(root, root, prime);
  uint64_t cur = root;
  uint64_t best = root;
  for (size_t i = 0; i < n; ++i) {
    if (cur < best) best = cur;
    cur = mulMod64(cur, rootSq, prime);
  }
  return static_cast<uint32_t>(best);
}

std::vector<ShoupTwiddle> buildForwardNttTable(uint32_t prime, size_t n) {
  assert(n >= 2 && llvm::isPowerOf2_64(n) && "n must be a power of 2 >= 2");
  unsigned logN = llvm::Log2_64(n);
  uint32_t root = findMinimalPrimitive2NthRoot(prime, n);

  std::vector<uint32_t> powers(n);
  std::vector<uint32_t> scaled(n);
  powers[0] = 1;
  scaled[0] = computeShoup(1, prime);

  uint64_t power = root;
  for (size_t j = 1; j < n; ++j) {
    size_t rev = reverseBits(j, logN);
    uint32_t p32 = static_cast<uint32_t>(power);
    powers[rev] = p32;
    scaled[rev] = computeShoup(p32, prime);
    power = mulMod64(power, root, prime);
  }

  uint32_t stage0End = static_cast<uint32_t>(std::min<size_t>(256, n));
  permuteRootPowers(powers, 1, stage0End, 4);
  permuteRootPowers(scaled, 1, stage0End, 4);
  if (n > 256) {
    permuteRootPowers(powers, 256, static_cast<uint32_t>(n), 4);
    permuteRootPowers(scaled, 256, static_cast<uint32_t>(n), 4);
  }

  std::vector<ShoupTwiddle> out(n);
  for (size_t j = 0; j < n; ++j) {
    out[j] = ShoupTwiddle{powers[j], scaled[j]};
  }
  return out;
}

std::vector<ShoupTwiddle> buildInverseNttTable(uint32_t prime, size_t n) {
  assert(n >= 2 && llvm::isPowerOf2_64(n) && "n must be a power of 2 >= 2");
  unsigned logN = llvm::Log2_64(n);
  uint32_t root = findMinimalPrimitive2NthRoot(prime, n);
  uint32_t invRoot = modInverseU32(root, prime);
  uint32_t twoInv = modInverseU32(2, prime);
  assert(invRoot != 0 && twoInv != 0);

  std::vector<uint32_t> powersDivTwo(n);
  std::vector<uint32_t> scaled(n);
  powersDivTwo[0] = twoInv;
  scaled[0] = computeShoup(twoInv, prime);

  uint64_t power = invRoot;
  for (size_t j = 1; j < n; ++j) {
    size_t rev = reverseBits(j, logN);
    uint32_t pDivTwo = static_cast<uint32_t>(mulMod64(power, twoInv, prime));
    powersDivTwo[rev] = pDivTwo;
    scaled[rev] = computeShoup(pDivTwo, prime);
    power = mulMod64(power, invRoot, prime);
  }

  if (n > 128) {
    permuteRootPowers(powersDivTwo, 128, static_cast<uint32_t>(n), 8);
    permuteRootPowers(scaled, 128, static_cast<uint32_t>(n), 8);
  }

  std::vector<ShoupTwiddle> out(n);
  for (size_t j = 0; j < n; ++j) {
    out[j] = ShoupTwiddle{powersDivTwo[j], scaled[j]};
  }
  return out;
}

std::vector<ShoupTwiddle> buildForwardNttTables(llvm::ArrayRef<uint32_t> primes,
                                                size_t n) {
  std::vector<ShoupTwiddle> out;
  out.reserve(primes.size() * n);
  for (uint32_t prime : primes) {
    auto single = buildForwardNttTable(prime, n);
    out.insert(out.end(), single.begin(), single.end());
  }
  return out;
}

std::vector<ShoupTwiddle> buildInverseNttTables(llvm::ArrayRef<uint32_t> primes,
                                                size_t n) {
  std::vector<ShoupTwiddle> out;
  out.reserve(primes.size() * n);
  for (uint32_t prime : primes) {
    auto single = buildInverseNttTable(prime, n);
    out.insert(out.end(), single.begin(), single.end());
  }
  return out;
}

std::vector<uint32_t> computeSudFactors(llvm::ArrayRef<uint32_t> primes,
                                        size_t dropIdx) {
  assert(dropIdx < primes.size() && "dropIdx out of bounds");
  uint32_t qDrop = primes[dropIdx];
  std::vector<uint32_t> factors(primes.size(), 0u);
  for (size_t i = 0; i < primes.size(); ++i) {
    if (i == dropIdx) continue;
    uint32_t qDropModQi = qDrop % primes[i];
    uint32_t inv = modInverseU32(qDropModQi, primes[i]);
    assert(inv != 0 && "primes must be pairwise coprime");
    factors[i] = inv;
  }
  return factors;
}

std::vector<uint32_t> computeMultiSudFactors(llvm::ArrayRef<uint32_t> auxPrimes,
                                             llvm::ArrayRef<uint32_t> primes) {
  std::vector<uint32_t> pmu = computePmuFactors(auxPrimes, primes);
  std::vector<uint32_t> factors(primes.size(), 0);
  for (size_t i = 0; i < primes.size(); ++i) {
    if (pmu[i] == 0) {
      factors[i] = 0;
      continue;
    }
    factors[i] = modInverseU32(pmu[i], primes[i]);
    assert(factors[i] != 0 && "auxPrimes and target prime must be coprime");
  }
  return factors;
}

std::vector<uint32_t> computeBehzBConvInvFactors(
    llvm::ArrayRef<uint32_t> srcPrimes) {
  size_t numIn = srcPrimes.size();
  std::vector<uint32_t> invQStarModQi(numIn, 1);
  for (size_t i = 0; i < numIn; ++i) {
    uint64_t qi = srcPrimes[i];
    uint64_t qStarModQi = 1;
    for (size_t k = 0; k < numIn; ++k) {
      if (k == i) continue;
      qStarModQi = mulMod64(qStarModQi, srcPrimes[k] % qi, qi);
    }
    invQStarModQi[i] = modInverseU32(static_cast<uint32_t>(qStarModQi),
                                     static_cast<uint32_t>(qi));
    assert(invQStarModQi[i] != 0 && "srcPrimes must be pairwise coprime");
  }
  return invQStarModQi;
}

std::vector<uint32_t> computeBehzBConvFactors(
    llvm::ArrayRef<uint32_t> srcPrimes, llvm::ArrayRef<uint32_t> dstPrimes) {
  size_t numIn = srcPrimes.size();
  size_t numOut = dstPrimes.size();
  std::vector<uint32_t> factors(numOut * numIn, 0);
  for (size_t j = 0; j < numOut; ++j) {
    uint64_t pj = dstPrimes[j];
    for (size_t i = 0; i < numIn; ++i) {
      uint64_t qStarModPj = 1;
      for (size_t k = 0; k < numIn; ++k) {
        if (k == i) continue;
        qStarModPj = mulMod64(qStarModPj, srcPrimes[k] % pj, pj);
      }
      factors[j * numIn + i] = static_cast<uint32_t>(qStarModPj);
    }
  }
  return factors;
}

std::vector<uint32_t> computeBConvFactors(llvm::ArrayRef<uint32_t> srcPrimes,
                                          llvm::ArrayRef<uint32_t> dstPrimes) {
  size_t numIn = srcPrimes.size();
  size_t numOut = dstPrimes.size();
  std::vector<uint32_t> invQStarModQi = computeBehzBConvInvFactors(srcPrimes);
  std::vector<uint32_t> factors = computeBehzBConvFactors(srcPrimes, dstPrimes);
  for (size_t j = 0; j < numOut; ++j) {
    uint64_t pj = dstPrimes[j];
    for (size_t i = 0; i < numIn; ++i) {
      factors[j * numIn + i] = static_cast<uint32_t>(
          mulMod64(factors[j * numIn + i], invQStarModQi[i], pj));
    }
  }
  return factors;
}

std::vector<uint32_t> computePmuFactors(llvm::ArrayRef<uint32_t> auxPrimes,
                                        llvm::ArrayRef<uint32_t> primes) {
  std::vector<uint32_t> factors(primes.size(), 1);
  for (size_t i = 0; i < primes.size(); ++i) {
    uint64_t q = primes[i];
    uint64_t prod = 1;
    for (uint32_t aux : auxPrimes) {
      prod = mulMod64(prod, aux % q, q);
    }
    factors[i] = static_cast<uint32_t>(prod);
  }
  return factors;
}

llvm::ArrayRef<uint32_t> getCerium28BitPrimes() { return kCerium28BitPrimes; }

uint32_t computeGaloisElt(uint32_t logN, int32_t rotStep) {
  assert(logN >= 1 && logN < 31 && "logN must be in [1, 30]");
  uint32_t n = uint32_t{1} << logN;
  uint64_t m = uint64_t{2} * n;
  if (rotStep == 0) {
    return static_cast<uint32_t>(m - 1);
  }
  uint64_t absStep = rotStep < 0 ? -static_cast<int64_t>(rotStep)
                                 : static_cast<int64_t>(rotStep);
  uint32_t halfSlots = n >> 1;
  assert(absStep < halfSlots && "|rotStep| must be < N / 2");
  uint64_t effStep =
      rotStep < 0 ? (static_cast<uint64_t>(halfSlots) - absStep) : absStep;
  return static_cast<uint32_t>(powMod64(5ULL, effStep, m));
}

std::vector<uint32_t> computeGaloisMap(uint32_t logN, int32_t rotStep,
                                       bool inverse) {
  uint32_t galoisElt = computeGaloisElt(logN, rotStep);
  uint32_t n = uint32_t{1} << logN;
  uint32_t nMask = n - 1;
  std::vector<uint32_t> forward(n);
  for (uint32_t k = 0; k < n; ++k) {
    size_t idx = static_cast<size_t>(n) + k;
    uint32_t reversed = static_cast<uint32_t>(reverseBits(idx, logN + 1));
    uint64_t indexRaw =
        (static_cast<uint64_t>(galoisElt) * static_cast<uint64_t>(reversed)) >>
        1;
    indexRaw &= static_cast<uint64_t>(nMask);
    forward[k] =
        static_cast<uint32_t>(reverseBits(static_cast<size_t>(indexRaw), logN));
  }
  if (!inverse) {
    return forward;
  }
  std::vector<uint32_t> inv(n);
  for (uint32_t k = 0; k < n; ++k) {
    inv[forward[k]] = k;
  }
  return inv;
}

RsvParams computeRsvParams(llvm::ArrayRef<uint32_t> primes,
                           llvm::ArrayRef<int32_t> dropLimbIndices) {
  assert(dropLimbIndices.size() == 2 &&
         "2-limb CRT rsv requires exactly 2 drop limb indices");
  int32_t i0 = dropLimbIndices[0];
  int32_t i1 = dropLimbIndices[1];
  assert(i0 >= 0 && static_cast<size_t>(i0) < primes.size() &&
         "dropLimbIndices[0] out of range");
  assert(i1 >= 0 && static_cast<size_t>(i1) < primes.size() &&
         "dropLimbIndices[1] out of range");
  assert(i0 != i1 && "dropLimbIndices must be distinct");

  uint32_t q0 = primes[i0];
  uint32_t q1 = primes[i1];
  uint64_t baseProd = static_cast<uint64_t>(q0) * static_cast<uint64_t>(q1);
  assert(baseProd >= 2 && "rns_base_prod must be >= 2");

  uint32_t inv1Mod0 = modInverseU32(q1 % q0, q0);
  uint32_t inv0Mod1 = modInverseU32(q0 % q1, q1);
  assert(inv1Mod0 != 0 && inv0Mod1 != 0 && "rsv primes must be coprime");

  uint32_t log2Prod = 63 - static_cast<uint32_t>(__builtin_clzll(baseProd));
  uint32_t barrettK = log2Prod + 63;
  __uint128_t ratio128 = (static_cast<__uint128_t>(1) << barrettK) / baseProd;

  RsvParams out;
  out.factors[0] = static_cast<uint64_t>(q1) * static_cast<uint64_t>(inv1Mod0);
  out.factors[1] = static_cast<uint64_t>(q0) * static_cast<uint64_t>(inv0Mod1);
  out.rnsBaseProd = baseProd;
  out.barrettK = barrettK;
  out.barrettRatio = static_cast<uint64_t>(ratio128);
  return out;
}

uint64_t barrettReduceU128U64(uint64_t xLo, uint64_t xHi, uint64_t modulus,
                              uint64_t barrettRatio, uint32_t barrettK) {
  assert(barrettK >= 64 && barrettK < 128 && "barrettK must be in [64, 127]");
  __uint128_t lo =
      static_cast<__uint128_t>(xLo) * static_cast<__uint128_t>(barrettRatio);
  __uint128_t hi =
      static_cast<__uint128_t>(xHi) * static_cast<__uint128_t>(barrettRatio);
  uint64_t loHi = static_cast<uint64_t>(lo >> 64);
  uint64_t hiLo = static_cast<uint64_t>(hi);
  uint64_t hiHi = static_cast<uint64_t>(hi >> 64);

  uint64_t mid = loHi + hiLo;
  if (mid < loHi) {
    hiHi += 1;
  }

  uint32_t shiftLo = barrettK - 64;
  uint32_t shiftHi = 128 - barrettK;
  uint64_t quot = (shiftLo == 0 ? mid : (mid >> shiftLo)) +
                  (shiftHi >= 64 ? 0ULL : (hiHi << shiftHi));

  uint64_t r = xLo - quot * modulus;
  if (r >= modulus) {
    r -= modulus;
  }
  return r;
}

uint64_t rsvReconstruct2(uint32_t s0, uint32_t s1, const RsvParams& params) {
  uint64_t acc = 0;
  const uint32_t inputs[2] = {s0, s1};
  for (int i = 0; i < 2; ++i) {
    __uint128_t wide = static_cast<__uint128_t>(inputs[i]) *
                       static_cast<__uint128_t>(params.factors[i]);
    uint64_t r = barrettReduceU128U64(
        static_cast<uint64_t>(wide), static_cast<uint64_t>(wide >> 64),
        params.rnsBaseProd, params.barrettRatio, params.barrettK);
    acc += r;
    if (acc >= params.rnsBaseProd) {
      acc -= params.rnsBaseProd;
    }
  }
  return acc;
}

}  // namespace mlir::heir::cerium_gpu
