#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_CONSTANTTABLES_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_CONSTANTTABLES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "llvm/include/llvm/ADT/ArrayRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Shoup twiddle pair matching CUDA's `uint2 {w, w_shoup}` in Cerium.
struct ShoupTwiddle {
  uint32_t w;
  uint32_t w_shoup;

  bool operator==(const ShoupTwiddle&) const = default;
};

/// Barrett reduction exponent `k = 58` matching `BARRETT_K` in Cerium's
/// `fhe_arith.cuh` and `EvaluatorContext::init_params()`.
inline constexpr uint32_t kBarrettK = 58;

/// Exclusive upper bound on Cerium 28-bit primes (`2^28`).
inline constexpr uint32_t kMax28BitPrimeExclusive = uint32_t{1} << 28;

/// Inclusive lower bound on primes whose 58-bit Barrett reciprocal fits in
/// `uint32_t` (`floor(2^58 / q) <= 2^32 - 1` iff `q > 2^26`).
inline constexpr uint32_t kMinBarrettPrimeInclusive = (uint32_t{1} << 26) + 1;

/// Returns true iff `prime` is in `[2^26 + 1, 2^28 - 1]`, guaranteeing that
/// `computeBarrettMu(prime)` fits in `uint32_t` and 58-bit Barrett reduction is
/// exact for all inputs `x < 2 * prime^2`.
bool isValidBarrett28BitPrime(uint32_t prime);

/// Computes Cerium's 58-bit Barrett reciprocal `floor(2^58 / prime)`.
/// Requires `isValidBarrett28BitPrime(prime)`.
uint32_t computeBarrettMu(uint32_t prime);

/// Computes `static_cast<uint64_t>(prime) * static_cast<uint64_t>(prime)`.
uint64_t computePrimeSquared(uint32_t prime);

/// Host reference implementation of Cerium's `barrett_reduce_u64_u32` from
/// `fhe_arith.cuh` using 58-bit Barrett reduction.
uint32_t barrettReduceU64U32(uint64_t x, uint32_t prime, uint32_t mu);

/// Computes Shoup's precomputed multiplier `floor((w * 2^32) / prime)`.
uint32_t computeShoup(uint32_t w, uint32_t prime);

/// Reverses the lowest `bitWidth` bits of `x`.
size_t reverseBits(size_t x, unsigned bitWidth);

/// Computes `a^{-1} mod prime` (or 0 if `gcd(a, prime) != 1`).
uint32_t modInverseU32(uint32_t a, uint32_t prime);

/// Finds the unique minimal primitive `2 * n`-th root of unity modulo `prime`,
/// matching `seal::util::try_minimal_primitive_root(2 * n, prime)`.
uint32_t findMinimalPrimitive2NthRoot(uint32_t prime, size_t n);

/// Builds Cerium's forward NTT Shoup twiddle table of size `n` (default
/// `n = 65536`) matching `EvaluatorContext::init_ntt_params()` bit-for-bit.
std::vector<ShoupTwiddle> buildForwardNttTable(uint32_t prime,
                                               size_t n = 65536);

/// Builds Cerium's inverse NTT (`inv_root_powers_div_two`) Shoup twiddle table
/// of size `n` matching `EvaluatorContext::init_ntt_params()` bit-for-bit.
std::vector<ShoupTwiddle> buildInverseNttTable(uint32_t prime,
                                               size_t n = 65536);

/// Builds flattened `[primes.size()][n]` forward NTT Shoup twiddle tables.
std::vector<ShoupTwiddle> buildForwardNttTables(llvm::ArrayRef<uint32_t> primes,
                                                size_t n = 65536);

/// Builds flattened `[primes.size()][n]` inverse NTT Shoup twiddle tables.
std::vector<ShoupTwiddle> buildInverseNttTables(llvm::ArrayRef<uint32_t> primes,
                                                size_t n = 65536);

/// Computes Cerium's single-limb `sud` factors for dropping `primes[dropIdx]`:
/// `out[i] = (primes[dropIdx] % primes[i])^{-1} mod primes[i]` for
/// `i != dropIdx`, and `out[dropIdx] = 0`, matching
/// `CeriumFunction::compute_sud_factors`.
std::vector<uint32_t> computeSudFactors(llvm::ArrayRef<uint32_t> primes,
                                        size_t dropIdx);

/// Computes Cerium's multi-limb `sud` factors for dividing by
/// `P = prod(auxPrimes)`: `out[i] = (P % primes[i])^{-1} mod primes[i]` when
/// `gcd(P, primes[i]) == 1`, and `0` otherwise, matching
/// `CeriumFunction::compute_sud_factors(..., divide_bases)`.
std::vector<uint32_t> computeMultiSudFactors(llvm::ArrayRef<uint32_t> auxPrimes,
                                             llvm::ArrayRef<uint32_t> primes);

/// Computes Cerium's RNS base conversion factor matrix
/// `[dstPrimes.size()][srcPrimes.size()]`: `M[j * K + i] = ((Q_i^* mod
/// dstPrimes[j]) * ((Q_i^*)^{-1} mod srcPrimes[i])) mod dstPrimes[j]` where
/// `Q_i^* = prod_{k != i} srcPrimes[k]`, matching
/// `DeviceBaseConverter::set_output_bases` in `evaluator.cpp` bit-for-bit.
std::vector<uint32_t> computeBConvFactors(llvm::ArrayRef<uint32_t> srcPrimes,
                                          llvm::ArrayRef<uint32_t> dstPrimes);

/// Computes per-source-limb BEHZ pre-scaling inverses `[srcPrimes.size()]`:
/// `out[i] = (Q_i^*)^{-1} mod srcPrimes[i]` where `Q_i^* = prod_{k != i}
/// srcPrimes[k]`. Multiplying input limb `x_i` by `out[i] mod srcPrimes[i]`
/// before accumulating with `computeBehzBConvFactors` bounds CRT overflow `k`
/// to `[0, srcPrimes.size() - 1]` instead of `O(srcPrimes[i])`.
std::vector<uint32_t> computeBehzBConvInvFactors(
    llvm::ArrayRef<uint32_t> srcPrimes);

/// Computes BEHZ RNS base conversion factor matrix
/// `[dstPrimes.size()][srcPrimes.size()]`: `M[j * K + i] = Q_i^* mod
/// dstPrimes[j]` where `Q_i^* = prod_{k != i} srcPrimes[k]`.
std::vector<uint32_t> computeBehzBConvFactors(
    llvm::ArrayRef<uint32_t> srcPrimes, llvm::ArrayRef<uint32_t> dstPrimes);

/// Computes Cerium's `pmu` factors `[primes.size()]`:
/// `out[i] = (prod(auxPrimes)) mod primes[i]`, matching
/// `CeriumFunction::compute_pmu_factors` in `function.cpp` bit-for-bit.
std::vector<uint32_t> computePmuFactors(llvm::ArrayRef<uint32_t> auxPrimes,
                                        llvm::ArrayRef<uint32_t> primes);

/// Returns Cerium's canonical 64 28-bit RNS primes from `examples/primes.py`.
llvm::ArrayRef<uint32_t> getCerium28BitPrimes();

/// Computes Cerium's Galois element in `Z_{2N}^*` for `N = 2^logN` and
/// `rotStep`, matching `GaloisTool::get_elt_from_step` bit-for-bit:
/// - `rotStep == 0`: `2*N - 1` (complex conjugation).
/// - `rotStep > 0`: `5^{rotStep} mod 2N` (left-rotate slots).
/// - `rotStep < 0`: `5^{(N/2) - |rotStep|} mod 2N` (right-rotate slots).
/// Requires `1 <= logN < 31` and `|rotStep| < N / 2`.
uint32_t computeGaloisElt(uint32_t logN, int32_t rotStep);

/// Computes Cerium's NTT-domain Galois permutation table `rot_map[0..N-1]`
/// matching `GaloisTool::get_galois_table_inverse` (when `inverse == true`,
/// default for `ROT_WRITE` scatter `out[rot_map[i]] = in[i]`) or
/// `GaloisTool::get_galois_table` (when `inverse == false`, gather
/// `out[i] = in[rot_map[i]]`) bit-for-bit.
std::vector<uint32_t> computeGaloisMap(uint32_t logN, int32_t rotStep,
                                       bool inverse = true);

/// Parameters for Cerium's 2-limb CRT resolve (`rsv_write_2` / `rsv`).
/// Given pairwise-coprime primes `q0, q1` with `Q = q0 * q1 < 2^64` (28-bit
/// primes satisfy `Q < 2^56`):
/// - `factors = {q1 * (q1^{-1} mod q0), q0 * (q0^{-1} mod q1)}`
/// - `rnsBaseProd = q0 * q1`
/// - `barrettK = floor(log2(Q)) + 63` (in `[64, 126]`)
/// - `barrettRatio = floor(2^{barrettK} / Q)` (`< 2^{63}`)
struct RsvParams {
  std::array<uint64_t, 2> factors = {0, 0};
  uint64_t rnsBaseProd = 0;
  uint32_t barrettK = 0;
  uint64_t barrettRatio = 0;

  bool operator==(const RsvParams&) const = default;
};

/// Computes 2-limb CRT `rsv` parameters matching Cerium's
/// `compute_rsv_factors` in `function_execution.cpp` bit-for-bit.
/// `dropLimbIndices` must have length 2 with distinct indices into `primes`.
RsvParams computeRsvParams(llvm::ArrayRef<uint32_t> primes,
                           llvm::ArrayRef<int32_t> dropLimbIndices);

/// Host reference implementation of Cerium's `barrett_reduce_u128_u64` from
/// `fhe_bconv.cuh`.
uint64_t barrettReduceU128U64(uint64_t xLo, uint64_t xHi, uint64_t modulus,
                              uint64_t barrettRatio, uint32_t barrettK);

/// Host reference implementation of Cerium's 2-limb CRT resolve
/// (`rsv_write_2`).
uint64_t rsvReconstruct2(uint32_t s0, uint32_t s1, const RsvParams& params);

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_CONSTANTTABLES_H_
