#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_KEYSWITCHDIGITS_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_KEYSWITCHDIGITS_H_

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Digit decomposition and auxiliary prime plan for Cerium key switching.
struct KeySwitchDigitPlan {
  uint32_t dnumGlo = 1;
  uint32_t dnumLoc = 1;
  uint32_t extensionSize = 0;
  /// Per-digit main limb indices in `[0, level)`.
  std::vector<std::vector<int32_t>> digits;
  /// Auxiliary limb indices in `[auxStart, totalPrimes)`.
  std::vector<int32_t> auxLimbIndices;
};

/// Returns `(dnum_glo, dnum_loc)` for Cerium's 28-bit Broadcast keyswitch
/// policy, or `std::nullopt` if `(level, modPartitions, currentPartitionSize)`
/// is unsupported.
std::optional<std::pair<uint16_t, uint16_t>> getKeySwitchDnumBroadcast28Bit(
    uint16_t level, uint32_t modPartitions = 1,
    uint32_t currentPartitionSize = 1);

/// Returns `(dnum_glo, dnum_loc)` for Cerium's 28-bit Aggregation keyswitch
/// policy, or `std::nullopt` if `(level, modPartitions, currentPartitionSize)`
/// is unsupported.
std::optional<std::pair<uint16_t, uint16_t>> getKeySwitchDnumAggregation28Bit(
    uint16_t level, uint32_t modPartitions = 1,
    uint32_t currentPartitionSize = 1);

/// Computes Cerium's keyswitch digit decomposition plan for `level` active main
/// limbs and `totalPrimes` total primes with auxiliary primes starting at
/// `auxStart`.
///
/// When `singleLimbDigits` is true (`keyswitch2`), each main limb forms its own
/// 1-limb digit (`dnumLoc = level`, `extensionSize = 1`).
/// When `aggregation` is true (BSGS giant-step keys `K:1`), uses Cerium's
/// Aggregation dnum schedule and contiguous digit partitioning.
/// Otherwise uses Broadcast `digitPolicy` (`"cerium_28b_1gpu"`).
///
/// Auxiliary limb indices are allocated from the trailing `extensionSize`
/// primes `[totalPrimes - extensionSize, totalPrimes)`, borrowing dropped
/// main primes in `[level, auxStart)` when `level < auxStart`.
std::optional<KeySwitchDigitPlan> computeKeySwitchPlan(
    uint32_t level, uint32_t auxStart, uint32_t totalPrimes,
    llvm::StringRef digitPolicy = "cerium_28b_1gpu",
    bool singleLimbDigits = false, bool aggregation = false);

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_UTILS_KEYSWITCHDIGITS_H_
