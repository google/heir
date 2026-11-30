#include "lib/Dialect/CeriumGPU/Utils/KeySwitchDigits.h"

#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

std::optional<std::pair<uint16_t, uint16_t>> getKeySwitchDnumBroadcast28Bit(
    uint16_t level, uint32_t modPartitions, uint32_t currentPartitionSize) {
  if (level < 1 || level > 63 || modPartitions != 1 ||
      currentPartitionSize != 1) {
    return std::nullopt;
  }
  uint16_t dnumLoc = 1;
  if (level <= 13) {
    dnumLoc = 1;
  } else if (level <= 22) {
    dnumLoc = 2;
  } else if (level <= 30) {
    dnumLoc = 1;
  } else if (level <= 42) {
    dnumLoc = 2;
  } else if (level <= 48) {
    dnumLoc = 3;
  } else if (level <= 51) {
    dnumLoc = 4;
  } else if (level <= 53) {
    dnumLoc = 5;
  } else if (level <= 54) {
    dnumLoc = 6;
  } else if (level <= 56) {
    dnumLoc = 7;
  } else if (level <= 57) {
    dnumLoc = 9;
  } else if (level <= 58) {
    dnumLoc = 10;
  } else if (level <= 59) {
    dnumLoc = 12;
  } else if (level <= 60) {
    dnumLoc = 19;
  } else if (level <= 61) {
    dnumLoc = 30;
  } else if (level <= 62) {
    dnumLoc = 61;
  } else {
    dnumLoc = 63;
  }
  return std::make_pair(uint16_t{1}, dnumLoc);
}

std::optional<std::pair<uint16_t, uint16_t>> getKeySwitchDnumAggregation28Bit(
    uint16_t level, uint32_t modPartitions, uint32_t currentPartitionSize) {
  if (level < 1 || level > 63 || modPartitions != 1 ||
      currentPartitionSize != 1) {
    return std::nullopt;
  }
  uint16_t dnumLoc = 1;
  if (level <= 32) {
    dnumLoc = 1;
  } else if (level <= 42) {
    dnumLoc = 2;
  } else if (level <= 48) {
    dnumLoc = 3;
  } else if (level <= 51) {
    dnumLoc = 4;
  } else if (level <= 53) {
    dnumLoc = 5;
  } else if (level <= 54) {
    dnumLoc = 6;
  } else if (level <= 56) {
    dnumLoc = 7;
  } else if (level <= 57) {
    dnumLoc = 9;
  } else if (level <= 58) {
    dnumLoc = 10;
  } else if (level <= 59) {
    dnumLoc = 12;
  } else if (level <= 60) {
    dnumLoc = 19;
  } else if (level <= 61) {
    dnumLoc = 30;
  } else if (level <= 62) {
    dnumLoc = 61;
  } else {
    dnumLoc = 63;
  }
  return std::make_pair(uint16_t{1}, dnumLoc);
}

std::optional<KeySwitchDigitPlan> computeKeySwitchPlan(
    uint32_t level, uint32_t auxStart, uint32_t totalPrimes,
    llvm::StringRef digitPolicy, bool singleLimbDigits, bool aggregation) {
  if (level == 0 || auxStart < level || totalPrimes < auxStart) {
    return std::nullopt;
  }

  KeySwitchDigitPlan plan;
  if (singleLimbDigits) {
    plan.dnumGlo = 1;
    plan.dnumLoc = level;
    plan.extensionSize = 1;
  } else {
    if (digitPolicy != "cerium_28b_1gpu" || level > 63) {
      return std::nullopt;
    }
    auto dnum =
        aggregation
            ? getKeySwitchDnumAggregation28Bit(static_cast<uint16_t>(level))
            : getKeySwitchDnumBroadcast28Bit(static_cast<uint16_t>(level));
    if (!dnum.has_value()) {
      return std::nullopt;
    }
    plan.dnumGlo = dnum->first;
    plan.dnumLoc = dnum->second;
    plan.extensionSize = (level + plan.dnumLoc - 1) / plan.dnumLoc;
  }

  uint32_t availableAux = totalPrimes - level;
  if (availableAux < plan.extensionSize) {
    return std::nullopt;
  }

  plan.digits.resize(plan.dnumLoc);
  if (aggregation && !singleLimbDigits) {
    uint32_t splitSize = level / plan.dnumLoc;
    uint32_t rem = level % plan.dnumLoc;
    uint32_t cursor = 0;
    for (uint32_t d = 0; d < plan.dnumLoc; ++d) {
      uint32_t bound = (d < rem) ? (splitSize + 1) : splitSize;
      for (uint32_t i = 0; i < bound; ++i) {
        plan.digits[d].push_back(static_cast<int32_t>(cursor++));
      }
    }
  } else {
    for (uint32_t limb = 0; limb < level; ++limb) {
      uint32_t digitIdx = singleLimbDigits ? limb : (limb % plan.dnumLoc);
      plan.digits[digitIdx].push_back(static_cast<int32_t>(limb));
    }
  }

  plan.auxLimbIndices.reserve(plan.extensionSize);
  uint32_t auxBegin = totalPrimes - plan.extensionSize;
  for (uint32_t idx = auxBegin; idx < totalPrimes; ++idx) {
    plan.auxLimbIndices.push_back(static_cast<int32_t>(idx));
  }
  return plan;
}

}  // namespace mlir::heir::cerium_gpu
