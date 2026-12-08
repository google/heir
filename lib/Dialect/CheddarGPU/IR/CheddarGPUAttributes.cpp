#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"

#include <cstddef>
#include <cstdint>

namespace mlir {
namespace heir {
namespace cheddar_gpu {

size_t ParamsAttr::getNumLimbs() const {
  return getTer().size() + getMain().size() + getAux().size();
}

uint64_t ParamsAttr::getPrimeAt(size_t limbIdx) const {
  size_t numTerPrimes = getTer().size();
  size_t numMainPrimes = getMain().size();
  size_t numAuxPrimes = getAux().size();

  if (limbIdx < numTerPrimes) {
    // Terminal primes in reversed order: ter[num_ter - 1 - limbIdx]
    return static_cast<uint64_t>(getTer()[numTerPrimes - 1 - limbIdx]);
  }
  limbIdx -= numTerPrimes;
  if (limbIdx < numMainPrimes) {
    return static_cast<uint64_t>(getMain()[limbIdx]);
  }
  limbIdx -= numMainPrimes;
  if (limbIdx < numAuxPrimes) {
    return static_cast<uint64_t>(getAux()[limbIdx]);
  }
  return 0;
}

}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir
