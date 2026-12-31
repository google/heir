#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"

#include <cstddef>
#include <cstdint>

namespace mlir {
namespace heir {
namespace cerium_gpu {

uint32_t ParamsAttr::getPrimeAt(size_t limbIdx) const {
  if (limbIdx >= getPrimes().size()) return 0;
  return static_cast<uint32_t>(getPrimes()[limbIdx]);
}

}  // namespace cerium_gpu
}  // namespace heir
}  // namespace mlir
