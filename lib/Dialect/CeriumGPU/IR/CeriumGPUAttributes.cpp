#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"

#include <cstddef>
#include <cstdint>

#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace cerium_gpu {

::mlir::LogicalResult ParamsAttr::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
    uint32_t log_n, ::mlir::DenseI64ArrayAttr primes, uint32_t aux_start,
    ::mlir::StringAttr digit_policy) {
  if (log_n < 1 || log_n >= 31) {
    return emitError() << "log_n must be in [1, 30], but got " << log_n;
  }
  size_t numPrimes = primes ? primes.size() : 0;
  if (numPrimes < 1 || numPrimes > 64) {
    return emitError() << "primes must contain between 1 and 64 entries, "
                       << "but got " << numPrimes;
  }

  constexpr int64_t kMaxPrimeExclusive = int64_t{1} << 28;
  for (int64_t prime : primes.asArrayRef()) {
    if (prime <= 1 || prime >= kMaxPrimeExclusive) {
      return emitError() << "prime " << prime << " must be in (1, 2^28)";
    }
  }

  if (aux_start > numPrimes) {
    return emitError() << "aux_start (" << aux_start
                       << ") must be <= primes.size() (" << numPrimes << ")";
  }

  if (!digit_policy || digit_policy.getValue().empty()) {
    return emitError() << "digit_policy must be non-empty";
  }

  return ::mlir::success();
}

uint32_t ParamsAttr::getPrimeAt(size_t limbIdx) const {
  if (limbIdx >= getPrimes().size()) return 0;
  return static_cast<uint32_t>(getPrimes()[limbIdx]);
}

::mlir::LogicalResult BootstrapParamsAttr::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
    ::mlir::StringAttr preset, uint32_t in_limbs, uint32_t out_limbs,
    uint32_t eval_limbs, uint32_t num_c2s_stages, uint32_t num_s2c_stages) {
  if (!preset || preset.getValue().empty()) {
    return emitError() << "bootstrap_params preset must be non-empty";
  }
  if (in_limbs == 0 || out_limbs == 0 || eval_limbs < out_limbs) {
    return emitError()
           << "bootstrap_params requires positive in_limbs/out_limbs "
              "and eval_limbs >= out_limbs";
  }
  if (num_c2s_stages == 0 || num_s2c_stages == 0) {
    return emitError() << "bootstrap_params requires positive stage counts";
  }
  return ::mlir::success();
}

}  // namespace cerium_gpu
}  // namespace heir
}  // namespace mlir
