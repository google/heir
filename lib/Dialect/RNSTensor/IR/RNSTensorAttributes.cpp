#include "lib/Dialect/RNSTensor/IR/RNSTensorAttributes.h"

#include <cstdint>

#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace rns_tensor {

::mlir::LogicalResult ParamsAttr::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
    ::mlir::DenseI64ArrayAttr qtower, ::mlir::DenseI64ArrayAttr ptower) {
  constexpr int64_t kMaxModulus = int64_t{1} << 32;
  if (!qtower || qtower.empty()) {
    return emitError() << "qtower must not be empty";
  }
  for (int64_t q : qtower.asArrayRef()) {
    if (q <= 1 || q >= kMaxModulus) {
      return emitError() << "qtower modulus " << q << " must be in (1, 2^32)";
    }
  }
  if (ptower) {
    if (ptower.empty()) {
      return emitError() << "ptower must not be empty when provided";
    }
    for (int64_t p : ptower.asArrayRef()) {
      if (p <= 1 || p >= kMaxModulus) {
        return emitError() << "ptower modulus " << p << " must be in (1, 2^32)";
      }
    }
  }
  return ::mlir::success();
}

}  // namespace rns_tensor
}  // namespace heir
}  // namespace mlir
