#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"

#include <cstdint>

#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"   // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

namespace mlir {
namespace heir {
namespace cross_tpu {

::mlir::LogicalResult EncodingAttr::verifyEncoding(
    ::mlir::ArrayRef<int64_t> shape, ::mlir::Type elementType,
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError) const {
  if (shape.size() != 4) {
    return emitError() << "cross_tpu.encoding requires rank-4 tensor, got rank "
                       << shape.size();
  }
  for (int64_t dim : shape) {
    if (::mlir::ShapedType::isDynamic(dim) || dim <= 0) {
      return emitError()
             << "cross_tpu.encoding requires statically shaped positive "
                "dimensions";
    }
  }
  if (!elementType.isUnsignedInteger(32)) {
    return emitError() << "cross_tpu.encoding requires ui32 element type, got "
                       << elementType;
  }
  return ::mlir::success();
}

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
  if (!ptower || ptower.empty()) {
    return emitError() << "ptower must not be empty";
  }
  for (int64_t p : ptower.asArrayRef()) {
    if (p <= 1 || p >= kMaxModulus) {
      return emitError() << "ptower modulus " << p << " must be in (1, 2^32)";
    }
  }
  return ::mlir::success();
}

}  // namespace cross_tpu
}  // namespace heir
}  // namespace mlir
