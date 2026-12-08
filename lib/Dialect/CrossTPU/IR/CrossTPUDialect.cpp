#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"

// IWYU pragma: begin_keep
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.cpp.inc"

// Generated definitions
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.cpp.inc"

namespace mlir {
namespace heir {
namespace cross_tpu {

void CrossTPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.cpp.inc"
      >();
}

}  // namespace cross_tpu
}  // namespace heir
}  // namespace mlir
