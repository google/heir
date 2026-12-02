#include "lib/Dialect/RNSTensor/IR/RNSTensorDialect.h"

// IWYU pragma: begin_keep
#include "lib/Dialect/RNSTensor/IR/RNSTensorAttributes.h"
#include "lib/Dialect/RNSTensor/IR/RNSTensorOps.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/RNSTensor/IR/RNSTensorAttributes.cpp.inc"

// Generated definitions
#include "lib/Dialect/RNSTensor/IR/RNSTensorDialect.cpp.inc"

namespace mlir {
namespace heir {
namespace rns_tensor {

void RNSTensorDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "lib/Dialect/RNSTensor/IR/RNSTensorAttributes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/RNSTensor/IR/RNSTensorOps.cpp.inc"
      >();
}

}  // namespace rns_tensor
}  // namespace heir
}  // namespace mlir
