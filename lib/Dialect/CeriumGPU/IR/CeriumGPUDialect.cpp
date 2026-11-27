#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.cpp.inc"

// Generated headers
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.cpp.inc"

namespace mlir {
namespace heir {
namespace cerium_gpu {

void CeriumGPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.cpp.inc"
      >();
}

}  // namespace cerium_gpu
}  // namespace heir
}  // namespace mlir
