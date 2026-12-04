#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"

// IWYU pragma: begin_keep
#include <cstdint>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUEnums.h"
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

// Generated enum definitions; they need the complete AsmParser/AsmPrinter
// types from DialectImplementation.h above.
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUEnums.cpp.inc"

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
}

}  // namespace cerium_gpu
}  // namespace heir
}  // namespace mlir
