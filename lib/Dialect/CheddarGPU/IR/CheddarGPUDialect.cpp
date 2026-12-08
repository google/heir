#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.h"

// IWYU pragma: begin_keep
#include <cstdint>
#include <initializer_list>

#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUEnums.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUOps.h"
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

// Generated enum definitions; they need the complete AsmParser/AsmPrinter
// types from DialectImplementation.h above.
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.cpp.inc"

// Generated headers
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.cpp.inc"

namespace mlir {
namespace heir {
namespace cheddar_gpu {

void CheddarGPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.cpp.inc"
      >();
}

}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir
