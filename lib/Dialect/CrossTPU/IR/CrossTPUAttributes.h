#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_H_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "mlir/include/mlir/IR/Attributes.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/TensorEncoding.h"     // from @llvm-project
// IWYU pragma: end_keep

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h.inc"

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_H_
