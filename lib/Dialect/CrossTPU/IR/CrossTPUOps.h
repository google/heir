#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_H_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/CrossTPU/IR/CrossTPUAttributes.h"
#include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.h"
#include "mlir/include/mlir/Bytecode/BytecodeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"            // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"       // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_OP_CLASSES
#include "lib/Dialect/CrossTPU/IR/CrossTPUOps.h.inc"

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_H_
