#ifndef LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_H_
#define LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/RNSTensor/IR/RNSTensorDialect.h"
#include "mlir/include/mlir/Bytecode/BytecodeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"            // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"       // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_OP_CLASSES
#include "lib/Dialect/RNSTensor/IR/RNSTensorOps.h.inc"

#endif  // LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_H_
