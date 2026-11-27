#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUOPS_H_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUOPS_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUTraits.h"
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/Bytecode/BytecodeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"        // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"    // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"      // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"          // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project

#define GET_OP_CLASSES
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h.inc"

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUOPS_H_
