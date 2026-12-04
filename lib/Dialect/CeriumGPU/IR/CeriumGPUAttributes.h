#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUATTRIBUTES_H_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUATTRIBUTES_H_

#include <cstddef>
#include <cstdint>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUEnums.h"
#include "mlir/include/mlir/IR/Attributes.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h.inc"

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUATTRIBUTES_H_
