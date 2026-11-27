#ifndef LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_CERIUMGPUTOGPU_H_
#define LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_CERIUMGPUTOGPU_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DECL
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/CeriumGPUToGPU.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/CeriumGPUToGPU.h.inc"

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_CERIUMGPUTOGPU_H_
