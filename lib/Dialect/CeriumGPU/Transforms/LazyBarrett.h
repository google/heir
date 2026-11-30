#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_LAZYBARRETT_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_LAZYBARRETT_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"               // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DECL_LAZYBARRETT
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_LAZYBARRETT_H_
