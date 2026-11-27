#ifndef LIB_DIALECT_CERIUMGPU_TRANSFORMS_EXPANDBOOTSTRAP_H_
#define LIB_DIALECT_CERIUMGPU_TRANSFORMS_EXPANDBOOTSTRAP_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DECL_EXPANDBOOTSTRAP
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_TRANSFORMS_EXPANDBOOTSTRAP_H_
