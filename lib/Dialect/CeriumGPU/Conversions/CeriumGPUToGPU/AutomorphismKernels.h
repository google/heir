#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_AUTOMORPHISMKERNELS_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_AUTOMORPHISMKERNELS_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "mlir/include/mlir/IR/PatternMatch.h"        // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Lowers `cerium_gpu.rotate_limbs` into a memoized `gpu.launch_func` invoking
/// Cerium's `ROT_WRITE` Galois scatter kernel (`out[rot_map[i]] = src[i]`)
/// with `ld.global.nc.L1::evict_last.u32` cache hints on `rot_map`.
LogicalResult lowerRotateLimbsOp(RotateLimbsOp op, PatternRewriter& rewriter,
                                 bool ceriumCompatAbi, bool useCacheHints);

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_AUTOMORPHISMKERNELS_H_
