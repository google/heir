#ifndef LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_RSVMODKERNELS_H_
#define LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_RSVMODKERNELS_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "mlir/include/mlir/IR/PatternMatch.h"        // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Lowers `cerium_gpu.rsv` into a memoized `gpu.launch_func` implementing
/// Cerium's 2-limb 128-bit Barrett CRT resolve (`rsv_write_2`).
LogicalResult lowerRsvOp(RsvOp op, PatternRewriter& rewriter,
                         bool useCacheHints);

/// Lowers `cerium_gpu.mod_reduce` into a memoized `gpu.launch_func`
/// reducing `1 x N x i64` to `M x N x i32` via 58-bit Barrett reduction
/// (`Mod` / `mod_read_2`).
LogicalResult lowerModReduceOp(ModReduceOp op, PatternRewriter& rewriter,
                               bool useCacheHints);

/// Lowers `cerium_gpu.batched_rsv` into a single `gridDim.y = G`
/// `gpu.launch_func` with zero-memcpy kernel pointer arguments.
LogicalResult lowerBatchedRsvOp(BatchedRsvOp op, PatternRewriter& rewriter,
                                bool useCacheHints);

/// Lowers `cerium_gpu.batched_mod_reduce` into a single `gridDim.y = sum(M_g)`
/// `gpu.launch_func` with zero-memcpy kernel pointer arguments.
LogicalResult lowerBatchedModReduceOp(BatchedModReduceOp op,
                                      PatternRewriter& rewriter,
                                      bool useCacheHints);

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_RSVMODKERNELS_H_
