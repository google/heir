#ifndef LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_BCONVKERNELS_H_
#define LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_BCONVKERNELS_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "mlir/include/mlir/IR/PatternMatch.h"        // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Lowers `cerium_gpu.bconv` into a memoized `gpu.launch_func` invoking
/// `_kernel_bco` with dynamic shared memory and Barrett reduction checkpoints
/// matching Cerium's `fhe_bconv.cuh`.
LogicalResult lowerBConvOp(BConvOp op, PatternRewriter& rewriter,
                           bool useCacheHints, bool useBehzBConv = true);

/// Lowers `cerium_gpu.batched_bconv` into a single `gridDim.y = G`
/// `gpu.launch_func` with zero-memcpy kernel pointer arguments and compile-time
/// deduplicated BConv tables.
LogicalResult lowerBatchedBConvOp(BatchedBConvOp op, PatternRewriter& rewriter,
                                  bool useCacheHints, bool useBehzBConv = true);

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_BCONVKERNELS_H_
