#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_NTTKERNELS_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_NTTKERNELS_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "mlir/include/mlir/IR/PatternMatch.h"        // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Lowers `cerium_gpu.intt` into 2-stage (`intt0` + `intt1`) GPU kernel
/// launches matching Cerium's `fhe_ntt.cuh` and `function.cu`.
LogicalResult lowerInttOp(InttOp op, PatternRewriter& rewriter,
                          bool useCacheHints);

/// Lowers `cerium_gpu.ntt` into 2-stage (`ntt0` + `ntt1`) GPU kernel
/// launches matching Cerium's `fhe_ntt.cuh` and `function.cu`.
LogicalResult lowerNttOp(NttOp op, PatternRewriter& rewriter,
                         bool useCacheHints);

/// Lowers `cerium_gpu.sud` into 2-stage (`sud0` + `sud1`) GPU kernel
/// launches matching Cerium's `fhe_ntt.cuh` and `function.cu`.
LogicalResult lowerSudOp(SudOp op, PatternRewriter& rewriter,
                         bool useCacheHints);

/// Lowers `cerium_gpu.batched_intt` into 2-stage (`intt0` + `intt1`) batched
/// GPU kernel launches over `gridDim.y = sum(L_g)`.
LogicalResult lowerBatchedInttOp(BatchedInttOp op, PatternRewriter& rewriter,
                                 bool useCacheHints);

/// Lowers `cerium_gpu.batched_ntt` into 2-stage (`ntt0` + `ntt1`) batched
/// GPU kernel launches over `gridDim.y = sum(L_g)`.
LogicalResult lowerBatchedNttOp(BatchedNttOp op, PatternRewriter& rewriter,
                                bool useCacheHints);

/// Lowers `cerium_gpu.batched_sud` into 2-stage (`sud0` + `sud1`) batched
/// GPU kernel launches over `gridDim.y = sum(L_g)`.
LogicalResult lowerBatchedSudOp(BatchedSudOp op, PatternRewriter& rewriter,
                                bool useCacheHints);

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_NTTKERNELS_H_
