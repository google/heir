#ifndef LIB_DIALECT_CERIUMGPU_TRANSFORMS_CERIUMGPUBUFFERIZE_H_
#define LIB_DIALECT_CERIUMGPU_TRANSFORMS_CERIUMGPUBUFFERIZE_H_

#include "llvm/include/llvm/Support/CommandLine.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"     // from @llvm-project
#include "mlir/include/mlir/Pass/PassOptions.h"     // from @llvm-project

namespace mlir::heir::cerium_gpu {

struct CeriumGPUBufferizeOptions
    : public PassPipelineOptions<CeriumGPUBufferizeOptions> {
  PassOptions::Option<bool> externalWorkspaceArena{
      *this, "external-workspace-arena",
      llvm::cl::desc("Pack temporary buffers into a caller-supplied arg0 "
                     "workspace slice across call boundaries"),
      llvm::cl::init(true)};
};

/// Bufferizes a `cerium_gpu` module using upstream MLIR One-Shot Bufferize,
/// promotes returned buffers to out-params, inserts/optimizes deallocations,
/// and packs temporary buffers into either a cross-function caller-supplied
/// workspace arena (`external-workspace-arena=true`, default) or per-function
/// `StaticMemoryPlannerAnalysisPass(algorithm=best-fit, arena-mode=allocate)`.
void buildCeriumGPUBufferizationPipeline(
    OpPassManager& pm, const CeriumGPUBufferizeOptions& options);

void buildCeriumGPUBufferizationPipeline(OpPassManager& pm);

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_TRANSFORMS_CERIUMGPUBUFFERIZE_H_
