#ifndef LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_H_
#define LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_H_

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/Transforms/CeriumGPUBufferize.h"
#include "lib/Dialect/CeriumGPU/Transforms/ExpandBootstrap.h"
#include "lib/Dialect/CeriumGPU/Transforms/ExpandKeySwitch.h"
#include "lib/Dialect/CeriumGPU/Transforms/ExpandModSwitch.h"
#include "lib/Dialect/CeriumGPU/Transforms/FuseHighLevel.h"
#include "lib/Dialect/CeriumGPU/Transforms/HorizontalFuse.h"
#include "lib/Dialect/CeriumGPU/Transforms/LazyBarrett.h"
#include "lib/Dialect/CeriumGPU/Transforms/VerticalFuse.h"
#include "lib/Dialect/CeriumGPU/Transforms/WorkspaceArena.h"

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_H_
