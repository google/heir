#include "lib/Dialect/CheddarGPU/Transforms/BufferizableOpInterfaceImpl.h"

#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUOps.h"
#include "lib/Utils/Bufferization/DpsBufferizableOpInterfaceImpl.h"
#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"      // from @llvm-project

namespace mlir::heir::cheddar_gpu {

void registerBufferizableOpInterfaceExternalModels(DialectRegistry& registry) {
  registry.addExtension(+[](MLIRContext* ctx, CheddarGPUDialect* dialect) {
    attachAllDefaultDpsBufferizableOpModels<
#define GET_OP_LIST
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUOps.cpp.inc"
        >(ctx);
  });
}

}  // namespace mlir::heir::cheddar_gpu
