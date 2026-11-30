#ifndef LIB_DIALECT_CERIUMGPU_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H_
#define LIB_DIALECT_CERIUMGPU_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H_

#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

void registerBufferizableOpInterfaceExternalModels(DialectRegistry& registry);

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_TRANSFORMS_BUFFERIZABLEOPINTERFACEIMPL_H_
