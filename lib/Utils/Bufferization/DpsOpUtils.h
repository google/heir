#ifndef LIB_UTILS_BUFFERIZATION_DPSOPUTILS_H_
#define LIB_UTILS_BUFFERIZATION_DPSOPUTILS_H_

#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

// IWYU pragma: begin_keep
#include "lib/Utils/Bufferization/DpsOpInterfaces.h.inc"
// IWYU pragma: end_keep

namespace mlir {
namespace heir {

/// Appends the memory effects of the destination-style op `op` to `effects`.
/// Only memref operands carry memory effects: each input is read and each init
/// is written (and also read when `readsDpsInit` is true). Tensor operands
/// carry no memory effects, keeping the pre-bufferization tensor form pure.
void getDpsMemoryEffects(
    Operation* op, bool readsDpsInit,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects);

/// Overload querying `readsDpsInit()` from `DpsBufferizationOpInterface`.
void getDpsMemoryEffects(
    DpsBufferizationOpInterface op,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects);

/// Verifies that `op` does not mix TensorType and BaseMemRefType operands.
LogicalResult verifyNoMixedTensorMemRef(Operation* op);

/// OpTrait enforcing that an operation does not mix tensor and memref operands.
template <typename ConcreteType>
class NoMixedTensorMemRef
    : public OpTrait::TraitBase<ConcreteType, NoMixedTensorMemRef> {
 public:
  static LogicalResult verifyTrait(Operation* op) {
    return verifyNoMixedTensorMemRef(op);
  }
};

}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_BUFFERIZATION_DPSOPUTILS_H_
