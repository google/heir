#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUTRAITS_H_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUTRAITS_H_

#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Appends the memory effects of the destination-style op `op` to `effects`.
/// Only memref operands carry memory effects: each input is read and each init
/// is written (and also read when `readsDpsInit` is true). Tensor operands
/// carry no memory effects.
void getDpsMemoryEffects(
    Operation* op, bool readsDpsInit,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects);

/// Verifies dual tensor/memref DPS invariants:
/// - All shaped operands are consistently either tensors or memrefs.
/// - Result count matches `getNumDpsInits()` in tensor mode and is 0 in memref
///   mode.
/// - If an enclosing `ModuleOp` carries `cerium_gpu.params`, validates rank-2
///   polynomial degree `dim 1 == 2^log_n` and static limb count `dim 0 <=
///   primes.size()`.
LogicalResult verifyDpsOp(Operation* op);

template <typename ConcreteType>
class DualDpsOp : public OpTrait::TraitBase<ConcreteType, DualDpsOp> {
 public:
  static LogicalResult verifyTrait(Operation* op) { return verifyDpsOp(op); }
};

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPUTRAITS_H_
