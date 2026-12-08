#include "lib/Utils/Bufferization/DpsOpUtils.h"

#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {

#include "lib/Utils/Bufferization/DpsOpInterfaces.cpp.inc"

void getDpsMemoryEffects(
    Operation* op, bool readsDpsInit,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects) {
  auto dpsOp = cast<DestinationStyleOpInterface>(op);
  for (OpOperand& operand : op->getOpOperands()) {
    if (!isa<BaseMemRefType>(operand.get().getType())) continue;
    bool isInit = dpsOp.isDpsInit(&operand);
    if (!isInit || readsDpsInit) {
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
    }
    if (isInit) {
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
    }
  }
}

void getDpsMemoryEffects(
    DpsBufferizationOpInterface op,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects) {
  getDpsMemoryEffects(op.getOperation(), op.readsDpsInit(), effects);
}

LogicalResult verifyNoMixedTensorMemRef(Operation* op) {
  bool hasTensor = false;
  bool hasMemRef = false;
  for (Type t : op->getOperandTypes()) {
    if (isa<TensorType>(t)) hasTensor = true;
    if (isa<BaseMemRefType>(t)) hasMemRef = true;
  }
  if (hasTensor && hasMemRef) {
    return op->emitOpError("cannot mix tensor and memref operands");
  }
  return success();
}

}  // namespace heir
}  // namespace mlir
