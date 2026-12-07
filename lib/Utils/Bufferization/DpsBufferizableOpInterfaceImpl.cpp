#include "lib/Utils/Bufferization/DpsBufferizableOpInterfaceImpl.h"

#include "llvm/include/llvm/ADT/DenseSet.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"    // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/include/mlir/IR/TypeRange.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {

LogicalResult bufferizeDpsOp(Operation* op, RewriterBase& rewriter,
                             const bufferization::BufferizationOptions& options,
                             bufferization::BufferizationState& state,
                             bool reconcileLayouts) {
  // `buffers` holds every operand, with each tensor replaced by its buffer.
  SmallVector<Value> buffers;
  SmallVector<unsigned> bufferizedOperands;
  buffers.reserve(op->getNumOperands());
  for (OpOperand& operand : op->getOpOperands()) {
    Value v = operand.get();
    if (!isa<TensorType>(v.getType())) {
      buffers.push_back(v);
      continue;
    }
    FailureOr<Value> buffer =
        bufferization::getBuffer(rewriter, v, options, state);
    if (failed(buffer)) return failure();
    buffers.push_back(*buffer);
    bufferizedOperands.push_back(operand.getOperandNumber());
  }

  rewriter.setInsertionPoint(op);

  SmallVector<Value> newOperands(buffers);
  if (reconcileLayouts) {
    // Operands that shared the same pre-bufferization TensorType can disagree
    // on memref layout (e.g. a fresh identity allocation alongside a strided
    // subview or function argument). Any layout can be cast to the fully
    // dynamic layout without copying, preserving AllTypesMatch invariants.
    llvm::SmallDenseSet<Type> visitedTypes;
    for (unsigned gIdx : bufferizedOperands) {
      Type origTy = op->getOperand(gIdx).getType();
      if (!visitedTypes.insert(origTy).second) continue;

      SmallVector<unsigned> groupIndices;
      for (unsigned idx : bufferizedOperands) {
        if (op->getOperand(idx).getType() == origTy) {
          groupIndices.push_back(idx);
        }
      }
      auto groupHasSameType = [&]() {
        return llvm::all_of(groupIndices, [&](unsigned i) {
          return newOperands[i].getType() ==
                 newOperands[groupIndices.front()].getType();
        });
      };
      if (!groupHasSameType()) {
        for (unsigned i : groupIndices) {
          auto bufferType = cast<BaseMemRefType>(buffers[i].getType());
          BaseMemRefType dynamicType =
              bufferization::getMemRefTypeWithFullyDynamicLayout(
                  cast<TensorType>(origTy), bufferType.getMemorySpace());
          if (bufferType == dynamicType) continue;
          FailureOr<Value> dynamicBuffer =
              options.castFn(rewriter, op->getLoc(), dynamicType, buffers[i]);
          if (failed(dynamicBuffer)) return failure();
          newOperands[i] = *dynamicBuffer;
        }
        if (!groupHasSameType()) {
          return op->emitError()
                 << "cannot bufferize: operand buffers are in different memory "
                    "spaces";
        }
      }
    }
  }

  Operation* newOp = Operation::create(
      op->getLoc(), op->getName(), /*resultTypes=*/TypeRange{}, newOperands,
      op->getDiscardableAttrDictionary(), op->getPropertiesStorage(),
      op->getSuccessors(), op->getNumRegions());
  for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i) {
    newOp->getRegion(i).getBlocks().splice(newOp->getRegion(i).begin(),
                                           op->getRegion(i).getBlocks());
  }
  rewriter.insert(newOp);

  // Replace each result with the original (uncast) buffer of its tied init,
  // since that is the buffer type the rest of bufferization expects.
  auto dstOp = cast<DestinationStyleOpInterface>(op);
  SmallVector<Value> replacements;
  for (OpResult res : op->getResults()) {
    replacements.push_back(
        buffers[dstOp.getTiedOpOperand(res)->getOperandNumber()]);
  }
  bufferization::replaceOpWithBufferizedValues(rewriter, op, replacements);
  return success();
}

}  // namespace heir
}  // namespace mlir
