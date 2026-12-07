#include "lib/Dialect/Cheddar/Transforms/BufferizableOpInterfaceImpl.h"

#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/Cheddar/IR/CheddarOps.h"
#include "lib/Utils/Bufferization/DpsBufferizableOpInterfaceImpl.h"
#include "lib/Utils/Bufferization/DpsOpUtils.h"
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"            // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

using namespace mlir;
using namespace mlir::heir;
using namespace mlir::heir::cheddar;

namespace {

// Bufferization model shared by all cheddar DPS ops. Cheddar's rank-0 payload
// ops accept strided subviews directly without layout reconciliation (the
// default `shouldReconcileBufferLayouts() == false`), and read-write
// destinations (user interfaces, accumulators) are move-only and must bufferize
// in place.
template <typename OpTy>
struct CheddarDpsModel
    : public DpsBufferizableOpInterfaceExternalModel<CheddarDpsModel<OpTy>,
                                                     OpTy> {
  LogicalResult verifyAnalysis(
      Operation* op, const bufferization::AnalysisState& state) const {
    if (!cast<DpsBufferizationOpInterface>(op).readsDpsInit()) return success();
    auto dstOp = cast<DestinationStyleOpInterface>(op);
    for (OpOperand& init : op->getOpOperands()) {
      if (!dstOp.isDpsInit(&init)) continue;
      if (isa<TensorType>(init.get().getType()) && !state.isInPlace(init))
        return op->emitOpError(
            "move-only read-write destination must bufferize in-place");
    }
    return success();
  }
};

}  // namespace

void mlir::heir::cheddar::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry& registry) {
  registry.addExtension(+[](MLIRContext* ctx, CheddarDialect* dialect) {
    attachAllDpsBufferizableOpModels<CheddarDpsModel,
#define GET_OP_LIST
#include "lib/Dialect/Cheddar/IR/CheddarOps.cpp.inc"
                                     >(ctx);
  });
}
