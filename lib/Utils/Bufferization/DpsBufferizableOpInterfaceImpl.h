#ifndef LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_
#define LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_

#include "lib/Utils/Bufferization/DpsOpUtils.h"
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {

/// Rebuilds a dual tensor/memref destination-style op `op` in buffer form with
/// zero results, preserving discardable attributes, properties, successors, and
/// regions, and replaces each tensor result with the buffer of its tied DPS
/// init.
///
/// When `reconcileLayouts` is true, bufferized operands that shared the same
/// pre-bufferization `TensorType` but disagree on memref layout are cast to a
/// common fully-dynamic layout via `options.castFn` (emitting an error if
/// their memory spaces differ).
LogicalResult bufferizeDpsOp(Operation* op, RewriterBase& rewriter,
                             const bufferization::BufferizationOptions& options,
                             bufferization::BufferizationState& state,
                             bool reconcileLayouts = false);

/// Reusable CRTP external model for dual tensor/memref DPS operations
/// implementing `DpsBufferizationOpInterface`.
///
/// Per-op behavior is configured via `DpsBufferizationOpInterface`:
/// - `readsDpsInit()`: whether init operands are read in addition to being
///   written (defaults conservatively to `true`).
/// - `isElementwiseInPlace()`: whether an input may alias an init in place
///   without a read-after-write conflict (defaults conservatively to `false`).
/// - `shouldReconcileBufferLayouts()`: whether same-TensorType operands with
///   differing memref layouts are cast to a common fully-dynamic layout
///   (defaults to `false`).
template <typename ConcreteModel, typename OpTy>
struct DpsBufferizableOpInterfaceExternalModel
    : public bufferization::DstBufferizableOpInterfaceExternalModel<
          ConcreteModel, OpTy> {
  bool bufferizesToMemoryRead(Operation* op, OpOperand& opOperand,
                              const bufferization::AnalysisState& state) const {
    auto dpsOp = cast<DpsBufferizationOpInterface>(op);
    return !cast<DestinationStyleOpInterface>(op).isDpsInit(&opOperand) ||
           dpsOp.readsDpsInit();
  }

  bool bufferizesToElementwiseAccess(Operation* op,
                                     const bufferization::AnalysisState& state,
                                     ArrayRef<OpOperand*> opOperands) const {
    return cast<DpsBufferizationOpInterface>(op).isElementwiseInPlace();
  }

  LogicalResult bufferize(Operation* op, RewriterBase& rewriter,
                          const bufferization::BufferizationOptions& options,
                          bufferization::BufferizationState& state) const {
    return bufferizeDpsOp(
        op, rewriter, options, state,
        cast<DpsBufferizationOpInterface>(op).shouldReconcileBufferLayouts());
  }
};

/// Default concrete specialization of
/// `DpsBufferizableOpInterfaceExternalModel`.
template <typename OpTy>
struct DefaultDpsBufferizableOpModel
    : public DpsBufferizableOpInterfaceExternalModel<
          DefaultDpsBufferizableOpModel<OpTy>, OpTy> {};

/// Attaches `ModelT<OpTy>` to `OpTy` iff `OpTy` implements
/// `DpsBufferizationOpInterface`.
template <template <typename> class ModelT, typename OpTy>
void attachDpsBufferizableOpModelIfDps(MLIRContext* ctx) {
  if constexpr (OpTy::template hasTrait<DpsBufferizationOpInterface::Trait>()) {
    OpTy::template attachInterface<ModelT<OpTy>>(*ctx);
  }
}

/// Attaches `ModelT<OpTy>` to every op in `OpTys...` that implements
/// `DpsBufferizationOpInterface`. Intended for use with `#define GET_OP_LIST`.
template <template <typename> class ModelT, typename... OpTys>
void attachAllDpsBufferizableOpModels(MLIRContext* ctx) {
  (attachDpsBufferizableOpModelIfDps<ModelT, OpTys>(ctx), ...);
}

/// Convenience overload using `DefaultDpsBufferizableOpModel`.
template <typename... OpTys>
void attachAllDefaultDpsBufferizableOpModels(MLIRContext* ctx) {
  (attachDpsBufferizableOpModelIfDps<DefaultDpsBufferizableOpModel, OpTys>(ctx),
   ...);
}

}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_
