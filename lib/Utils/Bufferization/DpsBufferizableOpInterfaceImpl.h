#ifndef LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_
#define LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_

#include <type_traits>
#include <utility>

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
/// zero results, preserving attributes, properties, successors, and regions,
/// and replaces each tensor result with the buffer of its tied DPS init.
///
/// When `reconcileLayouts` is true, bufferized operands that shared the same
/// pre-bufferization `TensorType` but disagree on memref layout are cast to a
/// common fully-dynamic layout via `options.castFn` (emitting an error if
/// their memory spaces differ).
LogicalResult bufferizeDpsOp(Operation* op, RewriterBase& rewriter,
                             const bufferization::BufferizationOptions& options,
                             bufferization::BufferizationState& state,
                             bool reconcileLayouts = true);

namespace detail {

template <typename OpTy, typename = void>
struct HasReadsDpsInit : std::false_type {};

template <typename OpTy>
struct HasReadsDpsInit<
    OpTy, std::void_t<decltype(std::declval<OpTy>().readsDpsInit())>>
    : std::true_type {};

template <typename OpTy, typename = void>
struct HasIsElementwiseInPlace : std::false_type {};

template <typename OpTy>
struct HasIsElementwiseInPlace<
    OpTy, std::void_t<decltype(std::declval<OpTy>().isElementwiseInPlace())>>
    : std::true_type {};

template <typename OpTy, typename = void>
struct HasReconcileBufferLayouts : std::false_type {};

template <typename OpTy>
struct HasReconcileBufferLayouts<
    OpTy, std::void_t<decltype(std::declval<OpTy>().reconcileBufferLayouts())>>
    : std::true_type {};

template <typename OpTy>
bool getReadsDpsInit(OpTy op) {
  if constexpr (HasReadsDpsInit<OpTy>::value) {
    return op.readsDpsInit();
  }
  return false;
}

template <typename OpTy>
bool getIsElementwiseInPlace(OpTy op) {
  if constexpr (HasIsElementwiseInPlace<OpTy>::value) {
    return op.isElementwiseInPlace();
  }
  return true;
}

template <typename OpTy, bool DefaultValue>
bool getReconcileBufferLayouts(OpTy op) {
  if constexpr (HasReconcileBufferLayouts<OpTy>::value) {
    return op.reconcileBufferLayouts();
  }
  return DefaultValue;
}

}  // namespace detail

/// Reusable CRTP external model for dual tensor/memref DPS operations.
///
/// Op behavior can be customized per-op via optional static or member methods
/// on `OpTy`:
/// - `bool readsDpsInit()`: whether init operands are read in addition to
///   being written (defaults to `false`).
/// - `bool isElementwiseInPlace()`: whether an input may alias an init in
///   place without a read-after-write conflict (defaults to `true`).
/// - `bool reconcileBufferLayouts()`: whether same-TensorType operands with
///   differing memref layouts are cast to a common fully-dynamic layout
///   (defaults to `DefaultReconcileLayouts`).
template <typename ConcreteModel, typename OpTy,
          bool DefaultReconcileLayouts = true>
struct DpsBufferizableOpInterfaceExternalModel
    : public bufferization::DstBufferizableOpInterfaceExternalModel<
          ConcreteModel, OpTy> {
  bool bufferizesToMemoryRead(Operation* op, OpOperand& opOperand,
                              const bufferization::AnalysisState& state) const {
    auto dstOp = cast<DestinationStyleOpInterface>(op);
    return !dstOp.isDpsInit(&opOperand) ||
           detail::getReadsDpsInit(cast<OpTy>(op));
  }

  bool bufferizesToElementwiseAccess(Operation* op,
                                     const bufferization::AnalysisState& state,
                                     ArrayRef<OpOperand*> opOperands) const {
    return detail::getIsElementwiseInPlace(cast<OpTy>(op));
  }

  LogicalResult bufferize(Operation* op, RewriterBase& rewriter,
                          const bufferization::BufferizationOptions& options,
                          bufferization::BufferizationState& state) const {
    return bufferizeDpsOp(
        op, rewriter, options, state,
        detail::getReconcileBufferLayouts<OpTy, DefaultReconcileLayouts>(
            cast<OpTy>(op)));
  }
};

/// Default concrete specialization of `DpsBufferizableOpInterfaceExternalModel`
/// with layout reconciliation enabled by default.
template <typename OpTy>
struct DefaultDpsBufferizableOpModel
    : public DpsBufferizableOpInterfaceExternalModel<
          DefaultDpsBufferizableOpModel<OpTy>, OpTy> {};

/// Attaches `ModelT<OpTy>` to `OpTy` iff `OpTy` implements
/// `DestinationStyleOpInterface`.
template <template <typename> class ModelT, typename OpTy>
void attachDpsBufferizableOpModelIfDps(MLIRContext* ctx) {
  if constexpr (OpTy::template hasTrait<DestinationStyleOpInterface::Trait>()) {
    OpTy::template attachInterface<ModelT<OpTy>>(*ctx);
  }
}

/// Attaches `ModelT<OpTy>` to every op in `OpTys...` that implements
/// `DestinationStyleOpInterface`. Intended for use with `#define GET_OP_LIST`.
template <template <typename> class ModelT, typename... OpTys>
void attachAllDpsBufferizableOpModels(MLIRContext* ctx) {
  (attachDpsBufferizableOpModelIfDps<ModelT, OpTys>(ctx), ...);
}

/// Convenience overload using `DefaultDpsBufferizableOpModel` (with layout
/// reconciliation enabled by default).
template <typename... OpTys>
void attachAllDefaultDpsBufferizableOpModels(MLIRContext* ctx) {
  (attachDpsBufferizableOpModelIfDps<DefaultDpsBufferizableOpModel, OpTys>(ctx),
   ...);
}

}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_BUFFERIZATION_DPSBUFFERIZABLEOPINTERFACEIMPL_H_
