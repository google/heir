#include "lib/Analysis/RangeAnalysis/RangeAnalysis.h"

#include <cassert>
#include <cmath>
#include <optional>

#include "lib/Analysis/Utils.h"
#include "lib/Dialect/Mgmt/IR/MgmtOps.h"
#include "lib/Utils/LogArithmetic.h"
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"              // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"               // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"   // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"               // from @llvm-project

#define DEBUG_TYPE "RangeAnalysis"

namespace mlir {
namespace heir {

namespace {

using RangeLookupFn = llvm::function_ref<const RangeState&(Value)>;

std::optional<RangeState> computeAdditiveRange(Operation* op,
                                               RangeLookupFn getState) {
  auto rangeResult = Log2Arithmetic::of(0);
  for (auto& operand : op->getOpOperands()) {
    const auto& rangeState = getState(operand.get());
    if (!rangeState.isInitialized()) {
      return std::nullopt;
    }
    rangeResult = rangeResult + rangeState.getRange();
  }
  return RangeState(rangeResult);
}

std::optional<RangeState> computeMultiplicativeRange(Operation* op,
                                                     RangeLookupFn getState) {
  auto rangeResult = Log2Arithmetic::of(1);
  for (auto& operand : op->getOpOperands()) {
    const auto& rangeState = getState(operand.get());
    if (!rangeState.isInitialized()) {
      return std::nullopt;
    }
    rangeResult = rangeResult * rangeState.getRange();
  }
  return RangeState(rangeResult);
}

std::optional<RangeState> computeRange(arith::AddFOp op,
                                       RangeLookupFn getState) {
  return computeAdditiveRange(op, getState);
}

std::optional<RangeState> computeRange(arith::AddIOp op,
                                       RangeLookupFn getState) {
  return computeAdditiveRange(op, getState);
}

std::optional<RangeState> computeRange(arith::SubFOp op,
                                       RangeLookupFn getState) {
  return computeAdditiveRange(op, getState);
}

std::optional<RangeState> computeRange(arith::SubIOp op,
                                       RangeLookupFn getState) {
  return computeAdditiveRange(op, getState);
}

std::optional<RangeState> computeRange(arith::MulFOp op,
                                       RangeLookupFn getState) {
  return computeMultiplicativeRange(op, getState);
}

std::optional<RangeState> computeRange(arith::MulIOp op,
                                       RangeLookupFn getState) {
  return computeMultiplicativeRange(op, getState);
}

std::optional<RangeState> computeRange(arith::ConstantOp op,
                                       RangeLookupFn getState) {
  // For constant, the range is [constant]
  std::optional<Log2Arithmetic> range = std::nullopt;
  TypedAttr constAttr = op.getValue();
  llvm::TypeSwitch<Attribute>(constAttr)
      .Case<FloatAttr>([&](FloatAttr value) {
        range = Log2Arithmetic::of(std::fabs(value.getValueAsDouble()));
      })
      .Case<IntegerAttr>([&](IntegerAttr value) {
        range = Log2Arithmetic::of(value.getValue().abs().roundToDouble());
      })
      .Case<DenseElementsAttr>([&](DenseElementsAttr denseAttr) {
        auto elementType = getElementTypeOrSelf(constAttr.getType());
        if (mlir::isa<FloatType>(elementType)) {
          std::optional<APFloat> maxValue;
          for (APFloat value : denseAttr.getValues<APFloat>()) {
            value.clearSign();
            if (!maxValue.has_value() ||
                maxValue->compare(value) == APFloat::cmpLessThan) {
              maxValue = value;
            }
          }
          if (maxValue.has_value()) {
            range = Log2Arithmetic::of(
                FloatAttr::getValueAsDouble(maxValue.value()));
          }
        } else if (mlir::isa<IntegerType>(elementType)) {
          std::optional<APInt> maxValue;
          for (const APInt& value : denseAttr.getValues<APInt>()) {
            APInt absVal = value.abs();
            if (!maxValue.has_value() || maxValue->ule(absVal)) {
              maxValue = absVal;
            }
          }
          if (maxValue.has_value()) {
            range = Log2Arithmetic::of(maxValue.value().roundToDouble());
          }
        }
      });
  // We can encounter DenseResourceElementsAttr, we do not know its range
  if (!range.has_value()) {
    return std::nullopt;
  }
  return RangeState(range.value());
}

std::optional<RangeState> computeRange(mgmt::InitOp op,
                                       RangeLookupFn getState) {
  const auto& inputState = getState(op.getInput());
  if (!inputState.isInitialized()) {
    return std::nullopt;
  }
  // For InitOp, the range is the same as the input range
  return inputState;
}

std::optional<RangeState> computeRange(tensor::InsertOp op,
                                       RangeLookupFn getState) {
  const auto& scalarState = getState(op.getScalar());
  const auto& destState = getState(op.getDest());
  if (!scalarState.isInitialized() || !destState.isInitialized()) {
    return std::nullopt;
  }
  return RangeState::join(scalarState, destState);
}

// Rotation does not change the CKKS range
std::optional<RangeState> computeRange(Operation* op, RangeLookupFn getState) {
  if (op->getNumOperands() == 0 || op->getNumResults() == 0) {
    return std::nullopt;
  }

  // short-circuit to get range
  for (auto operand : op->getOperands()) {
    const auto& operandRangeState = getState(operand);
    if (operandRangeState.isInitialized()) {
      return operandRangeState;
    }
  }
  return std::nullopt;
}

}  // namespace

//===----------------------------------------------------------------------===//
// RangeAnalysis (Forward)
//===----------------------------------------------------------------------===//

LogicalResult RangeAnalysis::visitOperation(
    Operation* op, ArrayRef<const RangeLattice*> operands,
    ArrayRef<RangeLattice*> results) {
  auto propagate = [&](Value value, const RangeState& state) {
    auto* lattice = getLatticeElement(value);
    LLVM_DEBUG(llvm::dbgs()
               << "Propagate RangeState to " << value << ": " << state << "\n");
    ChangeResult changed = lattice->join(state);
    propagateIfChanged(lattice, changed);
  };

  auto getState = [&](Value value) -> const RangeState& {
    return getLatticeElement(value)->getValue();
  };

  std::optional<RangeState> resultState =
      llvm::TypeSwitch<Operation*, std::optional<RangeState>>(op)
          .Case<arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp,
                arith::MulFOp, arith::MulIOp, arith::ConstantOp, mgmt::InitOp,
                tensor::InsertOp>([&](auto concreteOp) {
            return computeRange(concreteOp, getState);
          })
          .Default([&](Operation* defaultOp) {
            return computeRange(defaultOp, getState);
          });

  if (resultState.has_value()) {
    for (auto result : op->getResults()) {
      propagate(result, *resultState);
    }
  }
  return success();
}

void RangeAnalysis::visitExternalCall(
    CallOpInterface call, ArrayRef<const RangeLattice*> argumentLattices,
    ArrayRef<RangeLattice*> resultLattices) {
  ::mlir::heir::visitExternalCall<RangeState, RangeLattice>(
      call, argumentLattices, resultLattices,
      [this](AnalysisState* state, ChangeResult changed) {
        this->propagateIfChanged(state, changed);
      });
}

//===----------------------------------------------------------------------===//
// Utils
//===----------------------------------------------------------------------===//

std::optional<RangeState::RangeType> getRange(Value value,
                                              DataFlowSolver* solver) {
  auto* lattice = solver->lookupState<RangeLattice>(value);
  if (!lattice) {
    return std::nullopt;
  }
  if (!lattice->getValue().isInitialized()) {
    return std::nullopt;
  }
  return lattice->getValue().getRange();
}

}  // namespace heir
}  // namespace mlir
