#include "lib/Dialect/CeriumGPU/Transforms/BufferizableOpInterfaceImpl.h"

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/STLExtras.h"    // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"        // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"            // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

// Bufferization model shared by all destination-style cerium_gpu ops, which
// take either tensors (pre-bufferization) or memrefs (post-bufferization).
//
// - Inputs are read. Inits are written, and read only if `OpTy::readsDpsInit()`
//   is true.
// - `bufferizesToElementwiseAccess` delegates to `OpTy::isElementwiseInPlace()`
//   so elementwise ops (e.g. `add`) can share input/output buffers in place,
//   while non-elementwise ops (e.g. `rotate_limbs`, `sud`, `bconv`, `rsv` in
//   later milestones) cannot alias inputs with outputs.
// - `bufferize()` preserves attributes, properties, successors, and regions
//   (needed by `fused_kernel` in M2).
template <typename OpTy>
struct CeriumGPUDpsModel
    : public bufferization::DstBufferizableOpInterfaceExternalModel<
          CeriumGPUDpsModel<OpTy>, OpTy> {
  bool bufferizesToMemoryRead(Operation* op, OpOperand& opOperand,
                              const bufferization::AnalysisState& state) const {
    auto dstOp = cast<DestinationStyleOpInterface>(op);
    return !dstOp.isDpsInit(&opOperand) || OpTy::readsDpsInit();
  }

  bool bufferizesToElementwiseAccess(Operation* op,
                                     const bufferization::AnalysisState& state,
                                     ArrayRef<OpOperand*> opOperands) const {
    return cast<OpTy>(op).isElementwiseInPlace();
  }

  LogicalResult bufferize(Operation* op, RewriterBase& rewriter,
                          const bufferization::BufferizationOptions& options,
                          bufferization::BufferizationState& state) const {
    SmallVector<Value> buffers;
    SmallVector<unsigned> bufferizedOperands;
    buffers.reserve(op->getNumOperands());
    for (OpOperand& operand : op->getOpOperands()) {
      Value v = operand.get();
      if (!isa<TensorType>(v.getType())) {
        buffers.push_back(v);
        continue;
      }
      FailureOr<Value> buffer = getBuffer(rewriter, v, options, state);
      if (failed(buffer)) return failure();
      buffers.push_back(*buffer);
      bufferizedOperands.push_back(operand.getOperandNumber());
    }

    rewriter.setInsertionPoint(op);

    // If bufferized operands that shared the same pre-bufferization TensorType
    // disagree on memref layout (e.g. strided subview vs identity alloc), cast
    // each same-typed group to a common fully-dynamic layout so ops with
    // AllTypesMatch remain valid without copying. Skip batched ops because
    // their variadic operands do not require matching layouts across entries.
    SmallVector<Value> newOperands(buffers);
    if (!isa<BatchedInttOp, BatchedNttOp, BatchedSudOp, BatchedBConvOp,
             BatchedRsvOp, BatchedModReduceOp, BatchedFusedKernelOp>(op)) {
      for (size_t g = 0; g < bufferizedOperands.size(); ++g) {
        Type origTy = op->getOperand(bufferizedOperands[g]).getType();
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
                   << "cannot bufferize: operand buffers are in different "
                      "memory spaces";
          }
        }
      }
    }

    Operation* newOp = Operation::create(
        op->getLoc(), op->getName(), /*resultTypes=*/TypeRange{}, newOperands,
        op->getAttrDictionary(), op->getPropertiesStorage(),
        op->getSuccessors(), op->getNumRegions());
    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i) {
      rewriter.inlineRegionBefore(op->getRegion(i), newOp->getRegion(i),
                                  newOp->getRegion(i).end());
    }
    rewriter.insert(newOp);

    auto dstOp = cast<DestinationStyleOpInterface>(op);
    SmallVector<Value> replacements;
    for (OpResult res : op->getResults()) {
      replacements.push_back(
          buffers[dstOp.getTiedOpOperand(res)->getOperandNumber()]);
    }
    bufferization::replaceOpWithBufferizedValues(rewriter, op, replacements);
    return success();
  }
};

template <typename OpTy>
void attachIfDps(MLIRContext* ctx) {
  if constexpr (OpTy::template hasTrait<DestinationStyleOpInterface::Trait>()) {
    OpTy::template attachInterface<CeriumGPUDpsModel<OpTy>>(*ctx);
  }
}

template <typename... OpTys>
void attachAllDpsOps(MLIRContext* ctx) {
  (attachIfDps<OpTys>(ctx), ...);
}

// Bufferization model for read-only zero-copy `cerium_gpu.load_plain` op.
// It converts tensor<...> -> memref<...> directly in place without allocating
// or copying, because CeriumGPUToGPU resolves `load_plain` directly to the
// host-registered device pointer via `@__cerium_register_plain`.
struct LoadPlainBufferizableModel
    : public bufferization::BufferizableOpInterface::ExternalModel<
          LoadPlainBufferizableModel, LoadPlainOp> {
  bool bufferizesToAllocation(Operation*, Value) const { return false; }
  bool isWritable(Operation*, Value,
                  const bufferization::AnalysisState&) const {
    return false;
  }
  bool bufferizesToMemoryRead(Operation*, OpOperand&,
                              const bufferization::AnalysisState&) const {
    return false;
  }
  bool bufferizesToMemoryWrite(Operation*, OpOperand&,
                               const bufferization::AnalysisState&) const {
    return false;
  }
  bufferization::AliasingValueList getAliasingValues(
      Operation*, OpOperand&, const bufferization::AnalysisState&) const {
    return {};
  }

  FailureOr<BaseMemRefType> getBufferType(
      Operation* op, Value value, const bufferization::BufferizationOptions&,
      const bufferization::BufferizationState&, SmallVector<Value>&) const {
    auto resTy = dyn_cast<RankedTensorType>(value.getType());
    if (!resTy) return failure();
    return cast<BaseMemRefType>(
        MemRefType::get(resTy.getShape(), resTy.getElementType()));
  }

  LogicalResult bufferize(Operation* op, RewriterBase& rewriter,
                          const bufferization::BufferizationOptions& options,
                          bufferization::BufferizationState& state) const {
    auto lpOp = cast<LoadPlainOp>(op);
    auto resTy = dyn_cast<RankedTensorType>(lpOp.getResult().getType());
    if (!resTy) return failure();
    BaseMemRefType memrefTy =
        MemRefType::get(resTy.getShape(), resTy.getElementType());
    bufferization::replaceOpWithNewBufferizedOp<LoadPlainOp>(
        rewriter, op, memrefTy, lpOp.getPlainIdAttr(), lpOp.getPlainNameAttr(),
        lpOp.getPoolAttr());
    return success();
  }
};

// Bufferization model for read-only zero-copy `cerium_gpu.load_evk` op.
// Converts tensor<L x N x i32> -> memref<L x N x i32> (or strided<[S*N, 1]>
// when `evk_limb_indices` has uniform stride S > 1) in place with zero
// allocation and zero copy.
struct LoadEvkBufferizableModel
    : public bufferization::BufferizableOpInterface::ExternalModel<
          LoadEvkBufferizableModel, LoadEvkOp> {
  bool bufferizesToAllocation(Operation*, Value) const { return false; }
  bool isWritable(Operation*, Value,
                  const bufferization::AnalysisState&) const {
    return false;
  }
  bool bufferizesToMemoryRead(Operation*, OpOperand&,
                              const bufferization::AnalysisState&) const {
    return false;
  }
  bool bufferizesToMemoryWrite(Operation*, OpOperand&,
                               const bufferization::AnalysisState&) const {
    return false;
  }
  bufferization::AliasingValueList getAliasingValues(
      Operation*, OpOperand&, const bufferization::AnalysisState&) const {
    return {};
  }

  static FailureOr<BaseMemRefType> computeBufferType(LoadEvkOp leOp) {
    auto resTy = dyn_cast<RankedTensorType>(leOp.getResult().getType());
    if (!resTy || resTy.getRank() != 2) return failure();
    int64_t degree = resTy.getDimSize(1);
    int64_t stride = 1;
    if (auto evkLimbs = leOp.getEvkLimbIndices();
        evkLimbs && evkLimbs->size() > 1) {
      stride = static_cast<int64_t>((*evkLimbs)[1]) - (*evkLimbs)[0];
    }
    MemRefLayoutAttrInterface layout;
    if (stride > 1) {
      layout = StridedLayoutAttr::get(leOp.getContext(), /*offset=*/0,
                                      {stride * degree, 1});
    }
    return cast<BaseMemRefType>(
        MemRefType::get(resTy.getShape(), resTy.getElementType(), layout));
  }

  FailureOr<BaseMemRefType> getBufferType(
      Operation* op, Value value, const bufferization::BufferizationOptions&,
      const bufferization::BufferizationState&, SmallVector<Value>&) const {
    return computeBufferType(cast<LoadEvkOp>(op));
  }

  LogicalResult bufferize(Operation* op, RewriterBase& rewriter,
                          const bufferization::BufferizationOptions& options,
                          bufferization::BufferizationState& state) const {
    auto leOp = cast<LoadEvkOp>(op);
    FailureOr<BaseMemRefType> memrefTy = computeBufferType(leOp);
    if (failed(memrefTy)) return failure();
    bufferization::replaceOpWithNewBufferizedOp<LoadEvkOp>(
        rewriter, op, *memrefTy, leOp.getKeyKindAttr(), leOp.getKeyStepAttr(),
        leOp.getDigitIdxAttr(), leOp.getPolyIdxAttr(),
        leOp.getEvkLimbIndicesAttr(), leOp.getKeyLevelAttr());
    return success();
  }
};

}  // namespace

void registerBufferizableOpInterfaceExternalModels(DialectRegistry& registry) {
  registry.addExtension(+[](MLIRContext* ctx, CeriumGPUDialect* dialect) {
    attachAllDpsOps<
#define GET_OP_LIST
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.cpp.inc"
        >(ctx);
    LoadPlainOp::attachInterface<LoadPlainBufferizableModel>(*ctx);
    LoadEvkOp::attachInterface<LoadEvkBufferizableModel>(*ctx);
  });
}

}  // namespace mlir::heir::cerium_gpu
