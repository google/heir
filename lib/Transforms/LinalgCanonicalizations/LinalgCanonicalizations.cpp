#include "lib/Transforms/LinalgCanonicalizations/LinalgCanonicalizations.h"

#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Transforms/LinalgCanonicalizations/ConvPoolFusion.h"
#include "lib/Utils/TensorUtils.h"
#include "lib/Utils/Utils.h"
#include "llvm/include/llvm/ADT/DenseSet.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallBitVector.h"      // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"         // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVectorExtras.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/ReshapeOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StaticValueUtils.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineExpr.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"              // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"           // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

// IWYU pragma: begin_keep
#include "mlir/include/mlir/Dialect/Affine/IR/AffineOps.h"  // from @llvm-project
// IWYU pragma: end_keep

#define DEBUG_TYPE "linalg-canonicalizations"

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_LINALGCANONICALIZATIONS
#include "lib/Transforms/LinalgCanonicalizations/LinalgCanonicalizations.h.inc"

struct FoldBroadcastExtractSlice
    : public OpRewritePattern<tensor::ExtractSliceOp> {
 public:
  FoldBroadcastExtractSlice(MLIRContext* context)
      : OpRewritePattern<tensor::ExtractSliceOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extractSliceOp,
                                PatternRewriter& rewriter) const override {
    auto broadcastOp =
        extractSliceOp.getSource().getDefiningOp<linalg::BroadcastOp>();
    if (!broadcastOp) return failure();

    auto defConstantOp =
        broadcastOp.getInput().getDefiningOp<arith::ConstantOp>();
    if (!defConstantOp) return failure();

    ElementsAttr elementsAttr =
        dyn_cast<ElementsAttr>(defConstantOp.getValueAttr());
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(defConstantOp.getValueAttr())) {
      const auto data = denseResourceAttr.getData();
      elementsAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }

    if (!elementsAttr) return failure();

    auto isAllConstant = [](ArrayRef<OpFoldResult> mixed) {
      return llvm::all_of(mixed,
                          [](OpFoldResult ofr) { return isa<Attribute>(ofr); });
    };
    if (!isAllConstant(extractSliceOp.getMixedOffsets()) ||
        !isAllConstant(extractSliceOp.getMixedSizes()) ||
        !isAllConstant(extractSliceOp.getMixedStrides()))
      return failure();

    auto resultType = extractSliceOp.getType();
    if (!resultType.hasStaticShape()) return failure();

    auto broadcastInType =
        cast<RankedTensorType>(broadcastOp.getInput().getType());
    auto broadcastOutType =
        cast<RankedTensorType>(broadcastOp.getInit().getType());
    auto broadcastDims = broadcastOp.getDimensions();

    int64_t broadcastOutRank = broadcastOutType.getRank();
    SmallVector<int64_t> outToInDim(broadcastOutRank, -1);
    llvm::DenseSet<int64_t> addedDimsSet(broadcastDims.begin(),
                                         broadcastDims.end());
    int64_t inDimIdx = 0;
    for (int64_t i = 0; i < broadcastOutRank; ++i) {
      if (addedDimsSet.find(i) == addedDimsSet.end()) {
        outToInDim[i] = inDimIdx++;
      }
    }

    auto offsets = extractSliceOp.getStaticOffsets();
    auto strides = extractSliceOp.getStaticStrides();
    auto droppedDims = extractSliceOp.getDroppedDims();

    int64_t numElements = resultType.getNumElements();
    auto resultShape = resultType.getShape();

    auto inputValues = elementsAttr.getValues<Attribute>();

    SmallVector<Attribute> resultValues;
    resultValues.reserve(numElements);

    for (int64_t i = 0; i < numElements; ++i) {
      auto resultIndices = getIndicesFromRowMajorShape(
          i, SmallVector<int64_t>(resultShape.begin(), resultShape.end()));

      SmallVector<int64_t> fullSourceIndices(broadcastOutRank);
      int64_t rDim = 0;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (droppedDims.test(sDim)) {
          fullSourceIndices[sDim] = offsets[sDim];
        } else {
          fullSourceIndices[sDim] =
              offsets[sDim] + resultIndices[rDim++] * strides[sDim];
        }
      }

      SmallVector<int64_t> inputIndices;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (outToInDim[sDim] != -1) {
          inputIndices.push_back(fullSourceIndices[sDim]);
        }
      }

      auto flatIndex = getFlattenedIndex(
          broadcastInType,
          llvm::map_to_vector(inputIndices, [&](int64_t idx) -> OpFoldResult {
            return rewriter.getIndexAttr(idx);
          }));
      if (failed(flatIndex)) return failure();

      resultValues.push_back(inputValues[flatIndex.value()]);
    }

    auto resultAttr = DenseElementsAttr::get(resultType, resultValues);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(extractSliceOp, resultAttr);
    return success();
  }
};

struct FoldConstantLinalgTranspose
    : public OpRewritePattern<mlir::linalg::TransposeOp> {
 public:
  FoldConstantLinalgTranspose(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::TransposeOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::TransposeOp transposeOp,
                                PatternRewriter& rewriter) const override {
    ArrayRef<int64_t> outputShape = transposeOp.getInit().getType().getShape();
    ArrayRef<int64_t> permutation = transposeOp.getPermutation();

    TypedAttr attr;
    if (!matchPattern(transposeOp.getInput(), m_Constant(&attr)))
      return rewriter.notifyMatchFailure(transposeOp,
                                         "transpose input must be a constant");
    DenseElementsAttr denseAttr = dyn_cast<DenseElementsAttr>(attr);
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          transposeOp, "constant input must be a dense elements attribute");

    auto elementType = denseAttr.getElementType();
    if (elementType.isIntOrIndexOrFloat()) {
      DenseElementsAttr transposedDenseElementsAttr;
      if (auto intType = dyn_cast<IntegerType>(elementType)) {
        // This switch statement handles the different integer types with
        // templates instead of only using a generic APInt so that the
        // performance of accessing and transposing the element values is
        // improved.
        switch (intType.getWidth()) {
          case 1:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<bool>(
                    denseAttr, outputShape, permutation);
            break;
          case 8:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int8_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 16:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int16_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 32:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int32_t>(
                    denseAttr, outputShape, permutation);
            break;
          case 64:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<int64_t>(
                    denseAttr, outputShape, permutation);
            break;
          default:
            transposedDenseElementsAttr =
                convertConstantToTransposedElementsAttr<APInt>(
                    denseAttr, outputShape, permutation);
        }
      } else {  // floating point
        // Likewise, floating point types are handled with templates to enable
        // better performance.
        if (elementType.isF32()) {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<float>(
                  denseAttr, outputShape, permutation);
        } else if (elementType.isF64()) {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<double>(
                  denseAttr, outputShape, permutation);
        } else {
          transposedDenseElementsAttr =
              convertConstantToTransposedElementsAttr<APFloat>(
                  denseAttr, outputShape, permutation);
        }
      }
      auto transposedConstantOp = arith::ConstantOp::create(
          rewriter, transposeOp.getLoc(), transposedDenseElementsAttr);
      rewriter.replaceOp(transposeOp, transposedConstantOp.getResult());
      return success();
    }
    return rewriter.notifyMatchFailure(transposeOp, "unsupported element type");
  }

 private:
  // Converts a constant DenseElementsAttr to a transposed DenseElementsAttr.
  template <typename BaseType>
  DenseElementsAttr convertConstantToTransposedElementsAttr(
      DenseElementsAttr inputDenseAttr, ArrayRef<int64_t> outputShape,
      ArrayRef<int64_t> permutation) const {
    auto attrValues = inputDenseAttr.getValues<BaseType>();
    auto numElements = inputDenseAttr.getNumElements();
    auto inputShape = inputDenseAttr.getType().getShape();
    SmallVector<BaseType> transposedValues;
    transposedValues.reserve(numElements);

    // For each element in the transposed tensor, find the corresponding element
    // in the original tensor, and add it to the vector of transposed values.
    for (int i = 0; i < numElements; ++i) {
      int64_t originalIndex = convertTransposedIndexToOriginalIndex(
          inputShape, numElements, permutation, i);
      transposedValues.push_back(attrValues[originalIndex]);
    }
    return DenseElementsAttr::get(
        RankedTensorType::get(outputShape, inputDenseAttr.getElementType()),
        llvm::ArrayRef<BaseType>(transposedValues));
  }

  // Converts a transposed index to an original index.
  int64_t convertTransposedIndexToOriginalIndex(ArrayRef<int64_t> inputShape,
                                                int64_t totalSize,
                                                ArrayRef<int64_t> permutation,
                                                int64_t transposedIndex) const {
    // First compute the position of the transposed index.
    int64_t remainder = transposedIndex;
    int64_t remainingTensorSize = totalSize;
    int64_t inputShapeSize = static_cast<int64_t>(inputShape.size());
    SmallVector<int64_t> transposedIndices;
    transposedIndices.reserve(inputShape.size());
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      int64_t dimSize = inputShape[permutation[dim]];
      remainingTensorSize /= dimSize;
      int64_t indexAtDim = remainder / remainingTensorSize;
      remainder %= remainingTensorSize;
      transposedIndices.push_back(indexAtDim);
    }

    // Convert to the original indices by applying the permutation.
    SmallVector<int64_t> originalIndices(permutation.size(), 0);
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      originalIndices[permutation[dim]] = transposedIndices[dim];
    }

    // Then compute the index in the original tensor.
    int64_t originalIndex = 0;
    int64_t remainingTransposedTensorSize = totalSize;
    for (int64_t dim = 0; dim < inputShapeSize; ++dim) {
      remainingTransposedTensorSize /= inputShape[dim];
      originalIndex += originalIndices[dim] * remainingTransposedTensorSize;
    }
    return originalIndex;
  }
};

// Whether every element of `value` is nonnegative: it is a ReLU, max(x, c) or
// select(x > c, x, c') with c, c' >= 0, on tensors or in an elementwise
// linalg.generic.
static bool isNonNegative(Value value) {
  if (auto generic = value.getDefiningOp<linalg::GenericOp>()) {
    if (generic.getNumResults() != 1 || generic.getNumReductionLoops() != 0 ||
        !llvm::all_of(generic.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); }))
      return false;
    value = generic.getBody()->getTerminator()->getOperand(0);
  }
  if (auto max = value.getDefiningOp<arith::MaximumFOp>())
    return matchPattern(max.getLhs(), m_NonNegativeFloat()) ||
           matchPattern(max.getRhs(), m_NonNegativeFloat());
  auto select = value.getDefiningOp<arith::SelectOp>();
  if (!select) return false;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
  return cmp &&
         llvm::is_contained(
             {arith::CmpFPredicate::OGT, arith::CmpFPredicate::UGT,
              arith::CmpFPredicate::OGE, arith::CmpFPredicate::UGE},
             cmp.getPredicate()) &&
         cmp.getLhs() == select.getTrueValue() &&
         matchPattern(cmp.getRhs(), m_NonNegativeFloat()) &&
         matchPattern(select.getFalseValue(), m_NonNegativeFloat());
}

// torch pads the input of a max pool with -inf. If the input is nonnegative
// and every window holds an input element, padding with zero gives the same
// maxima. The layout passes only support zero padding, which the masks of the
// FHE kernels produce.
struct ZeroPadNonNegativeMaxPoolInput : public OpRewritePattern<tensor::PadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::PadOp pad,
                                PatternRewriter& rewriter) const override {
    APFloat padValue(0.0);
    Value constant = pad.getConstantPaddingValue();
    if (!constant || !matchPattern(constant, m_ConstantFloat(&padValue)) ||
        !padValue.isNegative() || padValue.isZero() || !pad.getLow().empty() ||
        !pad.getHigh().empty() || !isNonNegative(pad.getSource()))
      return failure();
    for (Operation* user : pad->getUsers()) {
      auto pool = dyn_cast<linalg::PoolingNchwMaxOp>(user);
      if (!pool || pool.getInputs()[0] != pad.getResult()) return failure();
      auto window = cast<ShapedType>(pool.getInputs()[1].getType());
      auto source = cast<ShapedType>(pad.getSource().getType());
      auto output = cast<ShapedType>(pool.getResult(0).getType());
      if (!source.hasStaticShape() || !output.hasStaticShape())
        return failure();
      auto strides = llvm::to_vector(pool.getStrides().getValues<int64_t>());
      auto dilations =
          llvm::to_vector(pool.getDilations().getValues<int64_t>());
      for (int64_t dim = 0; dim < 4; ++dim) {
        int64_t low = pad.getStaticLow()[dim];
        int64_t high = pad.getStaticHigh()[dim];
        if (ShapedType::isDynamic(low) || ShapedType::isDynamic(high))
          return failure();
        if (dim < 2) {
          if (low != 0 || high != 0) return failure();
          continue;
        }
        // The window of output o reads the padded input at
        // o * stride + t * dilation for each window position t. At least one
        // of these must land in the unpadded input.
        int64_t windowSize = window.getDimSize(dim - 2);
        for (int64_t o = 0; o < output.getDimSize(dim); ++o) {
          bool readsInput =
              llvm::any_of(llvm::seq<int64_t>(0, windowSize), [&](int64_t t) {
                int64_t i = o * strides[dim - 2] + t * dilations[dim - 2] - low;
                return 0 <= i && i < source.getDimSize(dim);
              });
          if (!readsInput) return failure();
        }
      }
    }
    rewriter.setInsertionPoint(pad);
    Value zero = arith::ConstantOp::create(
        rewriter, pad.getLoc(), rewriter.getFloatAttr(constant.getType(), 0.0));
    Operation* yield = pad.getBody()->getTerminator();
    rewriter.modifyOpInPlace(yield, [&] { yield->setOperand(0, zero); });
    return success();
  }
};

struct FoldConstantFill : public OpRewritePattern<mlir::linalg::FillOp> {
 public:
  FoldConstantFill(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::FillOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::FillOp fillOp,
                                PatternRewriter& rewriter) const override {
    auto value = getAsOpFoldResult(fillOp.getInputs()[0]);
    if (isa<Value>(value))
      return rewriter.notifyMatchFailure(fillOp,
                                         "fill value must be a constant");
    if (fillOp.getResults().empty()) {
      // memref semantics
      return rewriter.notifyMatchFailure(
          fillOp, "fillOp with memref semantics not supported");
    }
    auto outputTy = cast<RankedTensorType>(fillOp.getResultTypes()[0]);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        fillOp, outputTy,
        DenseElementsAttr::get(outputTy, cast<Attribute>(value)));
    return success();
  }
};

struct FoldConstantBroadcast
    : public OpRewritePattern<mlir::linalg::BroadcastOp> {
 public:
  FoldConstantBroadcast(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::BroadcastOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::BroadcastOp broadcastOp,
                                PatternRewriter& rewriter) const override {
    auto value = getAsOpFoldResult(broadcastOp.getInput());
    if (isa<Value>(value))
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "broadcast input must be a constant");

    auto elementsAttr = dyn_cast<ElementsAttr>(cast<Attribute>(value));
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(cast<Attribute>(value))) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(
            broadcastOp, "broadcast output too large to fold");

      elementsAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }

    if (!elementsAttr)
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "input must be an elements attribute");

    auto outputTy = cast<RankedTensorType>(broadcastOp.getResultTypes()[0]);

    // Replace with the new broadcasted constant.
    // If it's a splat, we can stay with splat.
    if (auto splatInput = dyn_cast<SplatElementsAttr>(elementsAttr)) {
      auto broadcastedInput = SplatElementsAttr::get(
          outputTy, splatInput.getSplatValue<Attribute>());
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(broadcastOp, outputTy,
                                                     broadcastedInput);
      return success();
    }

    auto broadcastInType =
        cast<RankedTensorType>(broadcastOp.getInput().getType());
    auto broadcastDims = broadcastOp.getDimensions();
    int64_t broadcastOutRank = outputTy.getRank();

    SmallVector<int64_t> outToInDim(broadcastOutRank, -1);
    llvm::DenseSet<int64_t> addedDimsSet(broadcastDims.begin(),
                                         broadcastDims.end());
    int64_t inDimIdx = 0;
    for (int64_t i = 0; i < broadcastOutRank; ++i) {
      if (addedDimsSet.find(i) == addedDimsSet.end()) {
        outToInDim[i] = inDimIdx++;
      }
    }

    auto inputValues = elementsAttr.getValues<Attribute>();
    SmallVector<Attribute> resultValues;
    int64_t numElements = outputTy.getNumElements();
    resultValues.reserve(numElements);

    auto resultShape = outputTy.getShape();
    for (int64_t i = 0; i < numElements; ++i) {
      auto resultIndices = getIndicesFromRowMajorShape(
          i, SmallVector<int64_t>(resultShape.begin(), resultShape.end()));
      SmallVector<int64_t> inputIndices;
      for (int64_t sDim = 0; sDim < broadcastOutRank; ++sDim) {
        if (outToInDim[sDim] != -1) {
          inputIndices.push_back(resultIndices[sDim]);
        }
      }
      auto flatIndex = getFlattenedIndex(
          broadcastInType,
          llvm::map_to_vector(inputIndices, [&](int64_t idx) -> OpFoldResult {
            return rewriter.getIndexAttr(idx);
          }));
      if (failed(flatIndex)) return failure();
      resultValues.push_back(inputValues[flatIndex.value()]);
    }

    auto resultAttr = DenseElementsAttr::get(outputTy, resultValues);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(broadcastOp, outputTy,
                                                   resultAttr);
    return success();
  }
};

// Folds linalg.map operations that apply a single elementwise operation into
// the elementwise operation on the tensors. This requires that the destination
// tensor was created with a tensor.empty operation.
struct LinalgMapToElementwise : public OpRewritePattern<mlir::linalg::MapOp> {
 public:
  LinalgMapToElementwise(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::MapOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::MapOp mapOp,
                                PatternRewriter& rewriter) const override {
    auto dest = mapOp.getInit();
    // The mapper should have exactly two operations (the second is a yield).
    auto* mapper = mapOp.getBody(0);
    if (mapper->getOperations().size() != 2)
      return rewriter.notifyMatchFailure(
          mapOp, "mapper block must have exactly two operations");

    // The operation should be elementwise.
    Operation& op = mapper->getOperations().front();
    if (!op.hasTrait<mlir::OpTrait::Elementwise>())
      return rewriter.notifyMatchFailure(
          mapOp, "operation in mapper must be elementwise");

    auto* elementwiseOp = rewriter.create(
        mapOp->getLoc(), op.getName().getIdentifier(), mapOp.getInputs(),
        TypeRange(dest.getType()), mapOp->getAttrs(), {}, {});
    rewriter.replaceOp(mapOp, elementwiseOp);
    if (dest.use_empty() && dest.getDefiningOp())
      rewriter.eraseOp(dest.getDefiningOp());
    return success();
  }
};

// Folds linalg.generic operations that apply a elementwise operations
// into the elementwise operations on the tensors. The indexing maps must all be
// identity maps and the iterator types must all be parallel.
struct LinalgGenericToElementwise
    : public OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  LinalgGenericToElementwise(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::GenericOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    // The operations should be elementwise or constants.
    for (auto& op : genericOp.getBody()->getOperations()) {
      if (isa<linalg::YieldOp>(op) || isa<arith::ConstantOp>(op)) continue;
      if (!OpTrait::hasElementwiseMappableTraits(&op)) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "requires operations in generic body to have elementwise "
            "mappable traits");
      }
    }

    // Check that the indexing maps are the identity.
    for (auto mapAttr : genericOp.getIndexingMapsArray()) {
      if (!mapAttr.isIdentity()) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "genericOp with non-identity indexing map not supported");
      }
    }

    // Check that the iterator types are all parallel.
    for (auto iteratorType : genericOp.getIteratorTypesArray()) {
      if (iteratorType != utils::IteratorType::parallel) {
        return rewriter.notifyMatchFailure(
            genericOp,
            "genericOp with non-parallel iterator type not supported");
      }
    }

    // Now replace the body with corresponding elementwise operations.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(genericOp);
    IRMapping bvm;

    // Map the block arguments to the tensor operands of the generic op.
    for (auto const& [i, arg] :
         llvm::enumerate(genericOp.getRegion().getArguments())) {
      bvm.map(arg, genericOp.getOperand(i));
    }

    for (auto& innerOp : genericOp.getBody()->getOperations()) {
      if (isa<linalg::YieldOp>(innerOp)) {
        SmallVector<Value> results;
        results.reserve(innerOp.getNumOperands());
        for (auto [idx, operand] : llvm::enumerate(innerOp.getOperands())) {
          if (bvm.contains(operand)) {
            results.push_back(bvm.lookup(operand));
          } else if (operand.getParentBlock() != genericOp.getBody()) {
            // If the yielded value is defined outside the generic op, we must
            // splat it to match the output shape.
            auto resultTensorType =
                cast<RankedTensorType>(genericOp.getResult(idx).getType());
            Value splatTensor = tensor::SplatOp::create(
                rewriter, genericOp.getLoc(), resultTensorType, operand);
            bvm.map(operand, splatTensor);
            results.push_back(splatTensor);
          } else {
            return rewriter.notifyMatchFailure(
                genericOp,
                "yielded value defined inside generic but not mapped");
          }
        }
        rewriter.replaceOp(genericOp, results);
        break;
      }

      // Since the generic indexing map and iterator types are the same for all
      // results, each result shape should be the same so use the first result
      // to infer the shapes of the tensor values.
      auto resultTensorShape =
          cast<RankedTensorType>(genericOp.getResult(0).getType()).getShape();
      for (auto& operand : innerOp.getOpOperands()) {
        Value operandValue = operand.get();
        if (auto blockArgument = dyn_cast<BlockArgument>(operandValue)) {
          assert(blockArgument.getArgNumber() < genericOp.getInputs().size() &&
                 "expecting that the elementwise operation does not use the "
                 "output's initial values");
          // Map the block argument to the operand of the generic op.
          bvm.map(operandValue,
                  genericOp.getOperand(blockArgument.getArgNumber()));
        } else if (operandValue.getParentBlock() != genericOp.getBody()) {
          // If this isn't a block argument and wasn't defined in the generic,
          // then it must be a constant from outside the generic. The shape of
          // the splat constant must match the result of this op since
          // all of the operations are elementwise.
          Value splatTensor = tensor::SplatOp::create(
              rewriter, genericOp.getLoc(),
              RankedTensorType::get(resultTensorShape, operandValue.getType()),
              operandValue);
          bvm.map(operandValue, splatTensor);
        } else {
          // This was defined within the generic op so it must be a result of
          // some other innerOp and its value must have a mapping in bvm.
          assert(bvm.lookup(operandValue) &&
                 "expected a mapping for this value");
        }
      }
      auto newInputs = llvm::to_vector(llvm::map_range(
          innerOp.getOperands(), [&](Value v) { return bvm.lookup(v); }));
      auto newDestTypes = llvm::to_vector(
          llvm::map_range(innerOp.getResultTypes(), [&](Type t) -> Type {
            return RankedTensorType::get(resultTensorShape, t);
          }));
      SmallVector<NamedAttribute> newAttrs = {innerOp.getAttrs().begin(),
                                              innerOp.getAttrs().end()};
      for (auto attr : genericOp->getAttrs()) {
        if (attr.getName().getValue() != "iterator_types" &&
            attr.getName().getValue() != "indexing_maps" &&
            attr.getName().getValue() != "operandSegmentSizes") {
          newAttrs.push_back(attr);
        }
      }
      auto* elementwiseOp = rewriter.create(
          genericOp->getLoc(), innerOp.getName().getIdentifier(), newInputs,
          newDestTypes, newAttrs, {}, {});
      bvm.map(innerOp.getResults(), elementwiseOp->getResults());
    }

    return success();
  }
};

struct BroadcastToExpandShape
    : public OpRewritePattern<mlir::linalg::BroadcastOp> {
 public:
  BroadcastToExpandShape(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::BroadcastOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::BroadcastOp broadcastOp,
                                PatternRewriter& rewriter) const override {
    // If the broadcast is only reassociating dimensions, replace with
    // expand_shape.
    SliceVerificationResult res = isRankReducedType(
        broadcastOp.getInit().getType(), broadcastOp.getInput().getType());
    if (res != SliceVerificationResult::Success)
      return rewriter.notifyMatchFailure(
          broadcastOp, "broadcast must be a rank-reducing broadcast");

    SmallVector<ReassociationIndices> expandingMap =
        getReassociationForReshapeAtDim(
            broadcastOp.getInit().getType().getRank(),
            broadcastOp.getDimensions());
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        broadcastOp, broadcastOp.getInit().getType(), broadcastOp.getInput(),
        expandingMap);
    return success();
  }
};

struct RewriteTransposedVecmat
    : public OpRewritePattern<mlir::linalg::VecmatOp> {
 public:
  RewriteTransposedVecmat(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::VecmatOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::VecmatOp vecmatOp,
                                PatternRewriter& rewriter) const override {
    auto transposeOp =
        vecmatOp.getInputs()[1].getDefiningOp<linalg::TransposeOp>();
    if (!transposeOp)
      return rewriter.notifyMatchFailure(
          vecmatOp, "second input to vecmat must be a transpose op");

    rewriter.replaceOpWithNewOp<linalg::MatvecOp>(
        vecmatOp, vecmatOp.getResultTypes()[0],
        ValueRange{transposeOp.getInput(), vecmatOp.getInputs()[0]},
        vecmatOp.getDpsInits()[0]);
    return success();
  }
};

struct RewriteTransposedMatvec
    : public OpRewritePattern<mlir::linalg::MatvecOp> {
 public:
  RewriteTransposedMatvec(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::MatvecOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::MatvecOp matvecOp,
                                PatternRewriter& rewriter) const override {
    auto transposeOp =
        matvecOp.getInputs()[0].getDefiningOp<linalg::TransposeOp>();
    if (!transposeOp)
      return rewriter.notifyMatchFailure(
          matvecOp, "first input to matvec must be a transpose op");

    rewriter.replaceOpWithNewOp<linalg::VecmatOp>(
        matvecOp, matvecOp.getResultTypes()[0],
        ValueRange{matvecOp.getInputs()[1], transposeOp.getInput()},
        matvecOp.getDpsInits()[0]);
    return success();
  }
};

// The init of a sum pool scaled by `scale`, scaled the same way, since the
// conv that replaces the pool adds its init unscaled. Supports a constant and a
// linalg.fill with a constant; returns null for any other init.
static Value scaleInit(Value init, const APFloat& scale,
                       PatternRewriter& rewriter) {
  auto scaled = [&](APFloat value) {
    value.multiply(scale, APFloat::rmNearestTiesToEven);
    return value;
  };
  DenseFPElementsAttr values;
  if (matchPattern(init, m_Constant(&values)))
    return arith::ConstantOp::create(
        rewriter, init.getLoc(),
        cast<TypedAttr>(values.mapValues(
            values.getElementType(), [&](const APFloat& value) {
              return scaled(value).bitcastToAPInt();
            })));
  auto fill = init.getDefiningOp<linalg::FillOp>();
  FloatAttr value;
  if (!fill || !matchPattern(fill.getInputs()[0], m_Constant(&value)))
    return Value();
  Value scalar = arith::ConstantOp::create(
      rewriter, fill.getLoc(),
      rewriter.getFloatAttr(value.getType(), scaled(value.getValue())));
  return linalg::FillOp::create(rewriter, fill.getLoc(), scalar,
                                fill.getOutputs()[0])
      .getResult(0);
}

struct RewriteAvgPoolAsConv1D
    : public OpRewritePattern<mlir::linalg::PoolingNcwSumOp> {
 public:
  RewriteAvgPoolAsConv1D(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::PoolingNcwSumOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::PoolingNcwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    auto inputTy = cast<RankedTensorType>(poolOp.getInputs()[0].getType());
    auto filterTy = cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputTy = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    auto c = inputTy.getDimSize(1);
    auto eltTy = filterTy.getElementType();
    auto kernelShape = SmallVector<int64_t>{c, c, filterTy.getDimSize(0)};
    auto kernelTy = RankedTensorType::get(kernelShape, eltTy);

    // Create kernel value attributes of ones and zeros for the filter.
    Attribute zeroAttr = rewriter.getZeroAttr(eltTy);
    Attribute oneAttr = rewriter.getOneAttr(eltTy);

    // Fold a constant scaling of the sum pool (an average pool) into the
    // kernel and the init.
    Attribute avgAttr = oneAttr;
    Value avgPoolOutput;
    Value init = poolOp.getOutputs()[0];
    if (poolOp->hasOneUse() && isa<FloatType>(eltTy)) {
      FailureOr<ScalingFactorInfo> scale =
          matchScalingFactor(*poolOp->getUsers().begin(), poolOp->getResult(0),
                             cast<FloatType>(eltTy).getFloatSemantics());
      Value scaledInit;
      if (succeeded(scale) &&
          (scaledInit = scaleInit(init, scale->scale, rewriter))) {
        avgAttr = rewriter.getFloatAttr(eltTy, scale->scale);
        avgPoolOutput = scale->op->getResult(0);
        init = scaledInit;
      }
    }

    // Build average pooling kernel as a special type of convolution. The kernel
    // computes a window average, so it is a fixed constant
    // (1 / divValue) where f == c and zeros where f != c (so each
    // channel is averaged independently) and strides equal to the pooling
    // sizes. See
    // https://machinelearningmastery.com/pooling-layers-for-convolutional-neural-networks/
    int64_t w = filterTy.getDimSize(0);
    int64_t numElements = c * c * w;
    SmallVector<Attribute> values(numElements, zeroAttr);

    for (int64_t f_idx = 0; f_idx < c; ++f_idx) {
      for (int64_t c_idx = 0; c_idx < c; ++c_idx) {
        if (f_idx == c_idx) {
          for (int64_t w_idx = 0; w_idx < w; ++w_idx) {
            int64_t idx = f_idx * (c * w) + c_idx * w + w_idx;
            values[idx] = avgAttr;
          }
        }
      }
    }

    TypedAttr kernelVals = DenseElementsAttr::get(kernelTy, values);
    auto kernel =
        arith::ConstantOp::create(rewriter, poolOp.getLoc(), kernelVals);
    Value conv =
        linalg::Conv1DNcwFcwOp::create(
            rewriter, poolOp.getLoc(), outputTy,
            ValueRange{poolOp.getInputs()[0], kernel}, ValueRange{init},
            poolOp.getStrides(), poolOp.getDilations())
            .getResult(0);

    if (avgPoolOutput) {
      rewriter.replaceAllUsesWith(avgPoolOutput, conv);
    } else {
      rewriter.replaceOp(poolOp, conv);
    }
    return success();
  }
};

struct RewriteAvgPoolAsConv2D
    : public OpRewritePattern<mlir::linalg::PoolingNchwSumOp> {
 public:
  RewriteAvgPoolAsConv2D(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::PoolingNchwSumOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::PoolingNchwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    auto inputTy = cast<RankedTensorType>(poolOp.getInputs()[0].getType());
    auto filterTy = cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputTy = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    auto c = inputTy.getDimSize(1);
    auto eltTy = filterTy.getElementType();
    auto kernelShape = SmallVector<int64_t>{c, c, filterTy.getDimSize(0),
                                            filterTy.getDimSize(1)};
    auto kernelTy = RankedTensorType::get(kernelShape, eltTy);

    // Create kernel value attributes of ones and zeros for the filter.
    Attribute zeroAttr = rewriter.getZeroAttr(eltTy);
    Attribute oneAttr = rewriter.getOneAttr(eltTy);

    // Fold a constant scaling of the sum pool (an average pool) into the
    // kernel and the init.
    Attribute avgAttr = oneAttr;
    Value avgPoolOutput;
    Value init = poolOp.getOutputs()[0];
    if (poolOp->hasOneUse() && isa<FloatType>(eltTy)) {
      FailureOr<ScalingFactorInfo> scale =
          matchScalingFactor(*poolOp->getUsers().begin(), poolOp->getResult(0),
                             cast<FloatType>(eltTy).getFloatSemantics());
      Value scaledInit;
      if (succeeded(scale) &&
          (scaledInit = scaleInit(init, scale->scale, rewriter))) {
        avgAttr = rewriter.getFloatAttr(eltTy, scale->scale);
        avgPoolOutput = scale->op->getResult(0);
        init = scaledInit;
      }
    }

    // Build average pooling kernel as a special type of convolution. The kernel
    // computes an average of pixels in a zone, so it constants a fixed constant
    // (one or 1 / divValue) where f == c and zeros where f != c (so each
    // channel is averaged independently) and strides equal to the pooling
    // sizes. See
    // https://machinelearningmastery.com/pooling-layers-for-convolutional-neural-networks/
    int64_t kh = filterTy.getDimSize(0);
    int64_t kw = filterTy.getDimSize(1);
    int64_t numElements = c * c * kh * kw;
    SmallVector<Attribute> values(numElements, zeroAttr);

    for (int64_t f_idx = 0; f_idx < c; ++f_idx) {
      for (int64_t c_idx = 0; c_idx < c; ++c_idx) {
        if (f_idx == c_idx) {
          for (int64_t h_idx = 0; h_idx < kh; ++h_idx) {
            for (int64_t w_idx = 0; w_idx < kw; ++w_idx) {
              int64_t idx = f_idx * (c * kh * kw) + c_idx * (kh * kw) +
                            h_idx * kw + w_idx;
              values[idx] = avgAttr;
            }
          }
        }
      }
    }

    TypedAttr kernelVals = DenseElementsAttr::get(kernelTy, values);
    auto kernel =
        arith::ConstantOp::create(rewriter, poolOp.getLoc(), kernelVals);
    Value conv =
        linalg::Conv2DNchwFchwOp::create(
            rewriter, poolOp.getLoc(), outputTy,
            ValueRange{poolOp.getInputs()[0], kernel}, ValueRange{init},
            poolOp.getStrides(), poolOp.getDilations())
            .getResult(0);

    if (avgPoolOutput) {
      rewriter.replaceAllUsesWith(avgPoolOutput, conv);
    } else {
      rewriter.replaceOp(poolOp, conv);
    }
    return success();
  }
};

/// A rewrite pattern that fuses a 2D convolution operation followed by a 2D
/// sum pooling operation (and optional average-pooling division/multiplication)
/// into a single, equivalent 2D convolution operation.
///
/// Mathematical Foundation:
/// Let Conv(X, W) be a convolution with stride s_c and filter W.
/// Let Pool(Y) be a sum pooling with window P and stride s_p.
/// The cascade Pool(Conv(X, W)) is equivalent to a single convolution Conv(X,
/// W_eff) with effective stride s_eff = s_c * s_p, and effective filter W_eff.
/// W_eff is computed by convolving the original weights W with the pooling
/// window (acting as a uniform filter of ones).
///
/// If a trailing division or multiplication by a constant (average pooling) is
/// present, it is folded directly into the effective weights W_eff by scaling
/// them.
///
/// Constraints:
/// - Only supports batch size 1.
/// - Only supports static shapes.
/// - Pooling padding must be 0 (no padding on the pooling layer). Boundary
/// zeroing
///   cannot be easily folded into a standard convolution.
struct FuseConv2DPooling : public OpRewritePattern<linalg::PoolingNchwSumOp> {
 public:
  FuseConv2DPooling(MLIRContext* context)
      : OpRewritePattern<linalg::PoolingNchwSumOp>(context, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(linalg::PoolingNchwSumOp poolOp,
                                PatternRewriter& rewriter) const override {
    Value poolInput = poolOp.getInputs()[0];

    auto convOp = poolInput.getDefiningOp<linalg::Conv2DNchwFchwOp>();
    if (!convOp) return failure();

    Value convFilter = convOp.getInputs()[1];
    TypedAttr constAttr;
    if (!matchPattern(convFilter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(poolOp,
                                         "conv filter must be a constant");

    DenseElementsAttr denseAttr = dyn_cast<DenseElementsAttr>(constAttr);
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(poolOp,
                                         "conv filter must be dense elements");

    // Verify static shapes and batch size 1
    auto inputType = cast<RankedTensorType>(convOp.getInputs()[0].getType());
    auto filterType = cast<RankedTensorType>(convFilter.getType());
    auto poolOutputType = cast<RankedTensorType>(poolOp.getResultTypes()[0]);

    if (!inputType.hasStaticShape() || !filterType.hasStaticShape() ||
        !poolOutputType.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp,
                                         "dynamic shapes not supported");

    if (inputType.getDimSize(0) != 1)
      return rewriter.notifyMatchFailure(poolOp,
                                         "only batch size 1 is supported");

    Type elementType = filterType.getElementType();

    Conv2DSizeParams conv;
    conv.F = filterType.getDimSize(0);
    conv.C = filterType.getDimSize(1);
    conv.kH = filterType.getDimSize(2);
    conv.kW = filterType.getDimSize(3);

    auto poolFilterType =
        cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    if (!poolFilterType.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp, "dynamic pool filter shape");
    Pool2DSizeParams pool;
    pool.pH = poolFilterType.getDimSize(0);
    pool.pW = poolFilterType.getDimSize(1);

    auto getValues = [](DenseIntElementsAttr attr, int64_t& h, int64_t& w) {
      if (attr) {
        auto values = attr.getValues<int64_t>();
        h = values[0];
        w = values[1];
      } else {
        h = 1;
        w = 1;
      }
    };

    getValues(convOp.getStrides(), conv.strideH, conv.strideW);
    getValues(convOp.getDilations(), conv.dilationH, conv.dilationW);
    getValues(poolOp.getStrides(), pool.strideH, pool.strideW);
    getValues(poolOp.getDilations(), pool.dilationH, pool.dilationW);

    // Check for trailing division/multiplication (average pooling)
    std::optional<APFloat> scaleVal;
    Operation* divOrMulOp = nullptr;
    bool foldDivision = false;

    if (isa<FloatType>(elementType)) {
      auto floatType = cast<FloatType>(elementType);
      if (poolOp->hasOneUse()) {
        Operation* user = *poolOp->getUsers().begin();
        auto scaleInfoOr = matchScalingFactor(user, poolOp.getResult(0),
                                              floatType.getFloatSemantics());
        if (succeeded(scaleInfoOr)) {
          scaleVal = scaleInfoOr->scale;
          divOrMulOp = scaleInfoOr->op;
          foldDivision = true;
        }
      }
    }

    // Fuse filters
    DenseElementsAttr fusedAttr =
        fuseConv2DPoolingFilters(denseAttr, conv, pool, scaleVal);
    if (!fusedAttr) {
      return rewriter.notifyMatchFailure(poolOp, "failed to fuse filters");
    }

    Value newFilter =
        arith::ConstantOp::create(rewriter, poolOp.getLoc(), fusedAttr);

    // Rewrite IR
    auto effStridesAttr = rewriter.getI64TensorAttr(
        {conv.strideH * pool.strideH, conv.strideW * pool.strideW});
    auto effDilationsAttr = rewriter.getI64TensorAttr({1, 1});

    // Apply pooling to the (usually cleartext) conv initializer
    Value pooledInit =
        linalg::PoolingNchwSumOp::create(
            rewriter, poolOp.getLoc(), poolOutputType,
            ValueRange{convOp.getOutputs()[0], poolOp.getInputs()[1]},
            ValueRange{poolOp.getOutputs()[0]}, poolOp.getStrides(),
            poolOp.getDilations())
            .getResult(0);

    Value initForConv = pooledInit;
    if (foldDivision) {
      IRMapping mapping;
      mapping.map(poolOp.getResult(0), pooledInit);
      Operation* clonedOp = rewriter.clone(*divOrMulOp, mapping);
      initForConv = clonedOp->getResult(0);
    }

    Value fusedConv =
        linalg::Conv2DNchwFchwOp::create(
            rewriter, poolOp.getLoc(), poolOutputType,
            ValueRange{convOp.getInputs()[0], newFilter},
            ValueRange{initForConv}, effStridesAttr, effDilationsAttr)
            .getResult(0);

    if (foldDivision) {
      rewriter.replaceOp(divOrMulOp, fusedConv);
    } else {
      rewriter.replaceOp(poolOp, fusedConv);
    }

    return success();
  }
};

static SmallVector<int64_t> getBroadcastDimensions(AffineMap map,
                                                   int64_t numDims) {
  llvm::SmallDenseSet<unsigned> usedDims;
  for (auto expr : map.getResults()) {
    if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
      usedDims.insert(dimExpr.getPosition());
    }
  }
  SmallVector<int64_t> addedDims;
  for (int i = 0; i < numDims; ++i) {
    if (usedDims.find(i) == usedDims.end()) {
      addedDims.push_back(i);
    }
  }
  return addedDims;
}

/// A rewrite pattern that materializes broadcasts for broadcasting operands in
/// linalg.generic ops with parallel iterators.
///
/// This pattern matches linalg.generic ops where all iterator types are
/// parallel, and at least one operand has a broadcasting indexing map (i.e.,
/// the map drops dimensions, mapping a larger iteration space to a smaller
/// operand space). It creates a linalg.broadcast op for each such operand to
/// materialize the broadcast, making the operand match the output shape.
/// This allows subsequent patterns (like LinalgGenericToElementwise) to convert
/// the op to elementwise operations.
struct MaterializeBroadcasts : public OpRewritePattern<linalg::GenericOp> {
 public:
  MaterializeBroadcasts(MLIRContext* context)
      : OpRewritePattern<linalg::GenericOp>(context) {}

  LogicalResult matchAndRewrite(linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    // Only handle ops with multiple inputs to avoid infinite loops when
    // materializing broadcasts. Single-input broadcast ops don't need to be
    // converted to elementwise ops.
    if (genericOp.getNumDpsInputs() <= 1) return failure();

    for (auto iteratorType : genericOp.getIteratorTypesArray()) {
      if (iteratorType != utils::IteratorType::parallel) {
        return failure();
      }
    }

    auto indexingMaps = genericOp.getIndexingMapsArray();
    bool madeChanges = false;
    SmallVector<Value> newInputs;
    SmallVector<AffineMap> newMaps;

    int64_t numDims = genericOp.getNumLoops();

    for (int64_t i = 0; i < genericOp.getNumDpsInputs(); ++i) {
      OpOperand* operand = genericOp.getDpsInputOperand(i);
      AffineMap map = indexingMaps[i];
      Value value = operand->get();

      if (map.isIdentity()) {
        newInputs.push_back(value);
        newMaps.push_back(map);
        continue;
      }

      if (map.getNumResults() < numDims) {
        madeChanges = true;
        auto materializedValue = materializeBroadcastForOperand(
            rewriter, genericOp, value, map, numDims);
        if (failed(materializedValue)) {
          return failure();
        }
        newInputs.push_back(*materializedValue);
        newMaps.push_back(rewriter.getMultiDimIdentityMap(numDims));
      } else {
        newInputs.push_back(value);
        newMaps.push_back(map);
      }
    }

    if (!madeChanges) return failure();

    for (int64_t i = 0; i < genericOp.getNumDpsInits(); ++i) {
      newMaps.push_back(indexingMaps[genericOp.getNumDpsInputs() + i]);
    }

    auto newGenericOp = linalg::GenericOp::create(
        rewriter, genericOp.getLoc(), genericOp.getResultTypes(), newInputs,
        genericOp.getDpsInits(), newMaps, genericOp.getIteratorTypesArray());

    rewriter.inlineRegionBefore(genericOp.getRegion(), newGenericOp.getRegion(),
                                newGenericOp.getRegion().begin());
    rewriter.replaceOp(genericOp, newGenericOp.getResults());

    return success();
  }

 private:
  LogicalResult tryCollapseUnitDims(PatternRewriter& rewriter, Location loc,
                                    Value& value, AffineMap& map,
                                    int64_t targetRank) const {
    auto inputType = cast<RankedTensorType>(value.getType());
    if (inputType.getRank() <= targetRank) return success();

    SmallVector<int64_t> dimsToDrop;
    for (unsigned j = 0; j < map.getNumResults(); ++j) {
      auto expr = map.getResult(j);
      if (auto constExpr = dyn_cast<AffineConstantExpr>(expr)) {
        if (inputType.getShape()[j] == 1) {
          dimsToDrop.push_back(j);
        }
      }
    }

    int64_t newRank = inputType.getRank() - dimsToDrop.size();
    if (dimsToDrop.empty() || newRank > targetRank) {
      return failure();
    }

    auto reassociation =
        getReassociationForReshapeAtDim(inputType.getRank(), dimsToDrop);

    SmallVector<int64_t> targetShape;
    for (int64_t k = 0; k < inputType.getRank(); ++k) {
      if (!llvm::is_contained(dimsToDrop, k)) {
        targetShape.push_back(inputType.getShape()[k]);
      }
    }

    auto collapsedType =
        RankedTensorType::get(targetShape, inputType.getElementType());

    auto collapseOp = tensor::CollapseShapeOp::create(
        rewriter, loc, collapsedType, value, reassociation);

    value = collapseOp.getResult();
    map = map.dropResults(dimsToDrop);
    return success();
  }

  FailureOr<Value> materializeBroadcastForOperand(PatternRewriter& rewriter,
                                                  linalg::GenericOp genericOp,
                                                  Value value, AffineMap map,
                                                  int64_t numDims) const {
    SmallVector<int64_t> addedDims = getBroadcastDimensions(map, numDims);
    int64_t targetRank = numDims - addedDims.size();

    if (failed(tryCollapseUnitDims(rewriter, genericOp.getLoc(), value, map,
                                   targetRank))) {
      return failure();
    }

    auto refOutput = genericOp.getDpsInitOperand(0)->get();
    auto refOutputType = cast<RankedTensorType>(refOutput.getType());
    auto inputType = cast<RankedTensorType>(value.getType());

    auto emptyOp = tensor::EmptyOp::create(rewriter, genericOp.getLoc(),
                                           refOutputType.getShape(),
                                           inputType.getElementType());

    auto broadcastOp = linalg::BroadcastOp::create(
        rewriter, genericOp.getLoc(), value, emptyOp.getResult(), addedDims);

    return broadcastOp.getResults()[0];
  }
};

struct DropCfAssertInLinalg : public OpRewritePattern<linalg::GenericOp> {
 public:
  DropCfAssertInLinalg(MLIRContext* context)
      : OpRewritePattern<linalg::GenericOp>(context) {}

  LogicalResult matchAndRewrite(linalg::GenericOp genericOp,
                                PatternRewriter& rewriter) const override {
    bool madeChanges = false;
    auto* body = genericOp.getBody();
    for (auto& op : llvm::make_early_inc_range(body->getOperations())) {
      if (auto assertOp = dyn_cast<cf::AssertOp>(op)) {
        rewriter.eraseOp(assertOp);
        madeChanges = true;
      }
    }
    if (madeChanges) return success();
    return failure();
  }
};

// Rewrites a linalg.conv_1d_ncw_fcw operation with dilation > 1 into an
// equivalent dilation=1 convolution This materializes the filter to insert
// `dilation-1` zeros between the filter entries See
// https://github.com/vdumoulin/conv_arithmetic/blob/af6f818b0bb396c26da79899554682a8a499101d/gif/dilation.gif
// for a visualization of dilation
struct UndilateConv1DNcwFcw
    : public OpRewritePattern<mlir::linalg::Conv1DNcwFcwOp> {
 public:
  UndilateConv1DNcwFcw(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::Conv1DNcwFcwOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::Conv1DNcwFcwOp convOp,
                                PatternRewriter& rewriter) const override {
    auto dilations = convOp.getDilations();
    if (!dilations)
      return rewriter.notifyMatchFailure(convOp, "no dilations attribute");
    int64_t d = *dilations.getValues<int64_t>().begin();

    if (d == 1) return rewriter.notifyMatchFailure(convOp, "already undilated");

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    auto filterTy = cast<RankedTensorType>(filter.getType());
    if (!filterTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convOp, "dynamic filter shape");

    // filter is (F, C, KW); dilation acts on KW. New KW' = d*(KW-1) + 1.
    ArrayRef<int64_t> shape = filterTy.getShape();
    int64_t f = shape[0], c = shape[1], kw = shape[2];
    int64_t newKw = d * (kw - 1) + 1;
    Type eltTy = filterTy.getElementType();
    auto newFilterTy = filterTy.clone({f, c, newKw});

    TypedAttr constAttr;
    if (!matchPattern(filter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(convOp, "filter must be a constant");

    auto denseAttr = dyn_cast<DenseElementsAttr>(constAttr);

    // handle denseResource
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(convOp,
                                           "filter too large to undilate");
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          convOp, "filter constant must be a dense elements attribute");

    SmallVector<Attribute> values(f * c * newKw, rewriter.getZeroAttr(eltTy));
    auto inputValues = denseAttr.getValues<Attribute>();
    for (int64_t fi = 0; fi < f; ++fi) {
      for (int64_t ci = 0; ci < c; ++ci) {
        for (int64_t ki = 0; ki < kw; ++ki) {
          int64_t src = fi * (c * kw) + ci * kw + ki;
          int64_t dst = fi * (c * newKw) + ci * newKw + ki * d;
          values[dst] = inputValues[src];
        }
      }
    }
    Value newFilter = arith::ConstantOp::create(
        rewriter, convOp.getLoc(), DenseElementsAttr::get(newFilterTy, values));

    rewriter.replaceOpWithNewOp<linalg::Conv1DNcwFcwOp>(
        convOp, convOp.getResultTypes(), ValueRange{input, newFilter},
        ValueRange{convOp.getDpsInits()[0]}, convOp.getStrides(),
        rewriter.getI64TensorAttr({1}));
    return success();
  }
};

// Rewrites a linalg.conv_2d_nchw_fchw operation with dilation > 1 into an
// equivalent dilation=1 convolution This materializes the filter to insert
// `dilation-1` zeros between the filter entries See
// https://github.com/vdumoulin/conv_arithmetic/blob/af6f818b0bb396c26da79899554682a8a499101d/gif/dilation.gif
// for a visualization of dilation
struct UndilateConv2DNchwFchw
    : public OpRewritePattern<mlir::linalg::Conv2DNchwFchwOp> {
 public:
  UndilateConv2DNchwFchw(MLIRContext* context)
      : OpRewritePattern<mlir::linalg::Conv2DNchwFchwOp>(context) {}

  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::linalg::Conv2DNchwFchwOp convOp,
                                PatternRewriter& rewriter) const override {
    auto dilations = convOp.getDilations();
    if (!dilations)
      return rewriter.notifyMatchFailure(convOp, "no dilations attribute");
    SmallVector<int64_t> dilationValues =
        llvm::to_vector(dilations.getValues<int64_t>());

    int64_t dh = dilationValues[0];
    int64_t dw =
        (dilationValues.size() > 1) ? dilationValues[1] : dilationValues[0];

    if (dh == 1 && dw == 1)
      return rewriter.notifyMatchFailure(convOp, "already undilated");

    Value input = convOp.getInputs()[0];
    Value filter = convOp.getInputs()[1];
    auto filterTy = cast<RankedTensorType>(filter.getType());
    if (!filterTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convOp, "dynamic filter shape");

    // filter is (F, C, KH, KW); dilation acts on (KH, KW).
    // New KH' = dh*(KH-1) + 1 and KW' = dw*(KW-1) + 1.
    ArrayRef<int64_t> shape = filterTy.getShape();
    int64_t f = shape[0], c = shape[1], kh = shape[2], kw = shape[3];
    int64_t newKh = dh * (kh - 1) + 1;
    int64_t newKw = dw * (kw - 1) + 1;
    Type eltTy = filterTy.getElementType();
    auto newFilterTy = filterTy.clone({f, c, newKh, newKw});

    TypedAttr constAttr;
    if (!matchPattern(filter, m_Constant(&constAttr)))
      return rewriter.notifyMatchFailure(convOp, "filter must be a constant");

    auto denseAttr = dyn_cast<DenseElementsAttr>(constAttr);

    // handle denseResource
    if (auto denseResourceAttr =
            dyn_cast<DenseResourceElementsAttr>(constAttr)) {
      const auto data = denseResourceAttr.getData();
      // Limit size to avoid huge constants in IR.
      if (data.size() > 1024 * 1024)
        return rewriter.notifyMatchFailure(convOp,
                                           "filter too large to undilate");
      denseAttr = DenseElementsAttr::getFromRawBuffer(
          denseResourceAttr.getType(), data);
    }
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          convOp, "filter constant must be a dense elements attribute");

    SmallVector<Attribute> values(f * c * newKh * newKw,
                                  rewriter.getZeroAttr(eltTy));
    auto inputValues = denseAttr.getValues<Attribute>();
    for (int64_t fi = 0; fi < f; ++fi) {
      for (int64_t ci = 0; ci < c; ++ci) {
        for (int64_t khi = 0; khi < kh; ++khi) {
          for (int64_t kwi = 0; kwi < kw; ++kwi) {
            int64_t src = ((fi * c + ci) * kh + khi) * kw + kwi;
            int64_t dst = ((fi * c + ci) * newKh + khi * dh) * newKw + kwi * dw;
            values[dst] = inputValues[src];
          }
        }
      }
    }
    Value newFilter = arith::ConstantOp::create(
        rewriter, convOp.getLoc(), DenseElementsAttr::get(newFilterTy, values));

    rewriter.replaceOpWithNewOp<linalg::Conv2DNchwFchwOp>(
        convOp, convOp.getResultTypes(), ValueRange{input, newFilter},
        ValueRange{convOp.getDpsInits()[0]}, convOp.getStrides(),
        rewriter.getI64TensorAttr({1, 1}));
    return success();
  }
};

// If `value` is `x` scaled by a constant slope `a`, either as an arith.mulf or
// as a linalg.generic whose body is a single mulf of `x` and a broadcast
// constant (torch's PReLU weight), returns the op computing it.
static Operation* getConstantScaleOf(Value value, Value x) {
  Operation* op = value.getDefiningOp();
  if (!op) return nullptr;

  if (auto mul = dyn_cast<arith::MulFOp>(op)) {
    Value other = mul.getLhs() == x   ? mul.getRhs()
                  : mul.getRhs() == x ? mul.getLhs()
                                      : nullptr;
    return other && other != x && matchPattern(other, m_Constant()) ? op
                                                                    : nullptr;
  }

  auto generic = dyn_cast<linalg::GenericOp>(op);
  if (!generic || !generic.hasPureTensorSemantics() ||
      generic.getNumDpsInputs() != 2 || generic.getNumResults() != 1 ||
      generic.getNumParallelLoops() != generic.getNumLoops() ||
      !generic.getMatchingIndexingMap(generic.getDpsInitOperand(0))
           .isIdentity())
    return nullptr;
  Block* body = generic.getBody();
  if (body->getOperations().size() != 2) return nullptr;
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  auto mul = yield.getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!mul || &body->front() != mul.getOperation()) return nullptr;
  if (!llvm::is_contained({mul.getLhs(), mul.getRhs()}, body->getArgument(0)) ||
      !llvm::is_contained({mul.getLhs(), mul.getRhs()}, body->getArgument(1)))
    return nullptr;
  bool sawX = false;
  bool sawConstant = false;
  for (OpOperand* input : generic.getDpsInputOperands()) {
    AffineMap map = generic.getMatchingIndexingMap(input);
    if (input->get() == x && map.isIdentity()) {
      sawX = true;
    } else if (input->get() != x && matchPattern(input->get(), m_Constant())) {
      sawConstant = true;
    } else {
      return nullptr;
    }
  }
  return sawX && sawConstant ? op : nullptr;
}

// Rewrites a PReLU, select(x > 0, x, a * x) or select(x < 0, a * x, x) for a
// constant slope a (scalar or tensor), as
//   relu(x) + a * (x - relu(x)),
// so that it is approximated through ReLU (as max(x, 0)), which is continuous,
// rather than as a select on the discontinuous step x > 0. This matches the
// lowered form of LeakyReLU (max(x, 0) + a * min(x, 0) with min(x, 0) =
// x - max(x, 0)) and only multiplies by `a` once. torch exports the
// comparison, the scaling, and the select as separate linalg.generic ops; by
// the time this pattern applies, the comparison and select are elementwise
// tensor ops. a * (x - relu(x)) is computed by cloning the op computing a * x,
// so a per-channel slope works too.
struct RewritePReluAsRelu : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter& rewriter) const override {
    auto cmp = op.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp) return rewriter.notifyMatchFailure(op, "condition is not cmpf");
    if (!isa<FloatType>(getElementTypeOrSelf(op.getType())))
      return rewriter.notifyMatchFailure(op, "requires float type");

    auto isZero = [](Value v) { return matchPattern(v, m_AnyZeroFloat()); };
    // Match either:
    //   select(x > 0, x, a * x) / select(0 < x, x, a * x)
    //   select(x < 0, a * x, x) / select(0 > x, a * x, x)
    Value x, scaledVal;
    switch (cmp.getPredicate()) {
      case arith::CmpFPredicate::OGT:
      case arith::CmpFPredicate::OGE:
      case arith::CmpFPredicate::UGT:
      case arith::CmpFPredicate::UGE:
        if (cmp.getLhs() == op.getTrueValue() && isZero(cmp.getRhs())) {
          x = op.getTrueValue();
          scaledVal = op.getFalseValue();
        } else if (isZero(cmp.getLhs()) && cmp.getRhs() == op.getFalseValue()) {
          x = op.getFalseValue();
          scaledVal = op.getTrueValue();
        }
        break;
      case arith::CmpFPredicate::OLT:
      case arith::CmpFPredicate::OLE:
      case arith::CmpFPredicate::ULT:
      case arith::CmpFPredicate::ULE:
        if (isZero(cmp.getLhs()) && cmp.getRhs() == op.getTrueValue()) {
          x = op.getTrueValue();
          scaledVal = op.getFalseValue();
        } else if (cmp.getLhs() == op.getFalseValue() && isZero(cmp.getRhs())) {
          x = op.getFalseValue();
          scaledVal = op.getTrueValue();
        }
        break;
      default:
        break;
    }
    if (!x)
      return rewriter.notifyMatchFailure(op, "condition is not x > 0 or x < 0");

    Operation* scale = getConstantScaleOf(scaledVal, x);
    if (!scale)
      return rewriter.notifyMatchFailure(op,
                                         "scaled branch is not a constant * x");

    Location loc = op.getLoc();
    Value zero = arith::ConstantOp::create(
        rewriter, loc, cast<TypedAttr>(rewriter.getZeroAttr(x.getType())));
    auto relu = arith::MaximumFOp::create(rewriter, loc, x, zero);
    for (StringRef name : {"domain_lower", "domain_upper", "degree"}) {
      if (Attribute attr = op->getAttr(name))
        relu->setAttr(name, attr);
      else if (Attribute attr = cmp->getAttr(name))
        relu->setAttr(name, attr);
    }
    Value neg = arith::SubFOp::create(rewriter, loc, x, relu.getResult());
    IRMapping mapping;
    mapping.map(x, neg);
    Value scaledNeg = rewriter.clone(*scale, mapping)->getResult(0);
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, relu.getResult(), scaledNeg);
    return success();
  }
};

/// Rewrites a 2D convolution or pooling op whose window and output both have a
/// size-1 spatial dimension as the corresponding 1D op.
///
/// This arises because torch-mlir lowers a 1D pool as a 2D pool over an
/// expanded unit dimension (with strides [1, s]). An average pool is first
/// turned into a conv_2d by RewriteAvgPoolAsConv2D, so that the trailing
/// average pooling division is folded into the kernel, and the conv_2d is then
/// downscaled. A max pool is downscaled directly, so that
/// RewriteMaxPoolAsSelectionConvs can apply to it.
template <typename OpTy>
struct DownscaleSizeOneWindowed2DOp : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter& rewriter) const override {
    if (!op.hasPureTensorSemantics()) return failure();
    auto inputType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
    auto filterType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
    auto outputType = dyn_cast<RankedTensorType>(op.getOutputs()[0].getType());
    if (!inputType || !filterType || !outputType || inputType.getRank() != 4 ||
        outputType.getRank() != 4 || filterType.getRank() < 2)
      return failure();

    // Upstream linalg::downscaleSizeOneWindowedConvolution only checks that
    // filter/window and output spatial sizes are 1, and unconditionally picks H
    // first when both H and W qualify, before emitting a rank-reducing
    // tensor.extract_slice of the input. Guard with the same H-first priority
    // so we only downscale when the dropped input spatial dim is statically 1.
    int64_t filterRank = filterType.getRank();
    bool canRemoveH = filterType.getDimSize(filterRank - 2) == 1 &&
                      outputType.getDimSize(2) == 1;
    bool canRemoveW = filterType.getDimSize(filterRank - 1) == 1 &&
                      outputType.getDimSize(3) == 1;
    if (!canRemoveH && !canRemoveW) return failure();
    unsigned droppedSpatialDim = canRemoveH ? 2 : 3;
    if (inputType.getDimSize(droppedSpatialDim) != 1) return failure();

    return linalg::downscaleSizeOneWindowedConvolution(
        rewriter, cast<linalg::LinalgOp>(op.getOperation()));
  }
};

// Whether `value` is a splat of -inf, the identity of max, either as a constant
// or as a linalg.fill of a constant.
static bool isNegInfSplat(Value value) {
  APFloat splat(0.0);
  if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
    if (!matchPattern(fill.getInputs()[0], m_ConstantFloat(&splat)))
      return false;
  } else {
    DenseFPElementsAttr attr;
    if (!matchPattern(value, m_Constant(&attr)) || !attr.isSplat())
      return false;
    splat = attr.getSplatValue<APFloat>();
  }
  return splat.isInfinity() && splat.isNegative();
}

/// Rewrites a 1D max pool as an elementwise max over "selection" convolutions,
/// one per window offset. The selection convolution for window offset t has a
/// kernel that is 1 at (f, f, t) and 0 elsewhere, so with the pool's strides
/// and dilations its output at o is the input at o * stride + t * dilation.
/// The elementwise maxima are then approximated by PolynomialApproximation
/// (via max(a, b) = a + relu(b - a)), and the convolutions are linear kernels
/// that layout propagation supports.
///
/// The maxima are combined in a balanced tree to minimize multiplicative
/// depth. A window of k elements costs k convolutions and k - 1 maxima.
///
/// Requires the pool's init to be -inf (as exported by torch), so that it can
/// be dropped. A max pool whose input is a tensor.pad with a nonzero padding
/// value is left alone so that ZeroPadNonNegativeMaxPoolInput can first try to
/// rewrite the padding to zero.
struct RewriteMaxPoolAsSelectionConvs
    : public OpRewritePattern<linalg::PoolingNcwMaxOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::PoolingNcwMaxOp poolOp,
                                PatternRewriter& rewriter) const override {
    if (!poolOp.hasPureTensorSemantics())
      return rewriter.notifyMatchFailure(poolOp, "requires tensor semantics");
    Value input = poolOp.getInputs()[0];
    auto inputTy = dyn_cast<RankedTensorType>(input.getType());
    auto windowTy = dyn_cast<RankedTensorType>(poolOp.getInputs()[1].getType());
    auto outputTy = dyn_cast<RankedTensorType>(poolOp.getResultTypes()[0]);
    if (!inputTy || !windowTy || !outputTy || !inputTy.hasStaticShape() ||
        !windowTy.hasStaticShape() || !outputTy.hasStaticShape())
      return rewriter.notifyMatchFailure(poolOp, "requires static shapes");
    int64_t windowSize = windowTy.getNumElements();
    if (windowSize <= 0)
      return rewriter.notifyMatchFailure(poolOp, "requires non-empty window");
    if (!isa<FloatType>(outputTy.getElementType()))
      return rewriter.notifyMatchFailure(poolOp, "requires float elements");
    if (!isNegInfSplat(poolOp.getOutputs()[0]))
      return rewriter.notifyMatchFailure(poolOp, "requires a -inf init");
    // Peel view/slice ops (such as the rank-reducing tensor.extract_slice
    // inserted by DownscaleSizeOneWindowed2DOp, or reshape/cast ops) to check
    // whether the input comes from a tensor.pad with a nonzero padding value.
    Value cursor = input;
    while (Operation* def = cursor.getDefiningOp()) {
      if (auto pad = dyn_cast<tensor::PadOp>(def)) {
        APFloat padValue(0.0);
        Value padConstant = pad.getConstantPaddingValue();
        if (!padConstant ||
            !matchPattern(padConstant, m_ConstantFloat(&padValue)) ||
            !padValue.isZero())
          return rewriter.notifyMatchFailure(
              poolOp, "input has a nonzero padding value");
        break;
      }
      if (isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
              tensor::CollapseShapeOp, tensor::CastOp>(def)) {
        cursor = def->getOperand(0);
        continue;
      }
      break;
    }

    Location loc = poolOp.getLoc();
    Type eltTy = outputTy.getElementType();
    int64_t c = inputTy.getDimSize(1);
    SmallVector<int64_t> kernelShape{c, c};
    llvm::append_range(kernelShape, windowTy.getShape());
    auto kernelTy = RankedTensorType::get(kernelShape, eltTy);
    Attribute zeroAttr = rewriter.getZeroAttr(eltTy);
    Attribute oneAttr = rewriter.getOneAttr(eltTy);
    Value zeroInit = arith::ConstantOp::create(
        rewriter, loc, DenseElementsAttr::get(outputTy, zeroAttr));

    SmallVector<Value> selected;
    for (int64_t offset = 0; offset < windowSize; ++offset) {
      SmallVector<Attribute> values(c * c * windowSize, zeroAttr);
      for (int64_t f = 0; f < c; ++f) {
        values[(f * c + f) * windowSize + offset] = oneAttr;
      }
      Value kernel = arith::ConstantOp::create(
          rewriter, loc, DenseElementsAttr::get(kernelTy, values));
      selected.push_back(linalg::Conv1DNcwFcwOp::create(
                             rewriter, loc, outputTy, ValueRange{input, kernel},
                             ValueRange{zeroInit}, poolOp.getStrides(),
                             poolOp.getDilations())
                             .getResult(0));
    }

    while (selected.size() > 1) {
      SmallVector<Value> next;
      for (size_t i = 0; i + 1 < selected.size(); i += 2) {
        next.push_back(arith::MaximumFOp::create(rewriter, loc, selected[i],
                                                 selected[i + 1]));
      }
      if (selected.size() % 2 == 1) next.push_back(selected.back());
      selected = std::move(next);
    }

    rewriter.replaceOp(poolOp, selected.front());
    return success();
  }
};

struct LinalgCanonicalizations
    : public impl::LinalgCanonicalizationsBase<LinalgCanonicalizations> {
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto* module = getOperation();

    RewritePatternSet patterns(context);
    patterns.add<
        BroadcastToExpandShape, DropCfAssertInLinalg, FoldBroadcastExtractSlice,
        FoldConstantBroadcast, FoldConstantFill, FoldConstantLinalgTranspose,
        FuseConv2DPooling, LinalgGenericToElementwise, LinalgMapToElementwise,
        MaterializeBroadcasts, RewriteAvgPoolAsConv1D, RewriteAvgPoolAsConv2D,
        RewriteMaxPoolAsSelectionConvs, RewritePReluAsRelu,
        RewriteTransposedMatvec, RewriteTransposedVecmat, UndilateConv1DNcwFcw,
        UndilateConv2DNchwFchw, ZeroPadNonNegativeMaxPoolInput>(context);

    patterns.add<DownscaleSizeOneWindowed2DOp<linalg::Conv2DNchwFchwOp>,
                 DownscaleSizeOneWindowed2DOp<linalg::PoolingNchwMaxOp>>(
        context);
    mlir::linalg::populateDecomposeProjectedPermutationPatterns(patterns);

    // TODO (#1221): Investigate whether folding (default: on) can be skipped
    // here.
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

}  // namespace heir
}  // namespace mlir
