#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallSet.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"        // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"          // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

#define GET_OP_CLASSES
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.cpp.inc"

namespace mlir::heir::cerium_gpu {
namespace {

LogicalResult verifyLimbAndPartitionAttrs(
    Operation* op, ShapedType outType,
    std::optional<ArrayRef<int32_t>> limbIndices,
    std::optional<int32_t> partitionId, std::optional<int32_t> partitionSize) {
  if (limbIndices) {
    int64_t dim0 = outType.getDimSize(0);
    if (!ShapedType::isDynamic(dim0) &&
        static_cast<int64_t>(limbIndices->size()) != dim0) {
      return op->emitOpError("limb_indices length (")
             << limbIndices->size() << ") must match dim 0 of out (" << dim0
             << ")";
    }

    int64_t maxLimbs = -1;
    if (auto mod = op->getParentOfType<ModuleOp>()) {
      if (auto params = mod->getAttrOfType<ParamsAttr>(
              CeriumGPUDialect::kCeriumGpuParamsAttr)) {
        maxLimbs = static_cast<int64_t>(params.getNumLimbs());
      }
    }

    for (int32_t idx : *limbIndices) {
      if (idx < 0) {
        return op->emitOpError(
                   "limb_indices entries must be non-negative, got ")
               << idx;
      }
      if (maxLimbs >= 0 && idx >= maxLimbs) {
        return op->emitOpError("limb_indices entry ")
               << idx << " is out of bounds for module cerium_gpu.params ("
               << maxLimbs << " primes)";
      }
    }
  }

  if (partitionSize && *partitionSize < 1) {
    return op->emitOpError("partition_size must be >= 1, got ")
           << *partitionSize;
  }
  if (partitionId) {
    if (*partitionId < 0) {
      return op->emitOpError("partition_id must be >= 0, got ") << *partitionId;
    }
    if (partitionSize && *partitionId >= *partitionSize) {
      return op->emitOpError("partition_id (")
             << *partitionId << ") must be < partition_size (" << *partitionSize
             << ")";
    }
  }

  return success();
}

template <typename OpTy>
LogicalResult verifyElementwisePolyOp(OpTy op) {
  auto outType = ::llvm::cast<ShapedType>(op.getOut().getType());
  return verifyLimbAndPartitionAttrs(op.getOperation(), outType,
                                     op.getLimbIndices(), op.getPartitionId(),
                                     op.getPartitionSize());
}

}  // namespace

LogicalResult AddOp::verify() { return verifyElementwisePolyOp(*this); }

LogicalResult SubOp::verify() { return verifyElementwisePolyOp(*this); }

LogicalResult MulOp::verify() { return verifyElementwisePolyOp(*this); }

LogicalResult NegOp::verify() { return verifyElementwisePolyOp(*this); }

LogicalResult MulPlainOp::verify() { return verifyElementwisePolyOp(*this); }

LogicalResult MulPeriodicOp::verify() {
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  auto ptType = ::llvm::cast<ShapedType>(getPt().getType());
  int64_t outLimbs = outType.getDimSize(0);
  int64_t ptLimbs = ptType.getDimSize(0);
  if (!ShapedType::isDynamic(outLimbs) && !ShapedType::isDynamic(ptLimbs) &&
      outLimbs != ptLimbs) {
    return emitOpError("periodic plaintext limb count (")
           << ptLimbs << ") must match out limb count (" << outLimbs << ")";
  }

  int64_t degree = outType.getDimSize(1);
  int32_t period = getPeriod();
  int64_t maxPeriod = ShapedType::isDynamic(degree) ? 0 : (degree / 2);
  if (period < 1 || !llvm::isPowerOf2_64(static_cast<uint64_t>(period)) ||
      (!ShapedType::isDynamic(degree) && period > maxPeriod)) {
    return emitOpError("period (")
           << period << ") must be a power of 2 in [1, " << maxPeriod << "]";
  }

  int64_t ptLen = ptType.getDimSize(1);
  int64_t expectedPtLen = 2 * static_cast<int64_t>(period);
  if (!ShapedType::isDynamic(ptLen) && ptLen != expectedPtLen) {
    return emitOpError("periodic plaintext length (")
           << ptLen << ") must equal 2 * period (" << expectedPtLen << ")";
  }

  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult MulScalarOp::verify() {
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  auto scalarType = ::llvm::cast<ShapedType>(getScalar().getType());
  int64_t outLimbs = outType.getDimSize(0);
  int64_t scalarLimbs = scalarType.getDimSize(0);
  if (!ShapedType::isDynamic(outLimbs) && !ShapedType::isDynamic(scalarLimbs) &&
      outLimbs != scalarLimbs) {
    return emitOpError("scalar limb count (")
           << scalarLimbs << ") must match out limb count (" << outLimbs << ")";
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult AddScalarOp::verify() {
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  auto scalarType = ::llvm::cast<ShapedType>(getScalar().getType());
  int64_t outLimbs = outType.getDimSize(0);
  int64_t scalarLimbs = scalarType.getDimSize(0);
  if (!ShapedType::isDynamic(outLimbs) && !ShapedType::isDynamic(scalarLimbs) &&
      outLimbs != scalarLimbs) {
    return emitOpError("scalar limb count (")
           << scalarLimbs << ") must match out limb count (" << outLimbs << ")";
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult SubScalarOp::verify() {
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  auto scalarType = ::llvm::cast<ShapedType>(getScalar().getType());
  int64_t outLimbs = outType.getDimSize(0);
  int64_t scalarLimbs = scalarType.getDimSize(0);
  if (!ShapedType::isDynamic(outLimbs) && !ShapedType::isDynamic(scalarLimbs) &&
      outLimbs != scalarLimbs) {
    return emitOpError("scalar limb count (")
           << scalarLimbs << ") must match out limb count (" << outLimbs << ")";
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult RescaleOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  int64_t srcLimbs = srcType.getDimSize(0);
  int64_t outLimbs = outType.getDimSize(0);
  int64_t srcDeg = srcType.getDimSize(1);
  int64_t outDeg = outType.getDimSize(1);

  if (srcDeg != outDeg) {
    return emitOpError("rescale src degree (")
           << srcDeg << ") must match out degree (" << outDeg << ")";
  }
  if (!ShapedType::isDynamic(srcLimbs)) {
    if (srcLimbs < 2) {
      return emitOpError("rescale requires src limb count >= 2, got ")
             << srcLimbs;
    }
    if (!ShapedType::isDynamic(outLimbs) && outLimbs != srcLimbs - 1) {
      return emitOpError("rescale out limb count (")
             << outLimbs << ") must equal src limb count - 1 ("
             << (srcLimbs - 1) << ")";
    }
  }

  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      int64_t expectedDegree = static_cast<int64_t>(params.getDegree());
      int64_t maxLimbs = static_cast<int64_t>(params.getNumLimbs());
      if (srcDeg != expectedDegree) {
        return emitOpError("polynomial degree (")
               << srcDeg << ") does not match module cerium_gpu.params degree ("
               << expectedDegree << ")";
      }
      if (!ShapedType::isDynamic(srcLimbs) && srcLimbs > maxLimbs) {
        return emitOpError("src limb count (")
               << srcLimbs << ") exceeds module cerium_gpu.params prime count ("
               << maxLimbs << ")";
      }
    }
  }

  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

static LogicalResult verifyLimbIndexArray(Operation* op, StringRef attrName,
                                          ArrayRef<int32_t> indices,
                                          int64_t expectedDim0,
                                          bool requireNonEmpty,
                                          llvm::SmallSet<int32_t, 16>* outSet);

LogicalResult DoubleRescaleOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  int64_t srcLimbs = srcType.getDimSize(0);
  int64_t outLimbs = outType.getDimSize(0);
  int64_t srcDeg = srcType.getDimSize(1);
  int64_t outDeg = outType.getDimSize(1);

  if (srcDeg != outDeg) {
    return emitOpError("double_rescale src degree (")
           << srcDeg << ") must match out degree (" << outDeg << ")";
  }
  if (!ShapedType::isDynamic(srcLimbs)) {
    if (srcLimbs < 3) {
      return emitOpError("double_rescale requires src limb count >= 3, got ")
             << srcLimbs;
    }
    if (!ShapedType::isDynamic(outLimbs) && outLimbs != srcLimbs - 2) {
      return emitOpError("double_rescale out limb count (")
             << outLimbs << ") must equal src limb count - 2 ("
             << (srcLimbs - 2) << ")";
    }
  }

  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      int64_t expectedDegree = static_cast<int64_t>(params.getDegree());
      int64_t maxLimbs = static_cast<int64_t>(params.getNumLimbs());
      if (srcDeg != expectedDegree) {
        return emitOpError("polynomial degree (")
               << srcDeg << ") does not match module cerium_gpu.params degree ("
               << expectedDegree << ")";
      }
      if (!ShapedType::isDynamic(srcLimbs) && srcLimbs > maxLimbs) {
        return emitOpError("src limb count (")
               << srcLimbs << ") exceeds module cerium_gpu.params prime count ("
               << maxLimbs << ")";
      }
    }
  }

  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult BootstrapModRaiseOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getC0().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  int64_t srcLimbs = srcType.getDimSize(0);
  int64_t outLimbs = outType.getDimSize(0);
  int64_t srcDeg = srcType.getDimSize(1);
  int64_t outDeg = outType.getDimSize(1);

  if (srcDeg != outDeg) {
    return emitOpError("bootstrap_mod_raise src degree (")
           << srcDeg << ") must match out degree (" << outDeg << ")";
  }
  if (!ShapedType::isDynamic(srcLimbs) && srcLimbs != 2) {
    return emitOpError("bootstrap_mod_raise requires src limb count == 2, got ")
           << srcLimbs;
  }
  int32_t targetLimbs = static_cast<int32_t>(getTargetLimbs());
  if (targetLimbs <= 0) {
    return emitOpError("bootstrap_mod_raise target_limbs must be > 0, got ")
           << targetLimbs;
  }
  if (!ShapedType::isDynamic(outLimbs) && outLimbs != targetLimbs) {
    return emitOpError("bootstrap_mod_raise target_limbs (")
           << targetLimbs << ") must match out limb count (" << outLimbs << ")";
  }
  if (auto srcIndices = getSrcLimbIndices()) {
    if (failed(verifyLimbIndexArray(getOperation(), "src_limb_indices",
                                    *srcIndices, srcLimbs,
                                    /*requireNonEmpty=*/true, nullptr))) {
      return failure();
    }
  }
  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      int64_t expectedDegree = static_cast<int64_t>(params.getDegree());
      int64_t maxLimbs = static_cast<int64_t>(params.getNumLimbs());
      int64_t auxStart = static_cast<int64_t>(params.getAuxStart());
      if (srcDeg != expectedDegree) {
        return emitOpError("polynomial degree (")
               << srcDeg << ") does not match module cerium_gpu.params degree ("
               << expectedDegree << ")";
      }
      if (static_cast<int64_t>(targetLimbs) > auxStart ||
          static_cast<int64_t>(targetLimbs) + 1 > maxLimbs - 2) {
        return emitOpError("bootstrap_mod_raise target_limbs (")
               << targetLimbs
               << ") exceeds available main/mod-raise prime budget (aux_start="
               << auxStart << ", total_primes=" << maxLimbs << ")";
      }
      if (maxLimbs - auxStart < 2) {
        return emitOpError(
                   "bootstrap_mod_raise requires at least 2 aux primes, got ")
               << (maxLimbs - auxStart);
      }
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

template <typename NttOpTy>
static LogicalResult verifyNttLikeOp(NttOpTy op) {
  auto srcType = ::llvm::cast<ShapedType>(op.getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(op.getOut().getType());
  if (srcType.getShape() != outType.getShape()) {
    return op.emitOpError("src shape (")
           << srcType.getDimSize(0) << "x" << srcType.getDimSize(1)
           << ") must match out shape (" << outType.getDimSize(0) << "x"
           << outType.getDimSize(1) << ")";
  }
  return verifyLimbAndPartitionAttrs(op.getOperation(), outType,
                                     op.getLimbIndices(), op.getPartitionId(),
                                     op.getPartitionSize());
}

LogicalResult InttOp::verify() { return verifyNttLikeOp(*this); }

LogicalResult NttOp::verify() { return verifyNttLikeOp(*this); }

LogicalResult SudOp::verify() {
  auto baseType = ::llvm::cast<ShapedType>(getBase().getType());
  auto dropType = ::llvm::cast<ShapedType>(getDroppedIntt().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());

  if (baseType.getShape() != outType.getShape()) {
    return emitOpError("base shape (")
           << baseType.getDimSize(0) << "x" << baseType.getDimSize(1)
           << ") must match out shape (" << outType.getDimSize(0) << "x"
           << outType.getDimSize(1) << ")";
  }

  if (dropType.getDimSize(1) != outType.getDimSize(1)) {
    return emitOpError("dropped_intt degree (")
           << dropType.getDimSize(1) << ") must match out degree ("
           << outType.getDimSize(1) << ")";
  }

  int64_t maxLimbs = -1;
  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      maxLimbs = static_cast<int64_t>(params.getNumLimbs());
    }
  }

  std::optional<int32_t> droppedOpt = getDroppedLimbIndex();
  std::optional<ArrayRef<int32_t>> divideOpt = getDivideLimbIndices();
  if (droppedOpt.has_value() == divideOpt.has_value()) {
    return emitOpError(
        "must specify exactly one of dropped_limb_index or "
        "divide_limb_indices");
  }

  int64_t dropLimbs = dropType.getDimSize(0);
  if (droppedOpt) {
    if (!ShapedType::isDynamic(dropLimbs) && dropLimbs != 1) {
      return emitOpError("dropped_intt must have 1 limb, got ") << dropLimbs;
    }
    int32_t droppedIdx = *droppedOpt;
    if (droppedIdx < 0) {
      return emitOpError("dropped_limb_index must be non-negative, got ")
             << droppedIdx;
    }
    if (maxLimbs >= 0 && droppedIdx >= maxLimbs) {
      return emitOpError("dropped_limb_index (")
             << droppedIdx
             << ") is out of bounds for module cerium_gpu.params (" << maxLimbs
             << " primes)";
    }
    if (auto limbIndices = getLimbIndices()) {
      for (int32_t idx : *limbIndices) {
        if (idx == droppedIdx) {
          return emitOpError("dropped_limb_index (")
                 << droppedIdx << ") cannot appear in limb_indices";
        }
      }
    }
  } else {
    if (divideOpt->empty()) {
      return emitOpError("divide_limb_indices must be non-empty");
    }
    int64_t baseLimbs = baseType.getDimSize(0);
    if (!ShapedType::isDynamic(dropLimbs) &&
        !ShapedType::isDynamic(baseLimbs) && dropLimbs != baseLimbs) {
      return emitOpError("dropped_intt limb count (")
             << dropLimbs << ") must match base limb count (" << baseLimbs
             << ") when divide_limb_indices is set";
    }
    llvm::SmallSet<int32_t, 16> divSet;
    for (int32_t idx : *divideOpt) {
      if (idx < 0) {
        return emitOpError(
                   "divide_limb_indices entries must be non-negative, got ")
               << idx;
      }
      if (maxLimbs >= 0 && idx >= maxLimbs) {
        return emitOpError("divide_limb_indices entry ")
               << idx << " is out of bounds for module cerium_gpu.params ("
               << maxLimbs << " primes)";
      }
      if (!divSet.insert(idx).second) {
        return emitOpError("duplicate entry in divide_limb_indices: ") << idx;
      }
    }
    if (auto limbIndices = getLimbIndices()) {
      for (int32_t idx : *limbIndices) {
        if (divSet.contains(idx)) {
          return emitOpError("divide_limb_indices entry ")
                 << idx << " cannot appear in limb_indices";
        }
      }
    }
  }

  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

static LogicalResult verifyLimbIndexArray(Operation* op, StringRef attrName,
                                          ArrayRef<int32_t> indices,
                                          int64_t expectedDim0,
                                          bool requireNonEmpty,
                                          llvm::SmallSet<int32_t, 16>* outSet) {
  if (requireNonEmpty && indices.empty()) {
    return op->emitOpError() << attrName << " must be non-empty";
  }
  if (expectedDim0 >= 0 && !ShapedType::isDynamic(expectedDim0) &&
      static_cast<int64_t>(indices.size()) != expectedDim0) {
    return op->emitOpError()
           << attrName << " length (" << indices.size()
           << ") must match limb count (" << expectedDim0 << ")";
  }
  int64_t maxLimbs = -1;
  if (auto mod = op->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      maxLimbs = static_cast<int64_t>(params.getNumLimbs());
    }
  }
  llvm::SmallSet<int32_t, 16> seen;
  for (int32_t idx : indices) {
    if (idx < 0) {
      return op->emitOpError()
             << attrName << " entries must be non-negative, got " << idx;
    }
    if (maxLimbs >= 0 && idx >= maxLimbs) {
      return op->emitOpError()
             << attrName << " entry " << idx
             << " is out of bounds for module cerium_gpu.params (" << maxLimbs
             << " primes)";
    }
    if (!seen.insert(idx).second) {
      return op->emitOpError()
             << "duplicate entry in " << attrName << ": " << idx;
    }
  }
  if (outSet) {
    *outSet = std::move(seen);
  }
  return success();
}

LogicalResult KeySwitchOp::verify() {
  int32_t keyKind = static_cast<int32_t>(getKeyKind());
  if (keyKind < 0) {
    return emitOpError("key_kind must be non-negative, got ") << keyKind;
  }
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      if (outType.getDimSize(1) != static_cast<int64_t>(params.getDegree())) {
        return emitOpError("polynomial degree (")
               << outType.getDimSize(1)
               << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

static LogicalResult verifyRescaleShapeMatch(Operation* op, ShapedType srcType,
                                             ShapedType outType,
                                             int32_t rescaleLevels) {
  StringRef name = op->getName().stripDialect();
  if (rescaleLevels < 0) {
    return op->emitOpError("rescale_levels must be non-negative, got ")
           << rescaleLevels;
  }
  if (srcType.getDimSize(1) != outType.getDimSize(1)) {
    return op->emitOpError()
           << name << " src degree (" << srcType.getDimSize(1)
           << ") must match out degree (" << outType.getDimSize(1) << ")";
  }
  int64_t srcLimbs = srcType.getDimSize(0);
  int64_t outLimbs = outType.getDimSize(0);
  if (!ShapedType::isDynamic(srcLimbs)) {
    if (srcLimbs <= rescaleLevels) {
      return op->emitOpError()
             << name << " src limb count (" << srcLimbs
             << ") must be > rescale_levels (" << rescaleLevels << ")";
    }
    if (!ShapedType::isDynamic(outLimbs) &&
        outLimbs != srcLimbs - rescaleLevels) {
      return op->emitOpError()
             << name << " out limb count (" << outLimbs
             << ") must equal src limb count - rescale_levels ("
             << (srcLimbs - rescaleLevels) << ")";
    }
  }
  return success();
}

LogicalResult RelinearizeOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getD0().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  if (failed(verifyRescaleShapeMatch(getOperation(), srcType, outType,
                                     getRescaleLevels()))) {
    return failure();
  }
  return verifyLimbAndPartitionAttrs(getOperation(), srcType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult BConvOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  if (srcType.getDimSize(1) != outType.getDimSize(1)) {
    return emitOpError("bconv src degree (")
           << srcType.getDimSize(1) << ") must match out degree ("
           << outType.getDimSize(1) << ")";
  }
  llvm::SmallSet<int32_t, 16> srcSet;
  if (failed(verifyLimbIndexArray(getOperation(), "src_limb_indices",
                                  getSrcLimbIndices(), srcType.getDimSize(0),
                                  /*requireNonEmpty=*/true, &srcSet))) {
    return failure();
  }
  llvm::SmallSet<int32_t, 16> dstSet;
  if (failed(verifyLimbIndexArray(getOperation(), "dst_limb_indices",
                                  getDstLimbIndices(), outType.getDimSize(0),
                                  /*requireNonEmpty=*/true, &dstSet))) {
    return failure();
  }
  for (int32_t idx : getDstLimbIndices()) {
    if (srcSet.contains(idx)) {
      return emitOpError(
                 "src_limb_indices and dst_limb_indices must be disjoint, "
                 "found shared limb index ")
             << idx;
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

LogicalResult RsvOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  if (srcType.getDimSize(1) != outType.getDimSize(1)) {
    return emitOpError("rsv src degree (")
           << srcType.getDimSize(1) << ") must match out degree ("
           << outType.getDimSize(1) << ")";
  }
  if (!ShapedType::isDynamic(srcType.getDimSize(0)) &&
      srcType.getDimSize(0) != 2) {
    return emitOpError("rsv src limb count must be 2, got ")
           << srcType.getDimSize(0);
  }
  if (!ShapedType::isDynamic(outType.getDimSize(0)) &&
      outType.getDimSize(0) != 1) {
    return emitOpError("rsv out limb count must be 1, got ")
           << outType.getDimSize(0);
  }
  ArrayRef<int32_t> srcIndices = getSrcLimbIndices();
  if (srcIndices.size() != 2) {
    return emitOpError("rsv src_limb_indices length must be 2, got ")
           << srcIndices.size();
  }
  if (srcIndices[0] == srcIndices[1]) {
    return emitOpError("rsv src_limb_indices entries must be distinct, got ")
           << srcIndices[0];
  }
  if (failed(verifyLimbIndexArray(getOperation(), "src_limb_indices",
                                  srcIndices, /*expectedDim0=*/2,
                                  /*requireNonEmpty=*/true, nullptr))) {
    return failure();
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

LogicalResult ModReduceOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getSrc().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut().getType());
  if (srcType.getDimSize(1) != outType.getDimSize(1)) {
    return emitOpError("mod_reduce src degree (")
           << srcType.getDimSize(1) << ") must match out degree ("
           << outType.getDimSize(1) << ")";
  }
  if (!ShapedType::isDynamic(srcType.getDimSize(0)) &&
      srcType.getDimSize(0) != 1) {
    return emitOpError("mod_reduce src limb count must be 1, got ")
           << srcType.getDimSize(0);
  }
  ArrayRef<int32_t> srcIndices = getSrcLimbIndices();
  if (srcIndices.size() != 2) {
    return emitOpError("mod_reduce src_limb_indices length must be 2, got ")
           << srcIndices.size();
  }
  if (srcIndices[0] == srcIndices[1]) {
    return emitOpError(
               "mod_reduce src_limb_indices entries must be distinct, got ")
           << srcIndices[0];
  }
  if (failed(verifyLimbIndexArray(getOperation(), "src_limb_indices",
                                  srcIndices, /*expectedDim0=*/2,
                                  /*requireNonEmpty=*/true, nullptr))) {
    return failure();
  }
  ArrayRef<int32_t> dstIndices = getDstLimbIndices();
  int64_t outLimbs = outType.getDimSize(0);
  if (!ShapedType::isDynamic(outLimbs) &&
      static_cast<int64_t>(dstIndices.size()) != outLimbs) {
    return emitOpError("mod_reduce dst_limb_indices length (")
           << dstIndices.size() << ") must match out limb count (" << outLimbs
           << ")";
  }
  if (failed(verifyLimbIndexArray(getOperation(), "dst_limb_indices",
                                  dstIndices, outLimbs,
                                  /*requireNonEmpty=*/true, nullptr))) {
    return failure();
  }
  return verifyLimbAndPartitionAttrs(getOperation(), outType, std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

LogicalResult PmuOp::verify() {
  if (failed(verifyLimbIndexArray(getOperation(), "aux_limb_indices",
                                  getAuxLimbIndices(), /*expectedDim0=*/-1,
                                  /*requireNonEmpty=*/true, nullptr))) {
    return failure();
  }
  return verifyElementwisePolyOp(*this);
}

LogicalResult MadOp::verify() { return verifyElementwisePolyOp(*this); }

template <typename EvkOpTy>
static LogicalResult verifyEvkOp(EvkOpTy op) {
  int32_t keyKind = static_cast<int32_t>(op.getKeyKind());
  if (keyKind < 0) {
    return op.emitOpError("key_kind must be non-negative, got ") << keyKind;
  }
  int32_t digitIdx = static_cast<int32_t>(op.getDigitIdx());
  if (digitIdx < 0) {
    return op.emitOpError("digit_idx must be non-negative, got ") << digitIdx;
  }
  int32_t polyIdx = static_cast<int32_t>(op.getPolyIdx());
  if (polyIdx < 0) {
    return op.emitOpError("poly_idx must be non-negative, got ") << polyIdx;
  }
  auto outType = ::llvm::cast<ShapedType>(op.getOut().getType());
  if (auto evkLimbs = op.getEvkLimbIndices()) {
    if (!ShapedType::isDynamic(outType.getDimSize(0)) &&
        static_cast<int64_t>(evkLimbs->size()) != outType.getDimSize(0)) {
      return op.emitOpError("evk_limb_indices length (")
             << evkLimbs->size() << ") must match dim 0 of out ("
             << outType.getDimSize(0) << ")";
    }
    for (int32_t idx : *evkLimbs) {
      if (idx < 0) {
        return op.emitOpError(
                   "evk_limb_indices entries must be non-negative, got ")
               << idx;
      }
    }
  }
  return verifyElementwisePolyOp(op);
}

LogicalResult EvkMulOp::verify() { return verifyEvkOp(*this); }

LogicalResult EvkMadOp::verify() { return verifyEvkOp(*this); }

bool FusedKernelOp::hasAnyTailRot() {
  if (auto mask = getHasTailRot(); mask && !mask->empty()) {
    return llvm::any_of(*mask, [](bool v) { return v; });
  }
  auto steps = getTailRotSteps();
  return steps && !steps->empty();
}

std::optional<int32_t> FusedKernelOp::getTailRotStepForOutput(unsigned idx) {
  if (auto mask = getHasTailRot(); mask && !mask->empty()) {
    if (idx >= mask->size() || !(*mask)[idx]) return std::nullopt;
    auto steps = getTailRotSteps();
    if (!steps || idx >= steps->size()) return std::nullopt;
    return (*steps)[idx];
  }
  if (auto steps = getTailRotSteps(); steps && idx < steps->size()) {
    return (*steps)[idx];
  }
  return std::nullopt;
}

int32_t FusedKernelOp::getInputPeriod(unsigned idx) {
  if (auto periods = getInputPeriods(); periods && idx < periods->size()) {
    return (*periods)[idx];
  }
  return 0;
}

LogicalResult FusedKernelOp::verify() {
  if (getOuts().empty()) {
    return emitOpError("requires at least one output init in outs");
  }

  auto firstOutType = ::llvm::cast<ShapedType>(getOuts().front().getType());
  int64_t expectedLimbs = firstOutType.getDimSize(0);
  int64_t expectedDegree = firstOutType.getDimSize(1);

  for (Value out : getOuts()) {
    auto outTy = ::llvm::cast<ShapedType>(out.getType());
    if (outTy.getDimSize(0) != expectedLimbs ||
        outTy.getDimSize(1) != expectedDegree) {
      return emitOpError("all outs must have matching shape, expected ")
             << firstOutType << " but got " << outTy;
    }
  }

  std::optional<ArrayRef<int32_t>> periods = getInputPeriods();
  if (periods && !periods->empty() && periods->size() != getInputs().size()) {
    return emitOpError("input_periods length (")
           << periods->size() << ") must match inputs count ("
           << getInputs().size() << ")";
  }

  for (auto [idx, in] : llvm::enumerate(getInputs())) {
    auto inTy = ::llvm::cast<ShapedType>(in.getType());
    if (!ShapedType::isDynamic(expectedLimbs) &&
        !ShapedType::isDynamic(inTy.getDimSize(0)) &&
        inTy.getDimSize(0) != expectedLimbs) {
      return emitOpError("input limb count (")
             << inTy.getDimSize(0) << ") must match outs limb count ("
             << expectedLimbs << ")";
    }
    int32_t period =
        (periods && !periods->empty()) ? (*periods)[idx] : int32_t{0};
    if (period < 0) {
      return emitOpError("input_periods entry must be non-negative, got ")
             << period;
    }
    if (period > 0) {
      if (inTy.getRank() != 2) {
        return emitOpError("periodic input #") << idx << " must have rank 2";
      }
      int64_t maxPeriod =
          ShapedType::isDynamic(expectedDegree) ? 0 : (expectedDegree / 2);
      if (!llvm::isPowerOf2_64(static_cast<uint64_t>(period)) ||
          (!ShapedType::isDynamic(expectedDegree) && period > maxPeriod)) {
        return emitOpError("input period (")
               << period << ") must be a power of 2 in [1, " << maxPeriod
               << "]";
      }
      int64_t inLen = inTy.getDimSize(1);
      int64_t expectedPtLen = 2 * static_cast<int64_t>(period);
      if (!ShapedType::isDynamic(inLen) && inLen != expectedPtLen) {
        return emitOpError("periodic input #")
               << idx << " length (" << inLen << ") must equal 2 * period ("
               << expectedPtLen << ")";
      }
    } else if (inTy.getRank() == 2 && inTy.getDimSize(1) != expectedDegree) {
      return emitOpError("input polynomial degree (")
             << inTy.getDimSize(1) << ") must match outs degree ("
             << expectedDegree << ")";
    }
  }

  std::optional<ArrayRef<bool>> mask = getHasTailRot();
  std::optional<ArrayRef<int32_t>> steps = getTailRotSteps();
  if (mask && !mask->empty() && mask->size() != getOuts().size()) {
    return emitOpError("has_tail_rot length (")
           << mask->size() << ") must match outs count (" << getOuts().size()
           << ")";
  }
  if (steps && !steps->empty() && steps->size() != getOuts().size()) {
    return emitOpError("tail_rot_steps length (")
           << steps->size() << ") must match outs count (" << getOuts().size()
           << ")";
  }
  if (mask && !mask->empty() && llvm::any_of(*mask, [](bool v) { return v; }) &&
      (!steps || steps->empty())) {
    return emitOpError(
        "tail_rot_steps must be provided when has_tail_rot has true entries");
  }
  if (!ShapedType::isDynamic(expectedDegree)) {
    for (unsigned idx = 0; idx < getOuts().size(); ++idx) {
      if (auto step = getTailRotStepForOutput(idx)) {
        int64_t absStep = *step < 0 ? -static_cast<int64_t>(*step)
                                    : static_cast<int64_t>(*step);
        if (absStep >= expectedDegree / 2) {
          return emitOpError("rot_step magnitude (")
                 << absStep << ") must be < N / 2 (" << (expectedDegree / 2)
                 << ")";
        }
      }
    }
  }

  if (failed(verifyLimbAndPartitionAttrs(getOperation(), firstOutType,
                                         getLimbIndices(), getPartitionId(),
                                         getPartitionSize()))) {
    return failure();
  }

  Region& body = getBody();
  if (body.empty()) {
    return emitOpError("body region must not be empty");
  }
  Block& block = body.front();
  if (block.getNumArguments() != getInputs().size()) {
    return emitOpError("body block must have ")
           << getInputs().size() << " i32 argument(s) matching inputs, got "
           << block.getNumArguments();
  }
  for (auto [idx, arg] : llvm::enumerate(block.getArguments())) {
    if (!arg.getType().isInteger(32)) {
      return emitOpError("body block argument #")
             << idx << " must have type i32, got " << arg.getType();
    }
  }

  if (block.empty()) {
    return emitOpError("body block must terminate with cerium_gpu.yield");
  }
  auto yieldOp = ::llvm::dyn_cast<YieldOp>(block.getTerminator());
  if (!yieldOp) {
    return emitOpError("body block must terminate with cerium_gpu.yield");
  }
  if (yieldOp.getValues().size() != getOuts().size()) {
    return emitOpError("yield operand count (")
           << yieldOp.getValues().size() << ") must match outs count ("
           << getOuts().size() << ")";
  }

  return success();
}

template <typename RotateOpTy>
static LogicalResult verifyRotateOpCommon(RotateOpTy op, ShapedType outType) {
  if (auto mod = op->template getParentOfType<ModuleOp>()) {
    if (auto params = mod->template getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      if (outType.getDimSize(1) != static_cast<int64_t>(params.getDegree())) {
        return op.emitOpError("polynomial degree (")
               << outType.getDimSize(1)
               << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
    }
  }
  int64_t degree = outType.getDimSize(1);
  if (!ShapedType::isDynamic(degree)) {
    int64_t step = static_cast<int64_t>(static_cast<int32_t>(op.getRotStep()));
    int64_t absStep = step < 0 ? -step : step;
    if (absStep >= degree / 2) {
      return op.emitOpError("rot_step magnitude (")
             << absStep << ") must be < N / 2 (" << (degree / 2) << ")";
    }
  }
  return verifyLimbAndPartitionAttrs(op.getOperation(), outType,
                                     op.getLimbIndices(), op.getPartitionId(),
                                     op.getPartitionSize());
}

LogicalResult RotateOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getC0().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  if (failed(verifyRescaleShapeMatch(getOperation(), srcType, outType,
                                     getRescaleLevels()))) {
    return failure();
  }
  return verifyRotateOpCommon(*this, srcType);
}

LogicalResult RotateLimbsOp::verify() {
  return verifyRotateOpCommon(*this,
                              ::llvm::cast<ShapedType>(getOut().getType()));
}

template <typename CipherMacroOpTy>
static LogicalResult verifyCipherMacroOp(CipherMacroOpTy op) {
  auto outType = ::llvm::cast<ShapedType>(op.getOut0().getType());
  if (auto mod = op->template getParentOfType<ModuleOp>()) {
    if (auto params = mod->template getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      if (outType.getDimSize(1) != static_cast<int64_t>(params.getDegree())) {
        return op.emitOpError("polynomial degree (")
               << outType.getDimSize(1)
               << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
    }
  }
  return verifyLimbAndPartitionAttrs(op.getOperation(), outType,
                                     op.getLimbIndices(), op.getPartitionId(),
                                     op.getPartitionSize());
}

LogicalResult ConjugateOp::verify() {
  auto srcType = ::llvm::cast<ShapedType>(getC0().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  if (failed(verifyRescaleShapeMatch(getOperation(), srcType, outType,
                                     getRescaleLevels()))) {
    return failure();
  }
  return verifyLimbAndPartitionAttrs(getOperation(), srcType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

static LogicalResult verifyRotStepsAndParams(Operation* op,
                                             ArrayRef<int32_t> rotSteps,
                                             ShapedType srcType,
                                             std::optional<int32_t> keyLevel) {
  if (rotSteps.empty()) {
    return op->emitOpError("rot_steps must be non-empty");
  }
  if (keyLevel && *keyLevel <= 0) {
    return op->emitOpError("key_level must be > 0, got ") << *keyLevel;
  }
  int64_t degree = srcType.getDimSize(1);
  if (auto mod = op->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      if (degree != static_cast<int64_t>(params.getDegree())) {
        return op->emitOpError("polynomial degree (")
               << degree << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
    }
  }
  if (!ShapedType::isDynamic(degree)) {
    for (int32_t step : rotSteps) {
      int64_t absStep =
          step < 0 ? -static_cast<int64_t>(step) : static_cast<int64_t>(step);
      if (absStep >= degree / 2) {
        return op->emitOpError("rot_step magnitude (")
               << absStep << ") must be < N / 2 (" << (degree / 2) << ")";
      }
    }
  }
  return success();
}

template <typename MulAccOpTy>
static LogicalResult verifyPlainRotMulAccOp(MulAccOpTy op) {
  auto srcType = ::llvm::cast<ShapedType>(op.getC0().getType());
  auto outType = ::llvm::cast<ShapedType>(op.getOut0().getType());
  if (failed(verifyRescaleShapeMatch(op.getOperation(), srcType, outType,
                                     op.getRescaleLevels()))) {
    return failure();
  }
  ArrayRef<int32_t> rotSteps = op.getRotSteps();
  if (failed(verifyRotStepsAndParams(op.getOperation(), rotSteps, srcType,
                                     op.getKeyLevel()))) {
    return failure();
  }
  if (op.getPts().size() != rotSteps.size()) {
    return op.emitOpError("pts count (")
           << op.getPts().size() << ") must match rot_steps length ("
           << rotSteps.size() << ")";
  }
  int64_t srcLimbs = srcType.getDimSize(0);
  int64_t degree = srcType.getDimSize(1);
  for (auto [idx, pt] : llvm::enumerate(op.getPts())) {
    auto ptType = ::llvm::cast<ShapedType>(pt.getType());
    if (!ShapedType::isDynamic(srcLimbs) &&
        !ShapedType::isDynamic(ptType.getDimSize(0)) &&
        ptType.getDimSize(0) != srcLimbs) {
      return op.emitOpError("pts[")
             << idx << "] limb count (" << ptType.getDimSize(0)
             << ") must match src limb count (" << srcLimbs << ")";
    }
    if (ptType.getRank() == 2 && !ShapedType::isDynamic(degree) &&
        !ShapedType::isDynamic(ptType.getDimSize(1))) {
      int64_t ptLen = ptType.getDimSize(1);
      if (ptLen != degree) {
        if (ptLen < 2 || (ptLen & 1) != 0 ||
            !llvm::isPowerOf2_64(static_cast<uint64_t>(ptLen / 2)) ||
            ptLen / 2 > degree / 2) {
          return op.emitOpError("pts[")
                 << idx << "] dim 1 (" << ptLen << ") must equal degree ("
                 << degree << ") or 2 * power-of-2 period <= N";
        }
      }
    }
  }
  return verifyLimbAndPartitionAttrs(op.getOperation(), srcType,
                                     op.getLimbIndices(), op.getPartitionId(),
                                     op.getPartitionSize());
}

LogicalResult RotMulAccOp::verify() { return verifyPlainRotMulAccOp(*this); }

LogicalResult MulRotAccOp::verify() { return verifyPlainRotMulAccOp(*this); }

LogicalResult RotAccOp::verify() {
  if (getC0s().empty()) {
    return emitOpError("c0s must be non-empty");
  }
  if (getC0s().size() != getC1s().size()) {
    return emitOpError("c0s count (")
           << getC0s().size() << ") must match c1s count (" << getC1s().size()
           << ")";
  }
  ArrayRef<int32_t> rotSteps = getRotSteps();
  if (rotSteps.size() != getC0s().size()) {
    return emitOpError("c0s count (")
           << getC0s().size() << ") must match rot_steps length ("
           << rotSteps.size() << ")";
  }
  auto srcType = ::llvm::cast<ShapedType>(getC0s().front().getType());
  auto outType = ::llvm::cast<ShapedType>(getOut0().getType());
  for (size_t i = 0; i < getC0s().size(); ++i) {
    if (getC0s()[i].getType() != srcType || getC1s()[i].getType() != srcType) {
      return emitOpError("all c0s and c1s must match type ") << srcType;
    }
  }
  if (failed(verifyRescaleShapeMatch(getOperation(), srcType, outType,
                                     getRescaleLevels())) ||
      failed(verifyRotStepsAndParams(getOperation(), rotSteps, srcType,
                                     getKeyLevel()))) {
    return failure();
  }
  return verifyLimbAndPartitionAttrs(getOperation(), srcType, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult ToEphemeralOp::verify() { return verifyCipherMacroOp(*this); }

LogicalResult LoadPlainOp::verify() {
  if (static_cast<int32_t>(getPlainId()) < 0) {
    return emitOpError("plain_id must be >= 0, got ")
           << static_cast<int32_t>(getPlainId());
  }
  if (auto pool = getPool()) {
    if (*pool != "pinned" && *pool != "remapable") {
      return emitOpError("pool must be \"pinned\" or \"remapable\", got \"")
             << *pool << "\"";
    }
  }
  auto resTy = ::llvm::cast<ShapedType>(getResult().getType());
  if (resTy.getRank() == 2) {
    int64_t dim1 = resTy.getDimSize(1);
    if (!ShapedType::isDynamic(dim1) &&
        (dim1 < 2 || !llvm::isPowerOf2_64(static_cast<uint64_t>(dim1)))) {
      return emitOpError("load_plain rank-2 dim 1 (")
             << dim1 << ") must be a power of 2 >= 2";
    }
  }
  return success();
}

LogicalResult LoadEvkOp::verify() {
  if (static_cast<int32_t>(getKeyKind()) < 0) {
    return emitOpError("key_kind must be non-negative, got ")
           << static_cast<int32_t>(getKeyKind());
  }
  if (static_cast<int32_t>(getDigitIdx()) < 0) {
    return emitOpError("digit_idx must be non-negative, got ")
           << static_cast<int32_t>(getDigitIdx());
  }
  if (static_cast<int32_t>(getPolyIdx()) < 0) {
    return emitOpError("poly_idx must be non-negative, got ")
           << static_cast<int32_t>(getPolyIdx());
  }
  if (auto keyLevel = getKeyLevel()) {
    if (static_cast<int32_t>(*keyLevel) <= 0) {
      return emitOpError("key_level must be > 0, got ")
             << static_cast<int32_t>(*keyLevel);
    }
  }
  auto resTy = ::llvm::cast<ShapedType>(getResult().getType());
  ParamsAttr moduleParams;
  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      moduleParams = params;
      if (resTy.getDimSize(1) != static_cast<int64_t>(params.getDegree())) {
        return emitOpError("polynomial degree (")
               << resTy.getDimSize(1)
               << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
    }
  }
  if (auto evkLimbs = getEvkLimbIndices()) {
    if (evkLimbs->empty()) {
      return emitOpError("evk_limb_indices must be non-empty when present");
    }
    if (!ShapedType::isDynamic(resTy.getDimSize(0)) &&
        static_cast<int64_t>(evkLimbs->size()) != resTy.getDimSize(0)) {
      return emitOpError("evk_limb_indices length (")
             << evkLimbs->size() << ") must match dim 0 of result ("
             << resTy.getDimSize(0) << ")";
    }
    for (int32_t idx : *evkLimbs) {
      if (idx < 0) {
        return emitOpError(
                   "evk_limb_indices entries must be non-negative, got ")
               << idx;
      }
      if (moduleParams &&
          static_cast<size_t>(idx) >= moduleParams.getNumLimbs()) {
        return emitOpError("evk_limb_indices entry (")
               << idx << ") exceeds module cerium_gpu.params prime count ("
               << moduleParams.getNumLimbs() << ")";
      }
    }
    if (evkLimbs->size() > 1) {
      int32_t stride = (*evkLimbs)[1] - (*evkLimbs)[0];
      if (stride <= 0) {
        return emitOpError(
            "evk_limb_indices must form a positive-stride arithmetic "
            "progression");
      }
      for (size_t i = 2; i < evkLimbs->size(); ++i) {
        if ((*evkLimbs)[i] - (*evkLimbs)[i - 1] != stride) {
          return emitOpError(
              "evk_limb_indices must form a uniform-stride arithmetic "
              "progression");
        }
      }
    }
  }
  return success();
}

LogicalResult BootstrapOp::verify() {
  auto c0Ty = ::llvm::cast<ShapedType>(getC0().getType());
  auto out0Ty = ::llvm::cast<ShapedType>(getOut0().getType());
  int64_t inLimbs = c0Ty.getDimSize(0);
  int64_t outLimbs = out0Ty.getDimSize(0);
  int64_t inDeg = c0Ty.getDimSize(1);
  int64_t outDeg = out0Ty.getDimSize(1);
  if (inDeg != outDeg) {
    return emitOpError("bootstrap input degree (")
           << inDeg << ") must match output degree (" << outDeg << ")";
  }
  BootstrapParamsAttr bp = getBootstrapParams();
  if (!ShapedType::isDynamic(inLimbs) &&
      inLimbs != static_cast<int64_t>(bp.getInLimbs())) {
    return emitOpError("bootstrap input limbs (")
           << inLimbs << ") must match bootstrap_params in_limbs ("
           << bp.getInLimbs() << ")";
  }
  if (!ShapedType::isDynamic(outLimbs) &&
      outLimbs != static_cast<int64_t>(bp.getOutLimbs())) {
    return emitOpError("bootstrap output limbs (")
           << outLimbs << ") must match bootstrap_params out_limbs ("
           << bp.getOutLimbs() << ")";
  }
  if (auto mod = getOperation()->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      if (inDeg != static_cast<int64_t>(params.getDegree())) {
        return emitOpError("bootstrap degree (")
               << inDeg << ") does not match module cerium_gpu.params degree ("
               << params.getDegree() << ")";
      }
      if (static_cast<int64_t>(bp.getEvalLimbs()) + 1 >
          static_cast<int64_t>(params.getNumLimbs()) - 2) {
        return emitOpError("insufficient primes for bootstrap eval_limbs (")
               << bp.getEvalLimbs() << ") in module cerium_gpu.params";
      }
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), out0Ty,
                                     /*limbIndices=*/std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

LogicalResult HoistedRotateOp::verify() {
  auto c0Ty = ::llvm::cast<ShapedType>(getC0().getType());
  auto c1Ty = ::llvm::cast<ShapedType>(getC1().getType());
  if (c0Ty != c1Ty) {
    return emitOpError("hoisted_rotate requires matching c0 and c1 types");
  }
  ArrayRef<int32_t> steps = getRotSteps();
  if (steps.empty()) {
    return emitOpError("hoisted_rotate requires at least one rotation step");
  }
  int64_t degree = c0Ty.getDimSize(1);
  llvm::SmallSet<int32_t, 16> seenSteps;
  for (int32_t step : steps) {
    if (step == 0) {
      return emitOpError("hoisted_rotate rot_steps must be non-zero");
    }
    if (!seenSteps.insert(step).second) {
      return emitOpError("hoisted_rotate duplicate rot_step ") << step;
    }
    if (!ShapedType::isDynamic(degree)) {
      int64_t absStep =
          step < 0 ? -static_cast<int64_t>(step) : static_cast<int64_t>(step);
      if (absStep >= degree / 2) {
        return emitOpError("rot_step magnitude (")
               << absStep << ") must be < N / 2 (" << (degree / 2) << ")";
      }
    }
  }
  if (getResults().size() != steps.size() * 2) {
    return emitOpError(
               "hoisted_rotate must return 2 results per step (expected ")
           << (steps.size() * 2) << ", got " << getResults().size() << ")";
  }
  for (Type resTy : getResults().getTypes()) {
    if (resTy != c0Ty) {
      return emitOpError("hoisted_rotate result types must match input type");
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), c0Ty, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult BsgsMulAccOp::verify() {
  auto c0Ty = ::llvm::cast<ShapedType>(getC0().getType());
  auto outTy = ::llvm::cast<ShapedType>(getOut0().getType());
  int64_t inLimbs = c0Ty.getDimSize(0);
  int64_t outLimbs = outTy.getDimSize(0);
  int32_t rescaleLevels = static_cast<int32_t>(getRescaleLevels());
  if (rescaleLevels < 0) {
    return emitOpError("rescale_levels must be >= 0, got ") << rescaleLevels;
  }
  if (!ShapedType::isDynamic(inLimbs) && !ShapedType::isDynamic(outLimbs) &&
      inLimbs - rescaleLevels != outLimbs) {
    return emitOpError("bsgs_mul_acc output limbs (")
           << outLimbs << ") must equal input limbs - rescale_levels ("
           << (inLimbs - rescaleLevels) << ")";
  }
  if (getStagePrefix().empty()) {
    return emitOpError("stage_prefix must be non-empty");
  }
  if (getBabySteps().empty() || getGiantSteps().empty()) {
    return emitOpError("baby_steps and giant_steps must be non-empty");
  }
  int32_t period = static_cast<int32_t>(getPeriod());
  int64_t degree = c0Ty.getDimSize(1);
  if (period < 0) {
    return emitOpError("period must be >= 0, got ") << period;
  }
  if (period > 0 && (!llvm::isPowerOf2_64(static_cast<uint64_t>(period)) ||
                     (!ShapedType::isDynamic(degree) && period > degree / 2))) {
    return emitOpError("periodic period (")
           << period << ") must be a power of 2 in [1, N/2]";
  }
  return verifyLimbAndPartitionAttrs(getOperation(), c0Ty, getLimbIndices(),
                                     getPartitionId(), getPartitionSize());
}

LogicalResult PmuLazyOp::verify() {
  return verifyLimbIndexArray(getOperation(), "aux_limb_indices",
                              getAuxLimbIndices(), /*expectedDim0=*/-1,
                              /*requireNonEmpty=*/true, nullptr);
}

static LogicalResult verifyLimbIndexListEntry(
    Operation* op, StringRef attrName, Attribute entry, size_t idx,
    int64_t expectedDim0, bool requireNonEmpty, bool requireDistinct,
    llvm::SmallSet<int32_t, 16>* outSet = nullptr) {
  auto dense = llvm::dyn_cast<DenseI32ArrayAttr>(entry);
  if (!dense) {
    return op->emitOpError()
           << attrName << "[" << idx << "] must be a DenseI32ArrayAttr";
  }
  if (requireDistinct) {
    return verifyLimbIndexArray(op, attrName, dense.asArrayRef(), expectedDim0,
                                requireNonEmpty, outSet);
  }
  if (requireNonEmpty && dense.empty()) {
    return op->emitOpError() << attrName << "[" << idx << "] must be non-empty";
  }
  if (expectedDim0 >= 0 && !ShapedType::isDynamic(expectedDim0) &&
      static_cast<int64_t>(dense.size()) != expectedDim0) {
    return op->emitOpError()
           << attrName << "[" << idx << "] length (" << dense.size()
           << ") must match limb count (" << expectedDim0 << ")";
  }
  int64_t maxLimbs = -1;
  if (auto mod = op->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      maxLimbs = static_cast<int64_t>(params.getNumLimbs());
    }
  }
  for (int32_t limbIdx : dense.asArrayRef()) {
    if (limbIdx < 0) {
      return op->emitOpError()
             << attrName << " entries must be non-negative, got " << limbIdx;
    }
    if (maxLimbs >= 0 && limbIdx >= maxLimbs) {
      return op->emitOpError()
             << attrName << " entry " << limbIdx
             << " is out of bounds for module cerium_gpu.params (" << maxLimbs
             << " primes)";
    }
    if (outSet) outSet->insert(limbIdx);
  }
  return success();
}

template <typename BatchedNttOpTy>
static LogicalResult verifyBatchedNttLikeOp(BatchedNttOpTy op) {
  if (op.getOuts().empty()) {
    return op.emitOpError("requires at least one output init in outs");
  }
  if (op.getSrcs().size() != op.getOuts().size()) {
    return op.emitOpError("srcs count (")
           << op.getSrcs().size() << ") must match outs count ("
           << op.getOuts().size() << ")";
  }
  ArrayAttr list = op.getLimbIndicesList();
  if (list.size() != op.getOuts().size()) {
    return op.emitOpError("limb_indices_list length (")
           << list.size() << ") must match outs count (" << op.getOuts().size()
           << ")";
  }
  int64_t expectedDegree =
      ::llvm::cast<ShapedType>(op.getOuts().front().getType()).getDimSize(1);
  for (size_t i = 0; i < op.getOuts().size(); ++i) {
    auto srcTy = ::llvm::cast<ShapedType>(op.getSrcs()[i].getType());
    auto outTy = ::llvm::cast<ShapedType>(op.getOuts()[i].getType());
    if (srcTy.getShape() != outTy.getShape()) {
      return op.emitOpError("src #")
             << i << " shape (" << srcTy.getDimSize(0) << "x"
             << srcTy.getDimSize(1) << ") must match out #" << i << " shape ("
             << outTy.getDimSize(0) << "x" << outTy.getDimSize(1) << ")";
    }
    if (outTy.getDimSize(1) != expectedDegree) {
      return op.emitOpError("all operands must share degree ")
             << expectedDegree << ", got " << outTy.getDimSize(1);
    }
    if (failed(verifyLimbIndexListEntry(op.getOperation(), "limb_indices_list",
                                        list[i], i, outTy.getDimSize(0),
                                        /*requireNonEmpty=*/true,
                                        /*requireDistinct=*/false))) {
      return failure();
    }
  }
  return verifyLimbAndPartitionAttrs(
      op.getOperation(),
      ::llvm::cast<ShapedType>(op.getOuts().front().getType()), std::nullopt,
      op.getPartitionId(), op.getPartitionSize());
}

LogicalResult BatchedInttOp::verify() { return verifyBatchedNttLikeOp(*this); }

LogicalResult BatchedNttOp::verify() { return verifyBatchedNttLikeOp(*this); }

LogicalResult BatchedSudOp::verify() {
  if (getOuts().empty()) {
    return emitOpError("requires at least one output init in outs");
  }
  size_t n = getOuts().size();
  if (getBases().size() != n || getDroppedIntts().size() != n) {
    return emitOpError("bases, dropped_intts, and outs counts must match");
  }
  ArrayAttr limbList = getLimbIndicesList();
  ArrayAttr divList = getDivideLimbIndicesList();
  ArrayRef<bool> bcastFlags = getDroppedIsBroadcast();
  if (limbList.size() != n || divList.size() != n || bcastFlags.size() != n) {
    return emitOpError(
        "limb_indices_list, divide_limb_indices_list, and dropped_is_broadcast "
        "lengths must match outs count");
  }
  int64_t expectedDegree =
      ::llvm::cast<ShapedType>(getOuts().front().getType()).getDimSize(1);
  for (size_t i = 0; i < n; ++i) {
    auto baseTy = ::llvm::cast<ShapedType>(getBases()[i].getType());
    auto dropTy = ::llvm::cast<ShapedType>(getDroppedIntts()[i].getType());
    auto outTy = ::llvm::cast<ShapedType>(getOuts()[i].getType());
    if (baseTy.getShape() != outTy.getShape()) {
      return emitOpError("base #")
             << i << " shape must match out #" << i << " shape";
    }
    if (outTy.getDimSize(1) != expectedDegree ||
        dropTy.getDimSize(1) != expectedDegree) {
      return emitOpError("all operands must share degree ") << expectedDegree;
    }
    llvm::SmallSet<int32_t, 16> outSet;
    if (failed(verifyLimbIndexListEntry(getOperation(), "limb_indices_list",
                                        limbList[i], i, outTy.getDimSize(0),
                                        /*requireNonEmpty=*/true,
                                        /*requireDistinct=*/false, &outSet))) {
      return failure();
    }
    llvm::SmallSet<int32_t, 16> divSet;
    if (failed(verifyLimbIndexListEntry(
            getOperation(), "divide_limb_indices_list", divList[i], i,
            /*expectedDim0=*/-1, /*requireNonEmpty=*/true,
            /*requireDistinct=*/true, &divSet))) {
      return failure();
    }
    auto divDense = llvm::cast<DenseI32ArrayAttr>(divList[i]);
    if (bcastFlags[i]) {
      if (!ShapedType::isDynamic(dropTy.getDimSize(0)) &&
          dropTy.getDimSize(0) != 1) {
        return emitOpError("broadcast batched_sud dropped_intt #")
               << i << " must have 1 limb, got " << dropTy.getDimSize(0);
      }
      if (divDense.size() != 1) {
        return emitOpError("broadcast batched_sud divide_limb_indices_list[")
               << i << "] must have 1 entry, got " << divDense.size();
      }
    } else if (!ShapedType::isDynamic(dropTy.getDimSize(0)) &&
               !ShapedType::isDynamic(baseTy.getDimSize(0)) &&
               dropTy.getDimSize(0) != baseTy.getDimSize(0)) {
      return emitOpError("batched_sud dropped_intt #")
             << i << " limb count (" << dropTy.getDimSize(0)
             << ") must match base limb count (" << baseTy.getDimSize(0) << ")";
    }
    for (int32_t dIdx : divDense.asArrayRef()) {
      if (outSet.contains(dIdx)) {
        return emitOpError("divide_limb_indices_list[")
               << i << "] entry " << dIdx
               << " cannot appear in limb_indices_list[" << i << "]";
      }
    }
  }
  return verifyLimbAndPartitionAttrs(
      getOperation(), ::llvm::cast<ShapedType>(getOuts().front().getType()),
      std::nullopt, getPartitionId(), getPartitionSize());
}

LogicalResult BatchedBConvOp::verify() {
  if (getOuts().empty()) {
    return emitOpError("requires at least one output init in outs");
  }
  size_t n = getOuts().size();
  if (getSrcs().size() != n) {
    return emitOpError("srcs count (")
           << getSrcs().size() << ") must match outs count (" << n << ")";
  }
  ArrayAttr srcList = getSrcLimbIndicesList();
  ArrayAttr dstList = getDstLimbIndicesList();
  if (srcList.size() != n || dstList.size() != n) {
    return emitOpError(
        "src_limb_indices_list and dst_limb_indices_list lengths must match "
        "outs count");
  }
  auto firstSrcTy = ::llvm::cast<ShapedType>(getSrcs().front().getType());
  auto firstOutTy = ::llvm::cast<ShapedType>(getOuts().front().getType());
  if (firstSrcTy.getDimSize(1) != firstOutTy.getDimSize(1)) {
    return emitOpError("batched_bconv src degree must match out degree");
  }
  for (size_t i = 0; i < n; ++i) {
    auto srcTy = ::llvm::cast<ShapedType>(getSrcs()[i].getType());
    auto outTy = ::llvm::cast<ShapedType>(getOuts()[i].getType());
    if (srcTy.getShape() != firstSrcTy.getShape()) {
      return emitOpError("all batched_bconv srcs must have matching shape, ")
             << "expected " << firstSrcTy << " but got " << srcTy;
    }
    if (outTy.getShape() != firstOutTy.getShape()) {
      return emitOpError("all batched_bconv outs must have matching shape, ")
             << "expected " << firstOutTy << " but got " << outTy;
    }
    llvm::SmallSet<int32_t, 16> srcSet;
    if (failed(verifyLimbIndexListEntry(getOperation(), "src_limb_indices_list",
                                        srcList[i], i, srcTy.getDimSize(0),
                                        /*requireNonEmpty=*/true,
                                        /*requireDistinct=*/true, &srcSet))) {
      return failure();
    }
    llvm::SmallSet<int32_t, 16> dstSet;
    if (failed(verifyLimbIndexListEntry(getOperation(), "dst_limb_indices_list",
                                        dstList[i], i, outTy.getDimSize(0),
                                        /*requireNonEmpty=*/true,
                                        /*requireDistinct=*/true, &dstSet))) {
      return failure();
    }
    for (int32_t idx : llvm::cast<DenseI32ArrayAttr>(dstList[i]).asArrayRef()) {
      if (srcSet.contains(idx)) {
        return emitOpError("batched_bconv src and dst limb indices at #")
               << i << " must be disjoint, found shared limb index " << idx;
      }
    }
  }
  return verifyLimbAndPartitionAttrs(getOperation(), firstOutTy, std::nullopt,
                                     getPartitionId(), getPartitionSize());
}

LogicalResult BatchedRsvOp::verify() {
  if (getOuts().empty()) {
    return emitOpError("requires at least one output init in outs");
  }
  size_t n = getOuts().size();
  if (getSrcs().size() != n || getSrcLimbIndicesList().size() != n) {
    return emitOpError(
        "srcs, outs, and src_limb_indices_list lengths must match");
  }
  int64_t expectedDegree =
      ::llvm::cast<ShapedType>(getOuts().front().getType()).getDimSize(1);
  for (size_t i = 0; i < n; ++i) {
    auto srcTy = ::llvm::cast<ShapedType>(getSrcs()[i].getType());
    auto outTy = ::llvm::cast<ShapedType>(getOuts()[i].getType());
    if (srcTy.getDimSize(1) != expectedDegree ||
        outTy.getDimSize(1) != expectedDegree) {
      return emitOpError("all operands must share degree ") << expectedDegree;
    }
    if (!ShapedType::isDynamic(srcTy.getDimSize(0)) &&
        srcTy.getDimSize(0) != 2) {
      return emitOpError("batched_rsv src #") << i << " limb count must be 2";
    }
    if (!ShapedType::isDynamic(outTy.getDimSize(0)) &&
        outTy.getDimSize(0) != 1) {
      return emitOpError("batched_rsv out #") << i << " limb count must be 1";
    }
    if (failed(verifyLimbIndexListEntry(
            getOperation(), "src_limb_indices_list", getSrcLimbIndicesList()[i],
            i, /*expectedDim0=*/2, /*requireNonEmpty=*/true,
            /*requireDistinct=*/true))) {
      return failure();
    }
  }
  return verifyLimbAndPartitionAttrs(
      getOperation(), ::llvm::cast<ShapedType>(getOuts().front().getType()),
      std::nullopt, getPartitionId(), getPartitionSize());
}

LogicalResult BatchedModReduceOp::verify() {
  if (getOuts().empty()) {
    return emitOpError("requires at least one output init in outs");
  }
  size_t n = getOuts().size();
  if (getSrcs().size() != n || getSrcLimbIndicesList().size() != n ||
      getDstLimbIndicesList().size() != n) {
    return emitOpError(
        "srcs, outs, src_limb_indices_list, and dst_limb_indices_list lengths "
        "must match");
  }
  int64_t expectedDegree =
      ::llvm::cast<ShapedType>(getOuts().front().getType()).getDimSize(1);
  for (size_t i = 0; i < n; ++i) {
    auto srcTy = ::llvm::cast<ShapedType>(getSrcs()[i].getType());
    auto outTy = ::llvm::cast<ShapedType>(getOuts()[i].getType());
    if (srcTy.getDimSize(1) != expectedDegree ||
        outTy.getDimSize(1) != expectedDegree) {
      return emitOpError("all operands must share degree ") << expectedDegree;
    }
    if (!ShapedType::isDynamic(srcTy.getDimSize(0)) &&
        srcTy.getDimSize(0) != 1) {
      return emitOpError("batched_mod_reduce src #")
             << i << " limb count must be 1";
    }
    if (failed(verifyLimbIndexListEntry(
            getOperation(), "src_limb_indices_list", getSrcLimbIndicesList()[i],
            i, /*expectedDim0=*/2, /*requireNonEmpty=*/true,
            /*requireDistinct=*/true))) {
      return failure();
    }
    if (failed(verifyLimbIndexListEntry(
            getOperation(), "dst_limb_indices_list", getDstLimbIndicesList()[i],
            i, outTy.getDimSize(0), /*requireNonEmpty=*/true,
            /*requireDistinct=*/true))) {
      return failure();
    }
  }
  return verifyLimbAndPartitionAttrs(
      getOperation(), ::llvm::cast<ShapedType>(getOuts().front().getType()),
      std::nullopt, getPartitionId(), getPartitionSize());
}

bool BatchedFusedKernelOp::hasAnyTailRot() {
  if (auto mask = getHasTailRot(); mask && !mask->empty()) {
    return llvm::any_of(*mask, [](bool v) { return v; });
  }
  auto steps = getTailRotSteps();
  return steps && !steps->empty();
}

std::optional<int32_t> BatchedFusedKernelOp::getTailRotStepForOutput(
    unsigned idx) {
  if (auto mask = getHasTailRot(); mask && !mask->empty()) {
    if (idx >= mask->size() || !(*mask)[idx]) return std::nullopt;
    auto steps = getTailRotSteps();
    if (!steps || idx >= steps->size()) return std::nullopt;
    return (*steps)[idx];
  }
  if (auto steps = getTailRotSteps(); steps && idx < steps->size()) {
    return (*steps)[idx];
  }
  return std::nullopt;
}

int32_t BatchedFusedKernelOp::getInputPeriod(unsigned idx) {
  if (auto periods = getInputPeriods(); periods && idx < periods->size()) {
    return (*periods)[idx];
  }
  return 0;
}

LogicalResult BatchedFusedKernelOp::verify() {
  int32_t numIn = getNumInputsPerOp();
  int32_t numOut = getNumOutputsPerOp();
  if (numIn < 0 || numOut <= 0) {
    return emitOpError(
        "num_inputs_per_op must be >= 0 and num_outputs_per_op > 0");
  }
  ArrayAttr limbList = getLimbIndicesList();
  if (limbList.empty()) {
    return emitOpError("limb_indices_list must not be empty");
  }
  size_t numGroups = limbList.size();
  if (getInputs().size() != numGroups * static_cast<size_t>(numIn)) {
    return emitOpError("inputs count (")
           << getInputs().size()
           << ") must equal num_groups * num_inputs_per_op ("
           << (numGroups * static_cast<size_t>(numIn)) << ")";
  }
  if (getOuts().size() != numGroups * static_cast<size_t>(numOut)) {
    return emitOpError("outs count (")
           << getOuts().size()
           << ") must equal num_groups * num_outputs_per_op ("
           << (numGroups * static_cast<size_t>(numOut)) << ")";
  }

  auto firstOutTy = ::llvm::cast<ShapedType>(getOuts().front().getType());
  int64_t expectedDegree = firstOutTy.getDimSize(1);

  std::optional<ArrayRef<int32_t>> periods = getInputPeriods();
  if (periods && !periods->empty() &&
      static_cast<int32_t>(periods->size()) != numIn) {
    return emitOpError("input_periods length (")
           << periods->size() << ") must match num_inputs_per_op (" << numIn
           << ")";
  }

  SmallVector<int64_t> expectedSlotRanks(numIn, -1);
  for (size_t g = 0; g < numGroups; ++g) {
    auto gOut0Ty = ::llvm::cast<ShapedType>(getOuts()[g * numOut].getType());
    int64_t gLimbs = gOut0Ty.getDimSize(0);
    for (int32_t o = 0; o < numOut; ++o) {
      auto outTy =
          ::llvm::cast<ShapedType>(getOuts()[g * numOut + o].getType());
      if (outTy.getDimSize(0) != gLimbs ||
          outTy.getDimSize(1) != expectedDegree) {
        return emitOpError("group #")
               << g << " outs must match shape (" << gLimbs << "x"
               << expectedDegree << "), got " << outTy;
      }
    }
    if (failed(verifyLimbIndexListEntry(
            getOperation(), "limb_indices_list", limbList[g], g, gLimbs,
            /*requireNonEmpty=*/true, /*requireDistinct=*/false))) {
      return failure();
    }
    for (int32_t k = 0; k < numIn; ++k) {
      auto inTy =
          ::llvm::cast<ShapedType>(getInputs()[g * numIn + k].getType());
      if (g == 0) {
        expectedSlotRanks[k] = inTy.getRank();
      } else if (inTy.getRank() != expectedSlotRanks[k]) {
        return emitOpError("group #")
               << g << " input #" << k << " rank (" << inTy.getRank()
               << ") must match group #0 rank (" << expectedSlotRanks[k] << ")";
      }
      if (!ShapedType::isDynamic(gLimbs) &&
          !ShapedType::isDynamic(inTy.getDimSize(0)) &&
          inTy.getDimSize(0) != gLimbs) {
        return emitOpError("group #")
               << g << " input #" << k << " limb count (" << inTy.getDimSize(0)
               << ") must match group out limb count (" << gLimbs << ")";
      }
      int32_t period =
          (periods && !periods->empty()) ? (*periods)[k] : int32_t{0};
      if (period < 0) {
        return emitOpError("input_periods entry must be non-negative, got ")
               << period;
      }
      if (period > 0) {
        if (inTy.getRank() != 2) {
          return emitOpError("periodic input #") << k << " must have rank 2";
        }
        int64_t maxPeriod =
            ShapedType::isDynamic(expectedDegree) ? 0 : (expectedDegree / 2);
        if (!llvm::isPowerOf2_64(static_cast<uint64_t>(period)) ||
            (!ShapedType::isDynamic(expectedDegree) && period > maxPeriod)) {
          return emitOpError("input period (")
                 << period << ") must be a power of 2 in [1, " << maxPeriod
                 << "]";
        }
        int64_t inLen = inTy.getDimSize(1);
        int64_t expectedPtLen = 2 * static_cast<int64_t>(period);
        if (!ShapedType::isDynamic(inLen) && inLen != expectedPtLen) {
          return emitOpError("periodic input #")
                 << k << " length (" << inLen << ") must equal 2 * period ("
                 << expectedPtLen << ")";
        }
      } else if (inTy.getRank() == 2 && inTy.getDimSize(1) != expectedDegree) {
        return emitOpError("input polynomial degree (")
               << inTy.getDimSize(1) << ") must match outs degree ("
               << expectedDegree << ")";
      }
    }
  }

  std::optional<ArrayRef<bool>> mask = getHasTailRot();
  std::optional<ArrayRef<int32_t>> steps = getTailRotSteps();
  if (mask && !mask->empty() && static_cast<int32_t>(mask->size()) != numOut) {
    return emitOpError("has_tail_rot length (")
           << mask->size() << ") must match num_outputs_per_op (" << numOut
           << ")";
  }
  if (steps && !steps->empty() &&
      static_cast<int32_t>(steps->size()) != numOut) {
    return emitOpError("tail_rot_steps length (")
           << steps->size() << ") must match num_outputs_per_op (" << numOut
           << ")";
  }
  if (mask && !mask->empty() && llvm::any_of(*mask, [](bool v) { return v; }) &&
      (!steps || steps->empty())) {
    return emitOpError(
        "tail_rot_steps must be provided when has_tail_rot has true entries");
  }
  if (!ShapedType::isDynamic(expectedDegree)) {
    for (int32_t idx = 0; idx < numOut; ++idx) {
      if (auto step = getTailRotStepForOutput(idx)) {
        int64_t absStep = *step < 0 ? -static_cast<int64_t>(*step)
                                    : static_cast<int64_t>(*step);
        if (absStep >= expectedDegree / 2) {
          return emitOpError("rot_step magnitude (")
                 << absStep << ") must be < N / 2 (" << (expectedDegree / 2)
                 << ")";
        }
      }
    }
  }

  if (failed(verifyLimbAndPartitionAttrs(getOperation(), firstOutTy,
                                         std::nullopt, getPartitionId(),
                                         getPartitionSize()))) {
    return failure();
  }

  Region& body = getBody();
  if (body.empty()) {
    return emitOpError("body region must not be empty");
  }
  Block& block = body.front();
  if (static_cast<int32_t>(block.getNumArguments()) != numIn) {
    return emitOpError("body block must have ")
           << numIn << " i32 argument(s) matching num_inputs_per_op, got "
           << block.getNumArguments();
  }
  for (auto [idx, arg] : llvm::enumerate(block.getArguments())) {
    if (!arg.getType().isInteger(32)) {
      return emitOpError("body block argument #")
             << idx << " must have type i32, got " << arg.getType();
    }
  }
  if (block.empty()) {
    return emitOpError("body block must terminate with cerium_gpu.yield");
  }
  auto yieldOp = ::llvm::dyn_cast<YieldOp>(block.getTerminator());
  if (!yieldOp) {
    return emitOpError("body block must terminate with cerium_gpu.yield");
  }
  if (static_cast<int32_t>(yieldOp.getValues().size()) != numOut) {
    return emitOpError("yield operand count (")
           << yieldOp.getValues().size() << ") must match num_outputs_per_op ("
           << numOut << ")";
  }
  return success();
}

}  // namespace mlir::heir::cerium_gpu
