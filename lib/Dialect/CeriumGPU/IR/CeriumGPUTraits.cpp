#include "lib/Dialect/CeriumGPU/IR/CeriumGPUTraits.h"

#include <cstdint>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

void getDpsMemoryEffects(
    Operation* op, bool readsDpsInit,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects) {
  auto dpsOp = ::llvm::cast<DestinationStyleOpInterface>(op);
  for (OpOperand& operand : op->getOpOperands()) {
    if (!::llvm::isa<MemRefType>(operand.get().getType())) continue;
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

LogicalResult verifyDpsOp(Operation* op) {
  bool hasTensor = false;
  bool hasMemRef = false;
  for (Type t : op->getOperandTypes()) {
    if (::llvm::isa<RankedTensorType>(t)) hasTensor = true;
    if (::llvm::isa<MemRefType>(t)) hasMemRef = true;
  }
  if (hasTensor && hasMemRef) {
    return op->emitOpError("cannot mix tensor and memref operands");
  }

  if (auto dpsOp = ::llvm::dyn_cast<DestinationStyleOpInterface>(op)) {
    if (hasMemRef && op->getNumResults() != 0) {
      return op->emitOpError("memref-mode DPS op must have 0 results, but got ")
             << op->getNumResults();
    }
    if (hasTensor) {
      if (op->getNumResults() != dpsOp.getNumDpsInits()) {
        return op->emitOpError("tensor-mode DPS op expected ")
               << dpsOp.getNumDpsInits() << " results, but got "
               << op->getNumResults();
      }
      for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
        Type resTy = op->getResult(i).getType();
        Type initTy = dpsOp.getDpsInitOperand(i)->get().getType();
        if (resTy != initTy) {
          return op->emitOpError("tensor-mode DPS op result #")
                 << i << " type (" << resTy << ") must match init type ("
                 << initTy << ")";
        }
      }
    }
  }

  if (auto mod = op->getParentOfType<ModuleOp>()) {
    if (auto params = mod->getAttrOfType<ParamsAttr>(
            CeriumGPUDialect::kCeriumGpuParamsAttr)) {
      int64_t expectedDegree = static_cast<int64_t>(params.getDegree());
      int64_t maxLimbs = static_cast<int64_t>(params.getNumLimbs());
      StringRef opName = op->getName().getStringRef();
      bool skipInputDegreeCheck = opName == "cerium_gpu.mul_periodic" ||
                                  opName == "cerium_gpu.fused_kernel" ||
                                  opName == "cerium_gpu.batched_fused";
      for (OpOperand& operand : op->getOpOperands()) {
        auto shaped = ::llvm::dyn_cast<ShapedType>(operand.get().getType());
        if (!shaped || !shaped.hasRank() || shaped.getRank() != 2) continue;
        bool isInit = false;
        if (auto dpsOp = ::llvm::dyn_cast<DestinationStyleOpInterface>(op)) {
          isInit = dpsOp.isDpsInit(&operand);
        }
        if (isInit || !skipInputDegreeCheck) {
          int64_t degree = shaped.getDimSize(1);
          if (!ShapedType::isDynamic(degree) && degree != expectedDegree) {
            return op->emitOpError("polynomial degree (")
                   << degree << ") does not match module cerium_gpu.params "
                   << "degree 2^" << params.getLogN() << " (" << expectedDegree
                   << ")";
          }
        }
        int64_t limbs = shaped.getDimSize(0);
        if (!ShapedType::isDynamic(limbs) && limbs > maxLimbs) {
          return op->emitOpError("operand limb count (")
                 << limbs << ") exceeds module cerium_gpu.params prime count ("
                 << maxLimbs << ")";
        }
      }
    }
  }

  return success();
}

}  // namespace mlir::heir::cerium_gpu
