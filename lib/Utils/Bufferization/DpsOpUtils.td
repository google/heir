#ifndef LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_
#define LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Verifies that an operation does not mix RankedTensorType and MemRefType
// operands (dual tensor/memref DPS ops must be wholly in tensor or buffer form).
def NoMixedTensorMemRef : NativeOpTrait<"NoMixedTensorMemRef"> {
  let cppNamespace = "::mlir::heir";
}

// Common traits for dual tensor/memref destination-passing style (DPS) ops.
defvar DpsOpTraits = [
  DestinationStyleOpInterface,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
];

// Out-of-line MemoryEffectsOpInterface::getEffects definition delegating to
// ::mlir::heir::getDpsMemoryEffects. Expects the concrete op class to declare
// `readsDpsInit()` (static or member).
defvar DpsGetEffectsDef = [{
  void $cppClass::getEffects(::llvm::SmallVectorImpl<
      ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
          &effects) {
    ::mlir::heir::getDpsMemoryEffects(
        getOperation(), readsDpsInit(), effects);
  }
}];

#endif  // LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_
