#ifndef LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_
#define LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Verifies that an operation does not mix TensorType and BaseMemRefType
// operands (dual tensor/memref DPS ops must be wholly in tensor or buffer form).
def NoMixedTensorMemRef : NativeOpTrait<"NoMixedTensorMemRef"> {
  let cppNamespace = "::mlir::heir";
}

// Configures memory effects and bufferization behavior for dual tensor/memref
// destination-passing style (DPS) operations.
//
// Defaults are conservative:
// - `readsDpsInit()` returns `true` (init operands are assumed read as well as
//   written).
// - `isElementwiseInPlace()` returns `false` (inputs are not assumed safe to
//   alias an init in place).
// - `shouldReconcileBufferLayouts()` returns `false` (mismatched memref layouts
//   are not automatically cast to fully-dynamic layout).
def DpsBufferizationOpInterface
    : OpInterface<"DpsBufferizationOpInterface",
                  [DestinationStyleOpInterface]> {
  let cppNamespace = "::mlir::heir";
  let description = [{
    Configures memory effects and bufferization behavior for dual tensor/memref
    destination-passing style (DPS) operations.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns true if the operation reads its DPS init operands in addition
        to writing them. Defaults conservatively to true.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"readsDpsInit",
      /*args=*/(ins),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{ return true; }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if an input operand may alias a DPS init operand in place
        without a read-after-write conflict. Defaults conservatively to false.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isElementwiseInPlace",
      /*args=*/(ins),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{ return false; }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if bufferized operands that shared the same
        pre-bufferization TensorType but disagree on memref layout should be
        cast to a common fully-dynamic layout during bufferization. Defaults to
        false.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"shouldReconcileBufferLayouts",
      /*args=*/(ins),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{ return false; }]
    >,
  ];
}

// Common traits for dual tensor/memref destination-passing style (DPS) ops.
defvar DpsOpTraits = [
  DestinationStyleOpInterface,
  DpsBufferizationOpInterface,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
];

// Out-of-line MemoryEffectsOpInterface::getEffects definition delegating to
// ::mlir::heir::getDpsMemoryEffects using DpsBufferizationOpInterface.
defvar DpsGetEffectsDef = [{
  void $cppClass::getEffects(::llvm::SmallVectorImpl<
      ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
          &effects) {
    ::mlir::heir::getDpsMemoryEffects(*this, effects);
  }
}];

#endif  // LIB_UTILS_BUFFERIZATION_DPSOPUTILS_TD_
