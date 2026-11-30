#ifndef LIB_DIALECT_LWE_IR_LWETRAITS_TD_
#define LIB_DIALECT_LWE_IR_LWETRAITS_TD_

include "mlir/IR/OpBase.td"

def SameOperandsAndResultRings:  NativeOpTrait<"SameOperandsAndResultRings"> {
  let cppNamespace = "::mlir::heir::lwe";
}

def SameOperandsAndResultEncodings:  NativeOpTrait<"SameOperandsAndResultEncodings"> {
  let cppNamespace = "::mlir::heir::lwe";
}

def AllCiphertextTypesMatch:  NativeOpTrait<"AllCiphertextTypesMatch"> {
  let cppNamespace = "::mlir::heir::lwe";
}

def IsCiphertextPlaintextOp:  NativeOpTrait<"IsCiphertextPlaintextOp"> {
  let cppNamespace = "::mlir::heir::lwe";
}

class HasCiphertextSpaceSizePred<string name, int size> :
    And<[
      CPred<"::llvm::isa<::mlir::heir::lwe::LWECiphertextType>("
            "::mlir::getElementTypeOrSelf($" # name # ".getType()))">,
      CPred<"::llvm::cast<::mlir::heir::lwe::LWECiphertextType>("
            "::mlir::getElementTypeOrSelf($" # name # ".getType()))"
            ".getCiphertextSpace().getSize() == " # size>
    ]>;

class HasCiphertextSpaceSize<list<string> names, int size> :
    PredOpTrait<
        !if(!eq(!size(names), 1),
            !interleave(names, ", ") # " has ciphertext space size " # size,
            "all of {" # !interleave(names, ", ") #
                "} have ciphertext space size " # size),
        And<!foreach(n, names, HasCiphertextSpaceSizePred<n, size>)>> {
  list<string> values = names;
}

#endif // LIB_DIALECT_LWE_IR_LWETRAITS_TD_
