#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ENUMS_TD_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ENUMS_TD_

include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Evaluation Key Kind Enum (matches Cerium::Backend::EvalKeyType)
//===----------------------------------------------------------------------===//

def CeriumGPU_EvalKeyKind_Relinearization : I32EnumCase<"Relinearization", 0, "relinearization">;
def CeriumGPU_EvalKeyKind_Rotation : I32EnumCase<"Rotation", 1, "rotation">;
def CeriumGPU_EvalKeyKind_Conjugation : I32EnumCase<"Conjugation", 2, "conjugation">;
def CeriumGPU_EvalKeyKind_Bootstrap : I32EnumCase<"Bootstrap", 3, "bootstrap">;
def CeriumGPU_EvalKeyKind_Ephemeral : I32EnumCase<"Ephemeral", 4, "ephemeral">;
def CeriumGPU_EvalKeyKind_Bootstrap2 : I32EnumCase<"Bootstrap2", 5, "bootstrap2">;
def CeriumGPU_EvalKeyKind_RotationInv : I32EnumCase<"RotationInv", 6, "rotation_inv">;

def CeriumGPU_EvalKeyKindEnum : I32Enum<"EvalKeyKind", "Cerium evaluation key kind", [
  CeriumGPU_EvalKeyKind_Relinearization,
  CeriumGPU_EvalKeyKind_Rotation,
  CeriumGPU_EvalKeyKind_Conjugation,
  CeriumGPU_EvalKeyKind_Bootstrap,
  CeriumGPU_EvalKeyKind_Ephemeral,
  CeriumGPU_EvalKeyKind_Bootstrap2,
  CeriumGPU_EvalKeyKind_RotationInv
]> {
  let cppNamespace = "::mlir::heir::cerium_gpu";
}

//===----------------------------------------------------------------------===//
// Plaintext Memory Pool Kind Enum
//===----------------------------------------------------------------------===//

def CeriumGPU_PlainPoolKind_Pinned : I32EnumCase<"Pinned", 0, "pinned">;
def CeriumGPU_PlainPoolKind_Remappable : I32EnumCase<"Remappable", 1, "remappable">;

def CeriumGPU_PlainPoolKindEnum : I32Enum<"PlainPoolKind", "Cerium plaintext device memory pool kind", [
  CeriumGPU_PlainPoolKind_Pinned,
  CeriumGPU_PlainPoolKind_Remappable
]> {
  let cppNamespace = "::mlir::heir::cerium_gpu";
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ENUMS_TD_
