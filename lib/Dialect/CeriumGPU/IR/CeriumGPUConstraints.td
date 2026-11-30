#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_CONSTRAINTS_TD_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_CONSTRAINTS_TD_

include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/Constraints.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Type Constraints
//===----------------------------------------------------------------------===//

// Dim 0 is either dynamic (`?`) or strictly positive (`> 0`).
def CeriumGPU_Dim0ValidPred : CPred<
    "(::mlir::ShapedType::isDynamic(::llvm::cast<::mlir::ShapedType>($_self).getDimSize(0)) || "
    "::llvm::cast<::mlir::ShapedType>($_self).getDimSize(0) > 0)">;

// Dim 1 is static and a power of two >= 2.
def CeriumGPU_Dim1Pow2Pred : CPred<
    "!::mlir::ShapedType::isDynamic(::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1)) && "
    "::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1) >= 2 && "
    "(::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1) & "
    "(::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1) - 1)) == 0">;

// Dim 1 is either dynamic (`?`) or strictly positive (`> 0`).
def CeriumGPU_Dim1PositiveOrDynPred : CPred<
    "(::mlir::ShapedType::isDynamic(::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1)) || "
    "::llvm::cast<::mlir::ShapedType>($_self).getDimSize(1) > 0)">;

// 2D polynomial tensor of i32 elements: tensor<L x N x i32> (or <? x N x i32>)
// where N >= 2 is a power of two.
def CeriumGPU_PolyTensor : ConfinedType<
    TensorRankOf<[I32], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1Pow2Pred],
    "2D tensor<L x N x i32> polynomial with power-of-two N >= 2",
    "::mlir::RankedTensorType">;

// 2D polynomial buffer of i32 elements: memref<L x N x i32> (or <? x N x i32>)
// where N >= 2 is a power of two.
def CeriumGPU_PolyBuffer : ConfinedType<
    MemRefRankOf<[I32], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1Pow2Pred],
    "2D memref<L x N x i32> buffer with power-of-two N >= 2",
    "::mlir::MemRefType">;

// Dual tensor/memref 2D polynomial type.
def CeriumGPU_PolyLike : AnyTypeOf<
    [CeriumGPU_PolyBuffer, CeriumGPU_PolyTensor],
    "2D tensor<L x N x i32> polynomial or memref<L x N x i32> buffer with power-of-two N >= 2",
    "::mlir::ShapedType">;

// Wide 2D polynomial tensor/memref of i64 elements (accumulators).
def CeriumGPU_WidePolyTensor : ConfinedType<
    TensorRankOf<[I64], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1Pow2Pred],
    "2D tensor<L x N x i64> wide polynomial with power-of-two N >= 2",
    "::mlir::RankedTensorType">;

def CeriumGPU_WidePolyBuffer : ConfinedType<
    MemRefRankOf<[I64], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1Pow2Pred],
    "2D memref<L x N x i64> wide polynomial buffer with power-of-two N >= 2",
    "::mlir::MemRefType">;

def CeriumGPU_WidePolyLike : AnyTypeOf<
    [CeriumGPU_WidePolyBuffer, CeriumGPU_WidePolyTensor],
    "2D tensor<L x N x i64> or memref<L x N x i64> wide polynomial",
    "::mlir::ShapedType">;

// 1D per-limb scalar tensor/memref of i32 elements.
def CeriumGPU_LimbScalarTensor : ConfinedType<
    TensorRankOf<[I32], [1]>,
    [CeriumGPU_Dim0ValidPred],
    "1D tensor<L x i32> per-limb scalar array",
    "::mlir::RankedTensorType">;

def CeriumGPU_LimbScalarBuffer : ConfinedType<
    MemRefRankOf<[I32], [1]>,
    [CeriumGPU_Dim0ValidPred],
    "1D memref<L x i32> per-limb scalar buffer",
    "::mlir::MemRefType">;

def CeriumGPU_LimbScalarLike : AnyTypeOf<
    [CeriumGPU_LimbScalarBuffer, CeriumGPU_LimbScalarTensor],
    "1D tensor<L x i32> or memref<L x i32> per-limb scalar",
    "::mlir::ShapedType">;

// 2D periodic plaintext tensor/memref of i32 elements.
def CeriumGPU_PeriodicPlainTensor : ConfinedType<
    TensorRankOf<[I32], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1PositiveOrDynPred],
    "2D tensor<L x P x i32> periodic plaintext",
    "::mlir::RankedTensorType">;

def CeriumGPU_PeriodicPlainBuffer : ConfinedType<
    MemRefRankOf<[I32], [2]>,
    [CeriumGPU_Dim0ValidPred, CeriumGPU_Dim1PositiveOrDynPred],
    "2D memref<L x P x i32> periodic plaintext buffer",
    "::mlir::MemRefType">;

def CeriumGPU_PeriodicPlainLike : AnyTypeOf<
    [CeriumGPU_PeriodicPlainBuffer, CeriumGPU_PeriodicPlainTensor],
    "2D tensor<L x P x i32> or memref<L x P x i32> periodic plaintext",
    "::mlir::ShapedType">;

//===----------------------------------------------------------------------===//
// Native Traits
//===----------------------------------------------------------------------===//

def CeriumGPU_DualDpsOp : NativeOpTrait<"DualDpsOp"> {
  let cppNamespace = "::mlir::heir::cerium_gpu";
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_CONSTRAINTS_TD_
