#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUTYPES_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUTYPES_TD_

include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/OpBase.td"

def HasCrossTPUEncodingPred
    : CPred<"::llvm::isa_and_nonnull<::mlir::heir::cross_tpu::EncodingAttr>("
            "::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding())">;

class CrossTPU_Type<list<Type> elems, int rank, string descr>
    : ConfinedType<
          RankedTensorOf<elems>,
          [HasAnyRankOfPred<[rank]>, HasStaticShapePred, HasCrossTPUEncodingPred],
          descr,
          "::mlir::RankedTensorType">;

def CrossTPU_Rank4Tensor : CrossTPU_Type<
    [UI32], 4,
    "statically shaped rank-4 ui32 RNS polynomial tensor<batch x size x N x num_moduli x ui32, #cross_tpu.encoding>">;

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUTYPES_TD_
