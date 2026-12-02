#ifndef LIB_DIALECT_RNSTENSOR_IR_RNSTENSORTYPES_TD_
#define LIB_DIALECT_RNSTENSOR_IR_RNSTENSORTYPES_TD_

include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/OpBase.td"

class RNSTensor_Type<list<Type> elems, int rank, string descr>
    : ConfinedType<
          RankedTensorOf<elems>,
          [HasAnyRankOfPred<[rank]>, HasStaticShapePred],
          descr,
          "::mlir::RankedTensorType">;

def RNSTensor_Rank4Tensor : RNSTensor_Type<
    [UI32], 4,
    "statically shaped rank-4 ui32 RNS polynomial tensor<batch x size x N x num_moduli x ui32>">;

#endif  // LIB_DIALECT_RNSTENSOR_IR_RNSTENSORTYPES_TD_
