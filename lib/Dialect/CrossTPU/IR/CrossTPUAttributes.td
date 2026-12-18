#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_

include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/TensorEncoding.td"

def CrossTPU_EncodingAttr : AttrDef<CrossTPU_Dialect, "Encoding", [
    DeclareAttrInterfaceMethods<VerifiableTensorEncoding>
]> {
  let mnemonic = "encoding";
  let summary = "Marks a rank-4 ui32 tensor as a CrossTPU RNS polynomial tensor.";
  let description = [{
    Tensor encoding attribute attached to `RankedTensorType` to distinguish
    CrossTPU RNS polynomial tensors
    `tensor<batch x size x N x num_moduli x ui32, #cross_tpu.encoding>`
    from unrelated rank-4 `ui32` tensors in the same module.
  }];
}

def CrossTPU_ParamsAttr : AttrDef<CrossTPU_Dialect, "Params"> {
  let mnemonic = "params";
  let summary = "Module-level RNS modulus chain parameters.";
  let description = [{
    Module-level attribute recording the main RNS prime moduli `qtower`
    (in level order) and auxiliary key-switching prime moduli `ptower`,
    all in `(1, 2^32)`.
  }];

  let parameters = (ins
    AttrParameter<"::mlir::DenseI64ArrayAttr",
                  "Main RNS prime moduli">:$qtower,
    AttrParameter<"::mlir::DenseI64ArrayAttr",
                  "Auxiliary key-switching prime moduli">:$ptower
  );

  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_
