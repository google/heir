#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_

include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"

def CrossTPU_ParamsAttr : AttrDef<CrossTPU_Dialect, "Params"> {
  let mnemonic = "params";
  let summary = "Module-level RNS modulus chain parameters.";
  let description = [{
    Module-level attribute recording the main RNS prime moduli `qtower`
    (in level order) and optional auxiliary key-switching prime moduli `ptower`,
    all in `(1, 2^32)`.
  }];

  let parameters = (ins
    AttrParameter<"::mlir::DenseI64ArrayAttr",
                  "Main RNS prime moduli">:$qtower,
    OptionalParameter<"::mlir::DenseI64ArrayAttr",
                      "Optional auxiliary key-switching prime moduli">:$ptower
  );

  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUATTRIBUTES_TD_
