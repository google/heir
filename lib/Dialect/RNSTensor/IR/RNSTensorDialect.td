#ifndef LIB_DIALECT_RNSTENSOR_IR_RNSTENSORDIALECT_TD_
#define LIB_DIALECT_RNSTENSOR_IR_RNSTENSORDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def RNSTensor_Dialect : Dialect {
  let name = "rns_tensor";
  let summary = "RNS polynomial tensor dialect for XLA/TPU lowering.";
  let description = [{
    Intermediate dialect between HEIR's scheme/LWE dialects and `stablehlo`.
    Operations act on statically shaped rank-4 `ui32` tensors
    `tensor<batch x size x N x num_moduli x ui32>`, with
    master moduli stored on the enclosing module via `#rns_tensor.params`.
  }];

  let cppNamespace = "::mlir::heir::rns_tensor";

  let useDefaultAttributePrinterParser = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
}

#endif  // LIB_DIALECT_RNSTENSOR_IR_RNSTENSORDIALECT_TD_
