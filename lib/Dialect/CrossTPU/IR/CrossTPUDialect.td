#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def CrossTPU_Dialect : Dialect {
  let name = "cross_tpu";
  let summary = "RNS polynomial tensor dialect for XLA/TPU lowering.";
  let description = [{
    Intermediate dialect between HEIR's scheme/LWE dialects and `stablehlo`.
    Operations act on statically shaped rank-4 `ui32` tensors
    `tensor<batch x size x N x num_moduli x ui32>`, with
    master moduli stored on the enclosing module via `#cross_tpu.params`.
  }];

  let cppNamespace = "::mlir::heir::cross_tpu";

  let useDefaultAttributePrinterParser = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
}

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_
