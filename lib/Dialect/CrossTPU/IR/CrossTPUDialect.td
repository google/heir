#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def CrossTPU_Dialect : Dialect {
  let name = "cross_tpu";
  let summary = "A CKKS implementation for TPU.";
  let description = [{
    This dialect contains operations for CKKS optimized for TPU,
    based on the [CROSS project](https://github.com/EfficientPPML/CROSS).
    Elements along limb `i` are canonical residues in `[0, q_i)`. Ciphertext
    polynomials are assumed to be in NTT (evaluation) domain, matching CROSS.
  }];

  let cppNamespace = "::mlir::heir::cross_tpu";

  let useDefaultAttributePrinterParser = 1;
  let useDefaultOperationRegistration = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
}

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUDIALECT_TD_
