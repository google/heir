#ifndef LIB_TRANSFORMS_LINALGFUSELINEAROPS_LINALGFUSELINEAROPS_TD_
#define LIB_TRANSFORMS_LINALGFUSELINEAROPS_LINALGFUSELINEAROPS_TD_

include "mlir/Pass/PassBase.td"

def LinalgComplexifyMatmulOps : Pass<"linalg-complexify-matmul-ops", "ModuleOp"> {
  let summary = "Complexify matrix multiplication operations.";

  let description = [{
    Applies algebraic transformations to real-valued matrix multiplication
    operations, converting eligible operations into equivalent
    complex-valued matrix multiplications.

    The pass identifies opportunities to combine multiple real-valued
    matrix multiplications into complex-valued operations, reducing the
    number of matrix multiplications required.}];

  let dependentDialects = [
    "mlir::linalg::LinalgDialect",
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect"
  ];
}

#endif // LIB_TRANSFORMS_LINALGFUSELINEAROPS_LINALGFUSELINEAROPS_TD_
