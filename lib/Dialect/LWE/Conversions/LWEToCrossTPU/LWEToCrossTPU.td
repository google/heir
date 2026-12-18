#ifndef LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_TD_
#define LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_TD_

include "mlir/Pass/PassBase.td"

def LWEToCrossTPU : Pass<"lwe-to-cross-tpu", "mlir::ModuleOp"> {
  let summary = "Lower `lwe` to `cross_tpu` dialect.";

  let description = [{
    This pass lowers Ring-LWE operations in the `lwe` dialect to the
    `cross_tpu` dialect, attaching the RNS prime tower as a
    `cross_tpu.params` attribute on the enclosing module. Operands are assumed
    to be in NTT (evaluation) domain, so `lwe.rmul` expands into elementwise
    `cross_tpu.mul` and `cross_tpu.add` convolution using `tensor.extract_slice`
    and `tensor.concat` along dimension 1.
  }];

  let dependentDialects = [
    "mlir::heir::cross_tpu::CrossTPUDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_TD_
