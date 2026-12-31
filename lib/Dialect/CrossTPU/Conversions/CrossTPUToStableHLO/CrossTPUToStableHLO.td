#ifndef LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_TD_
#define LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_TD_

include "mlir/Pass/PassBase.td"

def CrossTPUToStableHLO : Pass<"cross-tpu-to-stablehlo", "mlir::ModuleOp"> {
  let summary = "Lower `cross_tpu` operations to `stablehlo` canonical rank-5 tensors.";

  let description = [{
    Lowers `cross_tpu` operations on rank-4 `ui32` tensors
    `tensor<batch x size x N x num_moduli x ui32, #cross_tpu.encoding>` to
    `stablehlo` operations on tiled rank-5 `ui32` tensors
    `tensor<batch x size x r x c x num_moduli x ui32>` (stripping the
    `#cross_tpu.encoding` attribute), where `r * c == N` is a power of two and
    moduli are read from the enclosing module's `cross_tpu.params` attribute.
    Unencoded rank-4 `ui32` tensors in the same module are left untouched.
    `cross_tpu.mul` lowers via Barrett reduction, and `#cross_tpu.encoding`
    `tensor.extract_slice` / `tensor.concat` ops along dimension 1 lower to
    `stablehlo.slice` / `stablehlo.concatenate`.

    When `r` and `c` are both `0` (default), they are auto-computed as
    `r = 2^(floor(log2(N) / 2))` and `c = N / r`; if only one of `r` or `c` is
    `0`, it is auto-computed as `N` divided by the other dimension.

    Input `ui32` tensor elements are assumed to be canonical residues in
    `[0, q_i)` for each active modulus `q_i`, and all lowered ops preserve this
    invariant. External callers supplying unreduced buffers must validate or
    reduce them modulo `q_i` at the host/deserialization boundary.
  }];

  let dependentDialects = [
    "mlir::stablehlo::StablehloDialect",
  ];

  let options = [
    Option<"r", "r", "int",
           /*default=*/"0",
           "TPU tiling row dimension (0 = auto-compute from ring degree N)">,
    Option<"c", "c", "int",
           /*default=*/"0",
           "TPU tiling column dimension (0 = auto-compute from ring degree N)">,
  ];
}

#endif  // LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_TD_
