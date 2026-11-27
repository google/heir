#ifndef LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_PASSES_TD_
#define LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_PASSES_TD_

include "mlir/Pass/PassBase.td"

def CKKSToCeriumGPU : Pass<"ckks-to-cerium-gpu", "ModuleOp"> {
  let summary = "Lower `ckks` operations on RNS ciphertexts to `cerium_gpu`.";

  let description = [{
    Converts `ckks` operations on `!lwe.lwe_ciphertext` values with 28-bit
    `!rns.rns<!mod_arith.int<q_i>, ...>` coefficients into limb-major 2D
    `tensor<L x N x i32>` operations in the `cerium_gpu` dialect, attaching
    `#cerium_gpu.params` to the enclosing `ModuleOp` if not already present.
  }];

  let options = [
    ListOption<"auxPrimes", "aux-primes", "int64_t",
               "Optional 28-bit auxiliary primes appended to #cerium_gpu.params">,
    Option<"digitPolicy", "digit-policy", "std::string",
           "\"cerium_28b_1gpu\"",
           "Digit decomposition / GPU partitioning policy recorded in #cerium_gpu.params">,
  ];

  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::tensor::TensorDialect",
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::lwe::LWEDialect",
    "mlir::heir::rns::RNSDialect",
  ];
}

#endif  // LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_PASSES_TD_
