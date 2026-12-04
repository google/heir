// RUN: heir-opt '--annotate-module=backend=lattigo scheme=ckks' '--mlir-to-ckks=min-slot-count=1024 greedy-modulus-switch-after-mul=true scaling-mod-bits=45 first-mod-bits=0' %s | FileCheck %s

// Regression test for https://github.com/google/heir/issues/3691 (linalg.matvec / kernel.linear_transform)
// 8x8 all-ones matrix with |x| <= 1 has output range 8 -> ceil(log2(8)) + 2 = 5 extra bits -> firstModBits = 50.
// A 50-bit prime is ~1.12e15 (16 digits), whereas before the fix range was 1 -> 47-bit prime (15 digits, ~1.4e14).
// CHECK: #ckks.scheme_param<logN = {{[0-9]+}}, Q = {{\[[0-9]{16},}}
func.func @f(%arg0 : tensor<8xf32> {secret.secret}) -> tensor<8xf32> {
  %matrix = arith.constant dense<1.0> : tensor<8x8xf32>
  %out = arith.constant dense<0.0> : tensor<8xf32>
  %0 = linalg.matvec ins(%matrix, %arg0 : tensor<8x8xf32>, tensor<8xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
