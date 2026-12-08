// RUN: heir-opt '--annotate-module=backend=lattigo scheme=ckks' '--mlir-to-ckks=scaling-mod-bits=45 first-mod-bits=0' %s | FileCheck %s

// Regression test for https://github.com/google/heir/issues/3691 (math.exp / kernel.eval_chebyshev)
// On [-1, 1], sum_k |c_k| ~ 2.72 -> ceil(log2(2.72)) + 2 = 4 extra bits -> firstModBits = 49.
// A 49-bit prime is ~5.6e14 (starts with 5, 15 digits), whereas before the fix range was 1 -> 47-bit prime (~1.4e14).
// CHECK: #ckks.scheme_param<logN = {{[0-9]+}}, Q = {{\[5[0-9]{14},}}
func.func @f(%x: f32 {secret.secret}) -> f32 {
  %y = math.exp %x : f32
  return %y : f32
}
