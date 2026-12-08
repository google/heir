// RUN: heir-opt --split-input-file '--annotate-module=backend=lattigo scheme=ckks' '--mlir-to-ckks=scaling-mod-bits=45 first-mod-bits=0' %s | FileCheck %s

// Regression test for https://github.com/google/heir/issues/3690
// 0.5 - 64*x with |x| <= 1 has range 64.5 -> ceil(log2(64.5)) + 2 = 9 extra bits -> firstModBits = 54.
// A 54-bit prime is ~1.8e16 (17 digits), whereas before the fix range was 0.5 -> 46-bit prime (14 digits).
// CHECK: #ckks.scheme_param<logN = {{[0-9]+}}, Q = {{\[[0-9]{17},}}
func.func @f(%x: f32 {secret.secret}) -> f32 {
  %c = arith.constant 64.0 : f32
  %half = arith.constant 0.5 : f32
  %m = arith.mulf %x, %c : f32
  %y = arith.subf %half, %m : f32
  return %y : f32
}

// -----

// -x + (-0.125) is rewritten to arith.subf -0.125, %x before generate-param-ckks.
// Range is 1.125 -> ceil(log2(1.125)) + 2 = 3 extra bits -> firstModBits = 48 (15 digits, vs 44 bits / 14 digits before fix).
// CHECK: #ckks.scheme_param<logN = {{[0-9]+}}, Q = {{\[[0-9]{15}\]}}
func.func @neg_add(%x: f32 {secret.secret}) -> f32 {
  %c = arith.constant -0.125 : f32
  %neg = arith.negf %x : f32
  %y = arith.addf %neg, %c : f32
  return %y : f32
}
