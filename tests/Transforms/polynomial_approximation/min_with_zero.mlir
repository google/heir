// RUN: heir-opt --polynomial-approximation %s | FileCheck %s

// min(x, 0) on a secret is rewritten to x - max(x, 0) before approximation.
// When both max(x, 0) and min(x, 0) appear (as in torch's LeakyReLU and ELU),
// CSE deduplicates the two ReLU polynomial evaluations into one.

// CHECK: @leaky_relu_cse
// CHECK-SAME: (%[[X:.*]]: tensor<4xf32>
// CHECK: %[[RELU:.*]] = polynomial.eval {{.*}}%[[X]]
// CHECK-NOT: polynomial.eval
// CHECK: %[[MIN:.*]] = arith.subf %[[X]], %[[RELU]] : tensor<4xf32>
// CHECK: %[[SCALED:.*]] = arith.mulf %[[MIN]], %{{.*}} : tensor<4xf32>
// CHECK: %[[RES:.*]] = arith.addf %[[RELU]], %[[SCALED]] : tensor<4xf32>
// CHECK: return %[[RES]]
func.func @leaky_relu_cse(%x: tensor<4xf32> {secret.secret}) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %alpha = arith.constant dense<0.01> : tensor<4xf32>
  %pos = arith.maximumf %zero, %x : tensor<4xf32>
  %neg = arith.minimumf %zero, %x : tensor<4xf32>
  %scaled = arith.mulf %neg, %alpha : tensor<4xf32>
  %res = arith.addf %pos, %scaled : tensor<4xf32>
  return %res : tensor<4xf32>
}

// Domain and degree attributes on min(x, 0) are forwarded to the ReLU.
// CHECK: @min_zero_attrs
// CHECK-SAME: (%[[X:.*]]: f32
// CHECK: %[[RELU:.*]] = polynomial.eval {{.*}}%[[X]]
// CHECK-SAME: domain_lower = -2.000000e+00 : f64
// CHECK-SAME: domain_upper = 2.000000e+00 : f64
// CHECK: %[[RES:.*]] = arith.subf %[[X]], %[[RELU]] : f32
// CHECK: return %[[RES]]
func.func @min_zero_attrs(%x: f32 {secret.secret}) -> f32 {
  %zero = arith.constant 0.0 : f32
  %0 = arith.minimumf %x, %zero {domain_lower = -2.0 : f64, domain_upper = 2.0 : f64, degree = 3 : i32} : f32
  return %0 : f32
}

// Cleartext min(x, 0) is left unchanged.
// CHECK: @cleartext_min_zero
// CHECK: arith.minimumf
// CHECK-NOT: polynomial.eval
func.func @cleartext_min_zero(%x: f32) -> f32 {
  %zero = arith.constant 0.0 : f32
  %0 = arith.minimumf %x, %zero : f32
  return %0 : f32
}
