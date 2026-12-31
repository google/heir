// RUN: heir-opt --cross-tpu-to-stablehlo --split-input-file %s | FileCheck %s --implicit-check-not=cross_tpu.

// Fast Barrett path (all q <= 2^31, s <= 62): single final select, no mixed-width mask.
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 1073563649], ptower = [163841]>
} {
  // CHECK: func.func @test_mul_fast(%[[LHS:.*]]: tensor<1x2x4x4x2xui32>, %[[RHS:.*]]: tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui32>
  // CHECK: %[[LHS64:.*]] = stablehlo.convert %[[LHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[RHS64:.*]] = stablehlo.convert %[[RHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[PROD:.*]] = stablehlo.multiply %[[LHS64]], %[[RHS64]] : tensor<1x2x4x4x2xui64>
  // CHECK: stablehlo.constant dense<4294967295> : tensor<1x2x4x4x2xui64>
  // CHECK: stablehlo.constant dense<32> : tensor<1x2x4x4x2xui64>
  // CHECK: stablehlo.and %[[PROD]]
  // CHECK: stablehlo.shift_right_logical %[[PROD]]
  // CHECK: stablehlo.subtract %[[PROD]]
  // CHECK: stablehlo.compare GE, {{.*}} UNSIGNED
  // CHECK: %[[SEL:.*]] = stablehlo.select
  // CHECK-NOT: stablehlo.select
  // CHECK: %[[RES:.*]] = stablehlo.convert %[[SEL]] : (tensor<1x2x4x4x2xui64>) -> tensor<1x2x4x4x2xui32>
  // CHECK: return %[[RES]] : tensor<1x2x4x4x2xui32>
  func.func @test_mul_fast(
      %lhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    %prod = cross_tpu.mul %lhs, %rhs : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %prod : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }
}

// -----

// Full-width Barrett path (all q > 2^31, s == 64): 32-bit-limb multiply-high, single final select.
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [4294967291], ptower = [163841]>
} {
  // CHECK: func.func @test_mul_full_width(%[[LHS:.*]]: tensor<1x2x4x4x1xui32>, %[[RHS:.*]]: tensor<1x2x4x4x1xui32>) -> tensor<1x2x4x4x1xui32>
  // CHECK: %[[PROD:.*]] = stablehlo.multiply
  // CHECK: stablehlo.constant dense<4294967295> : tensor<1x2x4x4x1xui64>
  // CHECK: stablehlo.constant dense<32> : tensor<1x2x4x4x1xui64>
  // CHECK: stablehlo.subtract %[[PROD]]
  // CHECK: %[[SEL:.*]] = stablehlo.select
  // CHECK-NOT: stablehlo.select
  // CHECK: %[[RES:.*]] = stablehlo.convert %[[SEL]] : (tensor<1x2x4x4x1xui64>) -> tensor<1x2x4x4x1xui32>
  // CHECK: return %[[RES]] : tensor<1x2x4x4x1xui32>
  func.func @test_mul_full_width(
      %lhs: tensor<1x2x16x1xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x1xui32, #cross_tpu.encoding>) -> tensor<1x2x16x1xui32, #cross_tpu.encoding> {
    %prod = cross_tpu.mul %lhs, %rhs : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    return %prod : tensor<1x2x16x1xui32, #cross_tpu.encoding>
  }
}

// -----

// Mixed Barrett path (one q <= 2^31, one q > 2^31): selects per-lane quotient using i1 mask.
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 4294967291], ptower = [163841]>
} {
  // CHECK: func.func @test_mul_mixed(%[[LHS:.*]]: tensor<1x2x4x4x2xui32>, %[[RHS:.*]]: tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui32>
  // CHECK: stablehlo.constant dense<[false, true]> : tensor<2xi1>
  // CHECK: stablehlo.broadcast_in_dim {{.*}}, dims = [4] : (tensor<2xi1>) -> tensor<1x2x4x4x2xi1>
  // CHECK: stablehlo.select
  // CHECK: stablehlo.select
  // CHECK: return {{.*}} : tensor<1x2x4x4x2xui32>
  func.func @test_mul_mixed(
      %lhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    %prod = cross_tpu.mul %lhs, %rhs : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %prod : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }
}

// -----

// Small moduli (s < 32, w < 32): broadcasts per-lane masks and shifts.
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [3, 17], ptower = [163841]>
} {
  // CHECK: func.func @test_mul_small(%{{.*}}: tensor<1x2x4x4x2xui32>, %{{.*}}: tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui32>
  // CHECK: stablehlo.constant dense<[15, 1023]> : tensor<2xui64>
  // CHECK: stablehlo.constant dense<[4, 10]> : tensor<2xui64>
  // CHECK: return {{.*}} : tensor<1x2x4x4x2xui32>
  func.func @test_mul_small(
      %lhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    %prod = cross_tpu.mul %lhs, %rhs : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %prod : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }
}
