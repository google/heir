// RUN: heir-opt --cross-tpu-to-stablehlo %s | FileCheck %s
// RUN: heir-opt --cross-tpu-to-stablehlo="r=2" %s | FileCheck %s --check-prefix=CUSTOM

// CHECK-NOT: cross_tpu
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 1073563649], ptower = [163841]>
} {
  // CHECK: func.func @test_add(%[[LHS:.*]]: tensor<1x2x4x4x2xui32>, %[[RHS:.*]]: tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui32>
  // CHECK: %[[LHS64:.*]] = stablehlo.convert %[[LHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[RHS64:.*]] = stablehlo.convert %[[RHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[SUM:.*]] = stablehlo.add %[[LHS64]], %[[RHS64]] : tensor<1x2x4x4x2xui64>
  // CHECK: %[[Q1D:.*]] = stablehlo.constant dense<[2147473409, 1073563649]> : tensor<2xui64>
  // CHECK: %[[Q5D:.*]] = stablehlo.broadcast_in_dim %[[Q1D]], dims = [4] : (tensor<2xui64>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[GE:.*]] = stablehlo.compare GE, %[[SUM]], %[[Q5D]], UNSIGNED : (tensor<1x2x4x4x2xui64>, tensor<1x2x4x4x2xui64>) -> tensor<1x2x4x4x2xi1>
  // CHECK: %[[DIFF:.*]] = stablehlo.subtract %[[SUM]], %[[Q5D]] : tensor<1x2x4x4x2xui64>
  // CHECK: %[[SEL:.*]] = stablehlo.select %[[GE]], %[[DIFF]], %[[SUM]] : tensor<1x2x4x4x2xi1>, tensor<1x2x4x4x2xui64>
  // CHECK: %[[RES:.*]] = stablehlo.convert %[[SEL]] : (tensor<1x2x4x4x2xui64>) -> tensor<1x2x4x4x2xui32>
  // CHECK: return %[[RES]] : tensor<1x2x4x4x2xui32>
  // CUSTOM: func.func @test_add(%{{.*}}: tensor<1x2x2x8x2xui32>, %{{.*}}: tensor<1x2x2x8x2xui32>) -> tensor<1x2x2x8x2xui32>
  func.func @test_add(%lhs: tensor<1x2x16x2xui32>, %rhs: tensor<1x2x16x2xui32>) -> tensor<1x2x16x2xui32> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x16x2xui32>
    return %sum : tensor<1x2x16x2xui32>
  }

  // CHECK: func.func @test_sub(%[[LHS:.*]]: tensor<1x2x4x4x2xui32>, %[[RHS:.*]]: tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui32>
  // CHECK: %[[LHS64:.*]] = stablehlo.convert %[[LHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[RHS64:.*]] = stablehlo.convert %[[RHS]] : (tensor<1x2x4x4x2xui32>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[Q1D:.*]] = stablehlo.constant dense<[2147473409, 1073563649]> : tensor<2xui64>
  // CHECK: %[[Q5D:.*]] = stablehlo.broadcast_in_dim %[[Q1D]], dims = [4] : (tensor<2xui64>) -> tensor<1x2x4x4x2xui64>
  // CHECK: %[[LT:.*]] = stablehlo.compare LT, %[[LHS64]], %[[RHS64]], UNSIGNED : (tensor<1x2x4x4x2xui64>, tensor<1x2x4x4x2xui64>) -> tensor<1x2x4x4x2xi1>
  // CHECK: %[[PLUSQ:.*]] = stablehlo.add %[[LHS64]], %[[Q5D]] : tensor<1x2x4x4x2xui64>
  // CHECK: %[[ADJ:.*]] = stablehlo.select %[[LT]], %[[PLUSQ]], %[[LHS64]] : tensor<1x2x4x4x2xi1>, tensor<1x2x4x4x2xui64>
  // CHECK: %[[DIFF:.*]] = stablehlo.subtract %[[ADJ]], %[[RHS64]] : tensor<1x2x4x4x2xui64>
  // CHECK: %[[RES:.*]] = stablehlo.convert %[[DIFF]] : (tensor<1x2x4x4x2xui64>) -> tensor<1x2x4x4x2xui32>
  // CHECK: return %[[RES]] : tensor<1x2x4x4x2xui32>
  func.func @test_sub(%lhs: tensor<1x2x16x2xui32>, %rhs: tensor<1x2x16x2xui32>) -> tensor<1x2x16x2xui32> {
    %diff = cross_tpu.sub %lhs, %rhs : tensor<1x2x16x2xui32>
    return %diff : tensor<1x2x16x2xui32>
  }

  // CHECK: func.func @test_single_limb_prefix(%{{.*}}: tensor<4x2x4x4x1xui32>, %{{.*}}: tensor<4x2x4x4x1xui32>) -> tensor<4x2x4x4x1xui32>
  // CHECK: stablehlo.constant dense<2147473409> : tensor<1xui64>
  // CHECK: stablehlo.broadcast_in_dim %{{.*}}, dims = [4] : (tensor<1xui64>) -> tensor<4x2x4x4x1xui64>
  // CUSTOM: func.func @test_single_limb_prefix(%{{.*}}: tensor<4x2x2x8x1xui32>, %{{.*}}: tensor<4x2x2x8x1xui32>) -> tensor<4x2x2x8x1xui32>
  func.func @test_single_limb_prefix(%lhs: tensor<4x2x16x1xui32>, %rhs: tensor<4x2x16x1xui32>) -> tensor<4x2x16x1xui32> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<4x2x16x1xui32>
    return %sum : tensor<4x2x16x1xui32>
  }
}
