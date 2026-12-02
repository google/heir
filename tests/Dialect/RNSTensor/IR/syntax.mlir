// RUN: heir-opt --verify-roundtrip %s | FileCheck %s

// CHECK: module attributes
// CHECK-SAME: rns_tensor.params = #rns_tensor.params<qtower = [65537, 114689, 147457], ptower = [163841, 180225]>
module attributes {
  rns_tensor.params = #rns_tensor.params<qtower = [65537, 114689, 147457], ptower = [163841, 180225]>
} {
  // CHECK: func.func @test_params_without_ptower()
  // CHECK-SAME: params_only_q = #rns_tensor.params<qtower = [2, 4294967295]>
  func.func @test_params_without_ptower() attributes {
    params_only_q = #rns_tensor.params<qtower = [2, 4294967295]>
  } {
    return
  }

  // CHECK: func.func @test_arithmetic_ops
  func.func @test_arithmetic_ops(
      %lhs: tensor<1x2x16x3xui32>,
      %rhs: tensor<1x2x16x3xui32>) -> tensor<1x2x16x3xui32> {
    // CHECK: rns_tensor.add
    %0 = rns_tensor.add %lhs, %rhs : tensor<1x2x16x3xui32>
    // CHECK: rns_tensor.sub
    %1 = rns_tensor.sub %0, %rhs : tensor<1x2x16x3xui32>
    // CHECK: rns_tensor.neg
    %2 = rns_tensor.neg %1 : tensor<1x2x16x3xui32>
    // CHECK: rns_tensor.mul
    %3 = rns_tensor.mul %2, %lhs : tensor<1x2x16x3xui32>
    return %3 : tensor<1x2x16x3xui32>
  }

  // CHECK: func.func @test_ntt_intt
  func.func @test_ntt_intt(%x: tensor<1x2x16x3xui32>) -> tensor<1x2x16x3xui32> {
    // CHECK: rns_tensor.ntt
    %0 = rns_tensor.ntt %x : tensor<1x2x16x3xui32>
    // CHECK: rns_tensor.intt
    %1 = rns_tensor.intt %0 : tensor<1x2x16x3xui32>
    return %1 : tensor<1x2x16x3xui32>
  }

  // CHECK: func.func @test_bconv
  func.func @test_bconv(%x: tensor<1x2x16x3xui32>) -> tensor<1x2x16x2xui32> {
    // CHECK: rns_tensor.bconv {{.*}} <src_indices = [0, 1, 2], dst_indices = [3, 4]> : tensor<1x2x16x3xui32> -> tensor<1x2x16x2xui32>
    %0 = rns_tensor.bconv %x <src_indices = [0, 1, 2], dst_indices = [3, 4]> : tensor<1x2x16x3xui32> -> tensor<1x2x16x2xui32>
    return %0 : tensor<1x2x16x2xui32>
  }

  // CHECK: func.func @test_mod_up_and_mod_down
  func.func @test_mod_up_and_mod_down(
      %x: tensor<1x2x16x3xui32>) -> (tensor<1x2x16x3xui32>, tensor<1x6x16x5xui32>) {
    // CHECK: rns_tensor.mod_up {{.*}} <num_aux = 2> : tensor<1x2x16x3xui32> -> tensor<1x2x16x5xui32>
    %0 = rns_tensor.mod_up %x <num_aux = 2> : tensor<1x2x16x3xui32> -> tensor<1x2x16x5xui32>
    // CHECK: rns_tensor.mod_up {{.*}} <num_aux = 2, num_digits = 3> : tensor<1x2x16x3xui32> -> tensor<1x6x16x5xui32>
    %1 = rns_tensor.mod_up %x <num_aux = 2, num_digits = 3> : tensor<1x2x16x3xui32> -> tensor<1x6x16x5xui32>
    // CHECK: rns_tensor.mod_down {{.*}} <num_aux = 2> : tensor<1x2x16x5xui32> -> tensor<1x2x16x3xui32>
    %2 = rns_tensor.mod_down %0 <num_aux = 2> : tensor<1x2x16x5xui32> -> tensor<1x2x16x3xui32>
    return %2, %1 : tensor<1x2x16x3xui32>, tensor<1x6x16x5xui32>
  }

  // CHECK: func.func @test_automorph
  func.func @test_automorph(%x: tensor<1x2x16x3xui32>) -> tensor<1x2x16x3xui32> {
    // CHECK: rns_tensor.automorph {{.*}} <galois_element = 5> : tensor<1x2x16x3xui32>
    %0 = rns_tensor.automorph %x <galois_element = 5> : tensor<1x2x16x3xui32>
    return %0 : tensor<1x2x16x3xui32>
  }
}
