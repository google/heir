// RUN: heir-opt --verify-roundtrip %s | FileCheck %s

// CHECK: module attributes
// CHECK-SAME: cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689, 147457], ptower = [163841, 180225]>
module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689, 147457], ptower = [163841, 180225]>
} {
  // CHECK: func.func @test_params_boundary_values()
  // CHECK-SAME: params_boundary = #cross_tpu.params<qtower = [2, 4294967295], ptower = [2, 4294967295]>
  func.func @test_params_boundary_values() attributes {
    params_boundary = #cross_tpu.params<qtower = [2, 4294967295], ptower = [2, 4294967295]>
  } {
    return
  }

  // CHECK: func.func @test_arithmetic_ops
  func.func @test_arithmetic_ops(
      %lhs: tensor<1x2x16x3xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x3xui32, #cross_tpu.encoding>) -> tensor<1x2x16x3xui32, #cross_tpu.encoding> {
    // CHECK: cross_tpu.add
    %0 = cross_tpu.add %lhs, %rhs : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.sub
    %1 = cross_tpu.sub %0, %rhs : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.neg
    %2 = cross_tpu.neg %1 : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.mul
    %3 = cross_tpu.mul %2, %lhs : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    return %3 : tensor<1x2x16x3xui32, #cross_tpu.encoding>
  }

  // CHECK: func.func @test_ntt_intt
  func.func @test_ntt_intt(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) -> tensor<1x2x16x3xui32, #cross_tpu.encoding> {
    // CHECK: cross_tpu.ntt
    %0 = cross_tpu.ntt %x : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.intt
    %1 = cross_tpu.intt %0 : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    return %1 : tensor<1x2x16x3xui32, #cross_tpu.encoding>
  }

  // CHECK: func.func @test_bconv
  func.func @test_bconv(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    // CHECK: cross_tpu.bconv {{.*}} <src_indices = [0, 1, 2], dst_indices = [3, 4]> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x2xui32, #cross_tpu.encoding>
    %0 = cross_tpu.bconv %x <src_indices = [0, 1, 2], dst_indices = [3, 4]> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %0 : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }

  // CHECK: func.func @test_mod_up_and_mod_down
  func.func @test_mod_up_and_mod_down(
      %x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) -> (tensor<1x2x16x3xui32, #cross_tpu.encoding>, tensor<1x6x16x5xui32, #cross_tpu.encoding>) {
    // CHECK: cross_tpu.mod_up {{.*}} <num_aux = 2> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x5xui32, #cross_tpu.encoding>
    %0 = cross_tpu.mod_up %x <num_aux = 2> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x5xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.mod_up {{.*}} <num_aux = 2, num_digits = 3> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x6x16x5xui32, #cross_tpu.encoding>
    %1 = cross_tpu.mod_up %x <num_aux = 2, num_digits = 3> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x6x16x5xui32, #cross_tpu.encoding>
    // CHECK: cross_tpu.mod_down {{.*}} <num_aux = 2> : tensor<1x2x16x5xui32, #cross_tpu.encoding> -> tensor<1x2x16x3xui32, #cross_tpu.encoding>
    %2 = cross_tpu.mod_down %0 <num_aux = 2> : tensor<1x2x16x5xui32, #cross_tpu.encoding> -> tensor<1x2x16x3xui32, #cross_tpu.encoding>
    return %2, %1 : tensor<1x2x16x3xui32, #cross_tpu.encoding>, tensor<1x6x16x5xui32, #cross_tpu.encoding>
  }

  // CHECK: func.func @test_automorph
  func.func @test_automorph(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) -> tensor<1x2x16x3xui32, #cross_tpu.encoding> {
    // CHECK: cross_tpu.automorph {{.*}} <galois_element = 5> : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    %0 = cross_tpu.automorph %x <galois_element = 5> : tensor<1x2x16x3xui32, #cross_tpu.encoding>
    return %0 : tensor<1x2x16x3xui32, #cross_tpu.encoding>
  }
}
