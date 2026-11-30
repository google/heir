// RUN: heir-opt --verify-roundtrip --split-input-file %s | FileCheck %s

// CHECK: module attributes
// CHECK-SAME: cerium_gpu.params = #cerium_gpu.params<log_n = 16, primes = [268369921, 267976705, 267780097, 267583489], aux_start = 3, digit_policy = "cerium_28b_1gpu">
module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 16,
    primes = [268369921, 267976705, 267780097, 267583489],
    aux_start = 3,
    digit_policy = "cerium_28b_1gpu"
  >
} {
  // CHECK-LABEL: func.func @test_add_tensor
  func.func @test_add_tensor(
      %lhs: tensor<4x65536xi32>,
      %rhs: tensor<4x65536xi32>,
      %out: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
    // CHECK: %{{.*}} = cerium_gpu.add %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<4x65536xi32> -> tensor<4x65536xi32>
    %res = cerium_gpu.add %lhs, %rhs outs(%out) : tensor<4x65536xi32> -> tensor<4x65536xi32>
    return %res : tensor<4x65536xi32>
  }

  // CHECK-LABEL: func.func @test_add_memref
  func.func @test_add_memref(
      %lhs: memref<4x65536xi32>,
      %rhs: memref<4x65536xi32>,
      %out: memref<4x65536xi32>) {
    // CHECK: cerium_gpu.add %{{.*}}, %{{.*}} outs(%{{.*}}) : memref<4x65536xi32>
    cerium_gpu.add %lhs, %rhs outs(%out) : memref<4x65536xi32>
    return
  }

  // CHECK-LABEL: func.func @test_add_with_limb_indices
  func.func @test_add_with_limb_indices(
      %lhs: tensor<3x65536xi32>,
      %rhs: tensor<3x65536xi32>,
      %out: tensor<3x65536xi32>) -> tensor<3x65536xi32> {
    // CHECK: %{{.*}} = cerium_gpu.add %{{.*}}, %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2], partition_id = 0, partition_size = 1> : tensor<3x65536xi32> -> tensor<3x65536xi32>
    %res = cerium_gpu.add %lhs, %rhs outs(%out) <limb_indices = [0, 1, 2], partition_id = 0, partition_size = 1> : tensor<3x65536xi32> -> tensor<3x65536xi32>
    return %res : tensor<3x65536xi32>
  }

  // CHECK-LABEL: func.func @test_add_dynamic_limbs
  func.func @test_add_dynamic_limbs(
      %lhs: memref<?x65536xi32>,
      %rhs: memref<?x65536xi32>,
      %out: memref<?x65536xi32>) {
    // CHECK: cerium_gpu.add %{{.*}}, %{{.*}} outs(%{{.*}}) <limb_indices = [0, 2]> : memref<?x65536xi32>
    cerium_gpu.add %lhs, %rhs outs(%out) <limb_indices = [0, 2]> : memref<?x65536xi32>
    return
  }
}

// -----

// Small power-of-two degree without module params for unit testing.
// CHECK-LABEL: func.func @test_add_small_degree
func.func @test_add_small_degree(
    %lhs: tensor<2x16xi32>,
    %rhs: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // CHECK: %{{.*}} = cerium_gpu.add %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
  %res = cerium_gpu.add %lhs, %rhs outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m2_elementwise_ops
func.func @test_m2_elementwise_ops(
    %a: tensor<2x16xi32>,
    %b: tensor<2x16xi32>,
    %s: tensor<2xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // CHECK: cerium_gpu.sub %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
  %0 = cerium_gpu.sub %a, %b outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.neg %{{.*}} outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
  %1 = cerium_gpu.neg %0 outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
  %2 = cerium_gpu.mul %1, %b outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.mul_plain %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
  %3 = cerium_gpu.mul_plain %2, %a outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.mul_scalar %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<2x16xi32>, tensor<2xi32> -> tensor<2x16xi32>
  %4 = cerium_gpu.mul_scalar %3, %s outs(%out) : tensor<2x16xi32>, tensor<2xi32> -> tensor<2x16xi32>
  return %4 : tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m2_elementwise_memref
func.func @test_m2_elementwise_memref(
    %a: memref<2x16xi32>,
    %b: memref<2x16xi32>,
    %s: memref<2xi32>,
    %out: memref<2x16xi32>) {
  // CHECK: cerium_gpu.sub %{{.*}}, %{{.*}} outs(%{{.*}}) : memref<2x16xi32>
  cerium_gpu.sub %a, %b outs(%out) : memref<2x16xi32>
  // CHECK: cerium_gpu.neg %{{.*}} outs(%{{.*}}) : memref<2x16xi32>
  cerium_gpu.neg %a outs(%out) : memref<2x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %{{.*}} outs(%{{.*}}) : memref<2x16xi32>
  cerium_gpu.mul %a, %b outs(%out) : memref<2x16xi32>
  // CHECK: cerium_gpu.mul_plain %{{.*}}, %{{.*}} outs(%{{.*}}) : memref<2x16xi32>
  cerium_gpu.mul_plain %a, %b outs(%out) : memref<2x16xi32>
  // CHECK: cerium_gpu.mul_scalar %{{.*}}, %{{.*}} outs(%{{.*}}) : memref<2x16xi32>, memref<2xi32>
  cerium_gpu.mul_scalar %a, %s outs(%out) : memref<2x16xi32>, memref<2xi32>
  return
}

// -----

// CHECK-LABEL: func.func @test_fused_kernel_tensor_and_memref
func.func @test_fused_kernel_tensor_and_memref(
    %a: tensor<2x16xi32>,
    %b: tensor<2x16xi32>,
    %s: tensor<2xi32>,
    %out0: tensor<2x16xi32>,
    %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  // CHECK: cerium_gpu.fused_kernel ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>)
  // CHECK: cerium_gpu.add_mod
  // CHECK: cerium_gpu.sub_mod
  // CHECK: cerium_gpu.neg_mod
  // CHECK: cerium_gpu.mul_lazy
  // CHECK: cerium_gpu.barrett_reduce
  // CHECK: cerium_gpu.yield
  %r:2 = cerium_gpu.fused_kernel ins(%a, %b, %s : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2xi32>) outs(%out0, %out1 : tensor<2x16xi32>, tensor<2x16xi32>) {
  ^bb0(%va: i32, %vb: i32, %vs: i32):
    %sum = cerium_gpu.add_mod %va, %vb : i32
    %diff = cerium_gpu.sub_mod %va, %vb : i32
    %neg = cerium_gpu.neg_mod %diff : i32
    %prod = cerium_gpu.mul_lazy %sum, %vs : (i32, i32) -> i64
    %red = cerium_gpu.barrett_reduce %prod : i64 -> i32
    cerium_gpu.yield %red, %neg : i32, i32
  } -> tensor<2x16xi32>, tensor<2x16xi32>
  return %r#0, %r#1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m3_rescale_ntt_intt_sud_tensor
func.func @test_m3_rescale_ntt_intt_sud_tensor(
    %src: tensor<4x16xi32>,
    %base: tensor<3x16xi32>,
    %drop: tensor<1x16xi32>,
    %out_drop: tensor<1x16xi32>,
    %out_res: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32>) {
  // CHECK: cerium_gpu.rescale %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2]> : tensor<4x16xi32> -> tensor<3x16xi32>
  %r0 = cerium_gpu.rescale %src outs(%out_res) <limb_indices = [0, 1, 2]> : tensor<4x16xi32> -> tensor<3x16xi32>
  // CHECK: cerium_gpu.intt %{{.*}} outs(%{{.*}}) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %i0 = cerium_gpu.intt %drop outs(%out_drop) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  // CHECK: cerium_gpu.ntt %{{.*}} outs(%{{.*}}) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %n0 = cerium_gpu.ntt %i0 outs(%out_drop) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  // CHECK: cerium_gpu.sud %{{.*}}, %{{.*}} outs(%{{.*}}) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  %s0 = cerium_gpu.sud %base, %i0 outs(%out_res) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %r0, %n0, %s0 : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m3_ntt_intt_sud_memref
func.func @test_m3_ntt_intt_sud_memref(
    %base: memref<3x16xi32>,
    %drop: memref<1x16xi32, strided<[16, 1], offset: 48>>,
    %out_drop: memref<1x16xi32>,
    %out_res: memref<3x16xi32>) {
  // CHECK: cerium_gpu.intt %{{.*}} outs(%{{.*}}) <limb_indices = [3]> : memref<1x16xi32, strided<[16, 1], offset: 48>>, memref<1x16xi32>
  cerium_gpu.intt %drop outs(%out_drop) <limb_indices = [3]> : memref<1x16xi32, strided<[16, 1], offset: 48>>, memref<1x16xi32>
  // CHECK: cerium_gpu.ntt %{{.*}} outs(%{{.*}}) <limb_indices = [3]> : memref<1x16xi32>, memref<1x16xi32>
  cerium_gpu.ntt %out_drop outs(%out_drop) <limb_indices = [3]> : memref<1x16xi32>, memref<1x16xi32>
  // CHECK: cerium_gpu.sud %{{.*}}, %{{.*}} outs(%{{.*}}) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : memref<3x16xi32>, memref<1x16xi32>, memref<3x16xi32>
  cerium_gpu.sud %base, %out_drop outs(%out_res) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : memref<3x16xi32>, memref<1x16xi32>, memref<3x16xi32>
  return
}

// -----

// CHECK-LABEL: func.func @test_m4_keyswitch_and_relinearize_macros
func.func @test_m4_keyswitch_and_relinearize_macros(
    %d0: tensor<4x16xi32>,
    %d1: tensor<4x16xi32>,
    %d2: tensor<4x16xi32>,
    %out0: tensor<4x16xi32>,
    %out1: tensor<4x16xi32>,
    %out0_rs: tensor<3x16xi32>,
    %out1_rs: tensor<3x16xi32>)
    -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<3x16xi32>, tensor<3x16xi32>) {
  // CHECK: cerium_gpu.keyswitch %{{.*}} outs(%{{.*}}, %{{.*}}) <key_kind = 0, limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %k0, %k1 = cerium_gpu.keyswitch %d2 outs(%out0, %out1) <key_kind = 0, key_step = 0, limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.relinearize %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rescale_levels = 0> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.relinearize %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <limb_indices = [0, 1, 2, 3], rescale_levels = 1> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
  %rs0, %rs1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0_rs, %out1_rs) <limb_indices = [0, 1, 2, 3], rescale_levels = 1> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
  return %k0, %k1, %r0, %r1, %rs0, %rs1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<3x16xi32>, tensor<3x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m4_keyswitch_elementary_tensor
func.func @test_m4_keyswitch_elementary_tensor(
    %main: tensor<4x16xi32>,
    %aux_in: tensor<2x16xi32>,
    %ext_in: tensor<6x16xi32>,
    %out_aux: tensor<2x16xi32>,
    %out_main: tensor<4x16xi32>,
    %out_ext: tensor<6x16xi32>)
    -> (tensor<2x16xi32>, tensor<4x16xi32>, tensor<6x16xi32>, tensor<4x16xi32>) {
  // CHECK: cerium_gpu.bconv %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1, 2, 3], dst_limb_indices = [4, 5]> : tensor<4x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %b0 = cerium_gpu.bconv %main outs(%out_aux) <dst_limb_indices = [4, 5], src_limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.evk_mul %{{.*}} outs(%{{.*}}) <key_kind = 0, digit_idx = 0, poly_idx = 0, limb_indices = [0, 1, 2, 3, 4, 5]> : tensor<6x16xi32> -> tensor<6x16xi32>
  %em0 = cerium_gpu.evk_mul %ext_in outs(%out_ext) <digit_idx = 0, key_kind = 0, key_step = 0, limb_indices = [0, 1, 2, 3, 4, 5], poly_idx = 0> : tensor<6x16xi32> -> tensor<6x16xi32>
  // CHECK: cerium_gpu.evk_mad %{{.*}}, %{{.*}} outs(%{{.*}}) <key_kind = 0, digit_idx = 1, poly_idx = 1, limb_indices = [0, 1, 2, 3, 4, 5]> : tensor<6x16xi32> -> tensor<6x16xi32>
  %em1 = cerium_gpu.evk_mad %ext_in, %em0 outs(%out_ext) <digit_idx = 1, key_kind = 0, key_step = 0, limb_indices = [0, 1, 2, 3, 4, 5], poly_idx = 1> : tensor<6x16xi32> -> tensor<6x16xi32>
  // CHECK: cerium_gpu.mad %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>
  %m0 = cerium_gpu.mad %main, %main, %main outs(%out_main) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>
  // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} outs(%{{.*}}) <aux_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>
  %p0 = cerium_gpu.pmu %m0, %main outs(%out_main) <aux_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>
  // CHECK: cerium_gpu.sud %{{.*}}, %{{.*}} outs(%{{.*}}) <divide_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32> -> tensor<4x16xi32>
  %s0 = cerium_gpu.sud %p0, %m0 outs(%out_main) <divide_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32> -> tensor<4x16xi32>
  return %b0, %s0, %em1, %p0 : tensor<2x16xi32>, tensor<4x16xi32>, tensor<6x16xi32>, tensor<4x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m4_keyswitch_elementary_memref
func.func @test_m4_keyswitch_elementary_memref(
    %main: memref<4x16xi32>,
    %ext: memref<6x16xi32>,
    %out_aux: memref<2x16xi32>,
    %out_main: memref<4x16xi32>,
    %out_ext: memref<6x16xi32>) {
  // CHECK: cerium_gpu.bconv %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1, 2, 3], dst_limb_indices = [4, 5]> : memref<4x16xi32>, memref<2x16xi32>
  cerium_gpu.bconv %main outs(%out_aux) <dst_limb_indices = [4, 5], src_limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>, memref<2x16xi32>
  // CHECK: cerium_gpu.evk_mul %{{.*}} outs(%{{.*}}) <key_kind = 0, digit_idx = 0, poly_idx = 0, limb_indices = [0, 1, 2, 3, 4, 5]> : memref<6x16xi32>
  cerium_gpu.evk_mul %ext outs(%out_ext) <digit_idx = 0, key_kind = 0, key_step = 0, limb_indices = [0, 1, 2, 3, 4, 5], poly_idx = 0> : memref<6x16xi32>
  // CHECK: cerium_gpu.evk_mad %{{.*}}, %{{.*}} outs(%{{.*}}) <key_kind = 0, digit_idx = 1, poly_idx = 1, limb_indices = [0, 1, 2, 3, 4, 5]> : memref<6x16xi32>
  cerium_gpu.evk_mad %ext, %out_ext outs(%out_ext) <digit_idx = 1, key_kind = 0, key_step = 0, limb_indices = [0, 1, 2, 3, 4, 5], poly_idx = 1> : memref<6x16xi32>
  // CHECK: cerium_gpu.mad %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>
  cerium_gpu.mad %main, %main, %out_main outs(%out_main) <limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>
  // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} outs(%{{.*}}) <aux_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>
  cerium_gpu.pmu %out_main, %main outs(%out_main) <aux_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>
  // CHECK: cerium_gpu.sud %{{.*}}, %{{.*}} outs(%{{.*}}) <divide_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>, memref<4x16xi32>, memref<4x16xi32>
  cerium_gpu.sud %main, %out_main outs(%out_main) <divide_limb_indices = [4, 5], limb_indices = [0, 1, 2, 3]> : memref<4x16xi32>, memref<4x16xi32>, memref<4x16xi32>
  return
}

// -----

// CHECK-LABEL: func.func @test_m5_rotate_and_rotate_limbs
func.func @test_m5_rotate_and_rotate_limbs(
    %c0: tensor<4x16xi32>,
    %c1: tensor<4x16xi32>,
    %out0: tensor<4x16xi32>,
    %out1: tensor<4x16xi32>,
    %m_src: memref<4x16xi32>,
    %m_out: memref<4x16xi32>)
    -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
  // CHECK: cerium_gpu.rotate %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %r0, %r1 = cerium_gpu.rotate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.rotate_limbs %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = -1> : tensor<4x16xi32> -> tensor<4x16xi32>
  %rl = cerium_gpu.rotate_limbs %c0 outs(%out0) <limb_indices = [0, 1, 2, 3], rot_step = -1> : tensor<4x16xi32> -> tensor<4x16xi32>
  // CHECK: cerium_gpu.rotate_limbs %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 0> : memref<4x16xi32>
  cerium_gpu.rotate_limbs %m_src outs(%m_out) <limb_indices = [0, 1, 2, 3], rot_step = 0> : memref<4x16xi32>
  return %r0, %r1, %rl : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m6_mul_periodic_and_lazy_ops
func.func @test_m6_mul_periodic_and_lazy_ops(
    %ct: tensor<2x16xi32>,
    %pt: tensor<2x4xi32>,
    %out0: tensor<2x16xi32>,
    %out1: tensor<2x16xi32>,
    %m_ct: memref<2x16xi32>,
    %m_pt: memref<2x4xi32>,
    %m_out: memref<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  // CHECK: cerium_gpu.mul_periodic %{{.*}}, %{{.*}} outs(%{{.*}}) <period = 2, limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %mp = cerium_gpu.mul_periodic %ct, %pt outs(%out0) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.mul_periodic %{{.*}}, %{{.*}} outs(%{{.*}}) <period = 2> : memref<2x16xi32>, memref<2x4xi32>
  cerium_gpu.mul_periodic %m_ct, %m_pt outs(%m_out) <period = 2> : memref<2x16xi32>, memref<2x4xi32>
  // CHECK: cerium_gpu.fused_kernel ins(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x4xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1], input_periods = [0, 2], has_tail_rot = [false, true], tail_rot_steps = [0, 0]>
  // CHECK: cerium_gpu.mul_lazy
  // CHECK: cerium_gpu.mad_lazy
  // CHECK: cerium_gpu.add_lazy
  // CHECK: cerium_gpu.sub_lazy
  // CHECK: cerium_gpu.neg_lazy
  // CHECK: cerium_gpu.barrett_reduce
  %fk:2 = cerium_gpu.fused_kernel ins(%ct, %pt : tensor<2x16xi32>, tensor<2x4xi32>) outs(%out0, %out1 : tensor<2x16xi32>, tensor<2x16xi32>) <has_tail_rot = [false, true], input_periods = [0, 2], limb_indices = [0, 1], tail_rot_steps = [0, 0]> {
  ^bb0(%vc: i32, %vp: i32):
    %p = cerium_gpu.mul_lazy %vc, %vp : (i32, i32) -> i64
    %m = cerium_gpu.mad_lazy %vc, %vp, %p : (i32, i32, i64) -> i64
    %s = cerium_gpu.add_lazy %p, %m : i64
    %d = cerium_gpu.sub_lazy %s, %p : i64
    %n = cerium_gpu.neg_lazy %d : i64
    %r0 = cerium_gpu.barrett_reduce %n : i64 -> i32
    %r1 = cerium_gpu.barrett_reduce %m : i64 -> i32
    cerium_gpu.yield %r0, %r1 : i32, i32
  } -> tensor<2x16xi32>, tensor<2x16xi32>
  return %mp, %fk#0, %fk#1 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m8a_bootstrap_primitives
func.func @test_m8a_bootstrap_primitives(
    %c0_4: tensor<4x16xi32>,
    %c1_4: tensor<4x16xi32>,
    %out0_4: tensor<4x16xi32>,
    %out1_4: tensor<4x16xi32>,
    %out_2: tensor<2x16xi32>,
    %c0_2: tensor<2x16xi32>,
    %c1_2: tensor<2x16xi32>,
    %out_wide: tensor<1x16xi64>,
    %m_in2: memref<2x16xi32>,
    %m_wide: memref<1x16xi64>,
    %m_out4: memref<4x16xi32>)
    -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<2x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
  // CHECK: cerium_gpu.conjugate %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %cj0, %cj1 = cerium_gpu.conjugate %c0_4, %c1_4 outs(%out0_4, %out1_4) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.double_rescale %{{.*}} outs(%{{.*}}) : tensor<4x16xi32> -> tensor<2x16xi32>
  %drs = cerium_gpu.double_rescale %c0_4 outs(%out_2) : tensor<4x16xi32> -> tensor<2x16xi32>
  // CHECK: cerium_gpu.to_ephemeral %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %ep0, %ep1 = cerium_gpu.to_ephemeral %c0_4, %c1_4 outs(%out0_4, %out1_4) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.bootstrap_mod_raise %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <target_limbs = 4> : tensor<2x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  %bm0, %bm1 = cerium_gpu.bootstrap_mod_raise %c0_2, %c1_2 outs(%out0_4, %out1_4) <target_limbs = 4> : tensor<2x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.rsv %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  %w = cerium_gpu.rsv %c0_2 outs(%out_wide) <src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  // CHECK: cerium_gpu.mod_reduce %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : tensor<1x16xi64>, tensor<4x16xi32> -> tensor<4x16xi32>
  %mr = cerium_gpu.mod_reduce %w outs(%out0_4) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : tensor<1x16xi64>, tensor<4x16xi32> -> tensor<4x16xi32>
  // CHECK: cerium_gpu.rsv %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1]> : memref<2x16xi32>, memref<1x16xi64>
  cerium_gpu.rsv %m_in2 outs(%m_wide) <src_limb_indices = [0, 1]> : memref<2x16xi32>, memref<1x16xi64>
  // CHECK: cerium_gpu.mod_reduce %{{.*}} outs(%{{.*}}) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : memref<1x16xi64>, memref<4x16xi32>
  cerium_gpu.mod_reduce %m_wide outs(%m_out4) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : memref<1x16xi64>, memref<4x16xi32>
  return %cj0, %cj1, %drs, %ep0, %ep1, %bm0, %bm1, %mr : tensor<4x16xi32>, tensor<4x16xi32>, tensor<2x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_m8b_bootstrap_macro_ops
func.func @test_m8b_bootstrap_macro_ops(
    %c0_2: tensor<2x16xi32>,
    %c1_2: tensor<2x16xi32>,
    %c0_4: tensor<4x16xi32>,
    %c1_4: tensor<4x16xi32>,
    %scalar4: tensor<4xi32>,
    %out_4: tensor<4x16xi32>,
    %out_2: tensor<2x16xi32>)
    -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  // CHECK: cerium_gpu.add_scalar %{{.*}}, %{{.*}} outs(%{{.*}}) : tensor<4x16xi32>, tensor<4xi32> -> tensor<4x16xi32>
  %as = cerium_gpu.add_scalar %c0_4, %scalar4 outs(%out_4) : tensor<4x16xi32>, tensor<4xi32> -> tensor<4x16xi32>
  // CHECK: cerium_gpu.load_plain <plain_id = 3> : tensor<4x16xi32>
  %lp = cerium_gpu.load_plain <plain_id = 3> : tensor<4x16xi32>
  // CHECK: cerium_gpu.load_plain <plain_id = 4, pool = "remapable"> : tensor<4x16xi32>
  %lp_rm = cerium_gpu.load_plain <plain_id = 4, pool = "remapable"> : tensor<4x16xi32>
  // CHECK: cerium_gpu.load_plain <plain_id = 5, pool = "pinned"> : tensor<4x16xi32>
  %lp_pin = cerium_gpu.load_plain <plain_id = 5, pool = "pinned"> : tensor<4x16xi32>
  // CHECK: cerium_gpu.hoisted_rotate %{{.*}}, %{{.*}} <rot_steps = [1, 2]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  %hr0, %hr1, %hr2, %hr3 = cerium_gpu.hoisted_rotate %c0_4, %c1_4 <rot_steps = [1, 2]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  // CHECK: cerium_gpu.bsgs_mul_acc %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <stage_prefix = "au", baby_steps = [0, 1], giant_steps = [0, 2], period = 4, rescale_levels = 2> : tensor<4x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
  %b0, %b1 = cerium_gpu.bsgs_mul_acc %c0_4, %c1_4 outs(%out_2, %out_2) <baby_steps = [0, 1], giant_steps = [0, 2], period = 4, rescale_levels = 2, stage_prefix = "au"> : tensor<4x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
  return %as, %lp, %hr0, %hr1, %hr3, %b0, %b1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17, 19, 23, 29, 31, 37, 41, 43], aux_start = 5, digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @test_m8b_bootstrap_op
  func.func @test_m8b_bootstrap_op(
      %c0: tensor<2x16xi32>,
      %c1: tensor<2x16xi32>,
      %out0: tensor<3x16xi32>,
      %out1: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK: cerium_gpu.bootstrap %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <bootstrap_params = <preset = "cerium_32k_33levels", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>>
    %r0, %r1 = cerium_gpu.bootstrap %c0, %c1 outs(%out0, %out1) <bootstrap_params = #cerium_gpu.bootstrap_params<preset = "cerium_32k_33levels", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>> : tensor<2x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
    return %r0, %r1 : tensor<3x16xi32>, tensor<3x16xi32>
  }
}

// -----

// CHECK-LABEL: func.func @test_o1_load_evk_and_pmu_lazy
func.func @test_o1_load_evk_and_pmu_lazy(
    %acc: tensor<2x16xi32>,
    %poly: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : tensor<2x16xi32>
  %e0 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : tensor<2x16xi32>
  // CHECK: cerium_gpu.load_evk <key_kind = 0, digit_idx = 1, poly_idx = 1> : tensor<2x16xi32>
  %e1 = cerium_gpu.load_evk <key_kind = 0, digit_idx = 1, poly_idx = 1> : tensor<2x16xi32>
  // CHECK: cerium_gpu.fused_kernel
  // CHECK: cerium_gpu.pmu_lazy %{{.*}}, %{{.*}} <aux_limb_indices = [4, 5]> : (i32, i64) -> i64
  %fk = cerium_gpu.fused_kernel ins(%acc, %poly : tensor<2x16xi32>, tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) {
  ^bb0(%va: i32, %vp: i32):
    %a64 = arith.extui %va : i32 to i64
    %p = cerium_gpu.pmu_lazy %vp, %a64 <aux_limb_indices = [4, 5]> : (i32, i64) -> i64
    %r = cerium_gpu.barrett_reduce %p : i64 -> i32
    cerium_gpu.yield %r : i32
  } -> tensor<2x16xi32>
  return %e0, %e1, %fk : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @test_o2_batched_ops_tensor_and_memref
func.func @test_o2_batched_ops_tensor_and_memref(
    %t1: tensor<1x16xi32>,
    %t2: tensor<2x16xi32>,
    %t3: tensor<3x16xi32>,
    %w1: tensor<1x16xi64>,
    %o1: tensor<1x16xi32>,
    %o2: tensor<2x16xi32>,
    %o3: tensor<3x16xi32>,
    %ow1: tensor<1x16xi64>,
    %m2: memref<2x16xi32>,
    %mo2: memref<2x16xi32>,
    %mw1: memref<1x16xi64>)
    -> (tensor<1x16xi32>, tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>,
        tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
        tensor<1x16xi64>, tensor<1x16xi64>, tensor<2x16xi32>, tensor<3x16xi32>,
        tensor<2x16xi32>, tensor<3x16xi32>) {
  // CHECK: cerium_gpu.batched_intt ins(
  %bi0, %bi1 = cerium_gpu.batched_intt ins(%t1, %t2 : tensor<1x16xi32>, tensor<2x16xi32>) outs(%o1, %o2 : tensor<1x16xi32>, tensor<2x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1, 2>]> -> tensor<1x16xi32>, tensor<2x16xi32>
  // CHECK: cerium_gpu.batched_ntt ins(
  %bn0, %bn1 = cerium_gpu.batched_ntt ins(%bi0, %bi1 : tensor<1x16xi32>, tensor<2x16xi32>) outs(%o1, %o2 : tensor<1x16xi32>, tensor<2x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1, 2>]> -> tensor<1x16xi32>, tensor<2x16xi32>
  // CHECK: cerium_gpu.batched_sud ins(
  %bs0, %bs1 = cerium_gpu.batched_sud ins(%t2, %t1 : tensor<2x16xi32>, tensor<1x16xi32>), (%t1, %t1 : tensor<1x16xi32>, tensor<1x16xi32>) outs(%o2, %o1 : tensor<2x16xi32>, tensor<1x16xi32>) <divide_limb_indices_list = [array<i32: 3>, array<i32: 4, 5>], dropped_is_broadcast = [true, false], limb_indices_list = [array<i32: 0, 1>, array<i32: 2>]> -> tensor<2x16xi32>, tensor<1x16xi32>
  // CHECK: cerium_gpu.batched_bconv ins(
  %bb0, %bb1 = cerium_gpu.batched_bconv ins(%t2, %t2 : tensor<2x16xi32>, tensor<2x16xi32>) outs(%o2, %o2 : tensor<2x16xi32>, tensor<2x16xi32>) <dst_limb_indices_list = [array<i32: 2, 3>, array<i32: 4, 5>], src_limb_indices_list = [array<i32: 0, 1>, array<i32: 1, 2>]> -> tensor<2x16xi32>, tensor<2x16xi32>
  // CHECK: cerium_gpu.batched_rsv ins(
  %br0, %br1 = cerium_gpu.batched_rsv ins(%t2, %t2 : tensor<2x16xi32>, tensor<2x16xi32>) outs(%ow1, %ow1 : tensor<1x16xi64>, tensor<1x16xi64>) <src_limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3>]> -> tensor<1x16xi64>, tensor<1x16xi64>
  // CHECK: cerium_gpu.batched_mod_reduce ins(
  %bm0, %bm1 = cerium_gpu.batched_mod_reduce ins(%w1, %w1 : tensor<1x16xi64>, tensor<1x16xi64>) outs(%o2, %o3 : tensor<2x16xi32>, tensor<3x16xi32>) <dst_limb_indices_list = [array<i32: 2, 3>, array<i32: 4, 5, 6>], src_limb_indices_list = [array<i32: 0, 1>, array<i32: 0, 1>]> -> tensor<2x16xi32>, tensor<3x16xi32>
  // CHECK: cerium_gpu.batched_fused ins(
  %bf0, %bf1 = cerium_gpu.batched_fused ins(%t2, %t2, %t3, %t3 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<3x16xi32>, tensor<3x16xi32>) outs(%o2, %o3 : tensor<2x16xi32>, tensor<3x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3, 4>], num_inputs_per_op = 2, num_outputs_per_op = 1> {
  ^bb0(%va: i32, %vb: i32):
    %p = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %r = cerium_gpu.barrett_reduce %p : i64 -> i32
    cerium_gpu.yield %r : i32
  } -> tensor<2x16xi32>, tensor<3x16xi32>
  // CHECK: cerium_gpu.batched_intt ins(
  cerium_gpu.batched_intt ins(%m2, %m2 : memref<2x16xi32>, memref<2x16xi32>) outs(%mo2, %mo2 : memref<2x16xi32>, memref<2x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3>]>
  // CHECK: cerium_gpu.batched_rsv ins(
  cerium_gpu.batched_rsv ins(%m2 : memref<2x16xi32>) outs(%mw1 : memref<1x16xi64>) <src_limb_indices_list = [array<i32: 0, 1>]>
  return %bi0, %bi1, %bn0, %bn1, %bs0, %bs1, %bb0, %bb1, %br0, %br1, %bm0, %bm1, %bf0, %bf1 : tensor<1x16xi32>, tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<1x16xi64>, tensor<1x16xi64>, tensor<2x16xi32>, tensor<3x16xi32>, tensor<2x16xi32>, tensor<3x16xi32>
}
