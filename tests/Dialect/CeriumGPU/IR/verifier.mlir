// RUN: heir-opt --verify-diagnostics --split-input-file %s

// ParamsAttr: log_n must be in [1, 30]
module attributes {
  // expected-error @below {{log_n must be in [1, 30], but got 0}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 0, primes = [17], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: primes must be non-empty
module attributes {
  // expected-error @below {{primes must contain between 1 and 64 entries, but got 0}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [], aux_start = 0, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: primes must have at most 64 entries
module attributes {
  // expected-error @below {{primes must contain between 1 and 64 entries, but got 65}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17], aux_start = 64, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: prime must be > 1
module attributes {
  // expected-error @below {{prime 1 must be in (1, 2^28)}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [1], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: prime must be < 2^28
module attributes {
  // expected-error @below {{prime 268435456 must be in (1, 2^28)}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [268435456], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: aux_start <= primes.size()
module attributes {
  // expected-error @below {{aux_start (3) must be <= primes.size() (2)}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17, 31], aux_start = 3, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// Mixed tensor and memref operands (generic syntax)
func.func @test_mixed_operands_generic(
    %lhs: tensor<4x16xi32>,
    %rhs: memref<4x16xi32>,
    %out: memref<4x16xi32>) {
  // expected-error @below {{failed to verify that all of {lhs, rhs, out} have same type}}
  "cerium_gpu.add"(%lhs, %rhs, %out) : (tensor<4x16xi32>, memref<4x16xi32>, memref<4x16xi32>) -> ()
  return
}

// -----

// Mismatched shapes (generic syntax)
func.func @test_mismatched_shapes(
    %lhs: tensor<4x16xi32>,
    %rhs: tensor<2x16xi32>,
    %out: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-error @below {{failed to verify that all of {lhs, rhs, out} have same type}}
  %res = "cerium_gpu.add"(%lhs, %rhs, %out) : (tensor<4x16xi32>, tensor<2x16xi32>, tensor<4x16xi32>) -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// -----

// Mismatched element type (i64 instead of i32)
func.func @test_wrong_element_type(
    %lhs: tensor<4x16xi64>,
    %rhs: tensor<4x16xi64>,
    %out: tensor<4x16xi64>) -> tensor<4x16xi64> {
  // expected-error @below {{must be 2D tensor<L x N x i32> polynomial or memref<L x N x i32> buffer with power-of-two N >= 2}}
  %res = cerium_gpu.add %lhs, %rhs outs(%out) : tensor<4x16xi64> -> tensor<4x16xi64>
  return %res : tensor<4x16xi64>
}

// -----

// Non-power-of-two polynomial degree
func.func @test_non_pow2_degree(
    %lhs: tensor<4x12xi32>,
    %rhs: tensor<4x12xi32>,
    %out: tensor<4x12xi32>) -> tensor<4x12xi32> {
  // expected-error @below {{must be 2D tensor<L x N x i32> polynomial or memref<L x N x i32> buffer with power-of-two N >= 2}}
  %res = cerium_gpu.add %lhs, %rhs outs(%out) : tensor<4x12xi32> -> tensor<4x12xi32>
  return %res : tensor<4x12xi32>
}

// -----

// Tensor-mode add with no result
func.func @test_tensor_no_result(
    %lhs: tensor<4x16xi32>,
    %rhs: tensor<4x16xi32>,
    %out: tensor<4x16xi32>) {
  // expected-error @below {{tensor-mode DPS op expected 1 results, but got 0}}
  cerium_gpu.add %lhs, %rhs outs(%out) : tensor<4x16xi32>
  return
}

// -----

// Memref-mode add with result (generic syntax)
func.func @test_memref_with_result(
    %lhs: memref<4x16xi32>,
    %rhs: memref<4x16xi32>,
    %out: memref<4x16xi32>) -> tensor<4x16xi32> {
  // expected-error @below {{memref-mode DPS op must have 0 results, but got 1}}
  %res = "cerium_gpu.add"(%lhs, %rhs, %out) : (memref<4x16xi32>, memref<4x16xi32>, memref<4x16xi32>) -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// -----

// limb_indices size mismatch with static dim 0
func.func @test_limb_indices_mismatch(
    %lhs: tensor<4x16xi32>,
    %rhs: tensor<4x16xi32>,
    %out: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-error @below {{limb_indices length (2) must match dim 0 of out (4)}}
  %res = cerium_gpu.add %lhs, %rhs outs(%out) <limb_indices = [0, 1]> : tensor<4x16xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// -----

// ParamsAttr: digit_policy must be non-empty
module attributes {
  // expected-error @below {{digit_policy must be non-empty}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17], aux_start = 1, digit_policy = "">
} {}

// -----

// Negative limb_indices entry
func.func @test_negative_limb_index(
    %lhs: tensor<2x16xi32>,
    %rhs: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{limb_indices entries must be non-negative, got -1}}
  %res = cerium_gpu.add %lhs, %rhs outs(%out) <limb_indices = [0, -1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// partition_id >= partition_size
func.func @test_partition_id_oob(
    %lhs: tensor<2x16xi32>,
    %rhs: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{partition_id (2) must be < partition_size (2)}}
  %res = cerium_gpu.add %lhs, %rhs outs(%out) <partition_id = 2, partition_size = 2> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// Degree mismatch with enclosing module cerium_gpu.params
module attributes {
  cerium_gpu.params = #cerium_gpu.params<log_n = 16, primes = [268369921], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {
  func.func @test_degree_mismatch_with_params(
      %lhs: tensor<1x16xi32>,
      %rhs: tensor<1x16xi32>,
      %out: tensor<1x16xi32>) -> tensor<1x16xi32> {
    // expected-error @below {{polynomial degree (16) does not match module cerium_gpu.params degree 2^16 (65536)}}
    %res = cerium_gpu.add %lhs, %rhs outs(%out) : tensor<1x16xi32> -> tensor<1x16xi32>
    return %res : tensor<1x16xi32>
  }
}

// -----

// mul_scalar: scalar dim 0 must match out dim 0
func.func @test_mul_scalar_limb_mismatch(
    %src: tensor<4x16xi32>,
    %scalar: tensor<2xi32>,
    %out: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-error @below {{scalar limb count (2) must match out limb count (4)}}
  %res = cerium_gpu.mul_scalar %src, %scalar outs(%out) : tensor<4x16xi32>, tensor<2xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// -----

// fused_kernel: block arg count must match inputs size
func.func @test_fused_kernel_arg_count_mismatch(
    %a: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{body block must have 1 i32 argument(s) matching inputs, got 2}}
  %res = cerium_gpu.fused_kernel ins(%a : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) {
  ^bb0(%x: i32, %y: i32):
    cerium_gpu.yield %x : i32
  } -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// fused_kernel: yield operand count must match outs size
func.func @test_fused_kernel_yield_count_mismatch(
    %a: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{yield operand count (2) must match outs count (1)}}
  %res = cerium_gpu.fused_kernel ins(%a : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) {
  ^bb0(%x: i32):
    cerium_gpu.yield %x, %x : i32, i32
  } -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// Scalar body op outside fused_kernel must fail verification
func.func @test_add_mod_outside_fused_kernel(%a: i32, %b: i32) -> i32 {
  // expected-error @below {{'cerium_gpu.add_mod' op expects parent op to be one of 'cerium_gpu.fused_kernel, cerium_gpu.batched_fused'}}
  %0 = cerium_gpu.add_mod %a, %b : i32
  return %0 : i32
}

// -----

// rescale: out limb count must equal src limb count - 1
func.func @test_rescale_bad_out_limbs(
    %src: tensor<4x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{rescale out limb count (2) must equal src limb count - 1 (3)}}
  %0 = cerium_gpu.rescale %src outs(%out) : tensor<4x16xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// rescale: src must have at least 2 limbs
func.func @test_rescale_too_few_limbs(
    %src: tensor<1x16xi32>,
    %out: tensor<1x16xi32>) -> tensor<1x16xi32> {
  // expected-error @below {{rescale requires src limb count >= 2, got 1}}
  %0 = cerium_gpu.rescale %src outs(%out) : tensor<1x16xi32> -> tensor<1x16xi32>
  return %0 : tensor<1x16xi32>
}

// -----

// intt: src and out shapes must match
func.func @test_intt_shape_mismatch(
    %src: tensor<1x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{src shape (1x16) must match out shape (2x16)}}
  %0 = cerium_gpu.intt %src outs(%out) : tensor<1x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// sud: dropped_intt must have 1 limb
func.func @test_sud_dropped_not_1_limb(
    %base: tensor<3x16xi32>,
    %drop: tensor<2x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{dropped_intt must have 1 limb, got 2}}
  %0 = cerium_gpu.sud %base, %drop outs(%out) <dropped_limb_index = 3> : tensor<3x16xi32>, tensor<2x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// sud: dropped_limb_index cannot appear in limb_indices
func.func @test_sud_dropped_in_limb_indices(
    %base: tensor<3x16xi32>,
    %drop: tensor<1x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{dropped_limb_index (2) cannot appear in limb_indices}}
  %0 = cerium_gpu.sud %base, %drop outs(%out) <dropped_limb_index = 2, limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// sud: dropped_limb_index out of bounds for module cerium_gpu.params
module attributes {
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [204865537, 205651969, 206307329], aux_start = 3, digit_policy = "cerium_28b_1gpu">
} {
  func.func @test_sud_dropped_oob(
      %base: tensor<2x16xi32>,
      %drop: tensor<1x16xi32>,
      %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
    // expected-error @below {{dropped_limb_index (3) is out of bounds for module cerium_gpu.params (3 primes)}}
    %0 = cerium_gpu.sud %base, %drop outs(%out) <dropped_limb_index = 3> : tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
    return %0 : tensor<2x16xi32>
  }
}

// -----

// keyswitch: negative key_kind fails verification
func.func @test_keyswitch_negative_key_kind(
    %src: tensor<4x16xi32>,
    %out0: tensor<4x16xi32>,
    %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
  // expected-error @below {{key_kind must be non-negative, got -1}}
  %0, %1 = cerium_gpu.keyswitch %src outs(%out0, %out1) <key_kind = -1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  return %0, %1 : tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// relinearize: out limbs must equal d0 limbs - rescale_levels
func.func @test_relinearize_bad_rescale_out_limbs(
    %d0: tensor<4x16xi32>,
    %d1: tensor<4x16xi32>,
    %d2: tensor<4x16xi32>,
    %out0: tensor<4x16xi32>,
    %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
  // expected-error @below {{relinearize out limb count (4) must equal src limb count - rescale_levels (3)}}
  %0, %1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <rescale_levels = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  return %0, %1 : tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// bconv: overlapping src_limb_indices and dst_limb_indices
func.func @test_bconv_overlapping_limbs(
    %src: tensor<3x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{src_limb_indices and dst_limb_indices must be disjoint, found shared limb index 2}}
  %0 = cerium_gpu.bconv %src outs(%out) <dst_limb_indices = [2, 3], src_limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// pmu: aux_limb_indices must not be empty
func.func @test_pmu_empty_aux(
    %acc: tensor<4x16xi32>,
    %poly: tensor<4x16xi32>,
    %out: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-error @below {{aux_limb_indices must be non-empty}}
  %0 = cerium_gpu.pmu %acc, %poly outs(%out) <aux_limb_indices = []> : tensor<4x16xi32> -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// sud: cannot specify both dropped_limb_index and divide_limb_indices
func.func @test_sud_both_dropped_and_divide(
    %base: tensor<3x16xi32>,
    %drop: tensor<1x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{must specify exactly one of dropped_limb_index or divide_limb_indices}}
  %0 = cerium_gpu.sud %base, %drop outs(%out) <divide_limb_indices = [4], dropped_limb_index = 3> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// sud: divide_limb_indices mode requires dropped_intt limbs == base limbs
func.func @test_sud_divide_limb_mismatch(
    %base: tensor<3x16xi32>,
    %moddown_coeff: tensor<2x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{dropped_intt limb count (2) must match base limb count (3) when divide_limb_indices is set}}
  %0 = cerium_gpu.sud %base, %moddown_coeff outs(%out) <divide_limb_indices = [4, 5]> : tensor<3x16xi32>, tensor<2x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// rotate: |rot_step| >= N/2 fails verification
func.func @test_rotate_step_oob(
    %c0: tensor<2x16xi32>,
    %c1: tensor<2x16xi32>,
    %out0: tensor<2x16xi32>,
    %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  // expected-error @below {{rot_step magnitude (8) must be < N / 2 (8)}}
  %0, %1 = cerium_gpu.rotate %c0, %c1 outs(%out0, %out1) <rot_step = 8> : tensor<2x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
  return %0, %1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// rotate_limbs: |rot_step| >= N/2 fails verification
func.func @test_rotate_limbs_neg_step_oob(
    %src: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{rot_step magnitude (8) must be < N / 2 (8)}}
  %0 = cerium_gpu.rotate_limbs %src outs(%out) <rot_step = -8> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// rotate_limbs: limb_indices length mismatch fails verification
func.func @test_rotate_limbs_bad_limb_indices(
    %src: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{limb_indices length (1) must match dim 0 of out (2)}}
  %0 = cerium_gpu.rotate_limbs %src outs(%out) <limb_indices = [0], rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// mul_periodic: period must be a power of 2 in [1, N/2]
func.func @test_mul_periodic_non_pow2_period(
    %ct: tensor<2x16xi32>,
    %pt: tensor<2x6xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{period (3) must be a power of 2 in [1, 8]}}
  %0 = cerium_gpu.mul_periodic %ct, %pt outs(%out) <period = 3> : tensor<2x16xi32>, tensor<2x6xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// mul_periodic: pt dim 1 must equal 2 * period
func.func @test_mul_periodic_bad_pt_len(
    %ct: tensor<2x16xi32>,
    %pt: tensor<2x8xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{periodic plaintext length (8) must equal 2 * period (4)}}
  %0 = cerium_gpu.mul_periodic %ct, %pt outs(%out) <period = 2> : tensor<2x16xi32>, tensor<2x8xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// mul_periodic: pt limb count must match out limb count
func.func @test_mul_periodic_limb_mismatch(
    %ct: tensor<2x16xi32>,
    %pt: tensor<3x4xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{periodic plaintext limb count (3) must match out limb count (2)}}
  %0 = cerium_gpu.mul_periodic %ct, %pt outs(%out) <period = 2> : tensor<2x16xi32>, tensor<3x4xi32> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// fused_kernel: input_periods length must match inputs count
func.func @test_fused_kernel_bad_input_periods_len(
    %a: tensor<2x16xi32>,
    %pt: tensor<2x4xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{input_periods length (1) must match inputs count (2)}}
  %0 = cerium_gpu.fused_kernel ins(%a, %pt : tensor<2x16xi32>, tensor<2x4xi32>) outs(%out : tensor<2x16xi32>) <input_periods = [0]> {
  ^bb0(%va: i32, %vp: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// fused_kernel: has_tail_rot length must match outs count
func.func @test_fused_kernel_bad_has_tail_rot_len(
    %a: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{has_tail_rot length (2) must match outs count (1)}}
  %0 = cerium_gpu.fused_kernel ins(%a : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) <has_tail_rot = [true, false], tail_rot_steps = [1]> {
  ^bb0(%va: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// fused_kernel: tail_rot_steps magnitude must be < N / 2
func.func @test_fused_kernel_tail_rot_oob(
    %a: tensor<2x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{rot_step magnitude (8) must be < N / 2 (8)}}
  %0 = cerium_gpu.fused_kernel ins(%a : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) <has_tail_rot = [true], tail_rot_steps = [8]> {
  ^bb0(%va: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// add_lazy outside fused_kernel must fail verification
func.func @test_add_lazy_outside_fused_kernel(%a: i64, %b: i64) -> i64 {
  // expected-error @below {{'cerium_gpu.add_lazy' op expects parent op to be one of 'cerium_gpu.fused_kernel, cerium_gpu.batched_fused'}}
  %0 = cerium_gpu.add_lazy %a, %b : i64
  return %0 : i64
}

// -----

// double_rescale: src must have at least 3 limbs
func.func @test_double_rescale_too_few_limbs(
    %src: tensor<2x16xi32>,
    %out: tensor<1x16xi32>) -> tensor<1x16xi32> {
  // expected-error @below {{double_rescale requires src limb count >= 3, got 2}}
  %0 = cerium_gpu.double_rescale %src outs(%out) : tensor<2x16xi32> -> tensor<1x16xi32>
  return %0 : tensor<1x16xi32>
}

// -----

// double_rescale: out limb count must equal src limb count - 2
func.func @test_double_rescale_bad_out_limbs(
    %src: tensor<4x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{double_rescale out limb count (3) must equal src limb count - 2 (2)}}
  %0 = cerium_gpu.double_rescale %src outs(%out) : tensor<4x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// rsv: src must have 2 limbs and out must have 1 limb
func.func @test_rsv_bad_out_limbs(
    %src: tensor<2x16xi32>,
    %out: tensor<2x16xi64>) -> tensor<2x16xi64> {
  // expected-error @below {{rsv out limb count must be 1, got 2}}
  %0 = cerium_gpu.rsv %src outs(%out) <src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi64> -> tensor<2x16xi64>
  return %0 : tensor<2x16xi64>
}

// -----

// rsv: src_limb_indices must have distinct entries
func.func @test_rsv_duplicate_indices(
    %src: tensor<2x16xi32>,
    %out: tensor<1x16xi64>) -> tensor<1x16xi64> {
  // expected-error @below {{rsv src_limb_indices entries must be distinct}}
  %0 = cerium_gpu.rsv %src outs(%out) <src_limb_indices = [1, 1]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  return %0 : tensor<1x16xi64>
}

// -----

// mod_reduce: dst_limb_indices length must match out limb count
func.func @test_mod_reduce_dst_len_mismatch(
    %src: tensor<1x16xi64>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  // expected-error @below {{mod_reduce dst_limb_indices length (2) must match out limb count (3)}}
  %0 = cerium_gpu.mod_reduce %src outs(%out) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3]> : tensor<1x16xi64>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %0 : tensor<3x16xi32>
}

// -----

// bootstrap_mod_raise: target_limbs must match out limb count
func.func @test_bootstrap_mod_raise_target_mismatch(
    %c0: tensor<2x16xi32>,
    %c1: tensor<2x16xi32>,
    %out0: tensor<4x16xi32>,
    %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
  // expected-error @below {{bootstrap_mod_raise target_limbs (5) must match out limb count (4)}}
  %r0, %r1 = cerium_gpu.bootstrap_mod_raise %c0, %c1 outs(%out0, %out1) <target_limbs = 5> : tensor<2x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
  return %r0, %r1 : tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// load_plain: plain_id must be >= 0
func.func @test_load_plain_negative_id() -> tensor<2x16xi32> {
  // expected-error @below {{plain_id must be >= 0, got -1}}
  %p = cerium_gpu.load_plain <plain_id = -1> : tensor<2x16xi32>
  return %p : tensor<2x16xi32>
}

// -----

// load_plain: pool must be "pinned" or "remapable"
func.func @test_load_plain_invalid_pool() -> tensor<2x16xi32> {
  // expected-error @below {{pool must be "pinned" or "remapable", got "invalid"}}
  %p = cerium_gpu.load_plain <plain_id = 0, pool = "invalid"> : tensor<2x16xi32>
  return %p : tensor<2x16xi32>
}

// -----

// hoisted_rotate: duplicate rot_step
func.func @test_hoisted_rotate_duplicate_step(
    %c0: tensor<4x16xi32>,
    %c1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
  // expected-error @below {{hoisted_rotate duplicate rot_step 1}}
  %r:4 = cerium_gpu.hoisted_rotate %c0, %c1 <rot_steps = [1, 1]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  return %r#0, %r#1, %r#2, %r#3 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
}

// -----

// bsgs_mul_acc: out limbs mismatch
func.func @test_bsgs_mul_acc_bad_out_limbs(
    %c0: tensor<4x16xi32>,
    %c1: tensor<4x16xi32>,
    %out: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<3x16xi32>) {
  // expected-error @below {{bsgs_mul_acc output limbs (3) must equal input limbs - rescale_levels (2)}}
  %r0, %r1 = cerium_gpu.bsgs_mul_acc %c0, %c1 outs(%out, %out) <baby_steps = [0], giant_steps = [0], period = 0, rescale_levels = 2, stage_prefix = "au"> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
  return %r0, %r1 : tensor<3x16xi32>, tensor<3x16xi32>
}

// -----

// ParamsAttr: log_n must be < 31
module attributes {
  // expected-error @below {{log_n must be in [1, 30], but got 31}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 31, primes = [17], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// load_evk: non-uniform stride evk_limb_indices rejected
func.func @test_load_evk_non_uniform_stride() -> tensor<3x16xi32> {
  // expected-error @below {{evk_limb_indices must form a uniform-stride arithmetic progression}}
  %e = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 2, 5]> : tensor<3x16xi32>
  return %e : tensor<3x16xi32>
}

// -----

// pmu_lazy: empty aux_limb_indices rejected
func.func @test_pmu_lazy_empty_aux(%a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %fk = cerium_gpu.fused_kernel ins(%a, %b : tensor<2x16xi32>, tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) {
  ^bb0(%va: i32, %vb: i32):
    %a64 = arith.extui %va : i32 to i64
    // expected-error @below {{aux_limb_indices must be non-empty}}
    %p = cerium_gpu.pmu_lazy %vb, %a64 <aux_limb_indices = []> : (i32, i64) -> i64
    %r = cerium_gpu.barrett_reduce %p : i64 -> i32
    cerium_gpu.yield %r : i32
  } -> tensor<2x16xi32>
  return %fk : tensor<2x16xi32>
}

// -----

// batched_intt: limb_indices_list length must match outs count
func.func @test_batched_intt_list_len_mismatch(
    %a: tensor<2x16xi32>, %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{limb_indices_list length (2) must match outs count (1)}}
  %0 = cerium_gpu.batched_intt ins(%a : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3>]> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// batched_bconv: all srcs must have matching limb count K
func.func @test_batched_bconv_k_mismatch(
    %a: tensor<2x16xi32>, %b: tensor<3x16xi32>,
    %oa: tensor<2x16xi32>, %ob: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  // expected-error @below {{all batched_bconv srcs must have matching shape}}
  %0, %1 = cerium_gpu.batched_bconv ins(%a, %b : tensor<2x16xi32>, tensor<3x16xi32>) outs(%oa, %ob : tensor<2x16xi32>, tensor<2x16xi32>) <dst_limb_indices_list = [array<i32: 4, 5>, array<i32: 4, 5>], src_limb_indices_list = [array<i32: 0, 1>, array<i32: 0, 1, 2>]> -> tensor<2x16xi32>, tensor<2x16xi32>
  return %0, %1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// batched_sud: broadcast requires 1-limb dropped_intt
func.func @test_batched_sud_bcast_bad_drop_limbs(
    %base: tensor<2x16xi32>, %drop: tensor<2x16xi32>, %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{broadcast batched_sud dropped_intt #0 must have 1 limb, got 2}}
  %0 = cerium_gpu.batched_sud ins(%base : tensor<2x16xi32>), (%drop : tensor<2x16xi32>) outs(%out : tensor<2x16xi32>) <divide_limb_indices_list = [array<i32: 2>], dropped_is_broadcast = [true], limb_indices_list = [array<i32: 0, 1>]> -> tensor<2x16xi32>
  return %0 : tensor<2x16xi32>
}

// -----

// batched_fused: inputs count must equal groups * num_inputs_per_op
func.func @test_batched_fused_arity_mismatch(
    %a: tensor<2x16xi32>, %b: tensor<3x16xi32>,
    %oa: tensor<2x16xi32>, %ob: tensor<3x16xi32>) -> (tensor<2x16xi32>, tensor<3x16xi32>) {
  // expected-error @below {{inputs count (2) must equal num_groups * num_inputs_per_op (4)}}
  %0, %1 = cerium_gpu.batched_fused ins(%a, %b : tensor<2x16xi32>, tensor<3x16xi32>) outs(%oa, %ob : tensor<2x16xi32>, tensor<3x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3, 4>], num_inputs_per_op = 2, num_outputs_per_op = 1> {
  ^bb0(%va: i32, %vb: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>, tensor<3x16xi32>
  return %0, %1 : tensor<2x16xi32>, tensor<3x16xi32>
}

// -----

// verifyDpsOp: tensor-mode DPS op result type must match init type.
func.func @dps_tensor_result_init_mismatch(
    %a: tensor<2x16xi32>, %init: tensor<3x16xi32>) -> tensor<2x16xi32> {
  // expected-error @below {{tensor-mode DPS op result #0 type ('tensor<2x16xi32>') must match init type ('tensor<3x16xi32>')}}
  %res = "cerium_gpu.bconv"(%a, %init) <{dst_limb_indices = array<i32: 2, 3>, src_limb_indices = array<i32: 0, 1>}> : (tensor<2x16xi32>, tensor<3x16xi32>) -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// BatchedFusedKernelOp: mixed 1D/2D ranks across groups in the same input slot.
func.func @batched_fused_kernel_mixed_rank_groups(
    %a0: tensor<2x16xi32>, %a1: tensor<16xi32>,
    %e0: tensor<2x16xi32>, %e1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  // expected-error @below {{group #1 input #0 rank}}
  %0, %1 = cerium_gpu.batched_fused ins(%a0, %a1 : tensor<2x16xi32>, tensor<16xi32>)
      outs(%e0, %e1 : tensor<2x16xi32>, tensor<2x16xi32>)
      <input_periods = [0], limb_indices_list = [array<i32: 0, 1>, array<i32: 0, 1>], num_inputs_per_op = 1, num_outputs_per_op = 1> {
  ^bb0(%va: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>, tensor<2x16xi32>
  return %0, %1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// LoadEvkOp: evk_limb_indices entry exceeding module cerium_gpu.params prime count.
module attributes {
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [268435399, 268435361], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {
  func.func @load_evk_limb_out_of_bounds() -> tensor<2x16xi32> {
    // expected-error @below {{evk_limb_indices entry (2) exceeds module cerium_gpu.params prime count (2)}}
    %evk = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 2]> : tensor<2x16xi32>
    return %evk : tensor<2x16xi32>
  }
}
