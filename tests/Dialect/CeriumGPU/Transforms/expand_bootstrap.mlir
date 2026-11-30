// RUN: heir-opt --cerium-gpu-expand-bootstrap --split-input-file %s | FileCheck %s

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              256770049, 257949697, 258605057, 260571137],
    aux_start = 4,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_hoisted_rotate_2_steps
  func.func @expand_hoisted_rotate_2_steps(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>)
      -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
    // Shared ModUp executes exactly once on %c1.
    // CHECK: %[[INTT:.*]] = cerium_gpu.intt %{{.*}} outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[BC:.*]] = cerium_gpu.bconv %[[INTT]] outs(%{{.*}}) <src_limb_indices = [0, 1, 2, 3], dst_limb_indices = [4, 5, 6, 7]>
    // CHECK: %[[NTT:.*]] = cerium_gpu.ntt %[[BC]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]>
    // CHECK-NOT: cerium_gpu.bconv %[[INTT]]
    //
    // Step 1 uses RotationInv key (key_kind = 6, key_step = -1).
    // CHECK-NOT: cerium_gpu.evk_mul
    // CHECK: cerium_gpu.load_evk <key_kind = 6, key_step = -1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3], key_level = 4>
    // CHECK: cerium_gpu.mul {{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.rotate_limbs {{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 1>
    // CHECK: cerium_gpu.rotate_limbs {{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 1>
    //
    // Step 2 uses RotationInv key (key_kind = 6, key_step = -2).
    // CHECK: cerium_gpu.load_evk <key_kind = 6, key_step = -2, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3], key_level = 4>
    // CHECK: cerium_gpu.mul {{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.rotate_limbs {{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 2>
    // CHECK: cerium_gpu.rotate_limbs {{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 2>
    %r:4 = cerium_gpu.hoisted_rotate %c0, %c1 <key_level = 4, rot_steps = [1, 2]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
    return %r#0, %r#1, %r#2, %r#3 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  }
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 16,
    primes = [
      204865537, 205651969, 206307329, 207880193, 209059841, 210370561,
      211025921, 211812353, 214171649, 215482369, 215744513, 216137729,
      216924161, 217317377, 218628097, 219676673, 220594177, 221249537,
      222035969, 222167041, 222953473, 223215617, 224002049, 224133121,
      225574913, 228065281, 228458497, 228720641, 230424577, 230686721,
      230817793, 231473153, 232390657, 232652801, 234356737, 235798529,
      236584961, 236716033, 239337473, 239861761, 240648193, 241827841,
      244842497, 244973569, 245235713, 245760001, 246415361, 249561089,
      253100033, 253493249, 254279681, 256376833, 256770049, 257949697,
      258605057, 260571137, 260702209, 261488641, 261881857, 263323649,
      263454721, 264634369, 265420801, 268042241
    ],
    aux_start = 51,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_full_bootstrap_32k
  func.func @expand_full_bootstrap_32k(
      %c0: tensor<2x65536xi32>,
      %c1: tensor<2x65536xi32>) -> (tensor<18x65536xi32>, tensor<18x65536xi32>) {
    %out = tensor.empty() : tensor<18x65536xi32>
    // CHECK-NOT: cerium_gpu.bootstrap %
    // CHECK-NOT: cerium_gpu.bsgs_mul_acc
    // CHECK-NOT: cerium_gpu.hoisted_rotate
    // CHECK-NOT: cerium_gpu.evk_mul
    // CHECK-NOT: cerium_gpu.evk_mad
    // CHECK-NOT: tensor<1x65536xi32>
    // CHECK: cerium_gpu.to_ephemeral {{.*}} <limb_indices = [0, 1], key_level = 2>
    // CHECK: cerium_gpu.bootstrap_mod_raise {{.*}} <target_limbs = 51, src_limb_indices = [0, 1], key_level = 52>
    // CHECK: cerium_gpu.load_plain <plain_id = 0, plain_name = "b33_18_sf"> : tensor<51xi32>
    // CHECK: cerium_gpu.mul_scalar
    // CHECK: cerium_gpu.load_evk <key_kind = 6
    // CHECK: cerium_gpu.mad
    // CHECK: cerium_gpu.mul_plain
    // CHECK: cerium_gpu.pmu {{.*}} <aux_limb_indices =
    // CHECK-NOT: cerium_gpu.double_rescale {{.*}} tensor<51x65536xi32> -> tensor<49x65536xi32>
    // CHECK: cerium_gpu.conjugate {{.*}} <limb_indices = [{{.*}}], key_level = 42, accumulate_input = true>
    // CHECK: cerium_gpu.double_rescale
    // CHECK: cerium_gpu.add_scalar
    // CHECK: cerium_gpu.relinearize {{.*}} key_level = 40>
    // CHECK: cerium_gpu.double_rescale
    // CHECK: cerium_gpu.relinearize {{.*}} rescale_levels = 2,
    // CHECK: cerium_gpu.rescale {{.*}} tensor<19x65536xi32> -> tensor<18x65536xi32>
    %r0, %r1 = cerium_gpu.bootstrap %c0, %c1 outs(%out, %out) <bootstrap_params = #cerium_gpu.bootstrap_params<preset = "cerium_32k_33levels", in_limbs = 2, out_limbs = 18, eval_limbs = 51, num_c2s_stages = 4, num_s2c_stages = 3>> : tensor<2x65536xi32> -> tensor<18x65536xi32>, tensor<18x65536xi32>
    return %r0, %r1 : tensor<18x65536xi32>, tensor<18x65536xi32>
  }
}
