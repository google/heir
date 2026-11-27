// RUN: heir-opt --cerium-gpu-fuse-high-level --split-input-file %s | FileCheck %s

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              256770049, 257949697, 258605057, 260571137],
    aux_start = 4,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @hoist_two_rotations
  // CHECK-SAME: (%[[C0:.*]]: tensor<4x16xi32>, %[[C1:.*]]: tensor<4x16xi32>)
  func.func @hoist_two_rotations(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK: %[[H:.*]]:4 = cerium_gpu.hoisted_rotate %[[C0]], %[[C1]] <rot_steps = [1, -3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK: return %[[H]]#0, %[[H]]#1, %[[H]]#2, %[[H]]#3
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %a0, %a1 = cerium_gpu.rotate %c0, %c1 outs(%e0, %e1) <rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %e2 = tensor.empty() : tensor<4x16xi32>
    %e3 = tensor.empty() : tensor<4x16xi32>
    %b0, %b1 = cerium_gpu.rotate %c0, %c1 outs(%e2, %e3) <rot_step = -3> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %a0, %a1, %b0, %b1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @hoist_dedup_duplicate_step
  func.func @hoist_dedup_duplicate_step(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK: %[[H:.*]]:4 = cerium_gpu.hoisted_rotate %{{.*}}, %{{.*}} <rot_steps = [2, 5]>
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK: return %[[H]]#0, %[[H]]#1, %[[H]]#0, %[[H]]#1, %[[H]]#2, %[[H]]#3
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %a0, %a1 = cerium_gpu.rotate %c0, %c1 outs(%e0, %e1) <rot_step = 2> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %e2 = tensor.empty() : tensor<4x16xi32>
    %e3 = tensor.empty() : tensor<4x16xi32>
    %b0, %b1 = cerium_gpu.rotate %c0, %c1 outs(%e2, %e3) <rot_step = 2> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %e4 = tensor.empty() : tensor<4x16xi32>
    %e5 = tensor.empty() : tensor<4x16xi32>
    %d0, %d1 = cerium_gpu.rotate %c0, %c1 outs(%e4, %e5) <rot_step = 5> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %a0, %a1, %b0, %b1, %d0, %d1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  }

  func.func private @opaque_barrier(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>)

  // CHECK-LABEL: func.func @no_hoist_across_call_barrier
  func.func @no_hoist_across_call_barrier(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK-NOT: cerium_gpu.hoisted_rotate
    // CHECK: cerium_gpu.rotate {{.*}} <rot_step = 1>
    // CHECK: call @opaque_barrier
    // CHECK: cerium_gpu.rotate {{.*}} <rot_step = 2>
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %a0, %a1 = cerium_gpu.rotate %c0, %c1 outs(%e0, %e1) <rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %x0, %x1 = func.call @opaque_barrier(%a0, %a1) : (tensor<4x16xi32>, tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>)
    %e2 = tensor.empty() : tensor<4x16xi32>
    %e3 = tensor.empty() : tensor<4x16xi32>
    %b0, %b1 = cerium_gpu.rotate %c0, %c1 outs(%e2, %e3) <rot_step = 2> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %x0, %x1, %b0, %b1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  }
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              256770049, 257949697, 258605057, 260571137],
    aux_start = 4,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @fuse_relinearize_rescale
  func.func @fuse_relinearize_rescale(
      %d0: tensor<4x16xi32>, %d1: tensor<4x16xi32>, %d2: tensor<4x16xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.relinearize %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <rescale_levels = 1> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: return %[[R0]], %[[R1]]
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%e0, %e1) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %s0_e = tensor.empty() : tensor<3x16xi32>
    %s1_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %r0 outs(%s0_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %r1 outs(%s1_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @no_fuse_relinearize_double_rescale
  func.func @no_fuse_relinearize_double_rescale(
      %d0: tensor<4x16xi32>, %d1: tensor<4x16xi32>, %d2: tensor<4x16xi32>)
      -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.relinearize %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK: %[[S0:.*]] = cerium_gpu.double_rescale %[[R0]]
    // CHECK: %[[S1:.*]] = cerium_gpu.double_rescale %[[R1]]
    // CHECK: return %[[S0]], %[[S1]]
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%e0, %e1) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %s0_e = tensor.empty() : tensor<2x16xi32>
    %s1_e = tensor.empty() : tensor<2x16xi32>
    %s0 = cerium_gpu.double_rescale %r0 outs(%s0_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    %s1 = cerium_gpu.double_rescale %r1 outs(%s1_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    return %s0, %s1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @no_fuse_multi_use_relinearize
  func.func @no_fuse_multi_use_relinearize(
      %d0: tensor<4x16xi32>, %d1: tensor<4x16xi32>, %d2: tensor<4x16xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>, tensor<4x16xi32>) {
    // CHECK: cerium_gpu.relinearize %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK: cerium_gpu.rescale
    // CHECK: cerium_gpu.rescale
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%e0, %e1) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %s0_e = tensor.empty() : tensor<3x16xi32>
    %s1_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %r0 outs(%s0_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %r1 outs(%s1_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1, %r0 : tensor<3x16xi32>, tensor<3x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @no_fuse_relinearize_rescale_mismatched_limbs
  func.func @no_fuse_relinearize_rescale_mismatched_limbs(
      %d0: tensor<4x16xi32>, %d1: tensor<4x16xi32>, %d2: tensor<4x16xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK: cerium_gpu.relinearize {{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.rescale {{.*}} <limb_indices = [0, 2, 3]>
    // CHECK: cerium_gpu.rescale {{.*}} <limb_indices = [0, 2, 3]>
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%e0, %e1) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %s0_e = tensor.empty() : tensor<3x16xi32>
    %s1_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %r0 outs(%s0_e) <limb_indices = [0, 2, 3]> : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %r1 outs(%s1_e) <limb_indices = [0, 2, 3]> : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @fuse_rot_mul_acc_with_zero_and_rescale
  func.func @fuse_rot_mul_acc_with_zero_and_rescale(
      %c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>,
      %pt0: tensor<4x16xi32>, %pt1: tensor<4x16xi32>, %pt2: tensor<4x8xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK-NOT: cerium_gpu.hoisted_rotate
    // CHECK-NOT: cerium_gpu.mul_plain
    // CHECK-NOT: cerium_gpu.mul_periodic
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.rot_mul_acc %{{.*}}, %{{.*}}, [%{{.*}}, %{{.*}}, %{{.*}}] outs(%{{.*}}, %{{.*}}) <rot_steps = [0, 1, -2], rescale_levels = 1> : tensor<4x16xi32>, [tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x8xi32>] -> tensor<3x16xi32>, tensor<3x16xi32>
    // CHECK: return %[[R0]], %[[R1]]
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %m0_0 = cerium_gpu.mul_plain %c0, %pt0 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %m0_1 = cerium_gpu.mul_plain %c1, %pt0 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>

    %r1_0, %r1_1 = cerium_gpu.rotate %c0, %c1 outs(%e0, %e1) <rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %m1_0 = cerium_gpu.mul_plain %r1_0, %pt1 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %m1_1 = cerium_gpu.mul_plain %r1_1, %pt1 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>

    %r2_0, %r2_1 = cerium_gpu.rotate %c0, %c1 outs(%e0, %e1) <rot_step = -2> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %m2_0 = cerium_gpu.mul_periodic %r2_0, %pt2 outs(%e0) <period = 4> : tensor<4x16xi32>, tensor<4x8xi32> -> tensor<4x16xi32>
    %m2_1 = cerium_gpu.mul_periodic %r2_1, %pt2 outs(%e1) <period = 4> : tensor<4x16xi32>, tensor<4x8xi32> -> tensor<4x16xi32>

    %a0 = cerium_gpu.add %m0_0, %m1_0 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %a1 = cerium_gpu.add %m0_1, %m1_1 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>
    %b0 = cerium_gpu.add %a0, %m2_0 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %b1 = cerium_gpu.add %a1, %m2_1 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>

    %s0_e = tensor.empty() : tensor<3x16xi32>
    %s1_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %b0 outs(%s0_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %b1 outs(%s1_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @fuse_mul_rot_acc_keep_double_rescale
  func.func @fuse_mul_rot_acc_keep_double_rescale(
      %c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>,
      %pt0: tensor<4x16xi32>, %pt1: tensor<4x16xi32>)
      -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK-NOT: cerium_gpu.mul_plain
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.mul_rot_acc %{{.*}}, %{{.*}}, [%{{.*}}, %{{.*}}] outs(%{{.*}}, %{{.*}}) <rot_steps = [1, -3]> : tensor<4x16xi32>, [tensor<4x16xi32>, tensor<4x16xi32>] -> tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK: %[[D0:.*]] = cerium_gpu.double_rescale %[[R0]]
    // CHECK: %[[D1:.*]] = cerium_gpu.double_rescale %[[R1]]
    // CHECK: return %[[D0]], %[[D1]]
    %e0 = tensor.empty() : tensor<4x16xi32>
    %e1 = tensor.empty() : tensor<4x16xi32>
    %m0_0 = cerium_gpu.mul_plain %c0, %pt0 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %m0_1 = cerium_gpu.mul_plain %c1, %pt0 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>
    %r0_0, %r0_1 = cerium_gpu.rotate %m0_0, %m0_1 outs(%e0, %e1) <rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>

    %m1_0 = cerium_gpu.mul_plain %c0, %pt1 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %m1_1 = cerium_gpu.mul_plain %c1, %pt1 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>
    %r1_0, %r1_1 = cerium_gpu.rotate %m1_0, %m1_1 outs(%e0, %e1) <rot_step = -3> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>

    %a0 = cerium_gpu.add %r0_0, %r1_0 outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
    %a1 = cerium_gpu.add %r0_1, %r1_1 outs(%e1) : tensor<4x16xi32> -> tensor<4x16xi32>
    %d_e = tensor.empty() : tensor<2x16xi32>
    %d0 = cerium_gpu.double_rescale %a0 outs(%d_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    %d1 = cerium_gpu.double_rescale %a1 outs(%d_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    return %d0, %d1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @fuse_rot_acc_and_rescale
  func.func @fuse_rot_acc_and_rescale(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.rot_acc(%{{.*}}, %{{.*}}), (%{{.*}}, %{{.*}}) outs(%{{.*}}, %{{.*}}) <rot_steps = [0, 4], rescale_levels = 1> : [tensor<4x16xi32>, tensor<4x16xi32>], [tensor<4x16xi32>, tensor<4x16xi32>] -> tensor<3x16xi32>, tensor<3x16xi32>
    // CHECK: return %[[R0]], %[[R1]]
    %e = tensor.empty() : tensor<4x16xi32>
    %r0, %r1 = cerium_gpu.rotate %c0, %c1 outs(%e, %e) <rot_step = 4> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %a0 = cerium_gpu.add %c0, %r0 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %a1 = cerium_gpu.add %c1, %r1 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %s_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %a0 outs(%s_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %a1 outs(%s_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @fuse_conjugate_add_keep_double_rescale
  func.func @fuse_conjugate_add_keep_double_rescale(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // CHECK-NOT: cerium_gpu.add
    // CHECK: %[[C0:.*]], %[[C1:.*]] = cerium_gpu.conjugate %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <accumulate_input = true> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK: %[[D0:.*]] = cerium_gpu.double_rescale %[[C0]]
    // CHECK: %[[D1:.*]] = cerium_gpu.double_rescale %[[C1]]
    // CHECK: return %[[D0]], %[[D1]]
    %e = tensor.empty() : tensor<4x16xi32>
    %j0, %j1 = cerium_gpu.conjugate %c0, %c1 outs(%e, %e) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %a0 = cerium_gpu.add %c0, %j0 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %a1 = cerium_gpu.add %c1, %j1 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %d_e = tensor.empty() : tensor<2x16xi32>
    %d0 = cerium_gpu.double_rescale %a0 outs(%d_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    %d1 = cerium_gpu.double_rescale %a1 outs(%d_e) : tensor<4x16xi32> -> tensor<2x16xi32>
    return %d0, %d1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @fuse_rot0_add_and_rescale
  func.func @fuse_rot0_add_and_rescale(%c0: tensor<4x16xi32>, %c1: tensor<4x16xi32>)
      -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK-NOT: cerium_gpu.rotate
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: %[[C0:.*]], %[[C1:.*]] = cerium_gpu.conjugate %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <rescale_levels = 1, accumulate_input = true> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
    // CHECK: return %[[C0]], %[[C1]]
    %e = tensor.empty() : tensor<4x16xi32>
    %j0, %j1 = cerium_gpu.rotate %c0, %c1 outs(%e, %e) <rot_step = 0> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    %a0 = cerium_gpu.add %c0, %j0 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %a1 = cerium_gpu.add %c1, %j1 outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
    %s_e = tensor.empty() : tensor<3x16xi32>
    %s0 = cerium_gpu.rescale %a0 outs(%s_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    %s1 = cerium_gpu.rescale %a1 outs(%s_e) : tensor<4x16xi32> -> tensor<3x16xi32>
    return %s0, %s1 : tensor<3x16xi32>, tensor<3x16xi32>
  }
}
