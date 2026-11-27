// RUN: heir-opt --cerium-gpu-expand-keyswitch --split-input-file %s | FileCheck %s

// 4 main primes + 4 aux primes (aux_start = 4):
// L = 4 uses dnumLoc = 1, extensionSize = 4, auxLimbs = [4, 5, 6, 7].
module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              256770049, 257949697, 258605057, 260571137],
    aux_start = 4,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_keyswitch_4_main_4_aux
  // CHECK-SAME: (%[[SRC:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  func.func @expand_keyswitch_4_main_4_aux(
      %src: tensor<4x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
    // ModUp: INTT(main) -> BConv(main -> aux) -> NTT(aux)
    // CHECK: %[[UP_INTT:.*]] = cerium_gpu.intt %[[SRC]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, tensor<4x16xi32> -> tensor<4x16xi32>
    // CHECK: %[[UP_BC:.*]] = cerium_gpu.bconv %[[UP_INTT]] outs(%{{.*}}) <src_limb_indices = [0, 1, 2, 3], dst_limb_indices = [4, 5, 6, 7]> : tensor<4x16xi32>, tensor<4x16xi32> -> tensor<4x16xi32>
    // CHECK: %[[UP_NTT:.*]] = cerium_gpu.ntt %[[UP_BC]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]> : tensor<4x16xi32>, tensor<4x16xi32> -> tensor<4x16xi32>
    //
    // Poly 0 & Poly 1 zero-copy LoadEvk + Mul (main + aux)
    // CHECK-NOT: cerium_gpu.evk_mul
    // CHECK: %[[EVK0_M:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>
    // CHECK: %[[ACC0_M:.*]] = cerium_gpu.mul %[[SRC]], %[[EVK0_M]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[EVK0_A:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [4, 5, 6, 7]> : tensor<4x16xi32>
    // CHECK: %[[ACC0_A:.*]] = cerium_gpu.mul %[[UP_NTT]], %[[EVK0_A]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]>
    // CHECK: %[[EVK1_M:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 1, evk_limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>
    // CHECK: %[[ACC1_M:.*]] = cerium_gpu.mul %[[SRC]], %[[EVK1_M]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[EVK1_A:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 1, evk_limb_indices = [4, 5, 6, 7]> : tensor<4x16xi32>
    // CHECK: %[[ACC1_A:.*]] = cerium_gpu.mul %[[UP_NTT]], %[[EVK1_A]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]>
    //
    // ModDown poly 0 and poly 1
    // CHECK: %[[MD0_INTT:.*]] = cerium_gpu.intt %[[ACC0_A]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]>
    // CHECK: %[[MD0_BC:.*]] = cerium_gpu.bconv %[[MD0_INTT]] outs(%{{.*}}) <src_limb_indices = [4, 5, 6, 7], dst_limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[RES0:.*]] = cerium_gpu.sud %[[ACC0_M]], %[[MD0_BC]] outs(%[[OUT0]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[MD1_INTT:.*]] = cerium_gpu.intt %[[ACC1_A]] outs(%{{.*}}) <limb_indices = [4, 5, 6, 7]>
    // CHECK: %[[MD1_BC:.*]] = cerium_gpu.bconv %[[MD1_INTT]] outs(%{{.*}}) <src_limb_indices = [4, 5, 6, 7], dst_limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[RES1:.*]] = cerium_gpu.sud %[[ACC1_M]], %[[MD1_BC]] outs(%[[OUT1]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: return %[[RES0]], %[[RES1]]
    %k0, %k1 = cerium_gpu.keyswitch %src outs(%out0, %out1) <key_kind = 0, limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %k0, %k1 : tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @expand_relinearize_no_rescale
  // CHECK-SAME: (%[[D0:.*]]: tensor<4x16xi32>, %[[D1:.*]]: tensor<4x16xi32>, %[[D2:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  func.func @expand_relinearize_no_rescale(
      %d0: tensor<4x16xi32>,
      %d1: tensor<4x16xi32>,
      %d2: tensor<4x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK-NOT: cerium_gpu.relinearize
    // CHECK-NOT: cerium_gpu.keyswitch
    // CHECK-NOT: cerium_gpu.add
    // CHECK: %[[PMU0:.*]] = cerium_gpu.pmu %{{.*}}, %[[D0]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[C0:.*]] = cerium_gpu.sud %[[PMU0]], %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[PMU1:.*]] = cerium_gpu.pmu %{{.*}}, %[[D1]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[C1:.*]] = cerium_gpu.sud %[[PMU1]], %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: return %[[C0]], %[[C1]]
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %r0, %r1 : tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @expand_relinearize_with_rescale
  // CHECK-SAME: (%[[D0:.*]]: tensor<4x16xi32>, %[[D1:.*]]: tensor<4x16xi32>, %[[D2:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<3x16xi32>, %[[OUT1:.*]]: tensor<3x16xi32>)
  func.func @expand_relinearize_with_rescale(
      %d0: tensor<4x16xi32>,
      %d1: tensor<4x16xi32>,
      %d2: tensor<4x16xi32>,
      %out0: tensor<3x16xi32>,
      %out1: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: %[[PMU0_P:.*]] = cerium_gpu.pmu %{{.*}}, %{{.*}} outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2]> : tensor<3x16xi32>
    // CHECK: %[[PMU0_D:.*]] = cerium_gpu.pmu %{{.*}}, %{{.*}} outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [3]> : tensor<1x16xi32>
    // CHECK: %[[SUD0:.*]] = cerium_gpu.sud %[[PMU0_P]], %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]> : tensor<3x16xi32>
    // CHECK: %[[SUD1:.*]] = cerium_gpu.sud %{{.*}}, %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]> : tensor<3x16xi32>
    // CHECK: return %[[SUD0]], %[[SUD1]]
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rescale_levels = 1> : tensor<4x16xi32> -> tensor<3x16xi32>, tensor<3x16xi32>
    return %r0, %r1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @expand_relinearize_with_double_rescale
  // CHECK-SAME: (%[[D0:.*]]: tensor<4x16xi32>, %[[D1:.*]]: tensor<4x16xi32>, %[[D2:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<2x16xi32>, %[[OUT1:.*]]: tensor<2x16xi32>)
  func.func @expand_relinearize_with_double_rescale(
      %d0: tensor<4x16xi32>,
      %d1: tensor<4x16xi32>,
      %d2: tensor<4x16xi32>,
      %out0: tensor<2x16xi32>,
      %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.double_rescale
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: %[[SUD0:.*]] = cerium_gpu.sud %{{.*}}, %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]> : tensor<2x16xi32>
    // CHECK: %[[SUD1:.*]] = cerium_gpu.sud %{{.*}}, %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]> : tensor<2x16xi32>
    // CHECK: return %[[SUD0]], %[[SUD1]]
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rescale_levels = 2> : tensor<4x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    return %r0, %r1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @expand_relinearize_with_triple_rescale
  func.func @expand_relinearize_with_triple_rescale(
      %d0: tensor<4x16xi32>,
      %d1: tensor<4x16xi32>,
      %d2: tensor<4x16xi32>,
      %out0: tensor<1x16xi32>,
      %out1: tensor<1x16xi32>) -> (tensor<1x16xi32>, tensor<1x16xi32>) {
    // CHECK-NOT: cerium_gpu.add
    // CHECK-NOT: cerium_gpu.double_rescale
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [1, 2, 3, 4, 5, 6, 7], limb_indices = [0]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [1, 2, 3, 4, 5, 6, 7], limb_indices = [0]>
    %r0, %r1 = cerium_gpu.relinearize %d0, %d1, %d2 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rescale_levels = 3> : tensor<4x16xi32> -> tensor<1x16xi32>, tensor<1x16xi32>
    return %r0, %r1 : tensor<1x16xi32>, tensor<1x16xi32>
  }

  // CHECK-LABEL: func.func @expand_rotate_pos_and_neg
  // CHECK-SAME: (%[[C0:.*]]: tensor<4x16xi32>, %[[C1:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  func.func @expand_rotate_pos_and_neg(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>) {
    // Pos (+1): rotate_limbs both polys -> EVK mul -> pmu fold rot0 pre-ModDown -> sud
    // CHECK-NOT: cerium_gpu.rotate %
    // CHECK-NOT: cerium_gpu.keyswitch
    // CHECK-NOT: cerium_gpu.add
    // CHECK: %[[ROT0_P:.*]] = cerium_gpu.rotate_limbs %[[C0]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 1>
    // CHECK: %[[ROT1_P:.*]] = cerium_gpu.rotate_limbs %[[C1]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 1>
    // CHECK: %[[EVK0M_P_K:.*]] = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[EVK0M_P:.*]] = cerium_gpu.mul %[[ROT1_P]], %[[EVK0M_P_K]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[PMU0_P:.*]] = cerium_gpu.pmu %[[EVK0M_P]], %[[ROT0_P]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[KS0_P:.*]] = cerium_gpu.sud %[[PMU0_P]], %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: %[[KS1_P:.*]] = cerium_gpu.sud %{{.*}}, %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    %p0, %p1 = cerium_gpu.rotate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rot_step = 1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>

    // Neg (-1): key_kind = 1, key_step = -1
    // CHECK: %[[ROT0_N:.*]] = cerium_gpu.rotate_limbs %[[C0]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = -1>
    // CHECK: %[[ROT1_N:.*]] = cerium_gpu.rotate_limbs %[[C1]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = -1>
    // CHECK: %[[EVK0M_N_K:.*]] = cerium_gpu.load_evk <key_kind = 1, key_step = -1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.mul %[[ROT1_N]], %[[EVK0M_N_K]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    %n0, %n1 = cerium_gpu.rotate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rot_step = -1> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %p0, %p1, %n0, %n1 : tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @expand_conjugate_step_zero
  // CHECK-SAME: (%[[C0:.*]]: tensor<4x16xi32>, %[[C1:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  func.func @expand_conjugate_step_zero(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK: cerium_gpu.rotate_limbs %[[C0]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 0>
    // CHECK: %[[ROT1:.*]] = cerium_gpu.rotate_limbs %[[C1]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 0>
    // CHECK: %[[EVK_C0:.*]] = cerium_gpu.load_evk <key_kind = 2, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.mul %[[ROT1]], %[[EVK_C0]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    %r0, %r1 = cerium_gpu.rotate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rot_step = 0> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %r0, %r1 : tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @expand_conjugate_macro
  // CHECK-SAME: (%[[C0:.*]]: tensor<4x16xi32>, %[[C1:.*]]: tensor<4x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  func.func @expand_conjugate_macro(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
    // CHECK-NOT: cerium_gpu.conjugate
    // CHECK-NOT: cerium_gpu.keyswitch
    // CHECK-NOT: cerium_gpu.add
    // CHECK: %[[ROT0:.*]] = cerium_gpu.rotate_limbs %[[C0]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 0>
    // CHECK: %[[ROT1:.*]] = cerium_gpu.rotate_limbs %[[C1]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3], rot_step = 0>
    // CHECK: %[[EVK_CM:.*]] = cerium_gpu.load_evk <key_kind = 2, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.mul %[[ROT1]], %[[EVK_CM]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.pmu %{{.*}}, %[[ROT0]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2, 3]>
    %r0, %r1 = cerium_gpu.conjugate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %r0, %r1 : tensor<4x16xi32>, tensor<4x16xi32>
  }

  // CHECK-LABEL: func.func @expand_conjugate_accum_rescale
  // CHECK-SAME: (%[[C0:.*]]: tensor<4x16xi32>, %[[C1:.*]]: tensor<4x16xi32>, %{{.*}}: tensor<2x16xi32>, %{{.*}}: tensor<2x16xi32>)
  func.func @expand_conjugate_accum_rescale(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %out0: tensor<2x16xi32>,
      %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // CHECK-NOT: cerium_gpu.double_rescale
    // CHECK: cerium_gpu.add %[[C0]], %{{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK-NOT: cerium_gpu.add
    // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1]>
    // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [2, 3]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]>
    // CHECK: %[[C1_SLICE0:.*]] = tensor.extract_slice %[[C1]][0, 0]
    // CHECK: cerium_gpu.pmu %{{.*}}, %[[C1_SLICE0]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1]>
    // CHECK: %[[C1_SLICE1:.*]] = tensor.extract_slice %[[C1]][2, 0]
    // CHECK: cerium_gpu.pmu %{{.*}}, %[[C1_SLICE1]] outs(%{{.*}}) <aux_limb_indices = [4, 5, 6, 7], limb_indices = [2, 3]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]>
    %r0, %r1 = cerium_gpu.conjugate %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1, 2, 3], rescale_levels = 2, accumulate_input = true> : tensor<4x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    return %r0, %r1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @expand_rot_mul_acc
  func.func @expand_rot_mul_acc(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %pt0: tensor<4x16xi32>,
      %pt1: tensor<4x16xi32>,
      %out0: tensor<3x16xi32>,
      %out1: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // 1 unrotated term (s=0) + 1 rotated term (s=1) -> ONE ModDown+Rescale!
    // CHECK-NOT: cerium_gpu.rot_mul_acc
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: cerium_gpu.mul_plain %[[C0_0:.*]], %{{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.mul_plain %[[C1_0:.*]], %{{.*}} <limb_indices = [0, 1, 2, 3]>
    // CHECK: cerium_gpu.rotate_limbs %{{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 1>
    // CHECK: cerium_gpu.rotate_limbs %{{.*}} <limb_indices = [0, 1, 2, 3], rot_step = 1>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.pmu {{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.pmu {{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK-NOT: cerium_gpu.sud
    %r0, %r1 = cerium_gpu.rot_mul_acc %c0, %c1, [%pt0, %pt1] outs(%out0, %out1) <rot_steps = [0, 1], rescale_levels = 1, limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, [tensor<4x16xi32>, tensor<4x16xi32>] -> tensor<3x16xi32>, tensor<3x16xi32>
    return %r0, %r1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @expand_mul_rot_acc
  func.func @expand_mul_rot_acc(
      %c0: tensor<4x16xi32>,
      %c1: tensor<4x16xi32>,
      %pt0: tensor<4x16xi32>,
      %pt1: tensor<4x16xi32>,
      %out0: tensor<2x16xi32>,
      %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // 2 rotated terms -> single ModDown with double rescale!
    // CHECK-NOT: cerium_gpu.mul_rot_acc
    // CHECK-NOT: cerium_gpu.double_rescale
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = -2, digit_idx = 0, poly_idx = 0
    // CHECK: cerium_gpu.mad
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [2, 3, 4, 5, 6, 7], limb_indices = [0, 1]>
    // CHECK-NOT: cerium_gpu.sud
    %r0, %r1 = cerium_gpu.mul_rot_acc %c0, %c1, [%pt0, %pt1] outs(%out0, %out1) <rot_steps = [1, -2], rescale_levels = 2, limb_indices = [0, 1, 2, 3]> : tensor<4x16xi32>, [tensor<4x16xi32>, tensor<4x16xi32>] -> tensor<2x16xi32>, tensor<2x16xi32>
    return %r0, %r1 : tensor<2x16xi32>, tensor<2x16xi32>
  }

  // CHECK-LABEL: func.func @expand_rot_acc
  func.func @expand_rot_acc(
      %a0: tensor<4x16xi32>, %a1: tensor<4x16xi32>,
      %b0: tensor<4x16xi32>, %b1: tensor<4x16xi32>,
      %out0: tensor<3x16xi32>, %out1: tensor<3x16xi32>) -> (tensor<3x16xi32>, tensor<3x16xi32>) {
    // CHECK-NOT: cerium_gpu.rot_acc
    // CHECK-NOT: cerium_gpu.rescale
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 2, digit_idx = 0
    // CHECK: cerium_gpu.pmu {{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.pmu {{.*}} <aux_limb_indices = [4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK: cerium_gpu.sud {{.*}} <divide_limb_indices = [3, 4, 5, 6, 7], limb_indices = [0, 1, 2]>
    // CHECK-NOT: cerium_gpu.sud
    %r0, %r1 = cerium_gpu.rot_acc (%a0, %b0), (%a1, %b1) outs(%out0, %out1) <rot_steps = [0, 2], rescale_levels = 1, limb_indices = [0, 1, 2, 3]> : [tensor<4x16xi32>, tensor<4x16xi32>], [tensor<4x16xi32>, tensor<4x16xi32>] -> tensor<3x16xi32>, tensor<3x16xi32>
    return %r0, %r1 : tensor<3x16xi32>, tensor<3x16xi32>
  }

  // CHECK-LABEL: func.func @expand_to_ephemeral
  // CHECK-SAME: (%[[C0:.*]]: tensor<2x16xi32>, %[[C1:.*]]: tensor<2x16xi32>, %[[OUT0:.*]]: tensor<2x16xi32>, %[[OUT1:.*]]: tensor<2x16xi32>)
  func.func @expand_to_ephemeral(
      %c0: tensor<2x16xi32>,
      %c1: tensor<2x16xi32>,
      %out0: tensor<2x16xi32>,
      %out1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
    // Ephemeral keyswitch: single_limb_digits = true -> dnumLoc = 2, extSize = 1, auxLimb = [7], evk_limb_indices = [2], key_kind = 4.
    // CHECK-NOT: cerium_gpu.to_ephemeral
    // CHECK-NOT: cerium_gpu.keyswitch
    // CHECK-NOT: cerium_gpu.evk_mul
    // CHECK-NOT: cerium_gpu.evk_mad
    // CHECK-NOT: cerium_gpu.add
    // CHECK: cerium_gpu.bconv %{{.*}} outs(%{{.*}}) <src_limb_indices = [0], dst_limb_indices = [1, 7]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0]>
    // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [0]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 0, poly_idx = 0, evk_limb_indices = [1]>
    // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [1]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 0, poly_idx = 0, evk_limb_indices = [2]>
    // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [7]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0]>
    // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [0]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 1, poly_idx = 0, evk_limb_indices = [1]>
    // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [1]>
    // CHECK: cerium_gpu.load_evk <key_kind = 4, digit_idx = 1, poly_idx = 0, evk_limb_indices = [2]>
    // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [7]>
    // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} <aux_limb_indices = [7], limb_indices = [0]>
    // CHECK: cerium_gpu.pmu %{{.*}}, %{{.*}} <aux_limb_indices = [7], limb_indices = [1]>
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [1, 16] [1, 1] : tensor<1x16xi32> into tensor<2x16xi32>
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[1, 0] [1, 16] [1, 1] : tensor<1x16xi32> into tensor<2x16xi32>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [7], limb_indices = [0, 1]>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [7], limb_indices = [0, 1]>
    %e0, %e1 = cerium_gpu.to_ephemeral %c0, %c1 outs(%out0, %out1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    return %e0, %e1 : tensor<2x16xi32>, tensor<2x16xi32>
  }
}

// -----

// 14 main primes + 7 aux primes (aux_start = 14):
// L = 14 uses cerium_28b_1gpu dnumLoc = 2, extensionSize = 7:
//   digit 0 = [0, 2, 4, 6, 8, 10, 12], comp 0 = [1, 3, 5, 7, 9, 11, 13] ++ aux [14..20]
//   digit 1 = [1, 3, 5, 7, 9, 11, 13], comp 1 = [0, 2, 4, 6, 8, 10, 12] ++ aux [14..20]
module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              208142337, 209453057, 209715201, 210501633,
              211288065, 212467713, 213254145, 214564865,
              215089153, 215875585,
              256770049, 257949697, 258605057, 260571137,
              261095425, 262406145, 262930433],
    aux_start = 14,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_keyswitch_dnum2_14_main_7_aux
  // CHECK-SAME: (%[[SRC:.*]]: tensor<14x16xi32>, %[[OUT0:.*]]: tensor<14x16xi32>, %[[OUT1:.*]]: tensor<14x16xi32>)
  func.func @expand_keyswitch_dnum2_14_main_7_aux(
      %src: tensor<14x16xi32>,
      %out0: tensor<14x16xi32>,
      %out1: tensor<14x16xi32>) -> (tensor<14x16xi32>, tensor<14x16xi32>) {
    // CHECK-NOT: cerium_gpu.keyswitch
    // CHECK-NOT: cerium_gpu.evk_mul
    // CHECK-NOT: cerium_gpu.evk_mad
    // CHECK-NOT: tensor<1x16xi32>
    // Digit 0 ModUp + per-partition Mul:
    // CHECK: %[[D0:.*]] = tensor.extract_slice %[[SRC]][0, 0] [7, 16] [2, 1] : tensor<14x16xi32> to tensor<7x16xi32>
    // CHECK: %[[D0_INTT:.*]] = cerium_gpu.intt %[[D0]] outs(%{{.*}}) <limb_indices = [0, 2, 4, 6, 8, 10, 12]>
    // CHECK: %[[D0_BC:.*]] = cerium_gpu.bconv %[[D0_INTT]] outs(%{{.*}}) <src_limb_indices = [0, 2, 4, 6, 8, 10, 12], dst_limb_indices = [1, 3, 5, 7, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20]>
    // CHECK: %[[D0_NTT:.*]] = cerium_gpu.ntt %[[D0_BC]] outs(%{{.*}}) <limb_indices = [1, 3, 5, 7, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 2, 4, 6, 8, 10, 12]>
    // CHECK: cerium_gpu.mul %[[D0]], %{{.*}} <limb_indices = [0, 2, 4, 6, 8, 10, 12]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [1, 3, 5, 7, 9, 11, 13]>
    // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [1, 3, 5, 7, 9, 11, 13]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [14, 15, 16, 17, 18, 19, 20]>
    // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [14, 15, 16, 17, 18, 19, 20]>
    // Digit 1 ModUp + per-partition Mad accumulation:
    // CHECK: %[[D1:.*]] = tensor.extract_slice %[[SRC]][1, 0] [7, 16] [2, 1] : tensor<14x16xi32> to tensor<7x16xi32>
    // CHECK: %[[D1_INTT:.*]] = cerium_gpu.intt %[[D1]] outs(%{{.*}}) <limb_indices = [1, 3, 5, 7, 9, 11, 13]>
    // CHECK: %[[D1_BC:.*]] = cerium_gpu.bconv %[[D1_INTT]] outs(%{{.*}}) <src_limb_indices = [1, 3, 5, 7, 9, 11, 13], dst_limb_indices = [0, 2, 4, 6, 8, 10, 12, 14, 15, 16, 17, 18, 19, 20]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0, 2, 4, 6, 8, 10, 12]>
    // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [0, 2, 4, 6, 8, 10, 12]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 0, evk_limb_indices = [1, 3, 5, 7, 9, 11, 13]>
    // CHECK: cerium_gpu.mad %[[D1]], %{{.*}} <limb_indices = [1, 3, 5, 7, 9, 11, 13]>
    // CHECK: cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 0, evk_limb_indices = [14, 15, 16, 17, 18, 19, 20]>
    // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [14, 15, 16, 17, 18, 19, 20]>
    // Final strided insert_slice assembly + single ModDown per poly:
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [7, 16] [2, 1] : tensor<7x16xi32> into tensor<14x16xi32>
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[1, 0] [7, 16] [2, 1] : tensor<7x16xi32> into tensor<14x16xi32>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT0]]) <divide_limb_indices = [14, 15, 16, 17, 18, 19, 20], limb_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]>
    // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT1]]) <divide_limb_indices = [14, 15, 16, 17, 18, 19, 20], limb_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]>
    %k0, %k1 = cerium_gpu.keyswitch %src outs(%out0, %out1) <key_kind = 1, key_step = 1, limb_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]> : tensor<14x16xi32> -> tensor<14x16xi32>, tensor<14x16xi32>
    return %k0, %k1 : tensor<14x16xi32>, tensor<14x16xi32>
  }
}

// -----

// 45 main primes + 15 aux primes (aux_start = 45): dnumLoc = 3 must emit 0 row-by-row copies.
module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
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
      258605057, 260571137, 260702209, 261488641, 261881857, 263323649
    ],
    aux_start = 45,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_keyswitch_dnum3_zero_copy
  // CHECK-NOT: cerium_gpu.keyswitch
  // CHECK-NOT: cerium_gpu.evk_mul
  // CHECK-NOT: cerium_gpu.evk_mad
  // CHECK-NOT: tensor<1x16xi32>
  // CHECK: cerium_gpu.bconv %{{.*}} <src_limb_indices = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42], dst_limb_indices = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]>
  // CHECK: cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42]> : tensor<15x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42]>
  // CHECK: cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43]> : tensor<15x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43]>
  // CHECK: cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44]> : tensor<15x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}} <limb_indices = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44]>
  // CHECK: cerium_gpu.load_evk <key_kind = 0, digit_idx = 2, poly_idx = 1, evk_limb_indices = [45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]> : tensor<15x16xi32>
  // CHECK: cerium_gpu.mad %{{.*}} <limb_indices = [45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]>
  // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [15, 16] [3, 1] : tensor<15x16xi32> into tensor<45x16xi32>
  // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[1, 0] [15, 16] [3, 1] : tensor<15x16xi32> into tensor<45x16xi32>
  // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[2, 0] [15, 16] [3, 1] : tensor<15x16xi32> into tensor<45x16xi32>
  // CHECK: cerium_gpu.sud
  func.func @expand_keyswitch_dnum3_zero_copy(
      %src: tensor<45x16xi32>,
      %out0: tensor<45x16xi32>,
      %out1: tensor<45x16xi32>) -> (tensor<45x16xi32>, tensor<45x16xi32>) {
    %k0, %k1 = cerium_gpu.keyswitch %src outs(%out0, %out1) <key_kind = 0> : tensor<45x16xi32> -> tensor<45x16xi32>, tensor<45x16xi32>
    return %k0, %k1 : tensor<45x16xi32>, tensor<45x16xi32>
  }
}
