// RUN: heir-opt --cerium-gpu-expand-modswitch --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @expand_rescale_4_to_3
// CHECK-SAME: (%[[SRC:.*]]: tensor<4x16xi32>, %[[OUT:.*]]: tensor<3x16xi32>) -> tensor<3x16xi32>
// CHECK: %[[DROP:.*]] = tensor.extract_slice %[[SRC]][3, 0] [1, 16] [1, 1] : tensor<4x16xi32> to tensor<1x16xi32>
// CHECK: %[[E_DROP:.*]] = tensor.empty() : tensor<1x16xi32>
// CHECK: %[[INTT:.*]] = cerium_gpu.intt %[[DROP]] outs(%[[E_DROP]]) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
// CHECK: %[[BASE:.*]] = tensor.extract_slice %[[SRC]][0, 0] [3, 16] [1, 1] : tensor<4x16xi32> to tensor<3x16xi32>
// CHECK: %[[RES:.*]] = cerium_gpu.sud %[[BASE]], %[[INTT]] outs(%[[OUT]]) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
// CHECK: return %[[RES]] : tensor<3x16xi32>
func.func @expand_rescale_4_to_3(
    %src: tensor<4x16xi32>,
    %out: tensor<3x16xi32>) -> tensor<3x16xi32> {
  %res = cerium_gpu.rescale %src outs(%out) : tensor<4x16xi32> -> tensor<3x16xi32>
  return %res : tensor<3x16xi32>
}

// -----

// CHECK-LABEL: func.func @expand_double_rescale_4_to_2
// CHECK-SAME: (%[[SRC:.*]]: tensor<4x16xi32>, %[[OUT:.*]]: tensor<2x16xi32>) -> tensor<2x16xi32>
// CHECK-NOT: cerium_gpu.double_rescale
// CHECK: %[[DROP:.*]] = tensor.extract_slice %[[SRC]][2, 0] [2, 16] [1, 1] : tensor<4x16xi32> to tensor<2x16xi32>
// CHECK: %[[INTT:.*]] = cerium_gpu.intt %[[DROP]] outs(%{{.*}}) <limb_indices = [2, 3]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
// CHECK: %[[RSV:.*]] = cerium_gpu.rsv %[[INTT]] outs(%{{.*}}) <src_limb_indices = [2, 3]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
// CHECK: %[[MOD:.*]] = cerium_gpu.mod_reduce %[[RSV]] outs(%{{.*}}) <src_limb_indices = [2, 3], dst_limb_indices = [0, 1]> : tensor<1x16xi64>, tensor<2x16xi32> -> tensor<2x16xi32>
// CHECK: %[[BASE:.*]] = tensor.extract_slice %[[SRC]][0, 0] [2, 16] [1, 1] : tensor<4x16xi32> to tensor<2x16xi32>
// CHECK: %[[RES:.*]] = cerium_gpu.sud %[[BASE]], %[[MOD]] outs(%[[OUT]]) <divide_limb_indices = [2, 3], limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
// CHECK: return %[[RES]] : tensor<2x16xi32>
func.func @expand_double_rescale_4_to_2(
    %src: tensor<4x16xi32>,
    %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %res = cerium_gpu.double_rescale %src outs(%out) : tensor<4x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [204865537, 205651969, 206307329, 207880193,
              208142337, 209453057,
              256770049, 257949697],
    aux_start = 6,
    digit_policy = "cerium_28b_1gpu">
} {
  // CHECK-LABEL: func.func @expand_bootstrap_mod_raise_2_to_4
  // CHECK-SAME: (%[[C0:.*]]: tensor<2x16xi32>, %[[C1:.*]]: tensor<2x16xi32>, %[[OUT0:.*]]: tensor<4x16xi32>, %[[OUT1:.*]]: tensor<4x16xi32>)
  // CHECK-NOT: cerium_gpu.bootstrap_mod_raise
  // CHECK-NOT: cerium_gpu.rescale
  // c0 mod-raise path: INTT -> RSV -> ModReduce([0..3]) -> NTT
  // CHECK: %[[C0_INTT:.*]] = cerium_gpu.intt %[[C0]] outs(%{{.*}}) <limb_indices = [0, 1]>
  // CHECK: %[[C1_INTT:.*]] = cerium_gpu.intt %[[C1]] outs(%{{.*}}) <limb_indices = [0, 1]>
  // CHECK: %[[C0_RSV:.*]] = cerium_gpu.rsv %[[C0_INTT]] outs(%{{.*}}) <src_limb_indices = [0, 1]>
  // CHECK: %[[C1_RSV:.*]] = cerium_gpu.rsv %[[C1_INTT]] outs(%{{.*}}) <src_limb_indices = [0, 1]>
  // CHECK: %[[C0_MOD:.*]] = cerium_gpu.mod_reduce %[[C0_RSV]] outs(%{{.*}}) <src_limb_indices = [0, 1], dst_limb_indices = [0, 1, 2, 3]>
  // CHECK: %[[C0_NTT:.*]] = cerium_gpu.ntt %[[C0_MOD]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3]>
  // c1 Par [0..4] and Ext [6, 7] mod-reduce -> NTT -> EVK mul (Boot2 key_kind=5, evk_limb_indices=[5, 6])
  // CHECK: cerium_gpu.mod_reduce %[[C1_RSV]] outs(%{{.*}}) <src_limb_indices = [0, 1], dst_limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.mod_reduce %[[C1_RSV]] outs(%{{.*}}) <src_limb_indices = [0, 1], dst_limb_indices = [6, 7]>
  // CHECK: cerium_gpu.ntt %{{.*}} <limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.ntt %{{.*}} <limb_indices = [6, 7]>
  // Poly 0: LoadEvk + Mul (Boot2 key_kind=5) -> ModDown -> single-limb rescale dropping limb 4
  // CHECK-NOT: cerium_gpu.evk_mul
  // CHECK: %[[EVK0_PAR:.*]] = cerium_gpu.load_evk <key_kind = 5, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1, 2, 3, 4]> : tensor<5x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %[[EVK0_PAR]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: %[[EVK0_EXT:.*]] = cerium_gpu.load_evk <key_kind = 5, digit_idx = 0, poly_idx = 0, evk_limb_indices = [5, 6]> : tensor<2x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %[[EVK0_EXT]] outs(%{{.*}}) <limb_indices = [6, 7]>
  // CHECK: cerium_gpu.bconv %{{.*}} <src_limb_indices = [6, 7], dst_limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.sud %{{.*}} <divide_limb_indices = [6, 7], limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.sud %{{.*}} <dropped_limb_index = 4, limb_indices = [0, 1, 2, 3]>
  // Poly 1: LoadEvk + Mul (Boot2 key_kind=5) -> ModDown -> single-limb rescale dropping limb 4 into OUT1
  // CHECK: %[[EVK1_PAR:.*]] = cerium_gpu.load_evk <key_kind = 5, digit_idx = 0, poly_idx = 1, evk_limb_indices = [0, 1, 2, 3, 4]> : tensor<5x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %[[EVK1_PAR]] outs(%{{.*}}) <limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: %[[EVK1_EXT:.*]] = cerium_gpu.load_evk <key_kind = 5, digit_idx = 0, poly_idx = 1, evk_limb_indices = [5, 6]> : tensor<2x16xi32>
  // CHECK: cerium_gpu.mul %{{.*}}, %[[EVK1_EXT]] outs(%{{.*}}) <limb_indices = [6, 7]>
  // CHECK: cerium_gpu.bconv %{{.*}} <src_limb_indices = [6, 7], dst_limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.sud %{{.*}} <divide_limb_indices = [6, 7], limb_indices = [0, 1, 2, 3, 4]>
  // CHECK: cerium_gpu.sud %{{.*}} outs(%[[OUT1]]) <dropped_limb_index = 4, limb_indices = [0, 1, 2, 3]>
  // Final add with c0_ntt into OUT0
  // CHECK: cerium_gpu.add %[[C0_NTT]], %{{.*}} outs(%[[OUT0]]) <limb_indices = [0, 1, 2, 3]>
  func.func @expand_bootstrap_mod_raise_2_to_4(
      %c0: tensor<2x16xi32>,
      %c1: tensor<2x16xi32>,
      %out0: tensor<4x16xi32>,
      %out1: tensor<4x16xi32>) -> (tensor<4x16xi32>, tensor<4x16xi32>) {
    %r0, %r1 = cerium_gpu.bootstrap_mod_raise %c0, %c1 outs(%out0, %out1) <target_limbs = 4> : tensor<2x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    return %r0, %r1 : tensor<4x16xi32>, tensor<4x16xi32>
  }
}
