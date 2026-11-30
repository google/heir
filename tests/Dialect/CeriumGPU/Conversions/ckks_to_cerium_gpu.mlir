// RUN: heir-opt --ckks-to-cerium-gpu --split-input-file %s | FileCheck %s

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!Z206307329 = !mod_arith.int<206307329 : i32>

!rns_L1 = !rns.rns<!Z204865537, !Z205651969>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#enc = #lwe.inverse_canonical_encoding<scaling_factor = 1024>
#key = #lwe.key<>
#mc = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32>, current = 1>
#ct_space = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks>
!ct = !lwe.lwe_ciphertext<encoding = #enc, ciphertext_space = #ct_space, key = #key, modulus_chain = #mc>

// CHECK: module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [204865537, 205651969, 206307329], aux_start = 3, digit_policy = "cerium_28b_1gpu">}
module {
  // CHECK-LABEL: func.func @add_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[Y0:.*]]: tensor<2x16xi32>, %[[Y1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @add_ct(%x: !ct, %y: !ct) -> !ct {
    // CHECK: %[[E0:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[Z0:.*]] = cerium_gpu.add %[[X0]], %[[Y0]] outs(%[[E0]]) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[E1:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.add %[[X1]], %[[Y1]] outs(%[[E1]]) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.add %x, %y : (!ct, !ct) -> !ct
    return %z : !ct
  }
}

// -----

// Size-3 ciphertext (e.g. post-mul) without modulus_chain lowers to 3 tensors.
!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>

!rns_L1 = !rns.rns<!Z204865537, !Z205651969>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#enc = #lwe.inverse_canonical_encoding<scaling_factor = 1024>
#key = #lwe.key<>
#ct_space_d3 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks, size = 3>
!ct_d3 = !lwe.lwe_ciphertext<encoding = #enc, ciphertext_space = #ct_space_d3, key = #key>

// CHECK: module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [204865537, 205651969], aux_start = 2, digit_policy = "cerium_28b_1gpu">}
module {
  // CHECK-LABEL: func.func @add_ct_d3
  // CHECK-SAME: (%[[A0:.*]]: tensor<2x16xi32>, %[[A1:.*]]: tensor<2x16xi32>, %[[A2:.*]]: tensor<2x16xi32>, %[[B0:.*]]: tensor<2x16xi32>, %[[B1:.*]]: tensor<2x16xi32>, %[[B2:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @add_ct_d3(%a: !ct_d3, %b: !ct_d3) -> !ct_d3 {
    // CHECK-COUNT-3: cerium_gpu.add {{.*}} : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return {{.*}} : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
    %c = ckks.add %a, %b : (!ct_d3, !ct_d3) -> !ct_d3
    return %c : !ct_d3
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!Z206307329 = !mod_arith.int<206307329 : i32>

!rns_L1 = !rns.rns<!Z204865537, !Z205651969>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32>, current = 1>
#ct_space = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks>
#ct_space_d3 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks, size = 3>
#pt_space = #lwe.plaintext_space<ring = #ring_L1, encoding = #enc_28>

!ct = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space, key = #key, modulus_chain = #mc>
!ct_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space, key = #key, modulus_chain = #mc>
!ct_d3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_d3, key = #key, modulus_chain = #mc>
!pt = !lwe.lwe_plaintext<plaintext_space = #pt_space>

module {
  // CHECK-LABEL: func.func @sub_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[Y0:.*]]: tensor<2x16xi32>, %[[Y1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @sub_ct(%x: !ct, %y: !ct) -> !ct {
    // CHECK: %[[Z0:.*]] = cerium_gpu.sub %[[X0]], %[[Y0]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.sub %[[X1]], %[[Y1]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.sub %x, %y : (!ct, !ct) -> !ct
    return %z : !ct
  }

  // CHECK-LABEL: func.func @negate_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @negate_ct(%x: !ct) -> !ct {
    // CHECK: %[[Z0:.*]] = cerium_gpu.neg %[[X0]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.neg %[[X1]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.negate %x : !ct
    return %z : !ct
  }

  // CHECK-LABEL: func.func @mul_plain_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[PT:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_plain_ct(%x: !ct, %p: !pt) -> !ct_mul {
    // CHECK: %[[Z0:.*]] = cerium_gpu.mul_plain %[[X0]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.mul_plain %[[X1]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.mul_plain %x, %p : (!ct, !pt) -> !ct_mul
    return %z : !ct_mul
  }

  // CHECK-LABEL: func.func @mul_plain_pt_lhs
  // CHECK-SAME: (%[[PT:.*]]: tensor<2x16xi32>, %[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_plain_pt_lhs(%p: !pt, %x: !ct) -> !ct_mul {
    // CHECK: %[[Z0:.*]] = cerium_gpu.mul_plain %[[X0]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.mul_plain %[[X1]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.mul_plain %p, %x : (!pt, !ct) -> !ct_mul
    return %z : !ct_mul
  }

  // CHECK-LABEL: func.func @add_plain_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[PT:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @add_plain_ct(%x: !ct, %p: !pt) -> !ct {
    // CHECK: %[[Z0:.*]] = cerium_gpu.add %[[X0]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK-NOT: cerium_gpu.add
    // CHECK: return %[[Z0]], %[[X1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.add_plain %x, %p : (!ct, !pt) -> !ct
    return %z : !ct
  }

  // CHECK-LABEL: func.func @sub_plain_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[PT:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @sub_plain_ct(%x: !ct, %p: !pt) -> !ct {
    // CHECK: %[[Z0:.*]] = cerium_gpu.sub %[[X0]], %[[PT]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK-NOT: cerium_gpu.sub
    // CHECK: return %[[Z0]], %[[X1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.sub_plain %x, %p : (!ct, !pt) -> !ct
    return %z : !ct
  }

  // CHECK-LABEL: func.func @sub_plain_pt_minus_ct
  // CHECK-SAME: (%[[PT:.*]]: tensor<2x16xi32>, %[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @sub_plain_pt_minus_ct(%p: !pt, %x: !ct) -> !ct {
    // CHECK: %[[Z0:.*]] = cerium_gpu.sub %[[PT]], %[[X0]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.neg %[[X1]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.sub_plain %p, %x : (!pt, !ct) -> !ct
    return %z : !ct
  }

  // CHECK-LABEL: func.func @mul_ct
  // CHECK-SAME: (%[[A0:.*]]: tensor<2x16xi32>, %[[A1:.*]]: tensor<2x16xi32>, %[[B0:.*]]: tensor<2x16xi32>, %[[B1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_ct(%a: !ct, %b: !ct) -> !ct_d3 {
    // CHECK: %[[D0:.*]] = cerium_gpu.mul %[[A0]], %[[B0]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[T01:.*]] = cerium_gpu.mul %[[A0]], %[[B1]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[T10:.*]] = cerium_gpu.mul %[[A1]], %[[B0]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[D1:.*]] = cerium_gpu.add %[[T01]], %[[T10]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[D2:.*]] = cerium_gpu.mul %[[A1]], %[[B1]] outs(%{{.*}}) : tensor<2x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[D0]], %[[D1]], %[[D2]] : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
    %c = ckks.mul %a, %b : (!ct, !ct) -> !ct_d3
    return %c : !ct_d3
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!Z206307329 = !mod_arith.int<206307329 : i32>

!rns_3 = !rns.rns<!Z204865537, !Z205651969, !Z206307329>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_3 = #polynomial.ring<coefficientType = !rns_3, polynomialModulus = <1 + x**16>>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#key = #lwe.key<>
#mc_3 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32>, current = 2>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32>, current = 1>
#ct_space_3 = #lwe.ciphertext_space<ring = #ring_3, encryption_type = ckks>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
!ct_3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_3, key = #key, modulus_chain = #mc_3>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_2_s56 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>

// CHECK: module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [204865537, 205651969, 206307329], aux_start = 3, digit_policy = "cerium_28b_1gpu">}
module {
  // CHECK-LABEL: func.func @rescale_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<3x16xi32>, %[[X1:.*]]: tensor<3x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @rescale_ct(%x: !ct_3) -> !ct_2 {
    // CHECK: %[[E0:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[R0:.*]] = cerium_gpu.rescale %[[X0]] outs(%[[E0]]) : tensor<3x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[E1:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[R1:.*]] = cerium_gpu.rescale %[[X1]] outs(%[[E1]]) : tensor<3x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[R0]], %[[R1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.rescale %x <to_ring = #ring_2> : !ct_3 -> !ct_2
    return %z : !ct_2
  }

  // CHECK-LABEL: func.func @level_reduce_ct
  // CHECK-SAME: (%[[X0:.*]]: tensor<3x16xi32>, %[[X1:.*]]: tensor<3x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @level_reduce_ct(%x: !ct_3) -> !ct_2_s56 {
    // CHECK: %[[S0:.*]] = tensor.extract_slice %[[X0]][0, 0] [2, 16] [1, 1] : tensor<3x16xi32> to tensor<2x16xi32>
    // CHECK: %[[S1:.*]] = tensor.extract_slice %[[X1]][0, 0] [2, 16] [1, 1] : tensor<3x16xi32> to tensor<2x16xi32>
    // CHECK: return %[[S0]], %[[S1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.level_reduce %x <levelToDrop = 1> : !ct_3 -> !ct_2_s56
    return %z : !ct_2_s56
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
#ct_space_3 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks, size = 3>
!ct_d2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_d3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_3, key = #key, modulus_chain = #mc_2>

module {
  // CHECK-LABEL: func.func @mul_then_relinearize_ct
  // CHECK-SAME: (%[[A0:.*]]: tensor<2x16xi32>, %[[A1:.*]]: tensor<2x16xi32>, %[[B0:.*]]: tensor<2x16xi32>, %[[B1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_then_relinearize_ct(%a: !ct_d2, %b: !ct_d2) -> !ct_mul {
    // CHECK: %[[D0:.*]] = cerium_gpu.mul %[[A0]], %[[B0]]
    // CHECK: %[[D1:.*]] = cerium_gpu.add
    // CHECK: %[[D2:.*]] = cerium_gpu.mul %[[A1]], %[[B1]]
    // CHECK: %[[E0:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[E1:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.relinearize %[[D0]], %[[D1]], %[[D2]] outs(%[[E0]], %[[E1]]) : tensor<2x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    // CHECK: return %[[R0]], %[[R1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %c = ckks.mul %a, %b : (!ct_d2, !ct_d2) -> !ct_d3
    %r = ckks.relinearize %c <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!ct_d3) -> !ct_mul
    return %r : !ct_mul
  }

  // CHECK-LABEL: func.func @rotate_ct_shifts
  // CHECK-SAME: (%[[A0:.*]]: tensor<2x16xi32>, %[[A1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @rotate_ct_shifts(%a: !ct_d2) -> (!ct_d2, !ct_d2, !ct_d2) {
    // CHECK: %[[E0:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[E1:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[L0:.*]], %[[L1:.*]] = cerium_gpu.rotate %[[A0]], %[[A1]] outs(%[[E0]], %[[E1]]) <rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    // CHECK: %[[E2:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[E3:.*]] = tensor.empty() : tensor<2x16xi32>
    // CHECK: %[[R0:.*]], %[[R1:.*]] = cerium_gpu.rotate %[[A0]], %[[A1]] outs(%[[E2]], %[[E3]]) <rot_step = -1> : tensor<2x16xi32> -> tensor<2x16xi32>, tensor<2x16xi32>
    // CHECK: return %[[L0]], %[[L1]], %[[R0]], %[[R1]], %[[A0]], %[[A1]] : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
    %rot_l = ckks.rotate %a <static_shift = 1 : i32> : !ct_d2
    %rot_r = ckks.rotate %a <static_shift = -1 : i32> : !ct_d2
    %rot_0 = ckks.rotate %a <static_shift = 0 : i32> : !ct_d2
    return %rot_l, %rot_r, %rot_0 : !ct_d2, !ct_d2, !ct_d2
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
#pt_space_2 = #lwe.plaintext_space<ring = #ring_2, encoding = #enc_28>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!pt_2 = !lwe.lwe_plaintext<plaintext_space = #pt_space_2>

module {
  // CHECK-LABEL: func.func @mul_periodic_arg_attr
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[PT:.*]]: tensor<2x4xi32> {cerium_gpu.period = 2 : i32}) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_periodic_arg_attr(
      %x: !ct_2,
      %p: !pt_2 {cerium_gpu.period = 2 : i32}) -> !ct_mul {
    // CHECK: %[[Z0:.*]] = cerium_gpu.mul_periodic %[[X0]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.mul_periodic %[[X1]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.mul_plain %x, %p : (!ct_2, !pt_2) -> !ct_mul
    return %z : !ct_mul
  }

  // CHECK-LABEL: func.func @mul_periodic_op_attr
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>, %[[PT:.*]]: tensor<2x4xi32> {cerium_gpu.period = 2 : i32}) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_periodic_op_attr(%x: !ct_2, %p: !pt_2) -> !ct_mul {
    // CHECK: %[[Z0:.*]] = cerium_gpu.mul_periodic %[[X0]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.mul_periodic %[[X1]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %z = ckks.mul_plain %x, %p {cerium_gpu.period = 2 : i32} : (!ct_2, !pt_2) -> !ct_mul
    return %z : !ct_mul
  }

  // CHECK-LABEL: func.func @mul_periodic_plain_id
  // CHECK-SAME: (%[[X0:.*]]: tensor<2x16xi32>, %[[X1:.*]]: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @mul_periodic_plain_id(%x: !ct_2) -> !ct_mul {
    // CHECK: %[[PT:.*]] = cerium_gpu.load_plain <plain_id = 42, plain_name = "tw"> : tensor<2x4xi32>
    // CHECK: %[[Z0:.*]] = cerium_gpu.mul_periodic %[[X0]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: %[[Z1:.*]] = cerium_gpu.mul_periodic %[[X1]], %[[PT]] outs(%{{.*}}) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %p = builtin.unrealized_conversion_cast to !pt_2
    %z = ckks.mul_plain %x, %p {cerium_gpu.plain_id = 42 : i32, cerium_gpu.plain_name = "tw", cerium_gpu.period = 2 : i32} : (!ct_2, !pt_2) -> !ct_mul
    return %z : !ct_mul
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>

module {
  // CHECK-LABEL: func.func private @double_remapable
  // CHECK-SAME: (%[[V0:.*]]: tensor<2x16xi32> {cerium_gpu.remapable}, %[[V1:.*]]: tensor<2x16xi32> {cerium_gpu.remapable}) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func private @double_remapable(%v: !ct_2 {cerium_gpu.remapable}) -> !ct_2 {
    // CHECK: cerium_gpu.add %[[V0]], %[[V0]]
    // CHECK: cerium_gpu.add %[[V1]], %[[V1]]
    %d = ckks.add %v, %v : (!ct_2, !ct_2) -> !ct_2
    return %d : !ct_2
  }

  // CHECK-LABEL: func.func @caller_with_remapable
  // CHECK-SAME: (%[[A0:.*]]: tensor<2x16xi32>, %[[A1:.*]]: tensor<2x16xi32>, %[[B0:.*]]: tensor<2x16xi32> {cerium_gpu.remapable}, %[[B1:.*]]: tensor<2x16xi32> {cerium_gpu.remapable}) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  func.func @caller_with_remapable(%a: !ct_2, %b: !ct_2 {cerium_gpu.remapable}) -> !ct_2 {
    // CHECK: %[[CALL:.*]]:2 = call @double_remapable(%[[B0]], %[[B1]]) : (tensor<2x16xi32>, tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
    // CHECK: %[[Z0:.*]] = cerium_gpu.add %[[A0]], %[[CALL]]#0
    // CHECK: %[[Z1:.*]] = cerium_gpu.add %[[A1]], %[[CALL]]#1
    // CHECK: return %[[Z0]], %[[Z1]] : tensor<2x16xi32>, tensor<2x16xi32>
    %d = func.call @double_remapable(%b) : (!ct_2) -> !ct_2
    %z = ckks.add %a, %d : (!ct_2, !ct_2) -> !ct_2
    return %z : !ct_2
  }
}

// -----

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!Z206307329 = !mod_arith.int<206307329 : i32>
!Z207880193 = !mod_arith.int<207880193 : i32>
!rns_4 = !rns.rns<!Z204865537, !Z205651969, !Z206307329, !Z207880193>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_4 = #polynomial.ring<coefficientType = !rns_4, polynomialModulus = <1 + x**16>>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_83 = #lwe.inverse_canonical_encoding<scaling_factor = 83>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#key = #lwe.key<>
#mc_4 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32>, current = 3>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32>, current = 1>
#ct_space_4 = #lwe.ciphertext_space<ring = #ring_4, encryption_type = ckks>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
!ct_4 = !lwe.lwe_ciphertext<encoding = #enc_83, ciphertext_space = #ct_space_4, key = #key, modulus_chain = #mc_4>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>

module {
  // CHECK-LABEL: func.func @conjugate_and_double_rescale
  // CHECK-SAME: (%[[X0:.*]]: tensor<4x16xi32>, %[[X1:.*]]: tensor<4x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<4x16xi32>, tensor<4x16xi32>)
  func.func @conjugate_and_double_rescale(%x: !ct_4) -> (!ct_2, !ct_4) {
    // CHECK: %[[C0:.*]], %[[C1:.*]] = cerium_gpu.conjugate %[[X0]], %[[X1]] outs(%{{.*}}, %{{.*}}) : tensor<4x16xi32> -> tensor<4x16xi32>, tensor<4x16xi32>
    // CHECK: %[[R0:.*]] = cerium_gpu.double_rescale %[[C0]] outs(%{{.*}}) : tensor<4x16xi32> -> tensor<2x16xi32>
    // CHECK: %[[R1:.*]] = cerium_gpu.double_rescale %[[C1]] outs(%{{.*}}) : tensor<4x16xi32> -> tensor<2x16xi32>
    // CHECK: return %[[R0]], %[[R1]], %[[C0]], %[[C1]]
    %cj = ckks.conjugate %x : !ct_4
    %rs = ckks.rescale %cj <to_ring = #ring_2> : !ct_4 -> !ct_2
    return %rs, %cj : !ct_2, !ct_4
  }
}

// -----

!p0 = !mod_arith.int<204865537 : i32>
!p1 = !mod_arith.int<205651969 : i32>
!p2 = !mod_arith.int<206307329 : i32>
!p3 = !mod_arith.int<207880193 : i32>
!p4 = !mod_arith.int<209059841 : i32>
!p5 = !mod_arith.int<210370561 : i32>
!p6 = !mod_arith.int<211025921 : i32>
!p7 = !mod_arith.int<211812353 : i32>
!p8 = !mod_arith.int<214171649 : i32>
!p9 = !mod_arith.int<215482369 : i32>
!p10 = !mod_arith.int<215744513 : i32>
!p11 = !mod_arith.int<216137729 : i32>
!p12 = !mod_arith.int<216924161 : i32>
!p13 = !mod_arith.int<217317377 : i32>
!p14 = !mod_arith.int<218628097 : i32>
!p15 = !mod_arith.int<219676673 : i32>
!p16 = !mod_arith.int<220594177 : i32>
!p17 = !mod_arith.int<221249537 : i32>

!rns_boot_in = !rns.rns<!p0, !p1>
!rns_boot_out = !rns.rns<!p0, !p1, !p2, !p3, !p4, !p5, !p6, !p7, !p8, !p9, !p10, !p11, !p12, !p13, !p14, !p15, !p16, !p17>
#ring_boot_in = #polynomial.ring<coefficientType = !rns_boot_in, polynomialModulus = <1 + x**65536>>
#ring_boot_out = #polynomial.ring<coefficientType = !rns_boot_out, polynomialModulus = <1 + x**65536>>
#enc_boot_in = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_boot_out = #lwe.inverse_canonical_encoding<scaling_factor = 42>
#key_boot = #lwe.key<>
#mc_boot_in = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#mc_boot_out = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32, 209059841 : i32, 210370561 : i32, 211025921 : i32, 211812353 : i32, 214171649 : i32, 215482369 : i32, 215744513 : i32, 216137729 : i32, 216924161 : i32, 217317377 : i32, 218628097 : i32, 219676673 : i32, 220594177 : i32, 221249537 : i32>, current = 17>
!ct_boot_in = !lwe.lwe_ciphertext<encoding = #enc_boot_in, ciphertext_space = #lwe.ciphertext_space<ring = #ring_boot_in, encryption_type = ckks>, key = #key_boot, modulus_chain = #mc_boot_in>
!ct_boot_out = !lwe.lwe_ciphertext<encoding = #enc_boot_out, ciphertext_space = #lwe.ciphertext_space<ring = #ring_boot_out, encryption_type = ckks>, key = #key_boot, modulus_chain = #mc_boot_out>

// CHECK: module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 16, primes = [204865537, {{.*}} 268042241], aux_start = 51, digit_policy = "cerium_28b_1gpu">}
module {
  // CHECK-LABEL: func.func @bootstrap_32k
  func.func @bootstrap_32k(%x: !ct_boot_in) -> !ct_boot_out {
    // CHECK: cerium_gpu.bootstrap %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <bootstrap_params = <preset = "cerium_32k_33levels", in_limbs = 2, out_limbs = 18, eval_limbs = 51, num_c2s_stages = 4, num_s2c_stages = 3>> : tensor<2x65536xi32> -> tensor<18x65536xi32>, tensor<18x65536xi32>
    %z = ckks.bootstrap %x : !ct_boot_in -> !ct_boot_out
    return %z : !ct_boot_out
  }
}

// -----

!p0 = !mod_arith.int<204865537 : i32>
!p1 = !mod_arith.int<205651969 : i32>
!p2 = !mod_arith.int<206307329 : i32>
!p3 = !mod_arith.int<207880193 : i32>
!p4 = !mod_arith.int<209059841 : i32>
!p5 = !mod_arith.int<210370561 : i32>
!p6 = !mod_arith.int<211025921 : i32>
!p7 = !mod_arith.int<211812353 : i32>
!p8 = !mod_arith.int<214171649 : i32>
!p9 = !mod_arith.int<215482369 : i32>
!p10 = !mod_arith.int<215744513 : i32>
!p11 = !mod_arith.int<216137729 : i32>
!p12 = !mod_arith.int<216924161 : i32>
!p13 = !mod_arith.int<217317377 : i32>
!p14 = !mod_arith.int<218628097 : i32>
!p15 = !mod_arith.int<219676673 : i32>
!p16 = !mod_arith.int<220594177 : i32>
!p17 = !mod_arith.int<221249537 : i32>
!p18 = !mod_arith.int<222035969 : i32>
!p19 = !mod_arith.int<222167041 : i32>
!p20 = !mod_arith.int<222953473 : i32>

!rns_boot_in = !rns.rns<!p0, !p1>
!rns_boot_out = !rns.rns<!p0, !p1, !p2, !p3, !p4, !p5, !p6, !p7, !p8, !p9, !p10, !p11, !p12, !p13, !p14, !p15, !p16, !p17, !p18, !p19, !p20>
#ring_boot_in = #polynomial.ring<coefficientType = !rns_boot_in, polynomialModulus = <1 + x**65536>>
#ring_boot_out = #polynomial.ring<coefficientType = !rns_boot_out, polynomialModulus = <1 + x**65536>>
#enc_boot_in = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_boot_out = #lwe.inverse_canonical_encoding<scaling_factor = 42>
#key_boot = #lwe.key<>
#mc_boot_in = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#mc_boot_out = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32, 209059841 : i32, 210370561 : i32, 211025921 : i32, 211812353 : i32, 214171649 : i32, 215482369 : i32, 215744513 : i32, 216137729 : i32, 216924161 : i32, 217317377 : i32, 218628097 : i32, 219676673 : i32, 220594177 : i32, 221249537 : i32, 222035969 : i32, 222167041 : i32, 222953473 : i32>, current = 20>
!ct_boot_in = !lwe.lwe_ciphertext<encoding = #enc_boot_in, ciphertext_space = #lwe.ciphertext_space<ring = #ring_boot_in, encryption_type = ckks>, key = #key_boot, modulus_chain = #mc_boot_in>
!ct_boot_out = !lwe.lwe_ciphertext<encoding = #enc_boot_out, ciphertext_space = #lwe.ciphertext_space<ring = #ring_boot_out, encryption_type = ckks>, key = #key_boot, modulus_chain = #mc_boot_out>
!pt_boot_in = !lwe.lwe_plaintext<plaintext_space = #lwe.plaintext_space<ring = #ring_boot_in, encoding = #enc_boot_in>>
!pt_boot_in_s56 = !lwe.lwe_plaintext<plaintext_space = #lwe.plaintext_space<ring = #ring_boot_in, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 56>>>
!ct_boot_in_mul = !lwe.lwe_ciphertext<encoding = #lwe.inverse_canonical_encoding<scaling_factor = 56>, ciphertext_space = #lwe.ciphertext_space<ring = #ring_boot_in, encryption_type = ckks>, key = #key_boot, modulus_chain = #mc_boot_in>

// CHECK: module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 16, primes = [204865537, {{.*}} 268042241], aux_start = 52, digit_policy = "cerium_28b_1gpu">}
module {
  // CHECK-LABEL: func.func @bootstrap_resnet20_and_plain_id
  // CHECK-NOT: builtin.unrealized_conversion_cast
  func.func @bootstrap_resnet20_and_plain_id(%x: !ct_boot_in) -> (!ct_boot_out, !ct_boot_in_mul) {
    // CHECK: %[[PT:.*]] = cerium_gpu.load_plain <plain_id = 1000, plain_name = "cn_w"> : tensor<2x65536xi32>
    // CHECK: %[[MP0:.*]] = cerium_gpu.mul_plain %{{.*}}, %[[PT]]
    // CHECK: %[[MP1:.*]] = cerium_gpu.mul_plain %{{.*}}, %[[PT]]
    // CHECK: %[[SC_ADD:.*]] = cerium_gpu.load_plain <plain_id = 1002, plain_name = "sc_add"> : tensor<2xi32>
    // CHECK: %[[AS0:.*]] = cerium_gpu.add_scalar %[[MP0]], %[[SC_ADD]]
    // CHECK: %[[SC_SUB:.*]] = cerium_gpu.load_plain <plain_id = 1003, plain_name = "sc_sub"> : tensor<2xi32>
    // CHECK: %[[SS0:.*]] = cerium_gpu.sub_scalar %[[AS0]], %[[SC_SUB]]
    // CHECK: %[[SC_MUL:.*]] = cerium_gpu.load_plain <plain_id = 1001, plain_name = "sc_mul"> : tensor<2xi32>
    // CHECK: %[[MS0:.*]] = cerium_gpu.mul_scalar %{{.*}}, %[[SC_MUL]]
    // CHECK: cerium_gpu.bootstrap %{{.*}}, %{{.*}} outs(%{{.*}}, %{{.*}}) <bootstrap_params = <preset = "cerium_resnet20_bootstrap", in_limbs = 2, out_limbs = 21, eval_limbs = 52, num_c2s_stages = 3, num_s2c_stages = 3>> : tensor<2x65536xi32> -> tensor<21x65536xi32>, tensor<21x65536xi32>
    %pt = builtin.unrealized_conversion_cast to !pt_boot_in
    %pt56 = builtin.unrealized_conversion_cast to !pt_boot_in_s56
    %m = ckks.mul_plain %x, %pt {cerium_gpu.plain_id = 1000 : i32, cerium_gpu.plain_name = "cn_w"} : (!ct_boot_in, !pt_boot_in) -> !ct_boot_in_mul
    %s2 = ckks.add_plain %m, %pt56 {cerium_gpu.plain_id = 1002 : i32, cerium_gpu.plain_name = "sc_add", cerium_gpu.is_scalar} : (!ct_boot_in_mul, !pt_boot_in_s56) -> !ct_boot_in_mul
    %s3 = ckks.sub_plain %s2, %pt56 {cerium_gpu.plain_id = 1003 : i32, cerium_gpu.plain_name = "sc_sub", cerium_gpu.is_scalar} : (!ct_boot_in_mul, !pt_boot_in_s56) -> !ct_boot_in_mul
    %s1 = ckks.mul_plain %x, %pt {cerium_gpu.plain_id = 1001 : i32, cerium_gpu.plain_name = "sc_mul", cerium_gpu.is_scalar} : (!ct_boot_in, !pt_boot_in) -> !ct_boot_in_mul
    %added = ckks.add %s3, %s1 : (!ct_boot_in_mul, !ct_boot_in_mul) -> !ct_boot_in_mul
    %z = ckks.bootstrap %x : !ct_boot_in -> !ct_boot_out
    return %z, %added : !ct_boot_out, !ct_boot_in_mul
  }
}
