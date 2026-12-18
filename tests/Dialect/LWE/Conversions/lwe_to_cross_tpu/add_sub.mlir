// RUN: heir-opt --lwe-to-cross-tpu --split-input-file %s | FileCheck %s

!Z65537 = !mod_arith.int<65537 : i64>
!Z114689 = !mod_arith.int<114689 : i64>
!rns_L0 = !rns.rns<!Z65537>
!rns_L1 = !rns.rns<!Z65537, !Z114689>
#ring_L0 = #polynomial.ring<coefficientType = !rns_L0, polynomialModulus = <1 + x**16>>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#modulus_chain_L1_C0 = #lwe.modulus_chain<elements = <65537 : i64, 114689 : i64>, current = 0>
#modulus_chain_L1_C1 = #lwe.modulus_chain<elements = <65537 : i64, 114689 : i64>, current = 1>
#ct_space_L0 = #lwe.ciphertext_space<ring = #ring_L0, encryption_type = lsb>
#ct_space_L1 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = lsb>
!ct_L0 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_L0, key = #key, modulus_chain = #modulus_chain_L1_C0>
!ct_L1 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_L1, key = #key, modulus_chain = #modulus_chain_L1_C1>

// CHECK: module attributes {cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689], ptower = [163841]>}
module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537, 114689], P = [163841], plaintextModulus = 65537>
} {
  // CHECK: func.func @test_radd(%[[LHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding>
  func.func @test_radd(%lhs: !ct_L1, %rhs: !ct_L1) -> !ct_L1 {
    // CHECK: %[[RES:.*]] = cross_tpu.add %[[LHS]], %[[RHS]] : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    %sum = lwe.radd %lhs, %rhs : (!ct_L1, !ct_L1) -> !ct_L1
    return %sum : !ct_L1
  }

  // CHECK: func.func @test_rsub(%[[LHS:.*]]: tensor<1x2x16x1xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x2x16x1xui32, #cross_tpu.encoding>) -> tensor<1x2x16x1xui32, #cross_tpu.encoding>
  func.func @test_rsub(%lhs: !ct_L0, %rhs: !ct_L0) -> !ct_L0 {
    // CHECK: %[[RES:.*]] = cross_tpu.sub %[[LHS]], %[[RHS]] : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    %diff = lwe.rsub %lhs, %rhs : (!ct_L0, !ct_L0) -> !ct_L0
    return %diff : !ct_L0
  }

  // CHECK: func.func @test_radd_batched(%[[LHS:.*]]: tensor<4x2x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<4x2x16x2xui32, #cross_tpu.encoding>) -> tensor<4x2x16x2xui32, #cross_tpu.encoding>
  func.func @test_radd_batched(%lhs: tensor<4x!ct_L1>, %rhs: tensor<4x!ct_L1>) -> tensor<4x!ct_L1> {
    // CHECK: %[[RES:.*]] = cross_tpu.add %[[LHS]], %[[RHS]] : tensor<4x2x16x2xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<4x2x16x2xui32, #cross_tpu.encoding>
    %sum = lwe.radd %lhs, %rhs : (tensor<4x!ct_L1>, tensor<4x!ct_L1>) -> tensor<4x!ct_L1>
    return %sum : tensor<4x!ct_L1>
  }
}

// -----

!Z65537_ckks = !mod_arith.int<65537 : i64>
!rns_ckks = !rns.rns<!Z65537_ckks>
#ring_ckks = #polynomial.ring<coefficientType = !rns_ckks, polynomialModulus = <1 + x**16>>
#encoding_ckks = #lwe.inverse_canonical_encoding<scaling_factor = 16>
#key_ckks = #lwe.key<>
#ct_space_ckks = #lwe.ciphertext_space<ring = #ring_ckks, encryption_type = ckks>
!ct_ckks = !lwe.lwe_ciphertext<encoding = #encoding_ckks, ciphertext_space = #ct_space_ckks, key = #key_ckks>

// CHECK: module attributes {cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689], ptower = [163841, 180225]>}
module attributes {
  ckks.schemeParam = #ckks.scheme_param<logN = 4, Q = [65537, 114689], P = [163841, 180225], logDefaultScale = 16>
} {
  // CHECK: func.func @test_ckks_radd(%[[LHS:.*]]: tensor<1x2x16x1xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x2x16x1xui32, #cross_tpu.encoding>) -> tensor<1x2x16x1xui32, #cross_tpu.encoding>
  func.func @test_ckks_radd(%lhs: !ct_ckks, %rhs: !ct_ckks) -> !ct_ckks {
    // CHECK: %[[RES:.*]] = cross_tpu.add %[[LHS]], %[[RHS]] : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    %sum = lwe.radd %lhs, %rhs : (!ct_ckks, !ct_ckks) -> !ct_ckks
    return %sum : !ct_ckks
  }
}
