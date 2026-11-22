// RUN: heir-opt --lwe-to-cross-tpu %s | FileCheck %s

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

// CHECK: module attributes {cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689]>}
module {
  // CHECK: func.func @test_radd(%[[LHS:.*]]: tensor<1x2x16x2xui32>, %[[RHS:.*]]: tensor<1x2x16x2xui32>) -> tensor<1x2x16x2xui32>
  func.func @test_radd(%lhs: !ct_L1, %rhs: !ct_L1) -> !ct_L1 {
    // CHECK: %[[RES:.*]] = cross_tpu.add %[[LHS]], %[[RHS]] : tensor<1x2x16x2xui32>
    // CHECK: return %[[RES]] : tensor<1x2x16x2xui32>
    %sum = lwe.radd %lhs, %rhs : (!ct_L1, !ct_L1) -> !ct_L1
    return %sum : !ct_L1
  }

  // CHECK: func.func @test_rsub(%[[LHS:.*]]: tensor<1x2x16x1xui32>, %[[RHS:.*]]: tensor<1x2x16x1xui32>) -> tensor<1x2x16x1xui32>
  func.func @test_rsub(%lhs: !ct_L0, %rhs: !ct_L0) -> !ct_L0 {
    // CHECK: %[[RES:.*]] = cross_tpu.sub %[[LHS]], %[[RHS]] : tensor<1x2x16x1xui32>
    // CHECK: return %[[RES]] : tensor<1x2x16x1xui32>
    %diff = lwe.rsub %lhs, %rhs : (!ct_L0, !ct_L0) -> !ct_L0
    return %diff : !ct_L0
  }
}
