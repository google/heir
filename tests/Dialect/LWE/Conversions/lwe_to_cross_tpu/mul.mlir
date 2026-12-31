// RUN: heir-opt --lwe-to-cross-tpu %s | FileCheck %s

!Z65537 = !mod_arith.int<65537 : i64>
!Z114689 = !mod_arith.int<114689 : i64>
!rns_L1 = !rns.rns<!Z65537, !Z114689>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#modulus_chain_L1_C1 = #lwe.modulus_chain<elements = <65537 : i64, 114689 : i64>, current = 1>
#ct_space_1 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = lsb, size = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = lsb, size = 2>
#ct_space_3 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = lsb, size = 3>
#ct_space_4 = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = lsb, size = 4>
!ct_1 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_1, key = #key, modulus_chain = #modulus_chain_L1_C1>
!ct_2 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #modulus_chain_L1_C1>
!ct_3 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_3, key = #key, modulus_chain = #modulus_chain_L1_C1>
!ct_4 = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space_4, key = #key, modulus_chain = #modulus_chain_L1_C1>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537, 114689], P = [163841], plaintextModulus = 65537>
} {
  // CHECK: func.func @test_rmul(%[[LHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x3x16x2xui32, #cross_tpu.encoding>
  func.func @test_rmul(%lhs: !ct_2, %rhs: !ct_2) -> !ct_3 {
    // CHECK: %[[A0:.*]] = tensor.extract_slice %[[LHS]][0, 0, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1] : tensor<1x2x16x2xui32, #cross_tpu.encoding> to tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[A1:.*]] = tensor.extract_slice %[[LHS]][0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1] : tensor<1x2x16x2xui32, #cross_tpu.encoding> to tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[B0:.*]] = tensor.extract_slice %[[RHS]][0, 0, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1] : tensor<1x2x16x2xui32, #cross_tpu.encoding> to tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[B1:.*]] = tensor.extract_slice %[[RHS]][0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1] : tensor<1x2x16x2xui32, #cross_tpu.encoding> to tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[C0:.*]] = cross_tpu.mul %[[A0]], %[[B0]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[A0B1:.*]] = cross_tpu.mul %[[A0]], %[[B1]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[A1B0:.*]] = cross_tpu.mul %[[A1]], %[[B0]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[C1:.*]] = cross_tpu.add %[[A0B1]], %[[A1B0]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[C2:.*]] = cross_tpu.mul %[[A1]], %[[B1]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK: %[[RES:.*]] = tensor.concat dim(1) %[[C0]], %[[C1]], %[[C2]] : (tensor<1x1x16x2xui32, #cross_tpu.encoding>, tensor<1x1x16x2xui32, #cross_tpu.encoding>, tensor<1x1x16x2xui32, #cross_tpu.encoding>) -> tensor<1x3x16x2xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x3x16x2xui32, #cross_tpu.encoding>
    %prod = lwe.rmul %lhs, %rhs : (!ct_2, !ct_2) -> !ct_3
    return %prod : !ct_3
  }

  // CHECK: func.func @test_rmul_batched(%[[LHS:.*]]: tensor<4x2x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<4x2x16x2xui32, #cross_tpu.encoding>) -> tensor<4x3x16x2xui32, #cross_tpu.encoding>
  func.func @test_rmul_batched(%lhs: tensor<4x!ct_2>, %rhs: tensor<4x!ct_2>) -> tensor<4x!ct_3> {
    // CHECK: tensor.extract_slice %[[LHS]][0, 0, 0, 0] [4, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: tensor.concat dim(1) {{.*}} -> tensor<4x3x16x2xui32, #cross_tpu.encoding>
    // CHECK: return {{.*}} : tensor<4x3x16x2xui32, #cross_tpu.encoding>
    %prod = lwe.rmul %lhs, %rhs : (tensor<4x!ct_2>, tensor<4x!ct_2>) -> tensor<4x!ct_3>
    return %prod : tensor<4x!ct_3>
  }

  // CHECK: func.func @test_rmul_asymmetric(%[[LHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x3x16x2xui32, #cross_tpu.encoding>) -> tensor<1x4x16x2xui32, #cross_tpu.encoding>
  func.func @test_rmul_asymmetric(%lhs: !ct_2, %rhs: !ct_3) -> !ct_4 {
    // CHECK: %[[A0:.*]] = tensor.extract_slice %[[LHS]][0, 0, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[A1:.*]] = tensor.extract_slice %[[LHS]][0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[B0:.*]] = tensor.extract_slice %[[RHS]][0, 0, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[B1:.*]] = tensor.extract_slice %[[RHS]][0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[B2:.*]] = tensor.extract_slice %[[RHS]][0, 2, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[C0:.*]] = cross_tpu.mul %[[A0]], %[[B0]]
    // CHECK: %[[A0B1:.*]] = cross_tpu.mul %[[A0]], %[[B1]]
    // CHECK: %[[A0B2:.*]] = cross_tpu.mul %[[A0]], %[[B2]]
    // CHECK: %[[A1B0:.*]] = cross_tpu.mul %[[A1]], %[[B0]]
    // CHECK: %[[C1:.*]] = cross_tpu.add %[[A0B1]], %[[A1B0]]
    // CHECK: %[[A1B1:.*]] = cross_tpu.mul %[[A1]], %[[B1]]
    // CHECK: %[[C2:.*]] = cross_tpu.add %[[A0B2]], %[[A1B1]]
    // CHECK: %[[C3:.*]] = cross_tpu.mul %[[A1]], %[[B2]]
    // CHECK: %[[RES:.*]] = tensor.concat dim(1) %[[C0]], %[[C1]], %[[C2]], %[[C3]] : {{.*}} -> tensor<1x4x16x2xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x4x16x2xui32, #cross_tpu.encoding>
    %prod = lwe.rmul %lhs, %rhs : (!ct_2, !ct_3) -> !ct_4
    return %prod : !ct_4
  }

  // CHECK: func.func @test_rmul_size_1(%[[LHS:.*]]: tensor<1x1x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x1x16x2xui32, #cross_tpu.encoding>) -> tensor<1x1x16x2xui32, #cross_tpu.encoding>
  func.func @test_rmul_size_1(%lhs: !ct_1, %rhs: !ct_1) -> !ct_1 {
    // CHECK-NOT: tensor.extract_slice
    // CHECK: %[[RES:.*]] = cross_tpu.mul %[[LHS]], %[[RHS]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    // CHECK-NOT: tensor.concat
    // CHECK: return %[[RES]] : tensor<1x1x16x2xui32, #cross_tpu.encoding>
    %prod = lwe.rmul %lhs, %rhs : (!ct_1, !ct_1) -> !ct_1
    return %prod : !ct_1
  }

  // CHECK: func.func @test_rmul_size_1_by_2(%[[LHS:.*]]: tensor<1x1x16x2xui32, #cross_tpu.encoding>, %[[RHS:.*]]: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding>
  func.func @test_rmul_size_1_by_2(%lhs: !ct_1, %rhs: !ct_2) -> !ct_2 {
    // CHECK-NOT: tensor.extract_slice %[[LHS]]
    // CHECK: %[[B0:.*]] = tensor.extract_slice %[[RHS]][0, 0, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[B1:.*]] = tensor.extract_slice %[[RHS]][0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
    // CHECK: %[[C0:.*]] = cross_tpu.mul %[[LHS]], %[[B0]]
    // CHECK: %[[C1:.*]] = cross_tpu.mul %[[LHS]], %[[B1]]
    // CHECK: %[[RES:.*]] = tensor.concat dim(1) %[[C0]], %[[C1]] : {{.*}} -> tensor<1x2x16x2xui32, #cross_tpu.encoding>
    // CHECK: return %[[RES]] : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    %prod = lwe.rmul %lhs, %rhs : (!ct_1, !ct_2) -> !ct_2
    return %prod : !ct_2
  }
}
