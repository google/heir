// RUN: heir-opt --ckks-to-cerium-gpu --cerium-gpu-expand-modswitch --cerium-gpu-bufferize --cerium-gpu-to-gpu %s | FileCheck %s

!q0 = !mod_arith.int<204865537 : i32>
!q1 = !mod_arith.int<205651969 : i32>
!q2 = !mod_arith.int<206307329 : i32>

!rns_3 = !rns.rns<!q0, !q1, !q2>
!rns_2 = !rns.rns<!q0, !q1>
#ring_3 = #polynomial.ring<coefficientType = !rns_3, polynomialModulus = <1 + x**65536>>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**65536>>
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

// CHECK: gpu.module @cerium_kernels
// CHECK: gpu.func @cerium_gpu_intt0_deg65536
// CHECK: gpu.func @cerium_gpu_intt1_deg65536
// CHECK: gpu.func @cerium_gpu_sud0_deg65536
// CHECK: gpu.func @cerium_gpu_sud1_drop2_deg65536
// CHECK: gpu.func @cerium_gpu_copy_deg65536
// CHECK-LABEL: func.func @pipeline_ckks_rescale
// CHECK-COUNT-2: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_intt0_deg65536
// CHECK-LABEL: func.func @pipeline_ckks_level_reduce
// CHECK-COUNT-2: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_deg65536
module {
  func.func @pipeline_ckks_rescale(%x: !ct_3) -> !ct_2 {
    %z = ckks.rescale %x <to_ring = #ring_2> : !ct_3 -> !ct_2
    return %z : !ct_2
  }

  func.func @pipeline_ckks_level_reduce(%x: !ct_3) -> !ct_2_s56 {
    %z = ckks.level_reduce %x <levelToDrop = 1> : !ct_3 -> !ct_2_s56
    return %z : !ct_2_s56
  }
}
