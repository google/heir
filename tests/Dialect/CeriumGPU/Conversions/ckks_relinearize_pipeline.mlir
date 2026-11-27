// RUN: heir-opt "--ckks-to-cerium-gpu=aux-primes=256770049,257949697" --cerium-gpu-expand-keyswitch --cerium-gpu-expand-modswitch --cerium-gpu-bufferize --cerium-gpu-to-gpu %s | FileCheck %s

!q0 = !mod_arith.int<204865537 : i32>
!q1 = !mod_arith.int<205651969 : i32>

!rns_2 = !rns.rns<!q0, !q1>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**65536>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
#ct_space_3 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks, size = 3>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!ct_d3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #ct_space_3, key = #key, modulus_chain = #mc_2>

// CHECK: gpu.module @cerium_kernels
// CHECK-DAG: gpu.func @cerium_gpu_mul_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_add_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_intt0_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_intt1_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_bco_k2_m2_s0_1_d2_3_behz_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_ntt0_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_ntt1_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_mul_deg65536_ev01
// CHECK-DAG: gpu.func @cerium_gpu_bco_k2_m2_s2_3_d0_1_behz_deg65536
// CHECK-DAG: gpu.func @cerium_gpu_sud1_div2_3_deg65536
// CHECK-LABEL: func.func @pipeline_ckks_mul_relinearize
// CHECK-SAME: (%[[ARENA:.*]]: memref<{{[0-9]+}}xi8>,
// CHECK-SAME: attributes {cerium_gpu.workspace_bytes = {{[0-9]+}} : i64}
// CHECK-NOT: gpu.alloc
// CHECK-NOT: gpu.dealloc
// CHECK: memref.view %[[ARENA]]
// CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k2_m2_s0_1_d2_3_behz_deg65536
// CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_deg65536_ev01
// CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k2_m2_s2_3_d0_1_behz_deg65536
// CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_sud1_div2_3_deg65536
// CHECK-LABEL: func.func @__cerium_workspace_bytes_pipeline_ckks_mul_relinearize() -> i64
// CHECK-LABEL: func.func @__cerium_register_evk
module {
  func.func @pipeline_ckks_mul_relinearize(%a: !ct_2, %b: !ct_2) -> !ct_mul {
    %c = ckks.mul %a, %b : (!ct_2, !ct_2) -> !ct_d3
    %r = ckks.relinearize %c <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!ct_d3) -> !ct_mul
    return %r : !ct_mul
  }
}
