// RUN: heir-opt --ckks-to-cerium-gpu --cerium-gpu-bufferize --cerium-gpu-to-gpu %s | FileCheck %s

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_L1 = !rns.rns<!Z204865537, !Z205651969>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#enc = #lwe.inverse_canonical_encoding<scaling_factor = 1024>
#key = #lwe.key<>
#ct_space = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks>
!ct = !lwe.lwe_ciphertext<encoding = #enc, ciphertext_space = #ct_space, key = #key>

// CHECK: gpu.module @cerium_kernels
// CHECK: gpu.func @cerium_gpu_add_deg16
// CHECK-LABEL: func.func @pipeline_ckks_add
// CHECK-SAME: (%{{.*}}: memref<2x16xi32>, %{{.*}}: memref<2x16xi32>, %{{.*}}: memref<2x16xi32>, %{{.*}}: memref<2x16xi32>, %{{.*}}: memref<2x16xi32> {bufferize.result}, %{{.*}}: memref<2x16xi32> {bufferize.result})
// CHECK-COUNT-2: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_add_deg16
// CHECK-NEXT: return
module {
  func.func @pipeline_ckks_add(%x: !ct, %y: !ct) -> !ct {
    %z = ckks.add %x, %y : (!ct, !ct) -> !ct
    return %z : !ct
  }
}
