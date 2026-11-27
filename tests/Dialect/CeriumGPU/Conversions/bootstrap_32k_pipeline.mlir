// RUN: heir-opt --ckks-to-cerium-gpu --cerium-gpu-expand-bootstrap --cerium-gpu-expand-keyswitch --cerium-gpu-expand-modswitch --cerium-gpu-horizontal-fuse=cross-block=false --cerium-gpu-vertical-fuse --cerium-gpu-lazy-barrett --cerium-gpu-horizontal-fuse --cerium-gpu-bufferize --cerium-gpu-to-gpu %s | FileCheck %s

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

!rns_in = !rns.rns<!p0, !p1>
!rns_out = !rns.rns<!p0, !p1, !p2, !p3, !p4, !p5, !p6, !p7, !p8, !p9, !p10, !p11, !p12, !p13, !p14, !p15, !p16, !p17>
#ring_in = #polynomial.ring<coefficientType = !rns_in, polynomialModulus = <1 + x**65536>>
#ring_out = #polynomial.ring<coefficientType = !rns_out, polynomialModulus = <1 + x**65536>>
#enc_in = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_out = #lwe.inverse_canonical_encoding<scaling_factor = 42>
#key = #lwe.key<>
#mc_in = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#mc_out = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32, 209059841 : i32, 210370561 : i32, 211025921 : i32, 211812353 : i32, 214171649 : i32, 215482369 : i32, 215744513 : i32, 216137729 : i32, 216924161 : i32, 217317377 : i32, 218628097 : i32, 219676673 : i32, 220594177 : i32, 221249537 : i32>, current = 17>
!ct_in = !lwe.lwe_ciphertext<encoding = #enc_in, ciphertext_space = #lwe.ciphertext_space<ring = #ring_in, encryption_type = ckks>, key = #key, modulus_chain = #mc_in>
!ct_out = !lwe.lwe_ciphertext<encoding = #enc_out, ciphertext_space = #lwe.ciphertext_space<ring = #ring_out, encryption_type = ckks>, key = #key, modulus_chain = #mc_out>

module {
  // Verify the entire 64-prime ckks.bootstrap pipeline compiles cleanly on CPU
  // down to GPU kernels, static arena allocation, and host registration hooks.
  // CHECK: gpu.module @cerium_kernels
  // CHECK-LABEL: func.func @bootstrap_32k
  // CHECK-SAME: (%[[ARENA:.*]]: memref<{{[0-9]+}}xi8>,
  // CHECK-SAME: attributes {cerium_gpu.workspace_bytes = {{[0-9]+}} : i64}
  // CHECK-NOT: cerium_gpu.
  // CHECK-NOT: ckks.
  // CHECK-NOT: memref.copy
  // CHECK-NOT: cerium_gpu_copy
  // CHECK-NOT: cerium_gpu_evk_mul
  // CHECK-NOT: cerium_gpu_evk_mad
  // CHECK-NOT: gpu.alloc
  // CHECK-NOT: gpu.dealloc
  // CHECK: memref.view %[[ARENA]]
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::
  // CHECK: func.func @__cerium_workspace_bytes_bootstrap_32k() -> i64
  // CHECK: func.func @__cerium_set_ntt_tables
  // CHECK: func.func @__cerium_register_evk_with_level
  // CHECK: func.func @__cerium_register_rot_map
  // CHECK: func.func @__cerium_register_plain
  // CHECK: func.func @__cerium_set_stream
  func.func @bootstrap_32k(%x: !ct_in) -> !ct_out {
    %z = ckks.bootstrap %x : !ct_in -> !ct_out
    return %z : !ct_out
  }
}
