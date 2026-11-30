// RUN: heir-opt "--scheme-to-cerium-gpu=aux-primes=256770049,257949697,258605057,260571137 emit-ptx-cache-hints=true" %s | FileCheck %s
// RUN: heir-opt "--scheme-to-cerium-gpu=aux-primes=256770049,257949697,258605057,260571137 cerium-compat-abi=true emit-ptx-cache-hints=false" %s | FileCheck %s --check-prefix=NO_HINTS
// RUN: heir-opt "--scheme-to-cerium-gpu=aux-primes=256770049,257949697,258605057,260571137 cerium-compat-abi=true" %s | FileCheck %s --check-prefix=DEFAULT_HINTS

!p0 = !mod_arith.int<204865537 : i32>
!p1 = !mod_arith.int<205651969 : i32>
!p2 = !mod_arith.int<206307329 : i32>
!p3 = !mod_arith.int<207880193 : i32>

!rns_4 = !rns.rns<!p0, !p1, !p2, !p3>
#ring_4 = #polynomial.ring<coefficientType = !rns_4, polynomialModulus = <1 + x**65536>>
!rns_3 = !rns.rns<!p0, !p1, !p2>
#ring_3 = #polynomial.ring<coefficientType = !rns_3, polynomialModulus = <1 + x**65536>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#enc_56 = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc_4 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32, 207880193 : i32>, current = 3>
#mc_3 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32, 206307329 : i32>, current = 2>
!ct_4 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #lwe.ciphertext_space<ring = #ring_4, encryption_type = ckks>, key = #key, modulus_chain = #mc_4>
!ct_4_d3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #lwe.ciphertext_space<ring = #ring_4, encryption_type = ckks, size = 3>, key = #key, modulus_chain = #mc_4>
!ct_3_d3 = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #lwe.ciphertext_space<ring = #ring_3, encryption_type = ckks, size = 3>, key = #key, modulus_chain = #mc_3>
!ct_3_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #lwe.ciphertext_space<ring = #ring_3, encryption_type = ckks>, key = #key, modulus_chain = #mc_3>
!ct_4_mul = !lwe.lwe_ciphertext<encoding = #enc_56, ciphertext_space = #lwe.ciphertext_space<ring = #ring_4, encryption_type = ckks>, key = #key, modulus_chain = #mc_4>
!ct_3 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #lwe.ciphertext_space<ring = #ring_3, encryption_type = ckks>, key = #key, modulus_chain = #mc_3>
!pt_4 = !lwe.lwe_plaintext<plaintext_space = #lwe.plaintext_space<ring = #ring_4, encoding = #enc_28>>
!pt_3 = !lwe.lwe_plaintext<plaintext_space = #lwe.plaintext_space<ring = #ring_3, encoding = #enc_28>>

module {
  // Verify the single-flag `--scheme-to-cerium-gpu` pipeline lowers CKKS
  // rotations (fused via --cerium-gpu-fuse-high-level), mul+relinearize+rescale,
  // and host-loaded plaintexts/scalars all the way to GPU kernels, static
  // arena allocations, and Cerium host hooks.
  // CHECK: gpu.module @cerium_kernels
  // CHECK-LABEL: func.func @rot_and_mul_relin_rescale
  // CHECK-SAME: (%[[ARENA:.*]]: memref<{{[0-9]+}}xi8>,
  // CHECK-SAME: attributes {cerium_gpu.workspace_bytes = {{[0-9]+}} : i64}
  // CHECK-NOT: ckks.
  // CHECK-NOT: cerium_gpu.
  // CHECK-NOT: gpu.alloc
  // CHECK-NOT: gpu.dealloc
  // CHECK: memref.view %[[ARENA]]
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::
  // CHECK: func.func @__cerium_workspace_bytes_rot_and_mul_relin_rescale() -> i64
  // CHECK: func.func @__cerium_set_ntt_tables
  // CHECK: func.func @__cerium_register_evk_with_level
  // CHECK-NOT: func.func @__cerium_register_evk(
  // CHECK: func.func @__cerium_set_stream
  // NO_HINTS: gpu.module @cerium_kernels
  // NO_HINTS-NOT: L2::256B
  // NO_HINTS-NOT: evict_last
  // NO_HINTS-NOT: .nc.
  // NO_HINTS-LABEL: func.func @rot_and_mul_relin_rescale
  // DEFAULT_HINTS: llvm.inline_asm has_side_effects "ld.cs.global.nc.L2::256B.u32
  func.func @rot_and_mul_relin_rescale(%x: !ct_4) -> !ct_3_mul {
    %pt = builtin.unrealized_conversion_cast to !pt_4
    %sc = builtin.unrealized_conversion_cast to !pt_3
    %r1 = ckks.rotate %x <static_shift = 1 : i32> : !ct_4
    %r2 = ckks.rotate %x <static_shift = 2 : i32> : !ct_4
    %r1_p = ckks.add_plain %r1, %pt {cerium_gpu.plain_id = 1000 : i32, cerium_gpu.plain_name = "bias"} : (!ct_4, !pt_4) -> !ct_4
    %prod = ckks.mul %r1_p, %r2 : (!ct_4, !ct_4) -> !ct_4_d3
    %relin = ckks.relinearize %prod <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!ct_4_d3) -> !ct_4_mul
    %rs = ckks.rescale %relin <to_ring = #ring_3> : !ct_4_mul -> !ct_3
    %sub = ckks.sub_plain %rs, %sc {cerium_gpu.plain_id = 1001 : i32, cerium_gpu.plain_name = "one", cerium_gpu.is_scalar} : (!ct_3, !pt_3) -> !ct_3
    %p2 = ckks.mul %sub, %sub : (!ct_3, !ct_3) -> !ct_3_d3
    %out = ckks.relinearize %p2 <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!ct_3_d3) -> !ct_3_mul
    return %out : !ct_3_mul
  }
}
