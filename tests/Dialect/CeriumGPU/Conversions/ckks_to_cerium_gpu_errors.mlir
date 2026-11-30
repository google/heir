// RUN: heir-opt --ckks-to-cerium-gpu --verify-diagnostics --split-input-file %s

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_2 = !rns.rns<!Z204865537, !Z205651969>
#ring_2 = #polynomial.ring<coefficientType = !rns_2, polynomialModulus = <1 + x**16>>
#enc_28 = #lwe.inverse_canonical_encoding<scaling_factor = 28>
#key = #lwe.key<>
#mc_2 = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space_2 = #lwe.ciphertext_space<ring = #ring_2, encryption_type = ckks>
#pt_space_2 = #lwe.plaintext_space<ring = #ring_2, encoding = #enc_28>
!ct_2 = !lwe.lwe_ciphertext<encoding = #enc_28, ciphertext_space = #ct_space_2, key = #key, modulus_chain = #mc_2>
!pt_2 = !lwe.lwe_plaintext<plaintext_space = #pt_space_2>

module {
  func.func @reject_period_on_add_plain(%x: !ct_2) -> !ct_2 {
    %p = builtin.unrealized_conversion_cast to !pt_2
    // expected-error @below {{failed to legalize operation 'ckks.add_plain'}}
    %z = ckks.add_plain %x, %p {cerium_gpu.plain_id = 42 : i32, cerium_gpu.period = 2 : i32} : (!ct_2, !pt_2) -> !ct_2
    return %z : !ct_2
  }
}
