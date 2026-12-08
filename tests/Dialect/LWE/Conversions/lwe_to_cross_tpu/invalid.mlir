// RUN: heir-opt --lwe-to-cross-tpu --split-input-file --verify-diagnostics %s

!Zbig = !mod_arith.int<4294967296 : i64>
!rns_big = !rns.rns<!Zbig>
#ring_big = #polynomial.ring<coefficientType = !rns_big, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#modulus_chain = #lwe.modulus_chain<elements = <4294967296 : i64>, current = 0>
#ct_space = #lwe.ciphertext_space<ring = #ring_big, encryption_type = lsb>
!ct_big = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space, key = #key, modulus_chain = #modulus_chain>

module {
  // expected-error @below {{lwe-to-cross-tpu requires RNS or mod_arith ciphertext moduli in (1, 2^32)}}
  func.func @modulus_too_large(%lhs: !ct_big, %rhs: !ct_big) -> !ct_big {
    %sum = lwe.radd %lhs, %rhs : (!ct_big, !ct_big) -> !ct_big
    return %sum : !ct_big
  }
}

// -----

!Z65537 = !mod_arith.int<65537 : i64>
!Z114689 = !mod_arith.int<114689 : i64>
!rns_a = !rns.rns<!Z65537>
!rns_b = !rns.rns<!Z114689>
#ring_a = #polynomial.ring<coefficientType = !rns_a, polynomialModulus = <1 + x**16>>
#ring_b = #polynomial.ring<coefficientType = !rns_b, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#mc_a = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#mc_b = #lwe.modulus_chain<elements = <114689 : i64>, current = 0>
#cs_a = #lwe.ciphertext_space<ring = #ring_a, encryption_type = lsb>
#cs_b = #lwe.ciphertext_space<ring = #ring_b, encryption_type = lsb>
!ct_a = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #cs_a, key = #key, modulus_chain = #mc_a>
!ct_b = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #cs_b, key = #key, modulus_chain = #mc_b>

module {
  func.func @tower_a(%lhs: !ct_a, %rhs: !ct_a) -> !ct_a {
    %sum = lwe.radd %lhs, %rhs : (!ct_a, !ct_a) -> !ct_a
    return %sum : !ct_a
  }

  // expected-error @below {{incompatible RNS prime towers in module}}
  func.func @tower_b(%lhs: !ct_b, %rhs: !ct_b) -> !ct_b {
    %sum = lwe.radd %lhs, %rhs : (!ct_b, !ct_b) -> !ct_b
    return %sum : !ct_b
  }
}

// -----

!Z65537_nomod = !mod_arith.int<65537 : i64>
#ring_nomod = #polynomial.ring<coefficientType = !Z65537_nomod>
#encoding_nomod = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_nomod = #lwe.key<>
#cs_nomod = #lwe.ciphertext_space<ring = #ring_nomod, encryption_type = lsb>
!ct_nomod = !lwe.lwe_ciphertext<encoding = #encoding_nomod, ciphertext_space = #cs_nomod, key = #key_nomod>

module {
  // expected-error @below {{lwe-to-cross-tpu requires a positive ciphertext size and polynomial modulus degree}}
  func.func @missing_poly_mod(%lhs: !ct_nomod, %rhs: !ct_nomod) -> !ct_nomod {
    %sum = lwe.radd %lhs, %rhs : (!ct_nomod, !ct_nomod) -> !ct_nomod
    return %sum : !ct_nomod
  }
}
