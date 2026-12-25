// RUN: heir-opt --lwe-to-cross-tpu --split-input-file --verify-diagnostics %s

!Z65537 = !mod_arith.int<65537 : i64>
!rns = !rns.rns<!Z65537>
#ring = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#mc = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs = #lwe.ciphertext_space<ring = #ring, encryption_type = lsb>
!ct = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #cs, key = #key, modulus_chain = #mc>

// expected-error @below {{lwe-to-cross-tpu requires ckks.schemeParam or bgv.schemeParam attribute on module}}
module {
  func.func @missing_scheme_param(%lhs: !ct, %rhs: !ct) -> !ct {
    %sum = lwe.radd %lhs, %rhs : (!ct, !ct) -> !ct
    return %sum : !ct
  }
}

// -----

!Zbig = !mod_arith.int<4294967296 : i64>
!rns_big = !rns.rns<!Zbig>
#ring_big = #polynomial.ring<coefficientType = !rns_big, polynomialModulus = <1 + x**16>>
#encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#modulus_chain = #lwe.modulus_chain<elements = <4294967296 : i64>, current = 0>
#ct_space = #lwe.ciphertext_space<ring = #ring_big, encryption_type = lsb>
!ct_big = !lwe.lwe_ciphertext<encoding = #encoding, ciphertext_space = #ct_space, key = #key, modulus_chain = #modulus_chain>

// expected-error @below {{lwe-to-cross-tpu requires non-empty schemeParam Q moduli in (1, 2^32)}}
module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [4294967296], P = [163841], plaintextModulus = 65537>
} {
  func.func @modulus_too_large(%lhs: !ct_big, %rhs: !ct_big) -> !ct_big {
    %sum = lwe.radd %lhs, %rhs : (!ct_big, !ct_big) -> !ct_big
    return %sum : !ct_big
  }
}

// -----

!Z65537_p = !mod_arith.int<65537 : i64>
!rns_p = !rns.rns<!Z65537_p>
#ring_p = #polynomial.ring<coefficientType = !rns_p, polynomialModulus = <1 + x**16>>
#encoding_p = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_p = #lwe.key<>
#mc_p = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_p = #lwe.ciphertext_space<ring = #ring_p, encryption_type = lsb>
!ct_p = !lwe.lwe_ciphertext<encoding = #encoding_p, ciphertext_space = #cs_p, key = #key_p, modulus_chain = #mc_p>

// expected-error @below {{lwe-to-cross-tpu requires non-empty schemeParam P moduli in (1, 2^32)}}
module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [4294967296], plaintextModulus = 65537>
} {
  func.func @ptower_too_large(%lhs: !ct_p, %rhs: !ct_p) -> !ct_p {
    %sum = lwe.radd %lhs, %rhs : (!ct_p, !ct_p) -> !ct_p
    return %sum : !ct_p
  }
}

// -----

!Z65537_ep = !mod_arith.int<65537 : i64>
!rns_ep = !rns.rns<!Z65537_ep>
#ring_ep = #polynomial.ring<coefficientType = !rns_ep, polynomialModulus = <1 + x**16>>
#encoding_ep = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_ep = #lwe.key<>
#mc_ep = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_ep = #lwe.ciphertext_space<ring = #ring_ep, encryption_type = lsb>
!ct_ep = !lwe.lwe_ciphertext<encoding = #encoding_ep, ciphertext_space = #cs_ep, key = #key_ep, modulus_chain = #mc_ep>

// expected-error @below {{lwe-to-cross-tpu requires non-empty schemeParam P moduli in (1, 2^32)}}
module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [], plaintextModulus = 65537>
} {
  func.func @ptower_empty(%lhs: !ct_ep, %rhs: !ct_ep) -> !ct_ep {
    %sum = lwe.radd %lhs, %rhs : (!ct_ep, !ct_ep) -> !ct_ep
    return %sum : !ct_ep
  }
}

// -----

!Z65537_q = !mod_arith.int<65537 : i64>
!rns_q = !rns.rns<!Z65537_q>
#ring_q = #polynomial.ring<coefficientType = !rns_q, polynomialModulus = <1 + x**16>>
#encoding_q = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_q = #lwe.key<>
#mc_q = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_q = #lwe.ciphertext_space<ring = #ring_q, encryption_type = lsb>
!ct_q = !lwe.lwe_ciphertext<encoding = #encoding_q, ciphertext_space = #cs_q, key = #key_q, modulus_chain = #mc_q>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [114689], P = [163841], plaintextModulus = 65537>
} {
  // expected-error @below {{failed to legalize operation 'func.func'}}
  func.func @qtower_mismatch(%lhs: !ct_q, %rhs: !ct_q) -> !ct_q {
    %sum = lwe.radd %lhs, %rhs : (!ct_q, !ct_q) -> !ct_q
    return %sum : !ct_q
  }
}

// -----

!Z65537_nomod = !mod_arith.int<65537 : i64>
#ring_nomod = #polynomial.ring<coefficientType = !Z65537_nomod>
#encoding_nomod = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_nomod = #lwe.key<>
#cs_nomod = #lwe.ciphertext_space<ring = #ring_nomod, encryption_type = lsb>
!ct_nomod = !lwe.lwe_ciphertext<encoding = #encoding_nomod, ciphertext_space = #cs_nomod, key = #key_nomod>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  // expected-error @below {{failed to legalize operation 'func.func'}}
  func.func @missing_poly_mod(%lhs: !ct_nomod, %rhs: !ct_nomod) -> !ct_nomod {
    %sum = lwe.radd %lhs, %rhs : (!ct_nomod, !ct_nomod) -> !ct_nomod
    return %sum : !ct_nomod
  }
}

// -----

!Z65537_t = !mod_arith.int<65537 : i64>
!rns_t = !rns.rns<!Z65537_t>
#ring_t = #polynomial.ring<coefficientType = !rns_t, polynomialModulus = <1 + x**16>>
#encoding_t = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_t = #lwe.key<>
#mc_t = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_t = #lwe.ciphertext_space<ring = #ring_t, encryption_type = lsb>
!ct_t = !lwe.lwe_ciphertext<encoding = #encoding_t, ciphertext_space = #cs_t, key = #key_t, modulus_chain = #mc_t>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  // expected-error @below {{failed to legalize operation 'func.func'}}
  func.func @ciphertext_tensor_2d(%lhs: tensor<2x4x!ct_t>, %rhs: tensor<2x4x!ct_t>) -> tensor<2x4x!ct_t> {
    %sum = lwe.radd %lhs, %rhs : (tensor<2x4x!ct_t>, tensor<2x4x!ct_t>) -> tensor<2x4x!ct_t>
    return %sum : tensor<2x4x!ct_t>
  }
}

// -----

!Z65537_dyn = !mod_arith.int<65537 : i64>
!rns_dyn = !rns.rns<!Z65537_dyn>
#ring_dyn = #polynomial.ring<coefficientType = !rns_dyn, polynomialModulus = <1 + x**16>>
#encoding_dyn = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_dyn = #lwe.key<>
#mc_dyn = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_dyn = #lwe.ciphertext_space<ring = #ring_dyn, encryption_type = lsb>
!ct_dyn = !lwe.lwe_ciphertext<encoding = #encoding_dyn, ciphertext_space = #cs_dyn, key = #key_dyn, modulus_chain = #mc_dyn>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  // expected-error @below {{failed to legalize operation 'func.func'}}
  func.func @ciphertext_tensor_dynamic(%lhs: tensor<?x!ct_dyn>, %rhs: tensor<?x!ct_dyn>) -> tensor<?x!ct_dyn> {
    %sum = lwe.radd %lhs, %rhs : (tensor<?x!ct_dyn>, tensor<?x!ct_dyn>) -> tensor<?x!ct_dyn>
    return %sum : tensor<?x!ct_dyn>
  }
}

// -----

!Z65537_m = !mod_arith.int<65537 : i64>
!rns_m = !rns.rns<!Z65537_m>
#ring_m = #polynomial.ring<coefficientType = !rns_m, polynomialModulus = <1 + x**16>>
#encoding_m = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_m = #lwe.key<>
#mc_m = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_2 = #lwe.ciphertext_space<ring = #ring_m, encryption_type = lsb, size = 2>
#cs_3 = #lwe.ciphertext_space<ring = #ring_m, encryption_type = lsb, size = 3>
!ct_2 = !lwe.lwe_ciphertext<encoding = #encoding_m, ciphertext_space = #cs_2, key = #key_m, modulus_chain = #mc_m>
!ct_3 = !lwe.lwe_ciphertext<encoding = #encoding_m, ciphertext_space = #cs_3, key = #key_m, modulus_chain = #mc_m>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  func.func @mismatched_ciphertext_size(%lhs: !ct_3, %rhs: !ct_2) -> !ct_3 {
    // expected-error @below {{failed to legalize operation 'lwe.radd'}}
    %sum = lwe.radd %lhs, %rhs : (!ct_3, !ct_2) -> !ct_3
    return %sum : !ct_3
  }
}

// -----

!Z65537_pt = !mod_arith.int<65537 : i64>
#ring_pt = #polynomial.ring<coefficientType = !Z65537_pt, polynomialModulus = <1 + x**16>>
#encoding_pt = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#ps_pt = #lwe.plaintext_space<ring = #ring_pt, encoding = #encoding_pt>
!pt = !lwe.lwe_plaintext<plaintext_space = #ps_pt>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  func.func @unsupported_lwe_encode(%arg0: tensor<16xi16>) -> !pt {
    // expected-error @below {{failed to legalize operation 'lwe.rlwe_encode'}}
    %pt = lwe.rlwe_encode %arg0 <encoding = #encoding_pt, ring = #ring_pt> : tensor<16xi16> -> !pt
    return %pt : !pt
  }
}

// -----

!Z65537_neg = !mod_arith.int<65537 : i64>
!rns_neg = !rns.rns<!Z65537_neg>
#ring_neg = #polynomial.ring<coefficientType = !rns_neg, polynomialModulus = <1 + x**16>>
#encoding_neg = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_neg = #lwe.key<>
#mc_neg = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_neg = #lwe.ciphertext_space<ring = #ring_neg, encryption_type = lsb>
!ct_neg = !lwe.lwe_ciphertext<encoding = #encoding_neg, ciphertext_space = #cs_neg, key = #key_neg, modulus_chain = #mc_neg>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  func.func @unsupported_lwe_rnegate(%arg0: !ct_neg) -> !ct_neg {
    // expected-error @below {{failed to legalize operation 'lwe.rnegate'}}
    %neg = lwe.rnegate %arg0 : !ct_neg
    return %neg : !ct_neg
  }
}

// -----

!Z65537_rmul_shape = !mod_arith.int<65537 : i64>
!rns_rmul_shape = !rns.rns<!Z65537_rmul_shape>
#ring_rmul_shape = #polynomial.ring<coefficientType = !rns_rmul_shape, polynomialModulus = <1 + x**16>>
#encoding_rmul_shape = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key_rmul_shape = #lwe.key<>
#mc_rmul_shape = #lwe.modulus_chain<elements = <65537 : i64>, current = 0>
#cs_rmul_2 = #lwe.ciphertext_space<ring = #ring_rmul_shape, encryption_type = lsb, size = 2>
#cs_rmul_3 = #lwe.ciphertext_space<ring = #ring_rmul_shape, encryption_type = lsb, size = 3>
!ct_rmul_2 = !lwe.lwe_ciphertext<encoding = #encoding_rmul_shape, ciphertext_space = #cs_rmul_2, key = #key_rmul_shape, modulus_chain = #mc_rmul_shape>
!ct_rmul_3 = !lwe.lwe_ciphertext<encoding = #encoding_rmul_shape, ciphertext_space = #cs_rmul_3, key = #key_rmul_shape, modulus_chain = #mc_rmul_shape>

module attributes {
  bgv.schemeParam = #bgv.scheme_param<logN = 4, Q = [65537], P = [163841], plaintextModulus = 65537>
} {
  func.func @rmul_mismatched_batch(%lhs: tensor<4x!ct_rmul_2>, %rhs: !ct_rmul_2) -> tensor<4x!ct_rmul_3> {
    // expected-error @below {{failed to legalize operation 'lwe.rmul'}}
    %prod = lwe.rmul %lhs, %rhs : (tensor<4x!ct_rmul_2>, !ct_rmul_2) -> tensor<4x!ct_rmul_3>
    return %prod : tensor<4x!ct_rmul_3>
  }
}
