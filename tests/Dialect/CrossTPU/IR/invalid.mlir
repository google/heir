// RUN: heir-opt --split-input-file --verify-diagnostics %s

// === #cross_tpu.params verifier ===

module attributes {
  // expected-error @below {{expected ','}}
  cross_tpu.params = #cross_tpu.params<qtower = [65537]>
} {}

// -----

module attributes {
  // expected-error @below {{qtower must not be empty}}
  cross_tpu.params = #cross_tpu.params<qtower = [], ptower = [65537]>
} {}

// -----

module attributes {
  // expected-error @below {{qtower modulus 1 must be in (1, 2^32)}}
  cross_tpu.params = #cross_tpu.params<qtower = [1], ptower = [65537]>
} {}

// -----

module attributes {
  // expected-error @below {{qtower modulus 4294967296 must be in (1, 2^32)}}
  cross_tpu.params = #cross_tpu.params<qtower = [4294967296], ptower = [65537]>
} {}

// -----

module attributes {
  // expected-error @below {{ptower must not be empty}}
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = []>
} {}

// -----

module attributes {
  // expected-error @below {{ptower modulus 4294967296 must be in (1, 2^32)}}
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [4294967296]>
} {}

// -----

// === #cross_tpu.encoding VerifiableTensorEncoding ===

// expected-error @below {{cross_tpu.encoding requires rank-4 tensor, got rank 3}}
func.func @invalid_encoding_rank(%x: tensor<2x16x3xui32, #cross_tpu.encoding>) {
  return
}

// -----

// expected-error @below {{cross_tpu.encoding requires statically shaped positive dimensions}}
func.func @invalid_encoding_dynamic_dim(%x: tensor<1x2x?x3xui32, #cross_tpu.encoding>) {
  return
}

// -----

// expected-error @below {{cross_tpu.encoding requires statically shaped positive dimensions}}
func.func @invalid_encoding_zero_dim(%x: tensor<1x0x16x3xui32, #cross_tpu.encoding>) {
  return
}

// -----

// expected-error @below {{cross_tpu.encoding requires ui32 element type, got 'i32'}}
func.func @invalid_encoding_elem_type(%x: tensor<1x2x16x3xi32, #cross_tpu.encoding>) {
  return
}

// -----

// === CrossTPU_Rank4Tensor type constraints ===

func.func @missing_encoding(%lhs: tensor<1x2x16x3xui32>, %rhs: tensor<1x2x16x3xui32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor<batch x size x N x num_moduli x ui32, #cross_tpu.encoding>}}
  %0 = cross_tpu.add %lhs, %rhs : tensor<1x2x16x3xui32>
  return
}

// -----

func.func @invalid_rank(%lhs: tensor<2x16x3xui32>, %rhs: tensor<2x16x3xui32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = cross_tpu.add %lhs, %rhs : tensor<2x16x3xui32>
  return
}

// -----

func.func @invalid_dynamic_dim(%x: tensor<1x2x?x3xui32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = cross_tpu.neg %x : tensor<1x2x?x3xui32>
  return
}

// -----

func.func @invalid_elem_type(%lhs: tensor<1x2x16x3xi32>, %rhs: tensor<1x2x16x3xi32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = cross_tpu.mul %lhs, %rhs : tensor<1x2x16x3xi32>
  return
}

// -----

// === IntPositive attribute constraints ===

func.func @invalid_mod_up_num_aux(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) {
  // expected-error @below {{attribute 'num_aux' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = cross_tpu.mod_up %x <num_aux = 0> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x3xui32, #cross_tpu.encoding>
  return
}

// -----

func.func @invalid_mod_up_num_digits(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) {
  // expected-error @below {{attribute 'num_digits' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = cross_tpu.mod_up %x <num_aux = 2, num_digits = 0> : tensor<1x2x16x3xui32, #cross_tpu.encoding> -> tensor<1x2x16x5xui32, #cross_tpu.encoding>
  return
}

// -----

func.func @invalid_mod_down_num_aux(%x: tensor<1x2x16x5xui32, #cross_tpu.encoding>) {
  // expected-error @below {{attribute 'num_aux' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = cross_tpu.mod_down %x <num_aux = 0> : tensor<1x2x16x5xui32, #cross_tpu.encoding> -> tensor<1x2x16x5xui32, #cross_tpu.encoding>
  return
}

// -----

func.func @invalid_automorph_galois_element(%x: tensor<1x2x16x3xui32, #cross_tpu.encoding>) {
  // expected-error @below {{attribute 'galois_element' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = cross_tpu.automorph %x <galois_element = 0> : tensor<1x2x16x3xui32, #cross_tpu.encoding>
  return
}
