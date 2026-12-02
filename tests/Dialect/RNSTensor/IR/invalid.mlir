// RUN: heir-opt --split-input-file --verify-diagnostics %s

// === #rns_tensor.params verifier ===

module attributes {
  // expected-error @below {{qtower must not be empty}}
  rns_tensor.params = #rns_tensor.params<qtower = []>
} {}

// -----

module attributes {
  // expected-error @below {{qtower modulus 1 must be in (1, 2^32)}}
  rns_tensor.params = #rns_tensor.params<qtower = [1]>
} {}

// -----

module attributes {
  // expected-error @below {{qtower modulus 4294967296 must be in (1, 2^32)}}
  rns_tensor.params = #rns_tensor.params<qtower = [4294967296]>
} {}

// -----

module attributes {
  // expected-error @below {{ptower must not be empty when provided}}
  rns_tensor.params = #rns_tensor.params<qtower = [65537], ptower = []>
} {}

// -----

module attributes {
  // expected-error @below {{ptower modulus 4294967296 must be in (1, 2^32)}}
  rns_tensor.params = #rns_tensor.params<qtower = [65537], ptower = [4294967296]>
} {}

// -----

// === RNSTensor_Rank4Tensor type constraints ===

func.func @invalid_rank(%lhs: tensor<2x16x3xui32>, %rhs: tensor<2x16x3xui32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = rns_tensor.add %lhs, %rhs : tensor<2x16x3xui32>
  return
}

// -----

func.func @invalid_dynamic_dim(%x: tensor<1x2x?x3xui32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = rns_tensor.neg %x : tensor<1x2x?x3xui32>
  return
}

// -----

func.func @invalid_elem_type(%lhs: tensor<1x2x16x3xi32>, %rhs: tensor<1x2x16x3xi32>) {
  // expected-error @below {{statically shaped rank-4 ui32 RNS polynomial tensor}}
  %0 = rns_tensor.mul %lhs, %rhs : tensor<1x2x16x3xi32>
  return
}

// -----

// === IntPositive attribute constraints ===

func.func @invalid_mod_up_num_aux(%x: tensor<1x2x16x3xui32>) {
  // expected-error @below {{attribute 'num_aux' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = rns_tensor.mod_up %x <num_aux = 0> : tensor<1x2x16x3xui32> -> tensor<1x2x16x3xui32>
  return
}

// -----

func.func @invalid_mod_up_num_digits(%x: tensor<1x2x16x3xui32>) {
  // expected-error @below {{attribute 'num_digits' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = rns_tensor.mod_up %x <num_aux = 2, num_digits = 0> : tensor<1x2x16x3xui32> -> tensor<1x2x16x5xui32>
  return
}

// -----

func.func @invalid_mod_down_num_aux(%x: tensor<1x2x16x5xui32>) {
  // expected-error @below {{attribute 'num_aux' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = rns_tensor.mod_down %x <num_aux = 0> : tensor<1x2x16x5xui32> -> tensor<1x2x16x5xui32>
  return
}

// -----

func.func @invalid_automorph_galois_element(%x: tensor<1x2x16x3xui32>) {
  // expected-error @below {{attribute 'galois_element' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  %0 = rns_tensor.automorph %x <galois_element = 0> : tensor<1x2x16x3xui32>
  return
}
