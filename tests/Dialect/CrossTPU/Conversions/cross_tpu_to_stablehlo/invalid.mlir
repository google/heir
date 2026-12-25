// RUN: heir-opt --cross-tpu-to-stablehlo --verify-diagnostics --split-input-file %s

// expected-error @below {{cross-tpu-to-stablehlo requires cross_tpu.params attribute on module}}
module {
  func.func @missing_params(
      %lhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %sum : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  // expected-error @below {{polynomial degree must be a power of two, got 6}}
  func.func @degree_not_power_of_two(
      %lhs: tensor<1x2x6x1xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x6x1xui32, #cross_tpu.encoding>) -> tensor<1x2x6x1xui32, #cross_tpu.encoding> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x6x1xui32, #cross_tpu.encoding>
    return %sum : tensor<1x2x6x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  // expected-error @below {{num_moduli (2) must be in [1, qtower.size()] (1)}}
  func.func @too_many_moduli(
      %lhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x2xui32, #cross_tpu.encoding>) -> tensor<1x2x16x2xui32, #cross_tpu.encoding> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x16x2xui32, #cross_tpu.encoding>
    return %sum : tensor<1x2x16x2xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  func.func @slice_along_degree_dim(
      %x: tensor<1x2x16x1xui32, #cross_tpu.encoding>)
      -> tensor<1x2x8x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.extract_slice'}}
    %s = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 8, 1] [1, 1, 1, 1]
        : tensor<1x2x16x1xui32, #cross_tpu.encoding>
       to tensor<1x2x8x1xui32, #cross_tpu.encoding>
    return %s : tensor<1x2x8x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537, 114689], ptower = [163841]>
} {
  func.func @slice_along_moduli_dim(
      %x: tensor<1x2x16x2xui32, #cross_tpu.encoding>)
      -> tensor<1x2x16x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.extract_slice'}}
    %s = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 16, 1] [1, 1, 1, 1]
        : tensor<1x2x16x2xui32, #cross_tpu.encoding>
       to tensor<1x2x16x1xui32, #cross_tpu.encoding>
    return %s : tensor<1x2x16x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  func.func @slice_non_unit_stride(
      %x: tensor<1x4x16x1xui32, #cross_tpu.encoding>)
      -> tensor<1x2x16x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.extract_slice'}}
    %s = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 16, 1] [1, 2, 1, 1]
        : tensor<1x4x16x1xui32, #cross_tpu.encoding>
       to tensor<1x2x16x1xui32, #cross_tpu.encoding>
    return %s : tensor<1x2x16x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  func.func @slice_dynamic_offset(
      %x: tensor<1x2x16x1xui32, #cross_tpu.encoding>, %off: index)
      -> tensor<1x1x16x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.extract_slice'}}
    %s = tensor.extract_slice %x[0, %off, 0, 0] [1, 1, 16, 1] [1, 1, 1, 1]
        : tensor<1x2x16x1xui32, #cross_tpu.encoding>
       to tensor<1x1x16x1xui32, #cross_tpu.encoding>
    return %s : tensor<1x1x16x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  func.func @concat_along_batch_dim(
      %a: tensor<1x2x16x1xui32, #cross_tpu.encoding>,
      %b: tensor<1x2x16x1xui32, #cross_tpu.encoding>)
      -> tensor<2x2x16x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.concat'}}
    %c = tensor.concat dim(0) %a, %b
        : (tensor<1x2x16x1xui32, #cross_tpu.encoding>,
           tensor<1x2x16x1xui32, #cross_tpu.encoding>)
       -> tensor<2x2x16x1xui32, #cross_tpu.encoding>
    return %c : tensor<2x2x16x1xui32, #cross_tpu.encoding>
  }
}

// -----

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [65537], ptower = [163841]>
} {
  func.func @concat_mixed_encoding(
      %a: tensor<1x1x16x1xui32, #cross_tpu.encoding>,
      %b: tensor<1x1x16x1xui32>)
      -> tensor<1x2x16x1xui32, #cross_tpu.encoding> {
    // expected-error @below {{failed to legalize operation 'tensor.concat'}}
    %c = tensor.concat dim(1) %a, %b
        : (tensor<1x1x16x1xui32, #cross_tpu.encoding>, tensor<1x1x16x1xui32>)
       -> tensor<1x2x16x1xui32, #cross_tpu.encoding>
    return %c : tensor<1x2x16x1xui32, #cross_tpu.encoding>
  }
}
