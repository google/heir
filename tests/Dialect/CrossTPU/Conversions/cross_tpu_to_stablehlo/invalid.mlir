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
