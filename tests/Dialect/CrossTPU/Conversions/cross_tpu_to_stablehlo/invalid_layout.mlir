// RUN: heir-opt --cross-tpu-to-stablehlo="r=4 c=8" --verify-diagnostics %s

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [2147473409], ptower = [163841]>
} {
  // expected-error @below {{degree layout (r=4, c=8) does not multiply to ring degree 16}}
  func.func @mismatched_degree_layout(
      %lhs: tensor<1x2x16x1xui32, #cross_tpu.encoding>,
      %rhs: tensor<1x2x16x1xui32, #cross_tpu.encoding>) -> tensor<1x2x16x1xui32, #cross_tpu.encoding> {
    %sum = cross_tpu.add %lhs, %rhs : tensor<1x2x16x1xui32, #cross_tpu.encoding>
    return %sum : tensor<1x2x16x1xui32, #cross_tpu.encoding>
  }
}
