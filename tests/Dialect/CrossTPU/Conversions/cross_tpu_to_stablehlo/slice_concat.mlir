// RUN: heir-opt --cross-tpu-to-stablehlo %s | FileCheck %s --implicit-check-not=cross_tpu.
// RUN: heir-opt --cross-tpu-to-stablehlo="r=2" %s | FileCheck %s --check-prefix=CUSTOM --implicit-check-not=cross_tpu.

module attributes {
  cross_tpu.params = #cross_tpu.params<qtower = [2147473409, 1073563649], ptower = [163841]>
} {
  // CHECK: func.func @test_extract_slice_dim1(%[[X:.*]]: tensor<1x3x4x4x2xui32>) -> tensor<1x1x4x4x2xui32>
  // CHECK: %[[S:.*]] = stablehlo.slice %[[X]] [0:1, 1:2, 0:4, 0:4, 0:2] : (tensor<1x3x4x4x2xui32>) -> tensor<1x1x4x4x2xui32>
  // CHECK: return %[[S]] : tensor<1x1x4x4x2xui32>
  // CUSTOM: func.func @test_extract_slice_dim1(%[[CX:.*]]: tensor<1x3x2x8x2xui32>) -> tensor<1x1x2x8x2xui32>
  // CUSTOM: stablehlo.slice %[[CX]] [0:1, 1:2, 0:2, 0:8, 0:2] : (tensor<1x3x2x8x2xui32>) -> tensor<1x1x2x8x2xui32>
  func.func @test_extract_slice_dim1(
      %x: tensor<1x3x16x2xui32, #cross_tpu.encoding>)
      -> tensor<1x1x16x2xui32, #cross_tpu.encoding> {
    %s = tensor.extract_slice %x[0, 1, 0, 0] [1, 1, 16, 2] [1, 1, 1, 1]
        : tensor<1x3x16x2xui32, #cross_tpu.encoding>
       to tensor<1x1x16x2xui32, #cross_tpu.encoding>
    return %s : tensor<1x1x16x2xui32, #cross_tpu.encoding>
  }

  // CHECK: func.func @test_concat_dim1(%[[A:.*]]: tensor<1x1x4x4x2xui32>, %[[B:.*]]: tensor<1x2x4x4x2xui32>) -> tensor<1x3x4x4x2xui32>
  // CHECK: %[[C:.*]] = stablehlo.concatenate %[[A]], %[[B]], dim = 1 : (tensor<1x1x4x4x2xui32>, tensor<1x2x4x4x2xui32>) -> tensor<1x3x4x4x2xui32>
  // CHECK: return %[[C]] : tensor<1x3x4x4x2xui32>
  func.func @test_concat_dim1(
      %a: tensor<1x1x16x2xui32, #cross_tpu.encoding>,
      %b: tensor<1x2x16x2xui32, #cross_tpu.encoding>)
      -> tensor<1x3x16x2xui32, #cross_tpu.encoding> {
    %c = tensor.concat dim(1) %a, %b
        : (tensor<1x1x16x2xui32, #cross_tpu.encoding>,
           tensor<1x2x16x2xui32, #cross_tpu.encoding>)
       -> tensor<1x3x16x2xui32, #cross_tpu.encoding>
    return %c : tensor<1x3x16x2xui32, #cross_tpu.encoding>
  }

  // Unencoded tensor.extract_slice and tensor.concat stay untouched.
  // CHECK: func.func @test_unencoded_tensor_ops_untouched
  // CHECK: tensor.extract_slice
  // CHECK: tensor.concat
  func.func @test_unencoded_tensor_ops_untouched(
      %x: tensor<1x2x6x2xui32>) -> tensor<1x2x6x2xui32> {
    %lo = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 3, 2] [1, 1, 1, 1]
        : tensor<1x2x6x2xui32> to tensor<1x2x3x2xui32>
    %hi = tensor.extract_slice %x[0, 0, 3, 0] [1, 2, 3, 2] [1, 1, 1, 1]
        : tensor<1x2x6x2xui32> to tensor<1x2x3x2xui32>
    %c = tensor.concat dim(2) %lo, %hi
        : (tensor<1x2x3x2xui32>, tensor<1x2x3x2xui32>) -> tensor<1x2x6x2xui32>
    return %c : tensor<1x2x6x2xui32>
  }
}
