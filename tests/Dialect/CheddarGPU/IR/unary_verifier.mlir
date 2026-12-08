// RUN: heir-opt --verify-diagnostics --split-input-file %s

#eval = #cheddar_gpu.form<eval>

// num_aux out of bounds for unary op
func.func @test_neg_num_aux_oob(%out: memref<4x65536xi32>, %in: memref<4x65536xi32>) {
  // expected-error @below {{num_aux must be in [0, 4], but got 5}}
  cheddar_gpu.neg %out, %in <{
    in_form = #eval,
    out_form = #eval,
    num_aux = 5 : i64
  }> : memref<4x65536xi32>
  return
}

// -----
// num_aux out of bounds for unary op on tensor operands

#eval = #cheddar_gpu.form<eval>

func.func @test_neg_num_aux_oob_tensor(%out: tensor<4x65536xi32>, %in: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
  // expected-error @below {{num_aux must be in [0, 4], but got 5}}
  %res = cheddar_gpu.neg %out, %in <{
    in_form = #eval,
    out_form = #eval,
    num_aux = 5 : i64
  }> : tensor<4x65536xi32> -> tensor<4x65536xi32>
  return %res : tensor<4x65536xi32>
}

// -----
// Limb ranges are only supported in buffer form

#eval = #cheddar_gpu.form<eval>

func.func @test_neg_limb_range_on_tensor(%out: tensor<4x65536xi32>, %in: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
  // expected-error @below {{'in_limb_range' is not supported on tensor operands}}
  %res = cheddar_gpu.neg %out, %in <{
    in_form = #eval,
    out_form = #eval,
    in_limb_range = array<i64: 0, 2>
  }> : tensor<4x65536xi32> -> tensor<4x65536xi32>
  return %res : tensor<4x65536xi32>
}

// -----
// Tensor-mode neg with no result type

#eval = #cheddar_gpu.form<eval>

func.func @test_neg_tensor_no_result(%out: tensor<4x65536xi32>, %in: tensor<4x65536xi32>) {
  // expected-error @below {{expected the number of tensor results (0) to be equal to the number of output tensors (1)}}
  cheddar_gpu.neg %out, %in <{
    in_form = #eval,
    out_form = #eval
  }> : tensor<4x65536xi32>
  return
}
