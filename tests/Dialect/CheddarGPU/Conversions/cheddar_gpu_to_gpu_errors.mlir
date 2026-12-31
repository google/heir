// RUN: heir-opt %s --cheddar-gpu-to-gpu --verify-diagnostics --split-input-file

#eval = #cheddar_gpu.form<eval>

module {
  func.func @test_missing_params(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<4x65536xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 6, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_grid_truncation(%out: memref<1x64xi32>, %lhs: memref<1x64xi32>, %rhs: memref<1x64xi32>) {
    // expected-error @below {{total threads (64) must be positive and divisible by block dimension (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x64xi32>
    return
  }
}
// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 31, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_overflow_int32(%out: memref<1x2147483648xi32>, %lhs: memref<1x2147483648xi32>, %rhs: memref<1x2147483648xi32>) {
    // expected-error @below {{elements or total threads exceed 32-bit signed integer range}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x2147483648xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_degree_mismatch(%out: memref<1x128xi32>, %lhs: memref<1x128xi32>, %rhs: memref<1x128xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x128xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_word_mismatch(%out: memref<1x256xi64>, %lhs: memref<1x256xi64>, %rhs: memref<1x256xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x256xi64>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_non_identity_layout(%out: memref<1x256xi32, strided<[?, ?], offset: ?>>, %lhs: memref<1x256xi32, strided<[?, ?], offset: ?>>, %rhs: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1x256xi32, strided<[?, ?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x256xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_non_default_memory_space(%out: memref<1x256xi32, 1>, %lhs: memref<1x256xi32, 1>, %rhs: memref<1x256xi32, 1>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1x256xi32, 1>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<1x256xi32, 1>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_num_aux_exceeds_alpha(%out: memref<2x256xi32>, %lhs: memref<2x256xi32>, %rhs: memref<2x256xi32>) {
    // expected-error @below {{num_aux (2) exceeds module params aux limb count (1)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 2 : i64
    }> : memref<2x256xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_num_q_exceeds_ter_plus_main(%out: memref<3x256xi32>, %lhs: memref<3x256xi32>, %rhs: memref<3x256xi32>) {
    // expected-error @below {{main limb count (3) exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : memref<3x256xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_add = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_add} {
  func.func @test_add_tensor_requires_buffer(%out: tensor<4x65536xi32>, %lhs: tensor<4x65536xi32>, %rhs: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
    // expected-error @below {{requires buffer operands; run --one-shot-bufferize before --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add'}}
    %res = cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval
    }> : tensor<4x65536xi32> -> tensor<4x65536xi32>
    return %res : tensor<4x65536xi32>
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_neg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_neg} {
  func.func @test_neg_tensor_requires_buffer(%out: tensor<2x256xi32>, %in: tensor<2x256xi32>) -> tensor<2x256xi32> {
    // expected-error @below {{requires buffer operands; run --one-shot-bufferize before --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.neg'}}
    %res = cheddar_gpu.neg %out, %in <{
      in_form = #eval,
      out_form = #eval
    }> : tensor<2x256xi32> -> tensor<2x256xi32>
    return %res : tensor<2x256xi32>
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_neg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_neg} {
  func.func @test_neg_limb_range_unsupported(%out: memref<2x256xi32>, %in: memref<2x256xi32>) {
    // expected-error @below {{limb ranges are not supported in --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.neg'}}
    cheddar_gpu.neg %out, %in <{
      in_form = #eval,
      out_form = #eval,
      out_limb_range = array<i64: 0, 1>,
      in_limb_range = array<i64: 0, 1>
    }> : memref<2x256xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_add2 = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_add2} {
  func.func @test_add_2_limb_range_unsupported(
      %out_bx: memref<2x256xi32>, %out_ax: memref<2x256xi32>,
      %lhs_bx: memref<2x256xi32>, %lhs_ax: memref<2x256xi32>,
      %rhs_bx: memref<2x256xi32>, %rhs_ax: memref<2x256xi32>) {
    // expected-error @below {{limb ranges are not supported in --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add_2'}}
    cheddar_gpu.add_2 ins(%lhs_bx, %lhs_ax, %rhs_bx, %rhs_ax) outs(%out_bx, %out_ax) <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      out_limb_range = array<i64: 0, 1>,
      lhs_limb_range = array<i64: 0, 1>,
      rhs_limb_range = array<i64: 0, 1>
    }> : memref<2x256xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_const_non_identity_layout(%out: memref<1x256xi32>, %in: memref<1x256xi32>, %cst: memref<1xi32, strided<[?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1xi32, strided<[?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add_const'}}
    cheddar_gpu.add_const %out, %in, %cst <{
      in_form = #eval,
      out_form = #eval
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32, strided<[?], offset: ?>>) -> ()
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_const_unit_stride_layout(%out: memref<1x256xi32>, %in: memref<1x256xi32>, %cst: memref<1xi32, strided<[1]>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1xi32, strided<[1]>>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.add_const'}}
    cheddar_gpu.add_const %out, %in, %cst <{
      in_form = #eval,
      out_form = #eval
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32, strided<[1]>>) -> ()
    return
  }
}

// -----

module {
  func.func @test_copy_non_identity_layout(%out: memref<1x256xi32>, %in: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1x256xi32, strided<[?, ?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.copy'}}
    "cheddar_gpu.copy"(%out, %in) : (memref<1x256xi32>, memref<1x256xi32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}

// -----

module {
  func.func @test_copy_non_default_memory_space(%out: memref<1x256xi32, 1>, %in: memref<1x256xi32>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1x256xi32, 1>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.copy'}}
    "cheddar_gpu.copy"(%out, %in) : (memref<1x256xi32, 1>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_zero_pad_non_identity_layout(%out: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space, but got 'memref<1x256xi32, strided<[?, ?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.zero_pad'}}
    "cheddar_gpu.zero_pad"(%out) <{
      limb_range = array<i64: 0, 1>
    }> : (memref<1x256xi32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}

// -----

module {
  func.func @test_copy_non_power_of_2_degree(%out: memref<1x768xi32>, %in: memref<1x768xi32>) {
    // expected-error @below {{operand degree (768) must be a power of 2}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.copy'}}
    "cheddar_gpu.copy"(%out, %in) : (memref<1x768xi32>, memref<1x768xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_zero_pad_non_power_of_2_degree(%out: memref<1x768xi32>) {
    // expected-error @below {{operand degree (768) must be a power of 2}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.zero_pad'}}
    "cheddar_gpu.zero_pad"(%out) <{
      limb_range = array<i64: 0, 1>
    }> : (memref<1x768xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_copy_zero_degree(%out: memref<1x0xi32>, %in: memref<1x0xi32>) {
    // expected-error @below {{limb count (1) and degree (0) must be positive}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.copy'}}
    "cheddar_gpu.copy"(%out, %in) : (memref<1x0xi32>, memref<1x0xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_permute_missing_params(%out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_tensor_requires_buffer(%out: tensor<2x256xi32>, %in: tensor<2x256xi32>) -> tensor<2x256xi32> {
    // expected-error @below {{requires buffer operands; run --one-shot-bufferize before --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    %res = cheddar_gpu.permute %out, %in <{
      galois = 5 : i64
    }> : tensor<2x256xi32> -> tensor<2x256xi32>
    return %res : tensor<2x256xi32>
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_limb_count_mismatch(%out: memref<2x256xi32>, %in: memref<2x256xi32>) {
    // expected-error @below {{permute limb count mismatch}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64,
      in_limb_range = array<i64: 0, 1>,
      out_limb_range = array<i64: 0, 2>
    }> : memref<2x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_2_non_identity_layout(
      %out_bx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %out_ax: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %in_bx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %in_ax: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_2'}}
    cheddar_gpu.permute_2 ins(%in_bx, %in_ax) outs(%out_bx, %out_ax) <{
      galois = 5 : i64
    }> : memref<1x256xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_even_galois(%out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{galois factor (2) must be an odd integer in [1, 512)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 2 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_non_positive_galois(%out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{galois factor (-1) must be an odd integer in [1, 512)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = -1 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_galois_out_of_range(%out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{galois factor (513) must be an odd integer in [1, 512)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 513 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_in_place(%buf: memref<1x256xi32>) {
    // expected-error @below {{in-place permutation is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %buf, %buf <{
      galois = 5 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_2_duplicate_outputs(
      %out: memref<1x256xi32>, %in_bx: memref<1x256xi32>, %in_ax: memref<1x256xi32>) {
    // expected-error @below {{output buffers must be distinct}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_2'}}
    cheddar_gpu.permute_2 ins(%in_bx, %in_ax) outs(%out, %out) <{
      galois = 5 : i64
    }> : memref<1x256xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_degree_mismatch(%out: memref<1x512xi32>, %in: memref<1x512xi32>) {
    // expected-error @below {{operand degree (512) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64
    }> : memref<1x512xi32>
    return
  }
}

// -----

#params = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {
  func.func @test_permute_bitwidth_mismatch(%out: memref<1x256xi64>, %in: memref<1x256xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute'}}
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64
    }> : memref<1x256xi64>
    return
  }
}

// -----

#params_mul_err = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mul_err} {
  func.func @test_mul_tensor_requires_buffer(
      %out: tensor<4x65536xi32>, %lhs: tensor<4x65536xi32>,
      %rhs: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
    // expected-error @below {{requires buffer operands; run --one-shot-bufferize before --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul'}}
    %res = cheddar_gpu.mul %out, %lhs, %rhs : tensor<4x65536xi32> -> tensor<4x65536xi32>
    return %res : tensor<4x65536xi32>
  }
}

// -----

#params_mc_err = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mc_err} {
  func.func @test_mul_const_prime_offset_out_of_range(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>, %cst: memref<1xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_const'}}
    cheddar_gpu.mul_const %out, %in, %cst <{
      prime_offset = 2 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_mc_overflow = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mc_overflow} {
  func.func @test_mul_const_prime_offset_overflow(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>, %cst: memref<1xi32>) {
    // expected-error @below {{prime_offset (9223372036854775807) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_const'}}
    cheddar_gpu.mul_const %out, %in, %cst <{
      prime_offset = 9223372036854775807 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_mc_lr_err = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mc_lr_err} {
  func.func @test_mul_const_limb_range_unsupported(
      %out: memref<2x256xi32>, %in: memref<2x256xi32>, %cst: memref<2xi32>) {
    // expected-error @below {{limb ranges are not supported in --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_const'}}
    cheddar_gpu.mul_const %out, %in, %cst <{
      out_limb_range = array<i64: 0, 2>,
      in_limb_range = array<i64: 0, 2>
    }> : (memref<2x256xi32>, memref<2x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_tensor_missing_params(
      %out_bx: memref<2x256xi32>, %out_ax: memref<2x256xi32>,
      %out_rx: memref<2x256xi32>, %s1_bx: memref<2x256xi32>,
      %s1_ax: memref<2x256xi32>, %s2_bx: memref<2x256xi32>,
      %s2_ax: memref<2x256xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor'}}
    cheddar_gpu.tensor ins(%s1_bx, %s1_ax, %s2_bx, %s2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<2x256xi32>
    return
  }
}

// -----

#params_t_lr = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_t_lr} {
  func.func @test_tensor_limb_range_unsupported(
      %out_bx: memref<2x256xi32>, %out_ax: memref<2x256xi32>,
      %out_rx: memref<2x256xi32>, %s1_bx: memref<2x256xi32>,
      %s1_ax: memref<2x256xi32>, %s2_bx: memref<2x256xi32>,
      %s2_ax: memref<2x256xi32>) {
    // expected-error @below {{limb ranges are not supported in --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor'}}
    cheddar_gpu.tensor ins(%s1_bx, %s1_ax, %s2_bx, %s2_ax)
        outs(%out_bx, %out_ax, %out_rx) <{
      out_limb_range = array<i64: 0, 1>
    }> : memref<2x256xi32>
    return
  }
}

// -----

#params_ts_lr = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_ts_lr} {
  func.func @test_tensor_square_limb_range_unsupported(
      %out_bx: memref<2x256xi32>, %out_ax: memref<2x256xi32>,
      %out_rx: memref<2x256xi32>, %s_bx: memref<2x256xi32>,
      %s_ax: memref<2x256xi32>) {
    // expected-error @below {{limb ranges are not supported in --cheddar-gpu-to-gpu}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor_square'}}
    cheddar_gpu.tensor_square ins(%s_bx, %s_ax)
        outs(%out_bx, %out_ax, %out_rx) <{
      out_limb_range = array<i64: 0, 1>
    }> : memref<2x256xi32>
    return
  }
}

// -----

#params_t_layout = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_t_layout} {
  func.func @test_tensor_non_identity_layout(
      %out_bx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %out_ax: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %out_rx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %s1_bx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %s1_ax: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %s2_bx: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %s2_ax: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor'}}
    cheddar_gpu.tensor ins(%s1_bx, %s1_ax, %s2_bx, %s2_ax)
        outs(%out_bx, %out_ax, %out_rx)
        : memref<1x256xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

#params_t_limbs = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_t_limbs} {
  func.func @test_tensor_main_limbs_exceed_ter_plus_main(
      %out_bx: memref<3x256xi32>, %out_ax: memref<3x256xi32>,
      %out_rx: memref<3x256xi32>, %s1_bx: memref<3x256xi32>,
      %s1_ax: memref<3x256xi32>, %s2_bx: memref<3x256xi32>,
      %s2_ax: memref<3x256xi32>) {
    // expected-error @below {{main limb count (3) exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor'}}
    cheddar_gpu.tensor ins(%s1_bx, %s1_ax, %s2_bx, %s2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<3x256xi32>
    return
  }
}

// -----

#params_ts_deg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_ts_deg} {
  func.func @test_tensor_square_degree_mismatch(
      %out_bx: memref<1x128xi32>, %out_ax: memref<1x128xi32>,
      %out_rx: memref<1x128xi32>, %s_bx: memref<1x128xi32>,
      %s_ax: memref<1x128xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor_square'}}
    cheddar_gpu.tensor_square ins(%s_bx, %s_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<1x128xi32>
    return
  }
}

// -----

#params_t_even_main = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [96], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_t_even_main} {
  func.func @test_tensor_even_main_modulus(
      %out_bx: memref<1x256xi32>, %out_ax: memref<1x256xi32>,
      %out_rx: memref<1x256xi32>, %s1_bx: memref<1x256xi32>,
      %s1_ax: memref<1x256xi32>, %s2_bx: memref<1x256xi32>,
      %s2_ax: memref<1x256xi32>) {
    // expected-error @below {{modulus (96) at limb 1 must be odd for Montgomery multiplication}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor'}}
    cheddar_gpu.tensor ins(%s1_bx, %s1_ax, %s2_bx, %s2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<1x256xi32>
    return
  }
}

// -----

#params_ts_even_aux = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [256], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_ts_even_aux} {
  func.func @test_tensor_square_even_aux_modulus(
      %out_bx: memref<1x256xi32>, %out_ax: memref<1x256xi32>,
      %out_rx: memref<1x256xi32>, %s_bx: memref<1x256xi32>,
      %s_ax: memref<1x256xi32>) {
    // expected-error @below {{modulus (256) at limb 2 must be odd for Montgomery multiplication}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.tensor_square'}}
    cheddar_gpu.tensor_square ins(%s_bx, %s_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<1x256xi32>
    return
  }
}

// -----

module {
  func.func @test_permute_accum_missing_params(
      %out: memref<1x256xi32>, %s0: memref<1x256xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_layout = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_layout} {
  func.func @test_permute_accum_non_identity_layout(
      %out: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %s0: memref<1x256xi32, strided<[?, ?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi32, strided<[?, ?], offset: ?>>, memref<1x256xi32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}

// -----

#params_pa_deg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_deg} {
  func.func @test_permute_accum_degree_mismatch(
      %out: memref<1x128xi32>, %s0: memref<1x128xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x128xi32>, memref<1x128xi32>) -> ()
    return
  }
}

// -----

#params_pa_word = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_word} {
  func.func @test_permute_accum_word_mismatch(
      %out: memref<1x256xi64>, %s0: memref<1x256xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi64>, memref<1x256xi64>) -> ()
    return
  }
}

// -----

#params_pa_aux = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_aux} {
  func.func @test_permute_accum_num_aux_exceeds_alpha(
      %out: memref<2x256xi32>, %s0: memref<2x256xi32>) {
    // expected-error @below {{num_aux (2) exceeds module params aux limb count (1)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>,
      num_aux = 2 : i64
    }> : (memref<2x256xi32>, memref<2x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_act = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257, 259], level_config = [[[1 : i32, 1 : i32]]], alpha = 2, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_act} {
  func.func @test_permute_accum_num_aux_exceeds_active_limbs(
      %out: memref<2x256xi32>, %s0: memref<2x256xi32>) {
    // expected-error @below {{num_aux (2) exceeds active limb count (1)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>,
      out_limb_range = array<i64: 0, 1>,
      num_aux = 2 : i64
    }> : (memref<2x256xi32>, memref<2x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_poff = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_poff} {
  func.func @test_permute_accum_prime_offset_out_of_range(
      %out: memref<1x256xi32>, %s0: memref<1x256xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 5>,
      prime_offset = 2 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa2_limbs = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa2_limbs} {
  func.func @test_permute_accum_2_main_limbs_exceed(
      %out_bx: memref<3x256xi32>, %out_ax: memref<3x256xi32>,
      %sb0: memref<3x256xi32>, %sa0: memref<3x256xi32>) {
    // expected-error @below {{main limb count (3) exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum_2'}}
    cheddar_gpu.permute_accum_2 %out_bx, %out_ax, srcs_bx(%sb0), srcs_ax(%sa0) <{
      galois_factors = array<i64: 5>
    }> : (memref<3x256xi32>, memref<3x256xi32>, memref<3x256xi32>, memref<3x256xi32>) -> ()
    return
  }
}

// -----

#params_pa2_mem = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa2_mem} {
  func.func @test_permute_accum_2_non_default_memory_space(
      %out_bx: memref<1x256xi32, 1>, %out_ax: memref<1x256xi32, 1>,
      %sb0: memref<1x256xi32, 1>, %sa0: memref<1x256xi32, 1>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum_2'}}
    cheddar_gpu.permute_accum_2 %out_bx, %out_ax, srcs_bx(%sb0), srcs_ax(%sa0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>) -> ()
    return
  }
}

// -----

#params_pa_gal = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_gal} {
  func.func @test_permute_accum_even_galois(
      %out: memref<1x256xi32>, %s0: memref<1x256xi32>, %s1: memref<1x256xi32>) {
    // expected-error @below {{galois factor (2) must be an odd integer in [1, 512)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0, %s1) <{
      galois_factors = array<i64: 5, 2>
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_gal_oor = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_gal_oor} {
  func.func @test_permute_accum_galois_out_of_range(
      %out: memref<1x256xi32>, %s0: memref<1x256xi32>) {
    // expected-error @below {{galois factor (513) must be an odd integer in [1, 512)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %out, srcs(%s0) <{
      galois_factors = array<i64: 513>
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_inplace = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_inplace} {
  func.func @test_permute_accum_in_place_src(%buf: memref<1x256xi32>) {
    // expected-error @below {{in-place permutation is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %buf, srcs(%buf) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa2_dup = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa2_dup} {
  func.func @test_permute_accum_2_duplicate_outputs(
      %out: memref<1x256xi32>, %sb0: memref<1x256xi32>, %sa0: memref<1x256xi32>) {
    // expected-error @below {{output buffers must be distinct}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum_2'}}
    cheddar_gpu.permute_accum_2 %out, %out, srcs_bx(%sb0), srcs_ax(%sa0) <{
      galois_factors = array<i64: 5>
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_pa_src_shift = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_src_shift} {
  func.func @test_permute_accum_in_place_src_with_limb_range(
      %buf: memref<3x256xi32>) {
    // expected-error @below {{in-place permutation is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.permute_accum'}}
    cheddar_gpu.permute_accum %buf, srcs(%buf) <{
      galois_factors = array<i64: 5>,
      out_limb_range = array<i64: 2, 1>
    }> : (memref<3x256xi32>, memref<3x256xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_cp_accum_missing_params(
      %out: memref<1x256xi32>, %c0: memref<1x256xi32>, %p0: memref<1xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_cpa_layout = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_layout} {
  func.func @test_cp_accum_1d_common_non_identity_layout(
      %out: memref<1x256xi32>, %c0: memref<1x256xi32>,
      %p0: memref<1xi32, strided<[?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32, strided<[?], offset: ?>>) -> ()
    return
  }
}

// -----

#params_cpa_word = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_word} {
  func.func @test_cp_accum_1d_common_word_mismatch(
      %out: memref<1x256xi32>, %c0: memref<1x256xi32>, %p0: memref<1xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi64>) -> ()
    return
  }
}

// -----

#params_cpa_deg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_deg} {
  func.func @test_cp_accum_degree_mismatch(
      %out: memref<1x128xi32>, %c0: memref<1x128xi32>, %p0: memref<1xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<1x128xi32>, memref<1x128xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_cpa_aux = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_aux} {
  func.func @test_cp_accum_num_aux_exceeds_alpha(
      %out: memref<2x256xi32>, %c0: memref<2x256xi32>, %p0: memref<2xi32>) {
    // expected-error @below {{num_aux (2) exceeds module params aux limb count (1)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0) <{
      num_aux = 2 : i64
    }> : (memref<2x256xi32>, memref<2x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

#params_cpa_poff = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_poff} {
  func.func @test_cp_accum_add_prime_offset_out_of_range(
      %out: memref<1x256xi32>, %acc: memref<1x256xi32>,
      %c0: memref<1x256xi32>, %p0: memref<1xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum_add'}}
    cheddar_gpu.cp_accum_add %out, acc(%acc), ct_srcs(%c0), common_srcs(%p0) <{
      prime_offset = 2 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_cpa2_ct = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa2_ct} {
  func.func @test_cp_accum_2_ct_limb_count_mismatch(
      %out_bx: memref<2x256xi32>, %out_ax: memref<2x256xi32>,
      %cb0: memref<3x256xi32>, %ca0: memref<2x256xi32>, %p0: memref<2xi32>) {
    // expected-error @below {{ct source polynomial limb counts mismatch at index 0 (3 vs 2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum_2'}}
    cheddar_gpu.cp_accum_2 %out_bx, %out_ax, ct_bx_srcs(%cb0),
        ct_ax_srcs(%ca0), common_srcs(%p0)
        : (memref<2x256xi32>, memref<2x256xi32>, memref<3x256xi32>, memref<2x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

#params_cpaa2_mem = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpaa2_mem} {
  func.func @test_cp_accum_add_2_non_default_memory_space(
      %out_bx: memref<1x256xi32, 1>, %out_ax: memref<1x256xi32, 1>,
      %acc_bx: memref<1x256xi32, 1>, %acc_ax: memref<1x256xi32, 1>,
      %cb0: memref<1x256xi32, 1>, %ca0: memref<1x256xi32, 1>,
      %p0: memref<1xi32>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum_add_2'}}
    cheddar_gpu.cp_accum_add_2 %out_bx, %out_ax, acc(%acc_bx, %acc_ax),
        ct_bx_srcs(%cb0), ct_ax_srcs(%ca0), common_srcs(%p0)
        : (memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_cpa2_dup = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa2_dup} {
  func.func @test_cp_accum_2_duplicate_outputs(
      %out: memref<1x256xi32>, %cb0: memref<1x256xi32>,
      %ca0: memref<1x256xi32>, %p0: memref<1xi32>) {
    // expected-error @below {{output buffers must be distinct}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum_2'}}
    cheddar_gpu.cp_accum_2 %out, %out, ct_bx_srcs(%cb0), ct_ax_srcs(%ca0),
        common_srcs(%p0)
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_cpa_ct_oor = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_ct_oor} {
  func.func @test_cp_accum_full_ct_prime_offset_exceeds_ct_main(
      %out: memref<2x256xi32>, %c0: memref<3x256xi32>, %p0: memref<2xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) exceeds ct source main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0) <{
      prime_offset = 2 : i64,
      num_aux = 1 : i64
    }> : (memref<2x256xi32>, memref<3x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

#params_cpa_common_oor = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_common_oor} {
  func.func @test_cp_accum_full_common_prime_offset_exceeds_common_main(
      %out: memref<2x256xi32>, %c0: memref<2x256xi32>, %p0: memref<3xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) exceeds common source main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0) <{
      prime_offset = 2 : i64,
      num_aux = 1 : i64
    }> : (memref<2x256xi32>, memref<2x256xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_cpa_shift_alias = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_shift_alias} {
  func.func @test_cp_accum_overlapping_shifted_in_place_ct(
      %buf: memref<4x256xi32>, %p0: memref<2xi32>) {
    // expected-error @below {{overlapping shifted in-place accumulation is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %buf, ct_srcs(%buf), common_srcs(%p0) <{
      out_limb_range = array<i64: 1, 2>,
      prime_offset = 0 : i64
    }> : (memref<4x256xi32>, memref<4x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

#params_cpa_even = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [96], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_even} {
  func.func @test_cp_accum_even_modulus(
      %out: memref<1x256xi32>, %c0: memref<1x256xi32>, %p0: memref<1xi32>) {
    // expected-error @below {{modulus (96) at limb 1 must be odd for Montgomery multiplication}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.cp_accum'}}
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_mul_imag_unit_missing_params(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>, %i_unit: memref<1xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_iu_deg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_deg} {
  func.func @test_mul_imag_unit_degree_mismatch(
      %out: memref<1x128xi32>, %in: memref<1x128xi32>, %i_unit: memref<1xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x128xi32>, memref<1x128xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_iu_word = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_word} {
  func.func @test_mul_imag_unit_word_mismatch(
      %out: memref<1x256xi64>, %in: memref<1x256xi64>, %i_unit: memref<1xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x256xi64>, memref<1x256xi64>, memref<1xi64>) -> ()
    return
  }
}

// -----

#params_iu_layout = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_layout} {
  func.func @test_mul_imag_unit_iunit_non_identity_layout(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>,
      %i_unit: memref<1xi32, strided<[?], offset: ?>>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32, strided<[?], offset: ?>>) -> ()
    return
  }
}

// -----

#params_iu_mem = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_mem} {
  func.func @test_mul_imag_unit_out_non_default_memory_space(
      %out: memref<1x256xi32, 1>, %in: memref<1x256xi32, 1>,
      %i_unit: memref<1xi32>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x256xi32, 1>, memref<1x256xi32, 1>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_iu_cnt = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_cnt} {
  func.func @test_mul_imag_unit_limb_count_mismatch(
      %out: memref<2x256xi32>, %in: memref<2x256xi32>, %i_unit: memref<2xi32>) {
    // expected-error @below {{mul_imag_unit limb count mismatch}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit <{
      in_limb_range = array<i64: 0, 1>,
      out_limb_range = array<i64: 0, 2>
    }> : (memref<2x256xi32>, memref<2x256xi32>, memref<2xi32>) -> ()
    return
  }
}

// -----

#params_iu_main = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257, 259], level_config = [[[1 : i32, 1 : i32]]], alpha = 2, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_main} {
  func.func @test_mul_imag_unit_main_limbs_exceed(
      %out: memref<4x256xi32>, %in: memref<4x256xi32>, %i_unit: memref<4xi32>) {
    // expected-error @below {{main limb count (4) exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<4x256xi32>, memref<4x256xi32>, memref<4xi32>) -> ()
    return
  }
}

// -----

#params_iu_poff = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_poff} {
  func.func @test_mul_imag_unit_out_limb_range_exceeds_main(
      %out: memref<3x256xi32>, %in: memref<3x256xi32>, %i_unit: memref<3xi32>) {
    // expected-error @below {{out_limb_range [2, 1] exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit <{
      in_limb_range = array<i64: 0, 1>,
      out_limb_range = array<i64: 2, 1>
    }> : (memref<3x256xi32>, memref<3x256xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_iu_alias = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_alias} {
  func.func @test_mul_imag_unit_overlapping_shifted_in_place(
      %buf: memref<3x256xi32>, %i_unit: memref<3xi32>) {
    // expected-error @below {{overlapping shifted in-place mul_imag_unit is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %buf, %buf, %i_unit <{
      in_limb_range = array<i64: 0, 2>,
      out_limb_range = array<i64: 1, 2>
    }> : (memref<3x256xi32>, memref<3x256xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_iu_grid = #cheddar_gpu.params<word = 32, log_n = 6, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_grid} {
  func.func @test_mul_imag_unit_grid_truncation(
      %out: memref<1x64xi32>, %in: memref<1x64xi32>, %i_unit: memref<1xi32>) {
    // expected-error @below {{total threads (64) must be positive and divisible by block dimension (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x64xi32>, memref<1x64xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

#params_iu_even = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [96], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iu_even} {
  func.func @test_mul_imag_unit_even_modulus(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>, %i_unit: memref<1xi32>) {
    // expected-error @below {{modulus (96) at limb 1 must be odd for Montgomery multiplication}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mul_imag_unit'}}
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<1x256xi32>, memref<1x256xi32>, memref<1xi32>) -> ()
    return
  }
}

// -----

module {
  func.func @test_mod_up_to_max_missing_params(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{missing cheddar_gpu.params on module}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_deg = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_deg} {
  func.func @test_mod_up_to_max_degree_mismatch(
      %out: memref<1x128xi32>, %in: memref<1x128xi32>) {
    // expected-error @below {{operand degree (128) does not match module params degree (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x128xi32>, memref<1x128xi32>) -> ()
    return
  }
}

// -----

#params_mutm_word = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_word} {
  func.func @test_mod_up_to_max_word_mismatch(
      %out: memref<1x256xi64>, %in: memref<1x256xi64>) {
    // expected-error @below {{operand bitwidth (64) does not match module params word (32)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x256xi64>, memref<1x256xi64>) -> ()
    return
  }
}

// -----

#params_mutm_layout = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_layout} {
  func.func @test_mod_up_to_max_non_identity_layout(
      %out: memref<1x256xi32, strided<[?, ?], offset: ?>>,
      %in: memref<1x256xi32>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x256xi32, strided<[?, ?], offset: ?>>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_mem = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_mem} {
  func.func @test_mod_up_to_max_in_non_default_memory_space(
      %out: memref<1x256xi32>, %in: memref<1x256xi32, 1>) {
    // expected-error @below {{requires operands with an identity layout in the default memory space}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x256xi32>, memref<1x256xi32, 1>) -> ()
    return
  }
}

// -----

#params_mutm_aux = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_aux} {
  func.func @test_mod_up_to_max_num_aux_exceeds_alpha(
      %out: memref<2x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{num_aux (2) exceeds module params aux limb count (1)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in <{
      num_aux = 2 : i64
    }> : (memref<2x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_main = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_main} {
  func.func @test_mod_up_to_max_main_limbs_exceed(
      %out: memref<3x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{main limb count (3) exceeds module params ter + main limb count (2)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<3x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_poff = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_poff} {
  func.func @test_mod_up_to_max_prime_offset_out_of_range(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{prime_offset (2) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in <{
      prime_offset = 2 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_ovf = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_ovf} {
  func.func @test_mod_up_to_max_prime_offset_overflow(
      %out: memref<1x256xi32>, %in: memref<1x256xi32>) {
    // expected-error @below {{prime_offset (9223372036854775807) + main limb count (1) out of range [0, 2]}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in <{
      prime_offset = 9223372036854775807 : i64
    }> : (memref<1x256xi32>, memref<1x256xi32>) -> ()
    return
  }
}

// -----

#params_mutm_grid = #cheddar_gpu.params<word = 32, log_n = 6, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_grid} {
  func.func @test_mod_up_to_max_grid_truncation(
      %out: memref<1x64xi32>, %in: memref<1x64xi32>) {
    // expected-error @below {{total threads (64) must be positive and divisible by block dimension (256)}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<1x64xi32>, memref<1x64xi32>) -> ()
    return
  }
}

// -----

#params_mutm_alias = #cheddar_gpu.params<word = 32, log_n = 8, ter = [17], main = [97], aux = [257], level_config = [[[1 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_alias} {
  func.func @test_mod_up_to_max_in_place_overlapping_limb0(
      %buf: memref<2x256xi32>) {
    // expected-error @below {{in-place mod_up_to_max overlapping limb 0 is not supported}}
    // expected-error @below {{failed to legalize operation 'cheddar_gpu.mod_up_to_max'}}
    cheddar_gpu.mod_up_to_max %buf, %buf
        : (memref<2x256xi32>, memref<2x256xi32>) -> ()
    return
  }
}
