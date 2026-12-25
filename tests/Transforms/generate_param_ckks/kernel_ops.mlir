// RUN: heir-opt --split-input-file --generate-param-ckks=first-mod-bits=0 %s | FileCheck %s

// kernel.eval_chebyshev: sum(|c_k|) = 512 + 512 + 256 = 1280.
// log2(1280) ~ 10.32 -> ceil = 11 -> extraBits = 13 -> firstModBits = 45 + 13 = 58 (18 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{18}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @eval_chebyshev(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %0 = secret.generic(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<4xf32>):
      %1 = kernel.eval_chebyshev %input0 <coefficients = [-512.0 : f64, 512.0 : f64, 256.0 : f64]> {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<4xf32> -> tensor<4xf32>
      secret.yield %1 : tensor<4xf32>
    } -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<tensor<4xf32>>
  }
}

// -----

// kernel.linear_transform with constant diagonals and source_row_indices.
// Active rows are 0 and 1 (row 2 is unused).
// Max column L1 norm = max(|100| + |-100|, |1| + |2|) = 200.
// input range = 1 -> output range = 200 -> log2(200) ~ 7.64 -> ceil = 8 -> extraBits = 10 -> firstModBits = 55 (17 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{17}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @linear_transform_const(%arg0: !secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %diags = arith.constant dense<[[100.0, 1.0], [-100.0, 2.0], [99999.0, 99999.0]]> : tensor<3x2xf32>
    %0 = secret.generic(%arg0: !secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<2xf32>):
      %1 = kernel.linear_transform %input0, %diags <diagonal_indices = [0, 1], source_row_indices = [0, 1]> {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<2xf32>, tensor<3x2xf32> -> tensor<2xf32>
      secret.yield %1 : tensor<2xf32>
    } -> (!secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<tensor<2xf32>>
  }
}

// -----

// kernel.linear_transform with non-constant diagonals (fallback: numDiags * range(diags) * range(input)).
// 4 diagonals, diags range = 256, input range = 1 -> output range = 4 * 256 * 1 = 1024.
// log2(1024) = 10 -> extraBits = 12 -> firstModBits = 57 (18 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{18}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @linear_transform_dynamic(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}, %arg1: tensor<4x4xf32>) -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %c256 = arith.constant dense<256.0> : tensor<4x4xf32>
    %diags = arith.mulf %arg1, %c256 : tensor<4x4xf32>
    %0 = secret.generic(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<4xf32>):
      %1 = kernel.linear_transform %input0, %diags <diagonal_indices = [0, 1, 2, 3]> {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<4xf32>, tensor<4x4xf32> -> tensor<4xf32>
      secret.yield %1 : tensor<4xf32>
    } -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<tensor<4xf32>>
  }
}

// -----

// kernel.prepare_linear_transform + kernel.apply_linear_transform.
// Max column L1 norm = |512| + |-512| = 1024.
// input range = 1 -> output range = 1024 -> log2(1024) = 10 -> extraBits = 12 -> firstModBits = 57 (18 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{18}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @prepare_and_apply_linear_transform(%arg0: !secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %diags = arith.constant dense<[[512.0, 0.0], [-512.0, 0.0]]> : tensor<2x2xf32>
    %prepared = kernel.prepare_linear_transform %diags <diagonal_indices = [0, 1]> : tensor<2x2xf32> -> !kernel.prepared_linear_transform<level = 0, slots = 2, log_bsgs_ratio = 0>
    %0 = secret.generic(%arg0: !secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<2xf32>):
      %1 = kernel.apply_linear_transform %input0, %prepared {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<2xf32>, !kernel.prepared_linear_transform<level = 0, slots = 2, log_bsgs_ratio = 0> -> tensor<2xf32>
      secret.yield %1 : tensor<2xf32>
    } -> (!secret.secret<tensor<2xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<tensor<2xf32>>
  }
}

// -----

// kernel.eval_chebyshev with p(x) = 260*T_1(x) - 260*T_3(x).
// L1 bound sum(|c_k|) = 520 would require 57 bits (18 digits), whereas the
// exact max on [-1, 1] is ~400.3 -> ceil(log2(400.3)) + 2 = 11 -> firstModBits = 56 (17 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{17}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @eval_chebyshev_tight_bound(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %0 = secret.generic(%arg0: !secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<4xf32>):
      %1 = kernel.eval_chebyshev %input0 <coefficients = [0.0 : f64, 260.0 : f64, 0.0 : f64, -260.0 : f64]> {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<4xf32> -> tensor<4xf32>
      secret.yield %1 : tensor<4xf32>
    } -> (!secret.secret<tensor<4xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<tensor<4xf32>>
  }
}
