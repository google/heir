// RUN: heir-opt --split-input-file --generate-param-ckks=first-mod-bits=0 %s | FileCheck %s

// Empty integer DenseElementsAttr must not crash RangeAnalysis.
// CHECK: #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{15}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @empty_int_dense(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %empty = arith.constant dense<> : tensor<0xi32>
    %0 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: f32):
      %1 = arith.addf %input0, %input0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %1 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<f32>
  }
}

// -----

// Negative values in integer DenseElementsAttr should use abs(), not clearSignBit()
// (which turned -1 into INT32_MAX).
// %input0 has range 1, %cst has range 2 -> addi range is 3 (log2 ~ 1.58 -> ceil = 2 -> extraBits = 4 -> firstModBits = 49, 15 digits).
// CHECK: #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{15}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @neg_int_dense(%arg0: !secret.secret<tensor<2xi32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<tensor<2xi32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %cst = arith.constant dense<[-1, -2]> : tensor<2xi32>
    %0 = mgmt.init %cst {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<2xi32>
    %1 = secret.generic(%arg0: !secret.secret<tensor<2xi32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: tensor<2xi32>):
      %2 = arith.addi %input0, %0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : tensor<2xi32>
      secret.yield %2 : tensor<2xi32>
    } -> (!secret.secret<tensor<2xi32>> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %1 : !secret.secret<tensor<2xi32>>
  }
}

// -----

// Wide (>64-bit) integer and INT64_MIN constants must not trigger UB or assertions.
// CHECK: #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{15}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @wide_and_min_int(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %min64 = arith.constant -9223372036854775808 : i64
    %wide = arith.constant -42 : i128
    %0 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: f32):
      %1 = arith.addf %input0, %input0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %1 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<f32>
  }
}

// -----

// f128 DenseElementsAttr must not assert in APFloat::convertToDouble().
// CHECK: #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{15}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @f128_dense(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %f128 = arith.constant dense<[1.0, -4.0]> : tensor<2xf128>
    %0 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: f32):
      %1 = arith.addf %input0, %input0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %1 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<f32>
  }
}
