// RUN: heir-opt --split-input-file --generate-param-ckks=first-mod-bits=0 %s | FileCheck %s

// %input0 has range 1, %cst has range 1024 -> subf range is 1025 (log2 ~ 10.001).
// extraBits = ceil(10.001) + 2 = 13, so firstModBits = 45 + 13 = 58.
// A 58-bit prime is in [2^57, 2^58), i.e., ~1.44e17 to ~2.88e17 (18 digits).
// Without SubFOp support, RangeAnalysis falls back to operand 0 (range 1 -> 47-bit prime, 15 digits).
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{18}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @subf(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %cst = arith.constant 1024.0 : f32
    %0 = mgmt.init %cst {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
    %1 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: f32):
      %2 = arith.subf %input0, %0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %2 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %1 : !secret.secret<f32>
  }
}

// -----

// %input0 has range 1, %c1024 has range 1024 -> subi range is 1025 (log2 ~ 10.001).
// extraBits = ceil(10.001) + 2 = 13, so firstModBits = 45 + 13 = 58.
// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{18}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @subi(%arg0: !secret.secret<i32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<i32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %c1024 = arith.constant 1024 : i32
    %0 = mgmt.init %c1024 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : i32
    %1 = secret.generic(%arg0: !secret.secret<i32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: i32):
      %2 = arith.subi %input0, %0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : i32
      secret.yield %2 : i32
    } -> (!secret.secret<i32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %1 : !secret.secret<i32>
  }
}
