// RUN: heir-translate --emit-metadata %s | FileCheck %s

module {
  func.func @predict(
      %arg0: !secret.secret<tensor<1x4xf32>>,
      %arg1: f32 {secret.secret},
      %arg2: memref<2x3xf32>) -> !secret.secret<tensor<1x4xf32>>
      attributes {heir.interface = {func_name = "predict", input_types = [tensor<1x4xf32>, f32, memref<2x3xf32>], result_types = [tensor<1x4xf32>], roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x4xf32>>
  }

  func.func @predict__encrypt__arg0(%arg0: tensor<1x4xf32>) -> !secret.secret<tensor<1x4xf32>>
      attributes {heir.interface = {func_name = "predict", index = 0 : i64, roles = ["client.encrypt"]}} {
    %0 = secret.conceal %arg0 : tensor<1x4xf32> -> !secret.secret<tensor<1x4xf32>>
    return %0 : !secret.secret<tensor<1x4xf32>>
  }

  func.func @predict__decrypt__result0(%arg0: !secret.secret<tensor<1x4xf32>>) -> tensor<1x4xf32>
      attributes {heir.interface = {func_name = "predict", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x4xf32>> -> tensor<1x4xf32>
    return %0 : tensor<1x4xf32>
  }
}

// CHECK:      "functions": [
// CHECK:        "interface": {
// CHECK-NEXT:     "func_name": "predict",
// CHECK-NEXT:     "input_types": [
// CHECK:            "tensor": {
// CHECK:              "float": {
// CHECK-NEXT:           "width": 32
// CHECK:          "roles": [
// CHECK-NEXT:       "entry",
// CHECK-NEXT:       "server.evaluate"
// CHECK-NEXT:     ]
// CHECK:        "name": "predict",
// CHECK-NEXT:   "params": [
// CHECK-NEXT:     {
// CHECK-NEXT:       "index": 0,
// CHECK-NEXT:       "secret": true,
// CHECK-NEXT:       "type": {
// CHECK-NEXT:         "tensor": {
// CHECK-NEXT:           "element_type": {
// CHECK-NEXT:             "float": {
// CHECK-NEXT:               "width": 32
// CHECK:              "shape": [
// CHECK-NEXT:             1,
// CHECK-NEXT:             4
// CHECK:          {
// CHECK-NEXT:       "index": 1,
// CHECK-NEXT:       "secret": true,
// CHECK-NEXT:       "type": {
// CHECK-NEXT:         "float": {
// CHECK-NEXT:           "width": 32
// CHECK:          {
// CHECK-NEXT:       "index": 2,
// CHECK-NEXT:       "type": {
// CHECK-NEXT:         "memref": {
// CHECK-NEXT:           "element_type": {
// CHECK-NEXT:             "float": {
// CHECK-NEXT:               "width": 32
// CHECK:        "return_types": [
// CHECK-NEXT:     {
// CHECK-NEXT:       "tensor": {
// CHECK:        "interface": {
// CHECK-NEXT:     "func_name": "predict",
// CHECK-NEXT:     "index": 0,
// CHECK-NEXT:     "roles": [
// CHECK-NEXT:       "client.encrypt"
// CHECK:        "name": "predict__encrypt__arg0",
// CHECK:        "interface": {
// CHECK-NEXT:     "func_name": "predict",
// CHECK-NEXT:     "index": 0,
// CHECK-NEXT:     "roles": [
// CHECK-NEXT:       "client.decrypt"
// CHECK:        "name": "predict__decrypt__result0",
