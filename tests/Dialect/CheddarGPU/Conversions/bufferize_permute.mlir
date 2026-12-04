// RUN: heir-opt %s --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s

// cheddar_gpu.permute reads other coefficients than the one it writes, so it
// must not bufferize in place.

// With a distinct init and input, the init is written directly.
// CHECK: func.func @test_permute
// CHECK-SAME: (%[[OUT:.*]]: memref<4x65536xi32>, %[[IN:.*]]: memref<4x65536xi32>)
// CHECK-NOT: memref.alloc
// CHECK: cheddar_gpu.permute %[[OUT]], %[[IN]]
// CHECK: return %[[OUT]]
func.func @test_permute(%out: tensor<4x65536xi32>, %in: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
  %0 = cheddar_gpu.permute %out, %in <{
    galois = 5 : i64
  }> : tensor<4x65536xi32> -> tensor<4x65536xi32>
  return %0 : tensor<4x65536xi32>
}

// With the same tensor as init and input, the result gets a new buffer. No
// copy is needed because permute does not read its init.
// CHECK: func.func @test_permute_same_value
// CHECK-SAME: (%[[IN:.*]]: memref<4x65536xi32>)
// CHECK: %[[OUT:.*]] = memref.alloc()
// CHECK-NOT: memref.copy
// CHECK: cheddar_gpu.permute %[[OUT]], %[[IN]]
// CHECK: return %[[OUT]]
func.func @test_permute_same_value(%in: tensor<4x65536xi32>) -> tensor<4x65536xi32> {
  %0 = cheddar_gpu.permute %in, %in <{
    galois = 5 : i64
  }> : tensor<4x65536xi32> -> tensor<4x65536xi32>
  return %0 : tensor<4x65536xi32>
}
