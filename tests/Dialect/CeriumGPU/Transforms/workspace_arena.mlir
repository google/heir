// RUN: heir-opt --cerium-gpu-bufferize --split-input-file %s | FileCheck %s

// 1. Single function with temporary buffers:
// - external-workspace-arena=true (default) prepends %arg0 : memref<S_total x i8>
// - zero memref.alloc / memref.dealloc
// - attaches cerium_gpu.workspace_bytes attribute
// - emits @__cerium_workspace_bytes_<fn>() -> i64 query helper
//
// CHECK-LABEL: func.func @single_func_temp_arena
// CHECK-SAME: (%[[ARENA:.*]]: memref<512xi8>, %[[A:.*]]: memref<2x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[C:.*]]: memref<2x16xi32>, %[[D:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-SAME: attributes {cerium_gpu.workspace_bytes = 512 : i64}
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: memref.view %[[ARENA]][%{{.*}}][] : memref<512xi8> to memref<2x16xi32>
//
// CHECK-LABEL: func.func @__cerium_workspace_bytes_single_func_temp_arena() -> i64
// CHECK-SAME: attributes {llvm.emit_c_interface}
// CHECK: %[[C512:.*]] = arith.constant 512 : i64
// CHECK: return %[[C512]] : i64
func.func @single_func_temp_arena(
    %a: tensor<2x16xi32>,
    %b: tensor<2x16xi32>,
    %c: tensor<2x16xi32>,
    %d: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %t1 = cerium_gpu.add %c, %d outs(%e1) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %t2 = cerium_gpu.add %t0, %a outs(%e2) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %t3 = cerium_gpu.add %t1, %t2 outs(%e3) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %res = cerium_gpu.add %t2, %t3 outs(%e4) : tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// 2. Zero-alloc leaf function keeps its signature untouched (no dummy 0-byte
// workspace argument and no __cerium_workspace_bytes_* helper).
// CHECK-LABEL: func.func @zero_alloc_leaf
// CHECK-SAME: (%[[LHS:.*]]: memref<4x16xi32>, %[[RHS:.*]]: memref<4x16xi32>, %[[OUT:.*]]: memref<4x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK-NOT: __cerium_workspace_bytes_zero_alloc_leaf
// CHECK: cerium_gpu.add %[[LHS]], %[[RHS]] outs(%[[OUT]]) : memref<4x16xi32>
// CHECK-NEXT: return
func.func @zero_alloc_leaf(%lhs: tensor<4x16xi32>, %rhs: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %e = tensor.empty() : tensor<4x16xi32>
  %res = cerium_gpu.add %lhs, %rhs outs(%e) : tensor<4x16xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// -----

// 3. Multi-function call graph with sequential calls + live caller buffers:
// - @helper_a uses 2x32xi32 temp (256B -> aligned 256B).
// - @helper_b uses 2x64xi32 temp (512B -> aligned 512B).
// - @caller holds live buffer %live (2x16xi32 = 128B) across @helper_a, then
//   passes %out_a (128B) + %live (128B) after @helper_a; both @helper_a and
//   @helper_b reuse workspace bytes sequentially starting above live caller
//   buffers (no memref.alloc / memref.dealloc anywhere!).
//
// CHECK-LABEL: func.func private @helper_a
// CHECK-SAME: (%[[HA_ARENA:.*]]: memref<256xi8>, %[[HA_X:.*]]: memref<2x32xi32>, %[[HA_OUT:.*]]: memref<2x32xi32> {bufferize.result})
// CHECK-SAME: attributes {cerium_gpu.workspace_bytes = 256 : i64}
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: %[[HA_V:.*]] = memref.view %[[HA_ARENA]][%{{.*}}][] : memref<256xi8> to memref<2x32xi32>
// CHECK: cerium_gpu.ntt %[[HA_X]] outs(%[[HA_V]])
// CHECK: cerium_gpu.ntt %[[HA_V]] outs(%[[HA_OUT]])
//
// CHECK-LABEL: func.func private @helper_b
// CHECK-SAME: (%[[HB_ARENA:.*]]: memref<512xi8>, %[[HB_X:.*]]: memref<2x64xi32>, %[[HB_OUT:.*]]: memref<2x64xi32> {bufferize.result})
// CHECK-SAME: attributes {cerium_gpu.workspace_bytes = 512 : i64}
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
//
// CHECK-LABEL: func.func @caller_seq
// CHECK-SAME: (%[[C_ARENA:.*]]: memref<1024xi8>,
// CHECK-SAME: attributes {cerium_gpu.workspace_bytes = 1024 : i64}
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: %[[CA_SLICE:.*]] = memref.view %[[C_ARENA]][%{{.*}}][] : memref<1024xi8> to memref<256xi8>
// CHECK: call @helper_a(%[[CA_SLICE]],
// CHECK: %[[CB_SLICE:.*]] = memref.view %[[C_ARENA]][%{{.*}}][] : memref<1024xi8> to memref<512xi8>
// CHECK: call @helper_b(%[[CB_SLICE]],
//
// CHECK-LABEL: func.func @__cerium_workspace_bytes_caller_seq() -> i64
// CHECK-SAME: attributes {llvm.emit_c_interface}
// CHECK: %[[C1024:.*]] = arith.constant 1024 : i64
// CHECK: return %[[C1024]] : i64
module {
  func.func private @helper_a(%x: tensor<2x32xi32>) -> tensor<2x32xi32> {
    %e0 = tensor.empty() : tensor<2x32xi32>
    %n0 = cerium_gpu.ntt %x outs(%e0) <limb_indices = [0, 1]> : tensor<2x32xi32>, tensor<2x32xi32> -> tensor<2x32xi32>
    %e1 = tensor.empty() : tensor<2x32xi32>
    %n1 = cerium_gpu.ntt %n0 outs(%e1) <limb_indices = [0, 1]> : tensor<2x32xi32>, tensor<2x32xi32> -> tensor<2x32xi32>
    return %n1 : tensor<2x32xi32>
  }

  func.func private @helper_b(%x: tensor<2x64xi32>) -> tensor<2x64xi32> {
    %e0 = tensor.empty() : tensor<2x64xi32>
    %n0 = cerium_gpu.ntt %x outs(%e0) <limb_indices = [0, 1]> : tensor<2x64xi32>, tensor<2x64xi32> -> tensor<2x64xi32>
    %e1 = tensor.empty() : tensor<2x64xi32>
    %n1 = cerium_gpu.ntt %n0 outs(%e1) <limb_indices = [0, 1]> : tensor<2x64xi32>, tensor<2x64xi32> -> tensor<2x64xi32>
    return %n1 : tensor<2x64xi32>
  }

  func.func @caller_seq(%a: tensor<2x32xi32>, %b: tensor<2x64xi32>) -> (tensor<2x32xi32>, tensor<2x64xi32>) {
    %e_live = tensor.empty() : tensor<2x32xi32>
    %live = cerium_gpu.ntt %a outs(%e_live) <limb_indices = [0, 1]> : tensor<2x32xi32>, tensor<2x32xi32> -> tensor<2x32xi32>
    %ra = func.call @helper_a(%a) : (tensor<2x32xi32>) -> tensor<2x32xi32>
    %e_sum = tensor.empty() : tensor<2x32xi32>
    %sum = cerium_gpu.add %ra, %live outs(%e_sum) : tensor<2x32xi32> -> tensor<2x32xi32>
    %rb = func.call @helper_b(%b) : (tensor<2x64xi32>) -> tensor<2x64xi32>
    return %sum, %rb : tensor<2x32xi32>, tensor<2x64xi32>
  }
}
