// RUN: heir-opt --cerium-gpu-workspace-arena --split-input-file %s | FileCheck %s

// Standalone pass invocation stamps alignment = 64 on unaligned allocs and
// places them into the function's workspace arena.
// CHECK-LABEL: func.func @unaligned_alloc_arena
// CHECK-SAME: (%[[WS:.*]]: memref<256xi8>, %[[ARG:.*]]: memref<2x16xi32>)
// CHECK-SAME: cerium_gpu.workspace_bytes = 256 : i64
// CHECK-NOT: memref.alloc
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[VIEW:.*]] = memref.view %[[WS]][%[[C0]]][] : memref<256xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[ARG]], %[[ARG]] outs(%[[VIEW]]) <limb_indices = [0, 1]> : memref<2x16xi32>
func.func @unaligned_alloc_arena(%arg0: memref<2x16xi32>) {
  %buf = memref.alloc() : memref<2x16xi32>
  cerium_gpu.add %arg0, %arg0 outs(%buf) <limb_indices = [0, 1]> : memref<2x16xi32>
  memref.dealloc %buf : memref<2x16xi32>
  return
}

// -----

// Multi-region structured control flow (scf.if): a buffer allocated in the
// entry block with a use inside a child region after a call must be treated
// as live across the call so the callee gets a non-overlapping frame offset.
module {
  func.func private @callee(%x: memref<2x16xi32>) {
    %tmp = memref.alloc() : memref<2x16xi32>
    cerium_gpu.add %x, %x outs(%tmp) <limb_indices = [0, 1]> : memref<2x16xi32>
    memref.dealloc %tmp : memref<2x16xi32>
    return
  }

  // CHECK-LABEL: func.func @caller_scf_if_live_across_call
  // CHECK-SAME: cerium_gpu.workspace_bytes = 512 : i64
  // CHECK: %[[OFF:.*]] = arith.constant 256 : index
  // CHECK: %[[SUBWS:.*]] = memref.view %{{.*}}[%[[OFF]]][] : memref<512xi8> to memref<256xi8>
  // CHECK: call @callee(%[[SUBWS]], %{{.*}})
  func.func @caller_scf_if_live_across_call(%x: memref<2x16xi32>, %cond: i1) -> i32 {
    %live = memref.alloc() : memref<2x16xi32>
    cerium_gpu.add %x, %x outs(%live) <limb_indices = [0, 1]> : memref<2x16xi32>
    func.call @callee(%x) : (memref<2x16xi32>) -> ()
    %res = scf.if %cond -> (i32) {
      %c0 = arith.constant 0 : index
      %v1 = memref.load %live[%c0, %c0] : memref<2x16xi32>
      scf.yield %v1 : i32
    } else {
      %c1 = arith.constant 0 : i32
      scf.yield %c1 : i32
    }
    memref.dealloc %live : memref<2x16xi32>
    return %res : i32
  }
}
