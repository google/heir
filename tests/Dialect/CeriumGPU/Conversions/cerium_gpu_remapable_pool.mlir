// RUN: heir-opt --cerium-gpu-bufferize --cerium-gpu-to-gpu --split-input-file %s | FileCheck %s

// O6 Gap 7: Double-indirect remapable weight pool lowering + async stream.
#params_remapable = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_remapable} {
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_pool_slot(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_offset_10(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_offset_11(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_offset_12(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_active_stream() {addr_space = 0 : i32} : !llvm.ptr
  // CHECK: gpu.module @cerium_kernels
  // CHECK: gpu.func @cerium_gpu_mul_plain_deg16_rm01_
  // CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %[[SLOT:.*]]: !llvm.ptr, %[[POFF:.*]]: i32, %[[OFF:.*]]: i64) kernel
  // CHECK: %[[BASE:.*]] = llvm.inline_asm has_side_effects "ld.global.u64 $0, [$1];", "=l,l"
  // CHECK: llvm.getelementptr inbounds %[[BASE]][%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  // CHECK: gpu.func @cerium_gpu_add_scalar_deg16_rm0_1
  // CHECK: llvm.inline_asm has_side_effects "ld.global.u64 $0, [$1];", "=l,l"
  // CHECK: gpu.func @cerium_gpu_batched_fused_
  // CHECK: llvm.inline_asm has_side_effects "ld.global.u64 $0, [$1];", "=l,l"
  // CHECK-LABEL: func.func @remapable_pool_lowering
  // CHECK-NOT: cerium_gpu.load_plain
  // CHECK: llvm.mlir.addressof @__cerium_active_stream
  // CHECK: llvm.mlir.addressof @__cerium_remapable_pool_slot
  // CHECK: llvm.mlir.addressof @__cerium_remapable_offset_10
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_plain_deg16_rm01_
  // CHECK: llvm.mlir.addressof @__cerium_remapable_offset_11
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_add_scalar_deg16_rm0_1
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_fused_
  // CHECK-LABEL: func.func @__cerium_set_remapable_pool_slot
  // CHECK-SAME: (%{{.*}}: i64) attributes {llvm.emit_c_interface}
  // CHECK-LABEL: func.func @__cerium_register_remapable_plain_offset
  // CHECK-SAME: (%{{.*}}: i32, %{{.*}}: i64) attributes {llvm.emit_c_interface}
  // CHECK-LABEL: func.func @__cerium_set_stream
  // CHECK-SAME: (%{{.*}}: i64) attributes {llvm.emit_c_interface}
  func.func @remapable_pool_lowering(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>,
      %o0: memref<2x16xi32>, %o1: memref<2x16xi32>,
      %o2: memref<1x16xi32>, %o3: memref<1x16xi32>) {
    %pt = cerium_gpu.load_plain <plain_id = 10, pool = "remapable"> : memref<2x16xi32>
    %sc = cerium_gpu.load_plain <plain_id = 11, pool = "remapable"> : memref<2xi32>
    cerium_gpu.mul_plain %a, %pt outs(%o0) : memref<2x16xi32>
    cerium_gpu.add_scalar %b, %sc outs(%o1) : memref<2x16xi32>, memref<2xi32>
    %a_hi = memref.subview %a[0, 0] [1, 16] [1, 1] : memref<2x16xi32> to memref<1x16xi32, strided<[16, 1]>>
    %a_lo = memref.subview %a[1, 0] [1, 16] [1, 1] : memref<2x16xi32> to memref<1x16xi32, strided<[16, 1], offset: 16>>
    %pt_hi = cerium_gpu.load_plain <plain_id = 12, pool = "remapable"> : memref<1x16xi32>
    %pt_lo = cerium_gpu.load_plain <plain_id = 13, pool = "pinned"> : memref<1x16xi32>
    cerium_gpu.batched_fused ins(%a_hi, %pt_hi, %a_lo, %pt_lo : memref<1x16xi32, strided<[16, 1]>>, memref<1x16xi32>, memref<1x16xi32, strided<[16, 1], offset: 16>>, memref<1x16xi32>) outs(%o2, %o3 : memref<1x16xi32>, memref<1x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1>], num_inputs_per_op = 2, num_outputs_per_op = 1> {
    ^bb0(%vx: i32, %vp: i32):
      %m = cerium_gpu.mul_lazy %vx, %vp : (i32, i32) -> i64
      %r = cerium_gpu.barrett_reduce %m : i64 -> i32
      cerium_gpu.yield %r : i32
    }
    return
  }
}

// -----

// Tensor-mode load_plain with pool = "remapable" survives bufferization.
#params_tensor_rm = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_tensor_rm} {
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_pool_slot(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_remapable_offset_7(0 : i64)
  // CHECK: gpu.func @cerium_gpu_mul_plain_deg16_rm01_
  // CHECK-LABEL: func.func @tensor_remapable_bufferize_and_lower
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_plain_deg16_rm01_
  func.func @tensor_remapable_bufferize_and_lower(
      %a: tensor<2x16xi32>, %out: tensor<2x16xi32>) -> tensor<2x16xi32> {
    %pt = cerium_gpu.load_plain <plain_id = 7, pool = "remapable"> : tensor<2x16xi32>
    %res = cerium_gpu.mul_plain %a, %pt outs(%out) : tensor<2x16xi32> -> tensor<2x16xi32>
    return %res : tensor<2x16xi32>
  }
}
