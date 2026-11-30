// RUN: heir-opt --cerium-gpu-bufferize=external-workspace-arena=false %s | FileCheck %s

// 1. Single cerium_gpu.add on tensors: lowers cleanly to memref DPS with
// caller-provided out-param and zero extra memref.alloc or memref.copy.
// CHECK-LABEL: func.func @single_add
// CHECK-SAME: (%[[LHS:.*]]: memref<4x16xi32>, %[[RHS:.*]]: memref<4x16xi32>, %[[OUT:.*]]: memref<4x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK-NOT: memref.dealloc
// CHECK: cerium_gpu.add %[[LHS]], %[[RHS]] outs(%[[OUT]]) : memref<4x16xi32>
// CHECK-NEXT: return
func.func @single_add(%lhs: tensor<4x16xi32>, %rhs: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %empty = tensor.empty() : tensor<4x16xi32>
  %res = cerium_gpu.add %lhs, %rhs outs(%empty) : tensor<4x16xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// 2. Chain of 3 cerium_gpu.add ops reusing destination in-place:
// t0 = add(a, b, outs(empty)); t1 = add(t0, c, outs(t0)); t2 = add(t1, d, outs(t1))
// All 3 reuse the hoisted out-param with zero memref.alloc or memref.copy.
// CHECK-LABEL: func.func @chain_add_inplace
// CHECK-SAME: (%[[A:.*]]: memref<4x16xi32>, %[[B:.*]]: memref<4x16xi32>, %[[C:.*]]: memref<4x16xi32>, %[[D:.*]]: memref<4x16xi32>, %[[OUT:.*]]: memref<4x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: cerium_gpu.add %[[A]], %[[B]] outs(%[[OUT]]) : memref<4x16xi32>
// CHECK: cerium_gpu.add %[[OUT]], %[[C]] outs(%[[OUT]]) : memref<4x16xi32>
// CHECK: cerium_gpu.add %[[OUT]], %[[D]] outs(%[[OUT]]) : memref<4x16xi32>
// CHECK-NEXT: return
func.func @chain_add_inplace(
    %a: tensor<4x16xi32>,
    %b: tensor<4x16xi32>,
    %c: tensor<4x16xi32>,
    %d: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %e0 = tensor.empty() : tensor<4x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) : tensor<4x16xi32> -> tensor<4x16xi32>
  %t1 = cerium_gpu.add %t0, %c outs(%t0) : tensor<4x16xi32> -> tensor<4x16xi32>
  %t2 = cerium_gpu.add %t1, %d outs(%t1) : tensor<4x16xi32> -> tensor<4x16xi32>
  return %t2 : tensor<4x16xi32>
}

// 3. Branching multi-temp DAG with distinct empty destinations:
// t0 (2x16xi32 = 128 bytes) and t1 (2x16xi32 = 128 bytes) are live
// simultaneously at t2 = add(t0, a) (2x16xi32 = 128 bytes).
// t0 dies right after t2 (before t3's buffer is allocated).
// StaticMemoryPlannerAnalysis(best-fit) packs all 3 non-out temps into a single
// 384-byte arena (3 * 128 bytes, NOT 4 * 128 = 512 bytes) and reuses t0's
// freed offset for t3, with zero memref.dealloc leaks.
// CHECK-LABEL: func.func @branching_dag_arena_reuse
// CHECK-SAME: (%[[A:.*]]: memref<2x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[C:.*]]: memref<2x16xi32>, %[[D:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<384xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: %[[C0_A:.*]] = arith.constant 0 : index
// CHECK: %[[V0:.*]] = memref.view %[[ARENA]][%[[C0_A]]][] : memref<384xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[A]], %[[B]] outs(%[[V0]])
// CHECK: %[[C128:.*]] = arith.constant 128 : index
// CHECK: %[[V1:.*]] = memref.view %[[ARENA]][%[[C128]]][] : memref<384xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[C]], %[[D]] outs(%[[V1]])
// CHECK: %[[C256:.*]] = arith.constant 256 : index
// CHECK: %[[V2:.*]] = memref.view %[[ARENA]][%[[C256]]][] : memref<384xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[V0]], %[[A]] outs(%[[V2]])
// CHECK: %[[C0_B:.*]] = arith.constant 0 : index
// CHECK: %[[V3:.*]] = memref.view %[[ARENA]][%[[C0_B]]][] : memref<384xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[V1]], %[[V2]] outs(%[[V3]])
// CHECK: cerium_gpu.add %[[V2]], %[[V3]] outs(%[[OUT]]) : memref<2x16xi32>
// CHECK-NEXT: return
func.func @branching_dag_arena_reuse(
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
  // t0 is dead here; t1 and t2 are live. t3's buffer should reuse t0's slot.
  %e3 = tensor.empty() : tensor<2x16xi32>
  %t3 = cerium_gpu.add %t1, %t2 outs(%e3) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %res = cerium_gpu.add %t2, %t3 outs(%e4) : tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// 4. mul_scalar with 1D per-limb scalar tensor bufferizes cleanly in-place.
// CHECK-LABEL: func.func @mul_scalar_inplace
// CHECK-SAME: (%[[SRC:.*]]: memref<4x16xi32>, %[[SCA:.*]]: memref<4xi32>, %[[OUT:.*]]: memref<4x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: cerium_gpu.mul_scalar %[[SRC]], %[[SCA]] outs(%[[OUT]]) : memref<4x16xi32>, memref<4xi32>
// CHECK-NEXT: return
func.func @mul_scalar_inplace(
    %src: tensor<4x16xi32>,
    %scalar: tensor<4xi32>) -> tensor<4x16xi32> {
  %e = tensor.empty() : tensor<4x16xi32>
  %res = cerium_gpu.mul_scalar %src, %scalar outs(%e) : tensor<4x16xi32>, tensor<4xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// 5. fused_kernel with empty tail_rot_steps is elementwise in-place and
// preserves its 1-block region across bufferization.
// CHECK-LABEL: func.func @fused_kernel_inplace
// CHECK-SAME: (%[[A:.*]]: memref<2x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: cerium_gpu.fused_kernel ins(%[[A]], %[[B]] : memref<2x16xi32>, memref<2x16xi32>) outs(%[[OUT]] : memref<2x16xi32>) {
// CHECK-NEXT: ^bb0(%[[VA:.*]]: i32, %[[VB:.*]]: i32):
// CHECK-NEXT:   %[[P:.*]] = cerium_gpu.mul_lazy %[[VA]], %[[VB]] : (i32, i32) -> i64
// CHECK-NEXT:   %[[R:.*]] = cerium_gpu.barrett_reduce %[[P]] : i64 -> i32
// CHECK-NEXT:   cerium_gpu.yield %[[R]] : i32
// CHECK-NEXT: }
// CHECK-NEXT: return
func.func @fused_kernel_inplace(
    %a: tensor<2x16xi32>,
    %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e = tensor.empty() : tensor<2x16xi32>
  %res = cerium_gpu.fused_kernel ins(%a, %b : tensor<2x16xi32>, tensor<2x16xi32>) outs(%e : tensor<2x16xi32>) {
  ^bb0(%va: i32, %vb: i32):
    %p = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %r = cerium_gpu.barrett_reduce %p : i64 -> i32
    cerium_gpu.yield %r : i32
  } -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// 6. fused_kernel with non-empty tail_rot_steps cannot alias its input with
// its output in-place (passing %t0 as both input and out forces a separate
// arena-backed temp buffer instead of in-place reuse).
// CHECK-LABEL: func.func @fused_kernel_tail_rot_no_alias
// CHECK-SAME: (%[[A:.*]]: memref<2x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<128xi8>
// CHECK: %[[VIEW:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[A]], %[[B]] outs(%[[VIEW]]) : memref<2x16xi32>
// CHECK: cerium_gpu.fused_kernel ins(%[[VIEW]] : memref<2x16xi32>) outs(%[[OUT]] : memref<2x16xi32>) <tail_rot_steps = [1]>
// CHECK-NEXT: ^bb0(%[[VA:.*]]: i32):
// CHECK-NEXT:   cerium_gpu.yield %[[VA]] : i32
// CHECK-NEXT: }
// CHECK-NEXT: return
func.func @fused_kernel_tail_rot_no_alias(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) : tensor<2x16xi32> -> tensor<2x16xi32>
  %rot = cerium_gpu.fused_kernel ins(%t0 : tensor<2x16xi32>) outs(%t0 : tensor<2x16xi32>) <tail_rot_steps = [1]> {
  ^bb0(%va: i32):
    cerium_gpu.yield %va : i32
  } -> tensor<2x16xi32>
  return %rot : tensor<2x16xi32>
}

// 7. intt, ntt, and sud are barrier ops (isElementwiseInPlace() == false):
// passing the same tensor as both input and out forces distinct buffers (no
// in-place aliasing across CTAs), and StaticMemoryPlannerAnalysis(best-fit)
// packs temporary buffers cleanly into a single 128-byte arena (2 * 64B).
// CHECK-LABEL: func.func @ntt_intt_sud_no_alias_and_arena_pack
// CHECK-SAME: (%[[SRC:.*]]: memref<4x16xi32>, %[[OUT:.*]]: memref<3x16xi32> {bufferize.result})
// CHECK-DAG: %[[DROP_SLICE:.*]] = memref.subview %[[SRC]][3, 0] [1, 16] [1, 1] : memref<4x16xi32> to memref<1x16xi32, strided<[16, 1], offset: 48>>
// CHECK-DAG: %[[BASE_SLICE:.*]] = memref.subview %[[SRC]][0, 0] [3, 16] [1, 1] : memref<4x16xi32> to memref<3x16xi32, strided<[16, 1]>>
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<128xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: %[[V_DROP:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<1x16xi32>
// CHECK: cerium_gpu.intt %{{.*}} outs(%{{.*}}) <limb_indices = [3]> : memref<1x16xi32, strided<[?, ?], offset: ?>>, memref<1x16xi32, strided<[?, ?], offset: ?>>
// CHECK: %[[V_NTT:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<1x16xi32>
// CHECK: cerium_gpu.ntt %[[V_DROP]] outs(%[[V_NTT]]) <limb_indices = [3]> : memref<1x16xi32>, memref<1x16xi32>
// CHECK: cerium_gpu.sud %{{.*}}, %[[V_NTT]] outs(%{{.*}}) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : memref<3x16xi32, strided<[?, ?], offset: ?>>, memref<1x16xi32>, memref<3x16xi32, strided<[?, ?], offset: ?>>
// CHECK-NEXT: return
func.func @ntt_intt_sud_no_alias_and_arena_pack(%src: tensor<4x16xi32>) -> tensor<3x16xi32> {
  %drop = tensor.extract_slice %src[3, 0] [1, 16] [1, 1] : tensor<4x16xi32> to tensor<1x16xi32>
  %base = tensor.extract_slice %src[0, 0] [3, 16] [1, 1] : tensor<4x16xi32> to tensor<3x16xi32>
  %e_drop = tensor.empty() : tensor<1x16xi32>
  %intt = cerium_gpu.intt %drop outs(%e_drop) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  // Pass %intt as BOTH input and out to prove ntt does NOT alias in-place.
  %ntt = cerium_gpu.ntt %intt outs(%intt) <limb_indices = [3]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %e_out = tensor.empty() : tensor<3x16xi32>
  %res = cerium_gpu.sud %base, %ntt outs(%e_out) <dropped_limb_index = 3, limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %res : tensor<3x16xi32>
}

// 8. M4 ops: evk_mul/evk_mad/mad/pmu bufferize cleanly in-place, while bconv
// and multi-limb divide sud do not alias input with output and pack into one
// arena without memref.copy.
// CHECK-LABEL: func.func @m4_keyswitch_ops_bufferize
// CHECK-SAME: (%[[MAIN:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<256xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK-NOT: memref.copy
// CHECK: cerium_gpu.evk_mul %[[MAIN]] outs(%[[V_EM:.*]]) <key_kind = 0, digit_idx = 0, poly_idx = 0, limb_indices = [0, 1]> : memref<2x16xi32>
// CHECK: cerium_gpu.evk_mad %[[MAIN]], %[[V_EM]] outs(%[[V_EM]]) <key_kind = 0, digit_idx = 0, poly_idx = 1, limb_indices = [0, 1]> : memref<2x16xi32>
// CHECK: cerium_gpu.bconv %[[V_EM]] outs(%[[V_BC:.*]]) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3]> : memref<2x16xi32>, memref<2x16xi32>
// CHECK: cerium_gpu.mad %[[V_BC]], %[[MAIN]], %[[V_BC]] outs(%[[V_BC]]) <limb_indices = [2, 3]> : memref<2x16xi32>
// CHECK: cerium_gpu.pmu %[[V_BC]], %[[MAIN]] outs(%[[V_BC]]) <aux_limb_indices = [4, 5], limb_indices = [2, 3]> : memref<2x16xi32>
// CHECK: cerium_gpu.sud %[[V_BC]], %[[V_EM]] outs(%[[OUT]]) <divide_limb_indices = [4, 5], limb_indices = [0, 1]> : memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>
// CHECK-NEXT: return
func.func @m4_keyswitch_ops_bufferize(%main: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %em0 = cerium_gpu.evk_mul %main outs(%e0) <digit_idx = 0, key_kind = 0, key_step = 0, limb_indices = [0, 1], poly_idx = 0> : tensor<2x16xi32> -> tensor<2x16xi32>
  %em1 = cerium_gpu.evk_mad %main, %em0 outs(%em0) <digit_idx = 0, key_kind = 0, key_step = 0, limb_indices = [0, 1], poly_idx = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %bc = cerium_gpu.bconv %em1 outs(%e1) <dst_limb_indices = [2, 3], src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %m0 = cerium_gpu.mad %bc, %main, %bc outs(%bc) <limb_indices = [2, 3]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %p0 = cerium_gpu.pmu %m0, %main outs(%m0) <aux_limb_indices = [4, 5], limb_indices = [2, 3]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %s0 = cerium_gpu.sud %p0, %em1 outs(%e2) <divide_limb_indices = [4, 5], limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  return %s0 : tensor<2x16xi32>
}

// -----

// 9. M5 rotate_limbs is a non-in-place barrier op (isElementwiseInPlace() == false):
// passing the same tensor %t0 as both src and out must allocate a separate
// buffer instead of aliasing in-place (scatter/gather across indices).
// CHECK-LABEL: func.func @rotate_limbs_no_alias
// CHECK-SAME: (%[[A:.*]]: memref<2x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<128xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: %[[V0:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.add %[[A]], %[[B]] outs(%[[V0]]) : memref<2x16xi32>
// CHECK: cerium_gpu.rotate_limbs %[[V0]] outs(%[[OUT]]) <limb_indices = [0, 1], rot_step = 1> : memref<2x16xi32>
// CHECK-NEXT: return
func.func @rotate_limbs_no_alias(
    %a: tensor<2x16xi32>,
    %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) : tensor<2x16xi32> -> tensor<2x16xi32>
  // Deliberately pass %t0 as both src and out to prove rotate_limbs never aliases.
  %rot = cerium_gpu.rotate_limbs %t0 outs(%t0) <limb_indices = [0, 1], rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %rot : tensor<2x16xi32>
}

// -----

// 10. M6 mul_periodic bufferizes in-place on ct/out, and fused_kernel with
// has_tail_rot = [true] and tail_rot_steps = [0] (conjugate!) must NOT alias
// input with output.
// CHECK-LABEL: func.func @mul_periodic_and_conjugate_tail_rot
// CHECK-SAME: (%[[CT:.*]]: memref<2x16xi32>, %[[PT:.*]]: memref<2x4xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<128xi8>
// CHECK: %[[VIEW:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<2x16xi32>
// CHECK: cerium_gpu.mul_periodic %[[CT]], %[[PT]] outs(%[[VIEW]]) <period = 2> : memref<2x16xi32>, memref<2x4xi32>
// CHECK: cerium_gpu.fused_kernel ins(%[[VIEW]], %[[PT]] : memref<2x16xi32>, memref<2x4xi32>) outs(%[[OUT]] : memref<2x16xi32>) <input_periods = [0, 2], has_tail_rot = [true], tail_rot_steps = [0]>
// CHECK: return
func.func @mul_periodic_and_conjugate_tail_rot(
    %ct: tensor<2x16xi32>,
    %pt: tensor<2x4xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.mul_periodic %ct, %pt outs(%e0) <period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %conj = cerium_gpu.fused_kernel ins(%t0, %pt : tensor<2x16xi32>, tensor<2x4xi32>) outs(%t0 : tensor<2x16xi32>) <has_tail_rot = [true], input_periods = [0, 2], tail_rot_steps = [0]> {
  ^bb0(%vc: i32, %vp: i32):
    %sum = cerium_gpu.add_mod %vc, %vp : i32
    cerium_gpu.yield %sum : i32
  } -> tensor<2x16xi32>
  return %conj : tensor<2x16xi32>
}

// -----

// 11. M7 inter-procedural func.call bufferization:
// - Callee gets bufferize.result out-params, preserves {cerium_gpu.remapable},
//   and has zero memref.alloc / memref.dealloc.
// - Caller preserves func.call (not inlined), allocates a single arena for
//   callee's out-params, copies to caller's out-params, and does not leak.
// CHECK-LABEL: func.func private @double_callee
// CHECK-SAME: (%[[V0:.*]]: memref<2x16xi32> {cerium_gpu.remapable}, %[[V1:.*]]: memref<2x16xi32> {cerium_gpu.remapable}, %[[COUT0:.*]]: memref<2x16xi32> {bufferize.result}, %[[COUT1:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: cerium_gpu.add %[[V0]], %[[V0]] outs(%[[COUT0]])
// CHECK: cerium_gpu.add %[[V1]], %[[V1]] outs(%[[COUT1]])
// CHECK-NEXT: return
func.func private @double_callee(
    %v0: tensor<2x16xi32> {cerium_gpu.remapable},
    %v1: tensor<2x16xi32> {cerium_gpu.remapable})
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %r0 = cerium_gpu.add %v0, %v0 outs(%e0) : tensor<2x16xi32> -> tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %r1 = cerium_gpu.add %v1, %v1 outs(%e1) : tensor<2x16xi32> -> tensor<2x16xi32>
  return %r0, %r1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// CHECK-LABEL: func.func @caller_double
// CHECK-SAME: (%[[X0:.*]]: memref<2x16xi32>, %[[X1:.*]]: memref<2x16xi32>, %[[OUT0:.*]]: memref<2x16xi32> {bufferize.result}, %[[OUT1:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<256xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK-DAG: %[[T0:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<256xi8> to memref<2x16xi32>
// CHECK-DAG: %[[T1:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<256xi8> to memref<2x16xi32>
// CHECK: call @double_callee(%[[X0]], %[[X1]], %[[T0]], %[[T1]]) : (memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>) -> ()
// CHECK: memref.copy %[[T0]], %[[OUT0]]
// CHECK: memref.copy %[[T1]], %[[OUT1]]
// CHECK-NEXT: return
func.func @caller_double(
    %x0: tensor<2x16xi32>,
    %x1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %d0, %d1 = func.call @double_callee(%x0, %x1) : (tensor<2x16xi32>, tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>)
  return %d0, %d1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 12. M8a rsv (2x16xi32 -> 1x16xi64) and mod_reduce (1x16xi64 -> 4x16xi32):
// WidePolyLike i64 temp buffer (16 * 8 = 128 bytes) packs cleanly into the
// StaticMemoryPlannerAnalysis byte arena without leaks or copies.
// CHECK-LABEL: func.func @rsv_mod_reduce_i64_arena_pack
// CHECK-SAME: (%[[SRC:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<4x16xi32> {bufferize.result})
// CHECK: %[[ARENA:.*]] = memref.alloc(){{.*}} : memref<128xi8>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK-NOT: memref.copy
// CHECK: %[[VIEW:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<1x16xi64>
// CHECK: cerium_gpu.rsv %[[SRC]] outs(%[[VIEW]]) <src_limb_indices = [0, 1]> : memref<2x16xi32>, memref<1x16xi64>
// CHECK: cerium_gpu.mod_reduce %[[VIEW]] outs(%[[OUT]]) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : memref<1x16xi64>, memref<4x16xi32>
// CHECK-NEXT: return
func.func @rsv_mod_reduce_i64_arena_pack(%src: tensor<2x16xi32>) -> tensor<4x16xi32> {
  %e_wide = tensor.empty() : tensor<1x16xi64>
  %w = cerium_gpu.rsv %src outs(%e_wide) <src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  %e_out = tensor.empty() : tensor<4x16xi32>
  %res = cerium_gpu.mod_reduce %w outs(%e_out) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3, 4, 5]> : tensor<1x16xi64>, tensor<4x16xi32> -> tensor<4x16xi32>
  return %res : tensor<4x16xi32>
}

// 13. O1 zero-copy load_evk (both contiguous and strided) bufferizes without
// allocation or copy, and mul/mad reuse the out-param in-place.
// CHECK-LABEL: func.func @load_evk_zero_copy
// CHECK-SAME: (%[[D0:.*]]: memref<2x16xi32>, %[[D1:.*]]: memref<2x16xi32>, %[[OUT:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK-NOT: memref.copy
// CHECK: %[[EVK0:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : memref<2x16xi32>
// CHECK: %[[EVK1:.*]] = cerium_gpu.load_evk <key_kind = 0, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0, 2], key_level = 4> : memref<2x16xi32, strided<[32, 1]>>
// CHECK: cerium_gpu.mul %[[D0]], %[[EVK0]] outs(%[[OUT]])
// CHECK: cerium_gpu.mad %{{.*}}, %{{.*}}, %{{.*}} outs(%{{.*}}) <limb_indices = [0, 2]>
// CHECK-NEXT: return
func.func @load_evk_zero_copy(%d0: tensor<2x16xi32>, %d1: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %evk0 = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : tensor<2x16xi32>
  %evk1 = cerium_gpu.load_evk <key_kind = 0, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0, 2], key_level = 4> : tensor<2x16xi32>
  %e0 = tensor.empty() : tensor<2x16xi32>
  %m0 = cerium_gpu.mul %d0, %evk0 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m1 = cerium_gpu.mad %d1, %evk1, %m0 outs(%m0) <limb_indices = [0, 2]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %m1 : tensor<2x16xi32>
}

// -----

// 14. O2 batched barrier & batched_fused ops bufferize with zero extra copies
// and isElementwiseInPlace() == false (passing %t0 as both input and out does
// not alias in-place across CTAs).
// CHECK-LABEL: func.func @o2_batched_ops_bufferize
// CHECK-SAME: (%[[A:.*]]: memref<1x16xi32>, %[[B:.*]]: memref<2x16xi32>, %[[OUT0:.*]]: memref<1x16xi32> {bufferize.result}, %[[OUT1:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-NOT: memref.copy
// CHECK: cerium_gpu.batched_intt ins(%[[A]], %[[B]] : memref<1x16xi32>, memref<2x16xi32>) outs(
// CHECK: cerium_gpu.batched_fused ins(
// CHECK-SAME: outs(%[[OUT0]], %[[OUT1]] : memref<1x16xi32>, memref<2x16xi32>)
// CHECK: return
func.func @o2_batched_ops_bufferize(
    %a: tensor<1x16xi32>, %b: tensor<2x16xi32>) -> (tensor<1x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<1x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %i0, %i1 = cerium_gpu.batched_intt ins(%a, %b : tensor<1x16xi32>, tensor<2x16xi32>) outs(%e0, %e1 : tensor<1x16xi32>, tensor<2x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1, 2>]> -> tensor<1x16xi32>, tensor<2x16xi32>
  // Pass %i0, %i1 as outs too to verify batched_fused has isElementwiseInPlace() == false.
  %f0, %f1 = cerium_gpu.batched_fused ins(%i0, %i1 : tensor<1x16xi32>, tensor<2x16xi32>) outs(%i0, %i1 : tensor<1x16xi32>, tensor<2x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1, 2>], num_inputs_per_op = 1, num_outputs_per_op = 1> {
  ^bb0(%vx: i32):
    %n = cerium_gpu.neg_mod %vx : i32
    cerium_gpu.yield %n : i32
  } -> tensor<1x16xi32>, tensor<2x16xi32>
  return %f0, %f1 : tensor<1x16xi32>, tensor<2x16xi32>
}

// Hoisted tensor.empty ops are sunk immediately before their first use before
// StaticMemoryPlannerAnalysis, achieving compact 2-slot arena reuse (128 bytes
// instead of 192 bytes for sequential 2x8xi32 out-of-place ntt chain).
// CHECK-LABEL: func.func @hoisted_empty_tight_arena_reuse
// CHECK: %[[ARENA:.*]] = memref.alloc() alignment = 64 : memref<128xi8>
// CHECK: %[[V0:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<2x8xi32>
// CHECK: cerium_gpu.ntt %{{.*}} outs(%[[V0]])
// CHECK: %[[V1:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<128xi8> to memref<2x8xi32>
// CHECK: cerium_gpu.ntt %[[V0]] outs(%[[V1]])
// CHECK-NOT: memref.alloc
func.func @hoisted_empty_tight_arena_reuse(%x: tensor<2x8xi32>) -> tensor<2x8xi32> {
  %e0 = tensor.empty() : tensor<2x8xi32>
  %e1 = tensor.empty() : tensor<2x8xi32>
  %e2 = tensor.empty() : tensor<2x8xi32>
  %n0 = cerium_gpu.ntt %x outs(%e0) <limb_indices = [0, 1]> : tensor<2x8xi32>, tensor<2x8xi32> -> tensor<2x8xi32>
  %n1 = cerium_gpu.ntt %n0 outs(%e1) <limb_indices = [0, 1]> : tensor<2x8xi32>, tensor<2x8xi32> -> tensor<2x8xi32>
  %n2 = cerium_gpu.ntt %n1 outs(%e2) <limb_indices = [0, 1]> : tensor<2x8xi32>, tensor<2x8xi32> -> tensor<2x8xi32>
  return %n2 : tensor<2x8xi32>
}

// Strided insert_slice into a larger tensor must preserve memref.copy when the
// writer is an AllTypesMatch DPS op (cerium_gpu.add), because rewriting its
// init operand to a non-identity strided subview would violate type equality.
// CHECK-LABEL: func.func @strided_insert_slice_preserves_copy
// CHECK: cerium_gpu.add
// CHECK: memref.subview {{.*}} : memref<4x8xi32> to memref<2x8xi32, strided<[16, 1]>>
// CHECK: memref.copy {{.*}} : memref<2x8xi32> to memref<2x8xi32, strided<[16, 1]>>
func.func @strided_insert_slice_preserves_copy(
    %a: tensor<2x8xi32>, %b: tensor<2x8xi32>, %init: tensor<2x8xi32>,
    %full: tensor<4x8xi32>) -> (tensor<4x8xi32>, tensor<2x8xi32>) {
  %sum = cerium_gpu.add %a, %b outs(%init) <limb_indices = [0, 1]> : tensor<2x8xi32> -> tensor<2x8xi32>
  %out = tensor.insert_slice %sum into %full[0, 0] [2, 8] [2, 1] : tensor<2x8xi32> into tensor<4x8xi32>
  return %out, %init : tensor<4x8xi32>, tensor<2x8xi32>
}

// Nested scf.if read of the destination tensor between writerOp and
// memref.copy must prevent EliminateDpsCopiesPass from folding the copy away.
// CHECK-LABEL: func.func @nested_scf_if_conflict_preserves_copy
// CHECK: cerium_gpu.add
// CHECK: scf.if
// CHECK: memref.load
// CHECK: memref.copy
func.func @nested_scf_if_conflict_preserves_copy(
    %a: tensor<2x8xi32>, %b: tensor<2x8xi32>, %dst_in: tensor<2x8xi32>, %cond: i1) -> (tensor<2x8xi32>, i32) {
  %e = tensor.empty() : tensor<2x8xi32>
  %tmp = cerium_gpu.add %a, %b outs(%e) <limb_indices = [0, 1]> : tensor<2x8xi32> -> tensor<2x8xi32>
  %v = scf.if %cond -> (i32) {
    %c0 = arith.constant 0 : index
    %el = tensor.extract %dst_in[%c0, %c0] : tensor<2x8xi32>
    scf.yield %el : i32
  } else {
    %z = arith.constant 0 : i32
    scf.yield %z : i32
  }
  %out = tensor.insert_slice %tmp into %dst_in[0, 0] [2, 8] [1, 1] : tensor<2x8xi32> into tensor<2x8xi32>
  return %out, %v : tensor<2x8xi32>, i32
}
