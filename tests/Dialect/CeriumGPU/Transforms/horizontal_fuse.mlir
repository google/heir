// RUN: heir-opt --cerium-gpu-horizontal-fuse --split-input-file %s | FileCheck %s

// 1. Independent sibling add ops on c0 & c1 fuse into one 2-output fused_kernel.
// CHECK-LABEL: func.func @horizontal_fuse_adds
// CHECK: %[[FK:.*]]:2 = cerium_gpu.fused_kernel ins(%[[A0:.*]], %[[B0:.*]], %[[A1:.*]], %[[B1:.*]] : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]>
// CHECK:   cerium_gpu.add_mod
// CHECK:   cerium_gpu.add_mod
// CHECK:   cerium_gpu.yield
// CHECK-NOT: cerium_gpu.add
// CHECK: return %[[FK]]#0, %[[FK]]#1
func.func @horizontal_fuse_adds(
    %a0: tensor<2x16xi32>, %b0: tensor<2x16xi32>,
    %a1: tensor<2x16xi32>, %b1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %z0 = cerium_gpu.add %a0, %b0 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %z1 = cerium_gpu.add %a1, %b1 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %z0, %z1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 2. Four independent rotate_limbs (+1 on c0/c1 and -1 on c0/c1) fuse into
// one 4-output fused_kernel with deduplicated inputs and tail_rot_steps (Cerium _kernel_0).
// Level-1 load reuse groups ops sharing the same input (%arg0 -> +1,-1; %arg1 -> +1,-1).
// CHECK-LABEL: func.func @horizontal_fuse_rotate_limbs
// CHECK: %[[FK:.*]]:4 = cerium_gpu.fused_kernel ins(%[[X0:.*]], %[[X1:.*]] : tensor<2x16xi32>, tensor<2x16xi32>) outs(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1], has_tail_rot = [true, true, true, true], tail_rot_steps = [1, -1, 1, -1]>
// CHECK:   ^bb0(%[[V0:.*]]: i32, %[[V1:.*]]: i32):
// CHECK:   cerium_gpu.yield %[[V0]], %[[V0]], %[[V1]], %[[V1]] : i32, i32, i32, i32
// CHECK-NOT: cerium_gpu.rotate_limbs
// CHECK: return %[[FK]]#0, %[[FK]]#2, %[[FK]]#1, %[[FK]]#3
func.func @horizontal_fuse_rotate_limbs(
    %x0: tensor<2x16xi32>, %x1: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %l0 = cerium_gpu.rotate_limbs %x0 outs(%e0) <limb_indices = [0, 1], rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  %l1 = cerium_gpu.rotate_limbs %x1 outs(%e1) <limb_indices = [0, 1], rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  %r0 = cerium_gpu.rotate_limbs %x0 outs(%e2) <limb_indices = [0, 1], rot_step = -1> : tensor<2x16xi32> -> tensor<2x16xi32>
  %r1 = cerium_gpu.rotate_limbs %x1 outs(%e3) <limb_indices = [0, 1], rot_step = -1> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %l0, %l1, %r0, %r1 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 3. Independent mul_periodic ops sharing periodic plaintext deduplicate pt input and preserve input_periods.
// CHECK-LABEL: func.func @horizontal_fuse_mul_periodic
// CHECK: %[[FK:.*]]:2 = cerium_gpu.fused_kernel ins(%[[C0:.*]], %[[PT:.*]], %[[C1:.*]] : tensor<2x16xi32>, tensor<2x4xi32>, tensor<2x16xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1], input_periods = [0, 2, 0]>
// CHECK: cerium_gpu.mul_lazy
// CHECK: cerium_gpu.barrett_reduce
// CHECK: cerium_gpu.mul_lazy
// CHECK: cerium_gpu.barrett_reduce
// CHECK-NOT: cerium_gpu.mul_periodic
func.func @horizontal_fuse_mul_periodic(
    %c0: tensor<2x16xi32>, %c1: tensor<2x16xi32>, %pt: tensor<2x4xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %m0 = cerium_gpu.mul_periodic %c0, %pt outs(%e0) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %m1 = cerium_gpu.mul_periodic %c1, %pt outs(%e1) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  return %m0, %m1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 4. Dependent ops and mismatched limb_indices must NOT be horizontally fused.
// CHECK-LABEL: func.func @no_fuse_dependent_or_mismatched
// CHECK-NOT: cerium_gpu.fused_kernel
// CHECK: cerium_gpu.add
// CHECK: cerium_gpu.add
// CHECK: cerium_gpu.add
func.func @no_fuse_dependent_or_mismatched(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %c: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %t1 = cerium_gpu.add %t0, %c outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %t2 = cerium_gpu.add %a, %c outs(%e2) <limb_indices = [2, 3]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %t1, %t2 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 5. func.call acts as a hard barrier: independent adds on opposite sides of
// func.call must NOT horizontally fuse.
func.func private @helper(%x: tensor<2x16xi32>) -> tensor<2x16xi32>

// CHECK-LABEL: func.func @no_horizontal_fuse_across_call
// CHECK-NOT: cerium_gpu.fused_kernel
// CHECK: cerium_gpu.add
// CHECK: call @helper
// CHECK: cerium_gpu.add
func.func @no_horizontal_fuse_across_call(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %x: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %h = func.call @helper(%x) : (tensor<2x16xi32>) -> tensor<2x16xi32>
  %t1 = cerium_gpu.add %a, %b outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %t0, %h, %t1 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 6. Multiple groups anchored at the same groupMaxDef must preserve SSA
// dominance when the second group consumes a result of the first group.
// CHECK-LABEL: func.func @horizontal_fuse_same_sink_slot_dominance
// CHECK: %[[NTT:.*]] = cerium_gpu.ntt
// CHECK: %[[F0:.*]]:2 = cerium_gpu.fused_kernel ins({{.*}}%[[NTT]]
// CHECK: %[[F1:.*]]:2 = cerium_gpu.fused_kernel ins({{.*}}%[[F0]]#1
// CHECK: return %[[F0]]#0, %[[F1]]#0, %[[F1]]#1
func.func @horizontal_fuse_same_sink_slot_dominance(
    %p0: tensor<2x16xi32>, %p1: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %a0 = cerium_gpu.add %p0, %p1 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %s1 = cerium_gpu.sub %p0, %p1 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %n2 = cerium_gpu.ntt %p0 outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %a3 = cerium_gpu.add %n2, %p1 outs(%e3) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %s4 = cerium_gpu.sub %a3, %p1 outs(%e4) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %a0, %s1, %s4 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 7. Omitted limb_indices matches explicit identity limb_indices [0, 1] for same-limb fusion.
// CHECK-LABEL: func.func @horizontal_fuse_identity_limb_indices
// CHECK: cerium_gpu.fused_kernel
// CHECK-NOT: cerium_gpu.add %
func.func @horizontal_fuse_identity_limb_indices(
    %a0: tensor<2x16xi32>, %b0: tensor<2x16xi32>,
    %a1: tensor<2x16xi32>, %b1: tensor<2x16xi32>) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %z0 = cerium_gpu.add %a0, %b0 outs(%e0) : tensor<2x16xi32> -> tensor<2x16xi32>
  %z1 = cerium_gpu.add %a1, %b1 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %z0, %z1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 8. Independent INTT / NTT / SUD ops batch across distinct limb sets.
// CHECK-LABEL: func.func @o2_batch_intt_ntt_sud
// CHECK: %[[BI:.*]]:2 = cerium_gpu.batched_intt ins(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<1x16xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<1x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2>]>
// CHECK: %[[BN:.*]]:2 = cerium_gpu.batched_ntt ins(%[[BI]]#0, %[[BI]]#1 : tensor<2x16xi32>, tensor<1x16xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<1x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2>]>
// CHECK: %[[BS:.*]]:2 = cerium_gpu.batched_sud ins(%[[BN]]#0, %[[BN]]#1 : tensor<2x16xi32>, tensor<1x16xi32>), (%{{.*}}, %{{.*}} : tensor<1x16xi32>, tensor<1x16xi32>) outs(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<1x16xi32>) <limb_indices_list = [array<i32: 0, 1>, array<i32: 2>], divide_limb_indices_list = [array<i32: 3>, array<i32: 4, 5>], dropped_is_broadcast = [true, false]>
// CHECK-NOT: cerium_gpu.intt
// CHECK-NOT: cerium_gpu.ntt
// CHECK-NOT: cerium_gpu.sud
// CHECK: return %[[BS]]#0, %[[BS]]#1
func.func @o2_batch_intt_ntt_sud(
    %x0: tensor<2x16xi32>, %x1: tensor<1x16xi32>, %d0: tensor<1x16xi32>, %d1: tensor<1x16xi32>)
    -> (tensor<2x16xi32>, tensor<1x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<1x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<1x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %e5 = tensor.empty() : tensor<1x16xi32>
  %i0 = cerium_gpu.intt %x0 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %i1 = cerium_gpu.intt %x1 outs(%e1) <limb_indices = [2]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %n0 = cerium_gpu.ntt %i0 outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %n1 = cerium_gpu.ntt %i1 outs(%e3) <limb_indices = [2]> : tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %s0 = cerium_gpu.sud %n0, %d0 outs(%e4) <dropped_limb_index = 3, limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %s1 = cerium_gpu.sud %n1, %d1 outs(%e5) <divide_limb_indices = [4, 5], limb_indices = [2]> : tensor<1x16xi32>, tensor<1x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  return %s0, %s1 : tensor<2x16xi32>, tensor<1x16xi32>
}

// -----

// 9. BConv (matching K, M only), Rsv, and ModReduce batching.
// CHECK-LABEL: func.func @o2_batch_bconv_rsv_mod
// CHECK: %[[BB:.*]]:2 = cerium_gpu.batched_bconv
// CHECK-SAME: src_limb_indices_list = [array<i32: 0, 1>, array<i32: 1, 2>]
// CHECK-SAME: dst_limb_indices_list = [array<i32: 2, 3>, array<i32: 4, 5>]
// CHECK: %[[BDIFF:.*]] = cerium_gpu.bconv
// CHECK: %[[BR:.*]]:2 = cerium_gpu.batched_rsv
// CHECK: %[[BM:.*]]:2 = cerium_gpu.batched_mod_reduce
// CHECK-NOT: cerium_gpu.rsv
// CHECK-NOT: cerium_gpu.mod_reduce
// CHECK: return %[[BB]]#0, %[[BB]]#1, %[[BDIFF]], %[[BM]]#0, %[[BM]]#1
func.func @o2_batch_bconv_rsv_mod(
    %x0: tensor<2x16xi32>, %x1: tensor<2x16xi32>, %x3: tensor<3x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<3x16xi32>) {
  %eb0 = tensor.empty() : tensor<2x16xi32>
  %eb1 = tensor.empty() : tensor<2x16xi32>
  %eb2 = tensor.empty() : tensor<1x16xi32>
  %er0 = tensor.empty() : tensor<1x16xi64>
  %er1 = tensor.empty() : tensor<1x16xi64>
  %em0 = tensor.empty() : tensor<2x16xi32>
  %em1 = tensor.empty() : tensor<3x16xi32>
  %b0 = cerium_gpu.bconv %x0 outs(%eb0) <dst_limb_indices = [2, 3], src_limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %b1 = cerium_gpu.bconv %x1 outs(%eb1) <dst_limb_indices = [4, 5], src_limb_indices = [1, 2]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %b2 = cerium_gpu.bconv %x3 outs(%eb2) <dst_limb_indices = [5], src_limb_indices = [0, 1, 2]> : tensor<3x16xi32>, tensor<1x16xi32> -> tensor<1x16xi32>
  %r0 = cerium_gpu.rsv %b0 outs(%er0) <src_limb_indices = [2, 3]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  %r1 = cerium_gpu.rsv %b1 outs(%er1) <src_limb_indices = [4, 5]> : tensor<2x16xi32>, tensor<1x16xi64> -> tensor<1x16xi64>
  %m0 = cerium_gpu.mod_reduce %r0 outs(%em0) <dst_limb_indices = [0, 1], src_limb_indices = [2, 3]> : tensor<1x16xi64>, tensor<2x16xi32> -> tensor<2x16xi32>
  %m1 = cerium_gpu.mod_reduce %r1 outs(%em1) <dst_limb_indices = [0, 1, 2], src_limb_indices = [4, 5]> : tensor<1x16xi64>, tensor<3x16xi32> -> tensor<3x16xi32>
  return %b0, %b1, %b2, %m0, %m1 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<3x16xi32>
}

// -----

// 10. Cross-limb horizontal batching of identical-body fused_kernel ops, and no batching on body/tail_rot mismatch.
// CHECK-LABEL: func.func @o2_batch_fused_kernels_cross_limb
// CHECK: %[[BF:.*]]:2 = cerium_gpu.batched_fused
// CHECK-SAME: num_inputs_per_op = 2
// CHECK-SAME: num_outputs_per_op = 1
// CHECK-SAME: limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3, 4>]
// CHECK: %[[MISMATCH:.*]] = cerium_gpu.fused_kernel
// CHECK: return %[[BF]]#0, %[[BF]]#1, %[[MISMATCH]]
func.func @o2_batch_fused_kernels_cross_limb(
    %a0: tensor<2x16xi32>, %b0: tensor<2x16xi32>,
    %a1: tensor<3x16xi32>, %b1: tensor<3x16xi32>)
    -> (tensor<2x16xi32>, tensor<3x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<3x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %f0 = cerium_gpu.fused_kernel ins(%a0, %b0 : tensor<2x16xi32>, tensor<2x16xi32>) outs(%e0 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%vx: i32, %vy: i32):
    %s = cerium_gpu.add_mod %vx, %vy : i32
    cerium_gpu.yield %s : i32
  } -> tensor<2x16xi32>
  %f1 = cerium_gpu.fused_kernel ins(%a1, %b1 : tensor<3x16xi32>, tensor<3x16xi32>) outs(%e1 : tensor<3x16xi32>) <limb_indices = [2, 3, 4]> {
  ^bb0(%vx: i32, %vy: i32):
    %s = cerium_gpu.add_mod %vx, %vy : i32
    cerium_gpu.yield %s : i32
  } -> tensor<3x16xi32>
  %f2 = cerium_gpu.fused_kernel ins(%a0, %b0 : tensor<2x16xi32>, tensor<2x16xi32>) outs(%e2 : tensor<2x16xi32>) <limb_indices = [5, 6]> {
  ^bb0(%vx: i32, %vy: i32):
    %s = cerium_gpu.sub_mod %vx, %vy : i32
    cerium_gpu.yield %s : i32
  } -> tensor<2x16xi32>
  return %f0, %f1, %f2 : tensor<2x16xi32>, tensor<3x16xi32>, tensor<2x16xi32>
}

// -----

// 11. func.call barrier stops cross-block barrier batching cleanly.
func.func private @barrier_fn(%x: tensor<2x16xi32>) -> tensor<2x16xi32>

// CHECK-LABEL: func.func @o2_no_batch_across_call_barrier
// CHECK-NOT: cerium_gpu.batched_intt
// CHECK: cerium_gpu.intt
// CHECK: call @barrier_fn
// CHECK: cerium_gpu.intt
func.func @o2_no_batch_across_call_barrier(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %i0 = cerium_gpu.intt %a outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %h = func.call @barrier_fn(%b) : (tensor<2x16xi32>) -> tensor<2x16xi32>
  %i1 = cerium_gpu.intt %b outs(%e1) <limb_indices = [2, 3]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  return %i0, %h, %i1 : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// O3 Two-Level Load Reuse, Batched Arg Cap, and Empty-Tensor Sinking Tests:

// Level-1 load reuse merges ops sharing an input (%shared) into one
// multi-output fused_kernel; disjoint identical-body fused_kernels (%c0/%d0,
// %c1/%d1) are left to Level-2 cross-block gridDim.y batching.
// CHECK-LABEL: func.func @horizontal_fuse_load_reuse_vs_batched_fused
// CHECK: %[[REUSE:.*]]:2 = cerium_gpu.fused_kernel ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x16xi32>, tensor<1x16xi32>, tensor<1x16xi32>)
// CHECK: cerium_gpu.batched_fused
func.func @horizontal_fuse_load_reuse_vs_batched_fused(
    %shared: tensor<1x16xi32>, %b0: tensor<1x16xi32>, %b1: tensor<1x16xi32>,
    %c0: tensor<2x16xi32>, %d0: tensor<2x16xi32>,
    %c1: tensor<2x16xi32>, %d1: tensor<2x16xi32>)
    -> (tensor<1x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<1x16xi32>
  %r0 = cerium_gpu.fused_kernel ins(%shared, %b0 : tensor<1x16xi32>, tensor<1x16xi32>)
      outs(%e0 : tensor<1x16xi32>) <limb_indices = [0]> {
  ^bb0(%x: i32, %y: i32):
    %s = cerium_gpu.add_mod %x, %y : i32
    cerium_gpu.yield %s : i32
  } -> tensor<1x16xi32>
  %e1 = tensor.empty() : tensor<1x16xi32>
  %r1 = cerium_gpu.fused_kernel ins(%shared, %b1 : tensor<1x16xi32>, tensor<1x16xi32>)
      outs(%e1 : tensor<1x16xi32>) <limb_indices = [0]> {
  ^bb0(%x: i32, %y: i32):
    %s = cerium_gpu.add_mod %x, %y : i32
    cerium_gpu.yield %s : i32
  } -> tensor<1x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %r2 = cerium_gpu.fused_kernel ins(%c0, %d0 : tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e2 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%x: i32, %y: i32):
    %s = cerium_gpu.add_mod %x, %y : i32
    cerium_gpu.yield %s : i32
  } -> tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %r3 = cerium_gpu.fused_kernel ins(%c1, %d1 : tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e3 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%x: i32, %y: i32):
    %s = cerium_gpu.add_mod %x, %y : i32
    cerium_gpu.yield %s : i32
  } -> tensor<2x16xi32>
  return %r0, %r1, %r2, %r3 : tensor<1x16xi32>, tensor<1x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// BatchedFusedKernelOp respects the <= 160 total kernel arg cap: 11 disjoint
// 1-input 16-output ops (17 args each -> max G=9 -> 153 args) split into 2
// batched_fused ops (G=9 and G=2).
// CHECK-LABEL: func.func @horizontal_fuse_batched_arg_cap
// CHECK-COUNT-2: cerium_gpu.batched_fused
// CHECK-NOT: cerium_gpu.fused_kernel
func.func @horizontal_fuse_batched_arg_cap(
    %x0: tensor<2x16xi32>, %x1: tensor<2x16xi32>, %x2: tensor<2x16xi32>, %x3: tensor<2x16xi32>,
    %x4: tensor<2x16xi32>, %x5: tensor<2x16xi32>, %x6: tensor<2x16xi32>, %x7: tensor<2x16xi32>,
    %x8: tensor<2x16xi32>, %x9: tensor<2x16xi32>, %x10: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
        tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
        tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) {
  %e = tensor.empty() : tensor<2x16xi32>
  %f0:16 = cerium_gpu.fused_kernel ins(%x0 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f1:16 = cerium_gpu.fused_kernel ins(%x1 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f2:16 = cerium_gpu.fused_kernel ins(%x2 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f3:16 = cerium_gpu.fused_kernel ins(%x3 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f4:16 = cerium_gpu.fused_kernel ins(%x4 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f5:16 = cerium_gpu.fused_kernel ins(%x5 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f6:16 = cerium_gpu.fused_kernel ins(%x6 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f7:16 = cerium_gpu.fused_kernel ins(%x7 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f8:16 = cerium_gpu.fused_kernel ins(%x8 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f9:16 = cerium_gpu.fused_kernel ins(%x9 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  %f10:16 = cerium_gpu.fused_kernel ins(%x10 : tensor<2x16xi32>) outs(%e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e, %e : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) <limb_indices = [0, 1]> { ^bb0(%a: i32): %n = cerium_gpu.neg_mod %a : i32
    cerium_gpu.yield %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n, %n : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 } -> tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
  return %f0#0, %f1#0, %f2#0, %f3#0, %f4#0, %f5#0, %f6#0, %f7#0, %f8#0, %f9#0, %f10#0 :
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// Sinks hoisted tensor.empty right before its earliest consumer so
// bufferization sees tight allocation liveness intervals.
// CHECK-LABEL: func.func @horizontal_fuse_sink_empty_tensors
// CHECK: cerium_gpu.add %{{.*}}, %{{.*}} outs
// CHECK-NEXT: %[[SUNK:.*]] = tensor.empty()
// CHECK-NEXT: cerium_gpu.mul {{.*}} outs(%[[SUNK]]
func.func @horizontal_fuse_sink_empty_tensors(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %s = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m = cerium_gpu.mul %s, %a outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %m : tensor<2x16xi32>
}

// -----

// Region-bearing ops (such as scf.if) act as horizontal fusion window
// barriers so ops on opposite sides are not fused or reordered across them.
// CHECK-LABEL: func.func @region_barrier_prevents_horizontal_fuse
// CHECK: cerium_gpu.add
// CHECK: scf.if
// CHECK: cerium_gpu.add
// CHECK-NOT: cerium_gpu.fused_kernel
// CHECK-NOT: cerium_gpu.batched_fused_kernel
func.func @region_barrier_prevents_horizontal_fuse(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %cond: i1) -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %r0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %guard = scf.if %cond -> (tensor<2x16xi32>) {
    scf.yield %r0 : tensor<2x16xi32>
  } else {
    scf.yield %a : tensor<2x16xi32>
  }
  %r1 = cerium_gpu.add %a, %b outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %guard, %r1 : tensor<2x16xi32>, tensor<2x16xi32>
}
