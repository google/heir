// RUN: heir-opt --cerium-gpu-vertical-fuse --split-input-file %s | FileCheck %s
// RUN: heir-opt --cerium-gpu-vertical-fuse="max-instructions=3" --split-input-file %s | FileCheck %s --check-prefix=BUDGET

// 1. Producer-consumer DAG x*d + (x<<1)*l + (x>>1)*r fuses into 1 fused_kernel.
// CHECK-LABEL: func.func @vertical_fuse_periodic_matrix_poly
// BUDGET-LABEL: func.func @vertical_fuse_periodic_matrix_poly
// CHECK: %[[FK:.*]] = cerium_gpu.fused_kernel ins(%[[X:.*]], %[[D:.*]], %[[XL:.*]], %[[L:.*]], %[[XR:.*]], %[[R:.*]] : tensor<2x16xi32>, tensor<2x4xi32>, tensor<2x16xi32>, tensor<2x4xi32>, tensor<2x16xi32>, tensor<2x4xi32>) outs(%{{.*}} : tensor<2x16xi32>) <limb_indices = [0, 1], input_periods = [0, 2, 0, 2, 0, 2]>
// CHECK-COUNT-3: cerium_gpu.mul_lazy
// CHECK-COUNT-2: cerium_gpu.add_mod
// CHECK-NOT: cerium_gpu.mul_periodic
// CHECK-NOT: cerium_gpu.add
// CHECK: return %[[FK]]
func.func @vertical_fuse_periodic_matrix_poly(
    %x: tensor<2x16xi32>, %xl: tensor<2x16xi32>, %xr: tensor<2x16xi32>,
    %d: tensor<2x4xi32>, %l: tensor<2x4xi32>, %r: tensor<2x4xi32>)
    -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %p0 = cerium_gpu.mul_periodic %x, %d outs(%e0) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p1 = cerium_gpu.mul_periodic %xl, %l outs(%e1) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p2 = cerium_gpu.mul_periodic %xr, %r outs(%e2) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %s0 = cerium_gpu.add %p0, %p1 outs(%e3) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %s1 = cerium_gpu.add %s0, %p2 outs(%e4) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %s1 : tensor<2x16xi32>
}

// -----

// 2. Tail ROT_WRITE fusion: add + rotate_limbs fuses into fused_kernel with
// has_tail_rot = [true], and stops further consumer fusion past the rotated output.
// CHECK-LABEL: func.func @vertical_fuse_tail_rot_write_and_stop
// BUDGET-LABEL: func.func @vertical_fuse_tail_rot_write_and_stop
// CHECK: %[[FK:.*]] = cerium_gpu.fused_kernel ins(%[[A:.*]], %[[B:.*]] : tensor<2x16xi32>, tensor<2x16xi32>) outs(%{{.*}} : tensor<2x16xi32>) <limb_indices = [0, 1], has_tail_rot = [true], tail_rot_steps = [1]>
// CHECK:   cerium_gpu.add_mod
// CHECK:   cerium_gpu.yield
// CHECK-NOT: cerium_gpu.rotate_limbs
// CHECK: %[[AFTER:.*]] = cerium_gpu.add %[[FK]], %[[C:.*]] outs(%{{.*}}) <limb_indices = [0, 1]>
// CHECK: return %[[AFTER]]
func.func @vertical_fuse_tail_rot_write_and_stop(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %c: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %rot = cerium_gpu.rotate_limbs %t0 outs(%e1) <limb_indices = [0, 1], rot_step = 1> : tensor<2x16xi32> -> tensor<2x16xi32>
  %after = cerium_gpu.add %rot, %c outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %after : tensor<2x16xi32>
}

// -----

// 3. Conjugation (rot_step = 0) tail ROT_WRITE also fuses cleanly with has_tail_rot = [true].
// CHECK-LABEL: func.func @vertical_fuse_tail_conjugate
// BUDGET-LABEL: func.func @vertical_fuse_tail_conjugate
// CHECK: %[[FK:.*]] = cerium_gpu.fused_kernel ins(%{{.*}}, %{{.*}} : tensor<2x16xi32>, tensor<2x16xi32>) outs(%{{.*}} : tensor<2x16xi32>) <limb_indices = [0, 1], has_tail_rot = [true], tail_rot_steps = [0]>
// CHECK-NOT: cerium_gpu.rotate_limbs
// CHECK: return %[[FK]]
func.func @vertical_fuse_tail_conjugate(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.sub %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %conj = cerium_gpu.rotate_limbs %t0 outs(%e1) <limb_indices = [0, 1], rot_step = 0> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %conj : tensor<2x16xi32>
}

// -----

// 4. Barrier ops (ntt/intt) prevent fusion across the barrier.
// CHECK-LABEL: func.func @respect_ntt_barrier
// BUDGET-LABEL: func.func @respect_ntt_barrier
// CHECK: cerium_gpu.add
// CHECK: cerium_gpu.intt
// CHECK: cerium_gpu.add
// CHECK-NOT: cerium_gpu.fused_kernel
func.func @respect_ntt_barrier(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %t1 = cerium_gpu.intt %t0 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  %t2 = cerium_gpu.add %t1, %a outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %t2 : tensor<2x16xi32>
}

// -----

// CHECK-LABEL: func.func @respect_max_instructions_budget
// CHECK: cerium_gpu.fused_kernel
// CHECK-COUNT-2: cerium_gpu.add_mod
// CHECK-NOT: cerium_gpu.mul_periodic
// CHECK-NOT: cerium_gpu.add {{.*}} outs
// BUDGET-LABEL: func.func @respect_max_instructions_budget
// BUDGET: cerium_gpu.fused_kernel
// BUDGET: cerium_gpu.add {{.*}} outs
func.func @respect_max_instructions_budget(
    %x: tensor<2x16xi32>, %d: tensor<2x4xi32>, %c: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %m0 = cerium_gpu.mul_periodic %x, %d outs(%e0) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %a0 = cerium_gpu.add %m0, %c outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %a1 = cerium_gpu.add %a0, %c outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %a1 : tensor<2x16xi32>
}

// -----

// 6. func.call acts as a hard barrier: producer before func.call and consumer
// after func.call must NOT vertically fuse across the call boundary.
func.func private @helper(%x: tensor<2x16xi32>) -> tensor<2x16xi32>

// CHECK-LABEL: func.func @no_vertical_fuse_across_call
// BUDGET-LABEL: func.func @no_vertical_fuse_across_call
// CHECK-NOT: cerium_gpu.fused_kernel
// CHECK: cerium_gpu.add
// CHECK: call @helper
// CHECK: cerium_gpu.add
func.func @no_vertical_fuse_across_call(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %x: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %t0 = cerium_gpu.add %a, %b outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %h = func.call @helper(%x) : (tensor<2x16xi32>) -> tensor<2x16xi32>
  %t1 = cerium_gpu.add %t0, %a outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %h, %t1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 7. O1: PmuOp fuses vertically with mul/add via pmu_lazy, and multi-digit
// load_evk + mul + mad chain fuses into one fused_kernel.
// CHECK-LABEL: func.func @vertical_fuse_evk_and_pmu
// BUDGET-LABEL: func.func @vertical_fuse_evk_and_pmu
// CHECK: %[[FK:.*]] = cerium_gpu.fused_kernel
// CHECK:   cerium_gpu.mul_lazy
// CHECK:   cerium_gpu.mad_lazy
// CHECK:   cerium_gpu.pmu_lazy {{.*}} <aux_limb_indices = [4, 5]>
// CHECK:   cerium_gpu.yield
// CHECK-NOT: cerium_gpu.mul %
// CHECK-NOT: cerium_gpu.mad %
// CHECK-NOT: cerium_gpu.pmu %
// CHECK: return %[[FK]]
func.func @vertical_fuse_evk_and_pmu(
    %d0: tensor<2x16xi32>, %d1: tensor<2x16xi32>, %poly: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %evk0 = cerium_gpu.load_evk <key_kind = 0, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : tensor<2x16xi32>
  %evk1 = cerium_gpu.load_evk <key_kind = 0, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 4> : tensor<2x16xi32>
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %m0 = cerium_gpu.mul %d0, %evk0 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m1 = cerium_gpu.mad %d1, %evk1, %m0 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %p = cerium_gpu.pmu %m1, %poly outs(%e2) <aux_limb_indices = [4, 5], limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %p : tensor<2x16xi32>
}

// -----

// O3 Weighted/Operand/Register-Pressure Splitting Tests:

// Respects max-operands (unique inputs + outputs <= 32 default).
// CHECK-LABEL: func.func @vertical_fuse_respect_max_operands
// BUDGET-LABEL: func.func @vertical_fuse_respect_max_operands
// CHECK: cerium_gpu.fused_kernel
// CHECK: cerium_gpu.fused_kernel
func.func @vertical_fuse_respect_max_operands(
    %a0: tensor<2x16xi32>, %a1: tensor<2x16xi32>, %a2: tensor<2x16xi32>, %a3: tensor<2x16xi32>,
    %a4: tensor<2x16xi32>, %a5: tensor<2x16xi32>, %a6: tensor<2x16xi32>, %a7: tensor<2x16xi32>,
    %a8: tensor<2x16xi32>, %a9: tensor<2x16xi32>, %a10: tensor<2x16xi32>, %a11: tensor<2x16xi32>,
    %a12: tensor<2x16xi32>, %a13: tensor<2x16xi32>, %a14: tensor<2x16xi32>, %a15: tensor<2x16xi32>,
    %a16: tensor<2x16xi32>, %a17: tensor<2x16xi32>,
    %b0: tensor<2x16xi32>, %b1: tensor<2x16xi32>, %b2: tensor<2x16xi32>, %b3: tensor<2x16xi32>,
    %b4: tensor<2x16xi32>, %b5: tensor<2x16xi32>, %b6: tensor<2x16xi32>, %b7: tensor<2x16xi32>,
    %b8: tensor<2x16xi32>, %b9: tensor<2x16xi32>, %b10: tensor<2x16xi32>, %b11: tensor<2x16xi32>,
    %b12: tensor<2x16xi32>, %b13: tensor<2x16xi32>, %b14: tensor<2x16xi32>, %b15: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %p = cerium_gpu.fused_kernel ins(
      %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %a8, %a9,
      %a10, %a11, %a12, %a13, %a14, %a15, %a16, %a17 :
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e0 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%x0: i32, %x1: i32, %x2: i32, %x3: i32, %x4: i32, %x5: i32, %x6: i32, %x7: i32, %x8: i32, %x9: i32,
       %x10: i32, %x11: i32, %x12: i32, %x13: i32, %x14: i32, %x15: i32, %x16: i32, %x17: i32):
    %s0 = cerium_gpu.add_mod %x0, %x1 : i32
    %s1 = cerium_gpu.add_mod %s0, %x2 : i32
    %s2 = cerium_gpu.add_mod %s1, %x3 : i32
    %s3 = cerium_gpu.add_mod %s2, %x4 : i32
    %s4 = cerium_gpu.add_mod %s3, %x5 : i32
    %s5 = cerium_gpu.add_mod %s4, %x6 : i32
    %s6 = cerium_gpu.add_mod %s5, %x7 : i32
    %s7 = cerium_gpu.add_mod %s6, %x8 : i32
    %s8 = cerium_gpu.add_mod %s7, %x9 : i32
    %s9 = cerium_gpu.add_mod %s8, %x10 : i32
    %s10 = cerium_gpu.add_mod %s9, %x11 : i32
    %s11 = cerium_gpu.add_mod %s10, %x12 : i32
    %s12 = cerium_gpu.add_mod %s11, %x13 : i32
    %s13 = cerium_gpu.add_mod %s12, %x14 : i32
    %s14 = cerium_gpu.add_mod %s13, %x15 : i32
    %s15 = cerium_gpu.add_mod %s14, %x16 : i32
    %s16 = cerium_gpu.add_mod %s15, %x17 : i32
    cerium_gpu.yield %s16 : i32
  } -> tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %c = cerium_gpu.fused_kernel ins(
      %p, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9,
      %b10, %b11, %b12, %b13, %b14, %b15 :
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>,
      tensor<2x16xi32>)
      outs(%e1 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%yp: i32, %y0: i32, %y1: i32, %y2: i32, %y3: i32, %y4: i32, %y5: i32, %y6: i32, %y7: i32, %y8: i32,
       %y9: i32, %y10: i32, %y11: i32, %y12: i32, %y13: i32, %y14: i32, %y15: i32):
    %t0 = cerium_gpu.add_mod %yp, %y0 : i32
    %t1 = cerium_gpu.add_mod %t0, %y1 : i32
    %t2 = cerium_gpu.add_mod %t1, %y2 : i32
    %t3 = cerium_gpu.add_mod %t2, %y3 : i32
    %t4 = cerium_gpu.add_mod %t3, %y4 : i32
    %t5 = cerium_gpu.add_mod %t4, %y5 : i32
    %t6 = cerium_gpu.add_mod %t5, %y6 : i32
    %t7 = cerium_gpu.add_mod %t6, %y7 : i32
    %t8 = cerium_gpu.add_mod %t7, %y8 : i32
    %t9 = cerium_gpu.add_mod %t8, %y9 : i32
    %t10 = cerium_gpu.add_mod %t9, %y10 : i32
    %t11 = cerium_gpu.add_mod %t10, %y11 : i32
    %t12 = cerium_gpu.add_mod %t11, %y12 : i32
    %t13 = cerium_gpu.add_mod %t12, %y13 : i32
    %t14 = cerium_gpu.add_mod %t13, %y14 : i32
    %t15 = cerium_gpu.add_mod %t14, %y15 : i32
    cerium_gpu.yield %t15 : i32
  } -> tensor<2x16xi32>
  return %c : tensor<2x16xi32>
}

// -----

// Respects max-live-values (<= 40 32-bit register slots inside body).
// 20 simultaneous i64 mul_lazy values = 40 slots; adding another input arg
// pushes peak live slots to 41 > 40 so vertical fusion is refused.
// CHECK-LABEL: func.func @vertical_fuse_respect_max_live_values
// BUDGET-LABEL: func.func @vertical_fuse_respect_max_live_values
// CHECK: cerium_gpu.fused_kernel
// CHECK: cerium_gpu.add
func.func @vertical_fuse_respect_max_live_values(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %c: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %p = cerium_gpu.fused_kernel ins(%a, %b : tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e0 : tensor<2x16xi32>) <limb_indices = [0, 1]> {
  ^bb0(%va: i32, %vb: i32):
    %m0 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m1 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m2 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m3 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m4 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m5 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m6 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m7 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m8 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m9 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m10 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m11 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m12 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m13 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m14 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m15 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m16 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m17 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m18 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %m19 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %s0 = cerium_gpu.add_lazy %m0, %m1 : i64
    %s1 = cerium_gpu.add_lazy %s0, %m2 : i64
    %s2 = cerium_gpu.add_lazy %s1, %m3 : i64
    %s3 = cerium_gpu.add_lazy %s2, %m4 : i64
    %s4 = cerium_gpu.add_lazy %s3, %m5 : i64
    %s5 = cerium_gpu.add_lazy %s4, %m6 : i64
    %s6 = cerium_gpu.add_lazy %s5, %m7 : i64
    %s7 = cerium_gpu.add_lazy %s6, %m8 : i64
    %s8 = cerium_gpu.add_lazy %s7, %m9 : i64
    %s9 = cerium_gpu.add_lazy %s8, %m10 : i64
    %s10 = cerium_gpu.add_lazy %s9, %m11 : i64
    %s11 = cerium_gpu.add_lazy %s10, %m12 : i64
    %s12 = cerium_gpu.add_lazy %s11, %m13 : i64
    %s13 = cerium_gpu.add_lazy %s12, %m14 : i64
    %s14 = cerium_gpu.add_lazy %s13, %m15 : i64
    %s15 = cerium_gpu.add_lazy %s14, %m16 : i64
    %s16 = cerium_gpu.add_lazy %s15, %m17 : i64
    %s17 = cerium_gpu.add_lazy %s16, %m18 : i64
    %s18 = cerium_gpu.add_lazy %s17, %m19 : i64
    %r = cerium_gpu.barrett_reduce %s18 : i64 -> i32
    cerium_gpu.yield %r : i32
  } -> tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %out = cerium_gpu.add %p, %c outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %out : tensor<2x16xi32>
}

// -----

// Multi-output fused_kernel with partial tail_rot: non-rotated output (#1)
// still fuses vertically with downstream add while rotated output (#0) keeps
// its tail_rot_step.
// CHECK-LABEL: func.func @vertical_fuse_partial_tail_rot_non_rotated_output
// BUDGET-LABEL: func.func @vertical_fuse_partial_tail_rot_non_rotated_output
// CHECK: %[[FK:.*]]:2 = cerium_gpu.fused_kernel
// CHECK-SAME: has_tail_rot = [true, false]
// CHECK-SAME: tail_rot_steps = [1, 0]
// CHECK: cerium_gpu.add_mod
// CHECK-NOT: cerium_gpu.add %
func.func @vertical_fuse_partial_tail_rot_non_rotated_output(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %c: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %fk:2 = cerium_gpu.fused_kernel ins(%a, %b : tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e0, %e1 : tensor<2x16xi32>, tensor<2x16xi32>)
      <limb_indices = [0, 1], has_tail_rot = [true, false], tail_rot_steps = [1, 0]> {
  ^bb0(%va: i32, %vb: i32):
    cerium_gpu.yield %va, %vb : i32, i32
  } -> tensor<2x16xi32>, tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %sum = cerium_gpu.add %fk#1, %c outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %fk#0, %sum : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// Regression test: if `consumer` reads BOTH a non-rotated output (#1) and a
// tail-rotated output (#0) of the same multi-output `fused_kernel`, vertical
// fusion must refuse to merge `consumer` into `producer`.
// CHECK-LABEL: func.func @vertical_fuse_partial_tail_rot_refuses_mixed_consumer
// BUDGET-LABEL: func.func @vertical_fuse_partial_tail_rot_refuses_mixed_consumer
// CHECK: %[[FK:.*]]:2 = cerium_gpu.fused_kernel
// CHECK-SAME: has_tail_rot = [true, false]
// CHECK: cerium_gpu.add %[[FK]]#1, %[[FK]]#0 outs
func.func @vertical_fuse_partial_tail_rot_refuses_mixed_consumer(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %fk:2 = cerium_gpu.fused_kernel ins(%a, %b : tensor<2x16xi32>, tensor<2x16xi32>)
      outs(%e0, %e1 : tensor<2x16xi32>, tensor<2x16xi32>)
      <limb_indices = [0, 1], has_tail_rot = [true, false], tail_rot_steps = [1, 0]> {
  ^bb0(%va: i32, %vb: i32):
    cerium_gpu.yield %va, %vb : i32, i32
  } -> tensor<2x16xi32>, tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %sum = cerium_gpu.add %fk#1, %fk#0 outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %sum : tensor<2x16xi32>
}

// -----

// Do not fuse a producer into a mul_periodic consumer when the producer
// supplies the periodic operand (period > 0, e.g. period == degree / 2),
// because inline periodic indexing differs from non-periodic poly indexing.
// CHECK-LABEL: func.func @no_fuse_into_periodic_operand
// CHECK: cerium_gpu.add
// CHECK: cerium_gpu.mul_periodic
// CHECK-NOT: cerium_gpu.fused_kernel
// BUDGET-LABEL: func.func @no_fuse_into_periodic_operand
// BUDGET: cerium_gpu.add
// BUDGET: cerium_gpu.mul_periodic
func.func @no_fuse_into_periodic_operand(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %pt: tensor<2x16xi32>) -> tensor<2x16xi32> {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %prod = cerium_gpu.add %pt, %pt outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %res = cerium_gpu.mul_periodic %a, %prod outs(%e1) <limb_indices = [0, 1], period = 8> : tensor<2x16xi32>, tensor<2x16xi32> -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}
