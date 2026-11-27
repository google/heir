// RUN: heir-opt --cerium-gpu-lazy-barrett --split-input-file %s | FileCheck %s
// RUN: heir-opt --cerium-gpu-horizontal-fuse --cerium-gpu-vertical-fuse --cerium-gpu-lazy-barrett --split-input-file %s | FileCheck %s --check-prefix=PIPELINE

// 1. x*d + (x<<1)*l + (x>>1)*r inside fused_kernel reduces from 3 barrett_reduce
// ops down to 1 final barrett_reduce before yield.
// CHECK-LABEL: func.func @lazy_barrett_periodic_matrix
// CHECK: cerium_gpu.fused_kernel
// CHECK-COUNT-3: cerium_gpu.mul_lazy
// CHECK-COUNT-2: cerium_gpu.add_lazy
// CHECK-COUNT-1: cerium_gpu.barrett_reduce
// CHECK-NOT: cerium_gpu.barrett_reduce
// CHECK-NOT: cerium_gpu.add_mod
// CHECK: cerium_gpu.yield
func.func @lazy_barrett_periodic_matrix(
    %x: tensor<2x16xi32>, %xl: tensor<2x16xi32>, %xr: tensor<2x16xi32>,
    %d: tensor<2x4xi32>, %l: tensor<2x4xi32>, %r: tensor<2x4xi32>)
    -> tensor<2x16xi32> {
  %e = tensor.empty() : tensor<2x16xi32>
  %res = cerium_gpu.fused_kernel ins(%x, %xl, %xr, %d, %l, %r : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2x4xi32>) outs(%e : tensor<2x16xi32>) <input_periods = [0, 0, 0, 2, 2, 2]> {
  ^bb0(%vx: i32, %vxl: i32, %vxr: i32, %vd: i32, %vl: i32, %vr: i32):
    %m0 = cerium_gpu.mul_lazy %vx, %vd : (i32, i32) -> i64
    %r0 = cerium_gpu.barrett_reduce %m0 : i64 -> i32
    %m1 = cerium_gpu.mul_lazy %vxl, %vl : (i32, i32) -> i64
    %r1 = cerium_gpu.barrett_reduce %m1 : i64 -> i32
    %m2 = cerium_gpu.mul_lazy %vxr, %vr : (i32, i32) -> i64
    %r2 = cerium_gpu.barrett_reduce %m2 : i64 -> i32
    %s0 = cerium_gpu.add_mod %r0, %r1 : i32
    %s1 = cerium_gpu.add_mod %s0, %r2 : i32
    cerium_gpu.yield %s1 : i32
  } -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// 2. sub_mod, neg_mod, and mixed R64 + R32 operands promote to sub_lazy / neg_lazy / add_lazy,
// while pure R32 add_mod stays add_mod, and R64 consumed by mul_lazy gets barrett_reduce.
// CHECK-LABEL: func.func @lazy_barrett_sub_neg_and_chain_mul
// CHECK: cerium_gpu.fused_kernel
// CHECK: %[[PURE32:.*]] = cerium_gpu.add_mod %{{.*}}, %{{.*}} : i32
// CHECK: %[[M0:.*]] = cerium_gpu.mul_lazy
// CHECK: %[[M1:.*]] = cerium_gpu.mul_lazy
// CHECK: %[[SUB64:.*]] = cerium_gpu.sub_lazy %[[M0]], %[[M1]] : i64
// CHECK: %[[NEG64:.*]] = cerium_gpu.neg_lazy %[[SUB64]] : i64
// CHECK: %[[EXT:.*]] = arith.extui %[[PURE32]] : i32 to i64
// CHECK: %[[ADD64:.*]] = cerium_gpu.add_lazy %[[NEG64]], %[[EXT]] : i64
// CHECK: %[[RED_MUL:.*]] = cerium_gpu.barrett_reduce %[[ADD64]] : i64 -> i32
// CHECK: %[[M2:.*]] = cerium_gpu.mul_lazy %[[RED_MUL]], %{{.*}} : (i32, i32) -> i64
// CHECK: %[[RED_YIELD:.*]] = cerium_gpu.barrett_reduce %[[M2]] : i64 -> i32
// CHECK: cerium_gpu.yield %[[RED_YIELD]] : i32
func.func @lazy_barrett_sub_neg_and_chain_mul(
    %a: tensor<2x16xi32>, %b: tensor<2x16xi32>, %c: tensor<2x16xi32>)
    -> tensor<2x16xi32> {
  %e = tensor.empty() : tensor<2x16xi32>
  %res = cerium_gpu.fused_kernel ins(%a, %b, %c : tensor<2x16xi32>, tensor<2x16xi32>, tensor<2x16xi32>) outs(%e : tensor<2x16xi32>) {
  ^bb0(%va: i32, %vb: i32, %vc: i32):
    %p32 = cerium_gpu.add_mod %va, %vb : i32
    %m0 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
    %r0 = cerium_gpu.barrett_reduce %m0 : i64 -> i32
    %m1 = cerium_gpu.mul_lazy %vb, %vc : (i32, i32) -> i64
    %r1 = cerium_gpu.barrett_reduce %m1 : i64 -> i32
    %sub = cerium_gpu.sub_mod %r0, %r1 : i32
    %neg = cerium_gpu.neg_mod %sub : i32
    %mix = cerium_gpu.add_mod %neg, %p32 : i32
    %m2 = cerium_gpu.mul_lazy %mix, %vc : (i32, i32) -> i64
    %r2 = cerium_gpu.barrett_reduce %m2 : i64 -> i32
    cerium_gpu.yield %r2 : i32
  } -> tensor<2x16xi32>
  return %res : tensor<2x16xi32>
}

// -----

// 3. Full pipeline test (horizontal-fuse + vertical-fuse + lazy-barrett) on
// 2-poly periodic_plaintext_matrix: 6 mul_periodic + 4 add -> 1 fused_kernel
// with 2 outputs and only 2 barrett_reduce ops (down from 6).
// PIPELINE-LABEL: func.func @full_fusion_pipeline_two_poly
// PIPELINE: %[[FK:.*]]:2 = cerium_gpu.fused_kernel
// PIPELINE-COUNT-6: cerium_gpu.mul_lazy
// PIPELINE-COUNT-4: cerium_gpu.add_lazy
// PIPELINE-COUNT-2: cerium_gpu.barrett_reduce
// PIPELINE-NOT: cerium_gpu.barrett_reduce
// PIPELINE-NOT: cerium_gpu.mul_periodic
// PIPELINE-NOT: cerium_gpu.add
// PIPELINE: return %[[FK]]#0, %[[FK]]#1
func.func @full_fusion_pipeline_two_poly(
    %x0: tensor<2x16xi32>, %x1: tensor<2x16xi32>,
    %xl0: tensor<2x16xi32>, %xl1: tensor<2x16xi32>,
    %xr0: tensor<2x16xi32>, %xr1: tensor<2x16xi32>,
    %d: tensor<2x4xi32>, %l: tensor<2x4xi32>, %r: tensor<2x4xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %e5 = tensor.empty() : tensor<2x16xi32>
  %e6 = tensor.empty() : tensor<2x16xi32>
  %e7 = tensor.empty() : tensor<2x16xi32>
  %e8 = tensor.empty() : tensor<2x16xi32>
  %e9 = tensor.empty() : tensor<2x16xi32>
  %p0_0 = cerium_gpu.mul_periodic %x0, %d outs(%e0) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p0_1 = cerium_gpu.mul_periodic %x1, %d outs(%e1) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p1_0 = cerium_gpu.mul_periodic %xl0, %l outs(%e2) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p1_1 = cerium_gpu.mul_periodic %xl1, %l outs(%e3) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p2_0 = cerium_gpu.mul_periodic %xr0, %r outs(%e4) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %p2_1 = cerium_gpu.mul_periodic %xr1, %r outs(%e5) <limb_indices = [0, 1], period = 2> : tensor<2x16xi32>, tensor<2x4xi32> -> tensor<2x16xi32>
  %s0_0 = cerium_gpu.add %p0_0, %p1_0 outs(%e6) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %s0_1 = cerium_gpu.add %p0_1, %p1_1 outs(%e7) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %z0 = cerium_gpu.add %s0_0, %p2_0 outs(%e8) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %z1 = cerium_gpu.add %s0_1, %p2_1 outs(%e9) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %z0, %z1 : tensor<2x16xi32>, tensor<2x16xi32>
}

// -----

// 4. O1: Full pipeline (horizontal + vertical + lazy-barrett) on a 3-digit
// 2-poly load_evk + mul + mad + mad + pmu chain fuses into 1 fused_kernel
// with only 2 final barrett_reduce ops (down from 8).
// PIPELINE-LABEL: func.func @full_fusion_evk_mad_and_pmu
// PIPELINE: %[[FK:.*]]:2 = cerium_gpu.fused_kernel
// PIPELINE-COUNT-2: cerium_gpu.mul_lazy
// PIPELINE-COUNT-4: cerium_gpu.mad_lazy
// PIPELINE-COUNT-2: cerium_gpu.pmu_lazy
// PIPELINE-COUNT-2: cerium_gpu.barrett_reduce
// PIPELINE-NOT: cerium_gpu.barrett_reduce
// PIPELINE-NOT: cerium_gpu.mul %
// PIPELINE-NOT: cerium_gpu.mad %
// PIPELINE-NOT: cerium_gpu.pmu %
// PIPELINE: return %[[FK]]#0, %[[FK]]#1
func.func @full_fusion_evk_mad_and_pmu(
    %d0: tensor<2x16xi32>, %d1: tensor<2x16xi32>, %d2: tensor<2x16xi32>,
    %c0: tensor<2x16xi32>, %c1: tensor<2x16xi32>)
    -> (tensor<2x16xi32>, tensor<2x16xi32>) {
  %k0_p0 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>
  %k0_p1 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 1, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>
  %k1_p0 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>
  %k1_p1 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 1, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>
  %k2_p0 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 2, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>
  %k2_p1 = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 2, poly_idx = 1, evk_limb_indices = [0, 1], key_level = 6> : tensor<2x16xi32>

  %e0 = tensor.empty() : tensor<2x16xi32>
  %e1 = tensor.empty() : tensor<2x16xi32>
  %e2 = tensor.empty() : tensor<2x16xi32>
  %e3 = tensor.empty() : tensor<2x16xi32>
  %e4 = tensor.empty() : tensor<2x16xi32>
  %e5 = tensor.empty() : tensor<2x16xi32>
  %e6 = tensor.empty() : tensor<2x16xi32>
  %e7 = tensor.empty() : tensor<2x16xi32>

  %m0_0 = cerium_gpu.mul %d0, %k0_p0 outs(%e0) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m0_1 = cerium_gpu.mul %d0, %k0_p1 outs(%e1) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m1_0 = cerium_gpu.mad %d1, %k1_p0, %m0_0 outs(%e2) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m1_1 = cerium_gpu.mad %d1, %k1_p1, %m0_1 outs(%e3) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m2_0 = cerium_gpu.mad %d2, %k2_p0, %m1_0 outs(%e4) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %m2_1 = cerium_gpu.mad %d2, %k2_p1, %m1_1 outs(%e5) <limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %p_0 = cerium_gpu.pmu %m2_0, %c0 outs(%e6) <aux_limb_indices = [6, 7], limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  %p_1 = cerium_gpu.pmu %m2_1, %c1 outs(%e7) <aux_limb_indices = [6, 7], limb_indices = [0, 1]> : tensor<2x16xi32> -> tensor<2x16xi32>
  return %p_0, %p_1 : tensor<2x16xi32>, tensor<2x16xi32>
}
