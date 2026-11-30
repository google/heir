// RUN: heir-opt --cerium-gpu-to-gpu --split-input-file %s | FileCheck %s
// RUN: heir-opt --cerium-gpu-to-gpu="async-stream=false" --split-input-file %s | FileCheck %s --check-prefix=SYNC
// RUN: heir-opt --cerium-gpu-to-gpu="behz-bconv=false" --split-input-file %s | FileCheck %s --check-prefix=NO_BEHZ
// RUN: heir-opt --cerium-gpu-to-gpu="cerium-compat-abi=true emit-ptx-cache-hints=true" --split-input-file %s | FileCheck %s --check-prefix=COMPAT

#params = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  // CHECK: llvm.mlir.global internal @__cerium_active_stream() {addr_space = 0 : i32} : !llvm.ptr
  // CHECK: gpu.module @cerium_kernels
  // CHECK-SAME: dlti.dl_spec = #dlti.dl_spec<
  // CHECK: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
  // CHECK-NOT: @__cerium_barrett_mu
  // CHECK: gpu.func @cerium_gpu_add_deg16(%[[OUT:.*]]: !llvm.ptr, %[[LHS:.*]]: !llvm.ptr, %[[RHS:.*]]: !llvm.ptr, %[[POFF:.*]]: i32) kernel
  // CHECK-SAME: known_block_size = array<i32: 16, 1, 1>
  // CHECK: %[[BX:.*]] = gpu.block_id x
  // CHECK: %[[BY:.*]] = gpu.block_id y
  // CHECK: %[[TX:.*]] = gpu.thread_id x
  // CHECK: %[[Q:.*]] = memref.load %{{.*}}[%{{.*}}] : memref<2xi32>
  // CHECK: %[[SUM:.*]] = arith.addi %{{.*}}, %{{.*}} : i32
  // CHECK: %[[CMP:.*]] = arith.cmpi uge, %[[SUM]], %[[Q]] : i32
  // CHECK: %[[SUB:.*]] = arith.subi %[[SUM]], %[[Q]] : i32
  // CHECK: %{{.*}} = arith.select %[[CMP]], %[[SUB]], %[[SUM]] : i32
  // CHECK: gpu.return

  // CHECK-LABEL: func.func @add_two_polys
  // CHECK: %[[ADDR:.*]] = llvm.mlir.addressof @__cerium_active_stream : !llvm.ptr
  // CHECK: %[[STREAM:.*]] = llvm.load %[[ADDR]] : !llvm.ptr -> !llvm.ptr
  // CHECK: %[[TOK0:.*]] = builtin.unrealized_conversion_cast %[[STREAM]] : !llvm.ptr to !gpu.async.token
  // CHECK: %[[TOK1:.*]] = gpu.launch_func async [%[[TOK0]]] @cerium_kernels::@cerium_gpu_add_deg16 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: %[[TOK2:.*]] = gpu.launch_func async [%[[TOK1]]] @cerium_kernels::@cerium_gpu_add_deg16 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK-NOT: cerium_gpu.add
  // CHECK-NOT: cerium_gpu.params

  // SYNC-NOT: @__cerium_active_stream
  // SYNC-NOT: @__cerium_set_stream
  // SYNC-LABEL: func.func @add_two_polys
  // SYNC-COUNT-2: gpu.launch_func @cerium_kernels::@cerium_gpu_add_deg16 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})

  // COMPAT: gpu.module @cerium_kernels
  // COMPAT: gpu.func @cerium_gpu_add_compat_ch_deg16(
  // COMPAT-SAME: %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr) kernel
  // COMPAT-SAME: known_block_size = array<i32: 16, 1, 1>
  // COMPAT: llvm.inline_asm has_side_effects "ld.global.u32 $0, [$1];", "=r,l"
  // COMPAT: llvm.inline_asm has_side_effects "ld.global.u64 $0, [$1];", "=l,l"
  // COMPAT: llvm.inline_asm has_side_effects "ld.cs.global.nc.L2::256B.u32 $0, [$1];", "=r,l"
  // COMPAT: llvm.inline_asm has_side_effects "st.global.u32 [$0], $1;", "l,r"
  // COMPAT-LABEL: func.func @add_two_polys
  // COMPAT-NOT: gpu.memcpy %
  // COMPAT: %[[W0:.*]] = gpu.wait async
  // COMPAT: %[[M0:.*]] = gpu.memcpy async [%[[W0]]]
  // COMPAT: gpu.wait [%[[M0]]]
  func.func @add_two_polys(
      %a0: memref<2x16xi32>, %a1: memref<2x16xi32>,
      %b0: memref<2x16xi32>, %b1: memref<2x16xi32>,
      %o0: memref<2x16xi32>, %o1: memref<2x16xi32>) {
    cerium_gpu.add %a0, %b0 outs(%o0) : memref<2x16xi32>
    cerium_gpu.add %a1, %b1 outs(%o1) : memref<2x16xi32>
    return
  }

  // Verify memref.alloc/dealloc/copy lowering and missing arena dealloc insertion.
  // CHECK-LABEL: func.func @memref_and_arena_cleanup
  // CHECK: %[[ARENA:.*]] = gpu.alloc () : memref<128xi8>
  // CHECK: %[[TMP:.*]] = gpu.alloc () : memref<2x16xi32>
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_deg16
  // CHECK: gpu.dealloc %[[TMP]] : memref<2x16xi32>
  // CHECK: gpu.dealloc %[[ARENA]] : memref<128xi8>
  // CHECK-NEXT: return
  func.func @memref_and_arena_cleanup(%in: memref<2x16xi32>, %out: memref<2x16xi32>) {
    %arena = memref.alloc() : memref<128xi8>
    %c0 = arith.constant 0 : index
    %view = memref.view %arena[%c0][] : memref<128xi8> to memref<2x16xi32>
    %tmp = memref.alloc() : memref<2x16xi32>
    memref.copy %in, %tmp : memref<2x16xi32> to memref<2x16xi32>
    cerium_gpu.add %view, %tmp outs(%out) : memref<2x16xi32>
    memref.dealloc %tmp : memref<2x16xi32>
    return
  }

  // Non-2D / i64 / i8 identity memref.copy lowers via flat stream-0 copy kernels
  // (never CU_STREAM_NON_BLOCKING gpu.memcpy async).
  // CHECK-LABEL: func.func @memref_copy_flat_stream0
  // CHECK-NOT: gpu.memcpy async
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_flat_i32
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_flat_i64
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_flat_i8
  // CHECK-LABEL: func.func @__cerium_set_stream
  // CHECK-SAME: (%{{.*}}: i64) attributes {llvm.emit_c_interface}
  func.func @memref_copy_flat_stream0(
      %in32: memref<16xi32>, %out32: memref<16xi32>,
      %in64: memref<1x16xi64>, %out64: memref<1x16xi64>,
      %in8: memref<32xi8>, %out8: memref<32xi8>) {
    memref.copy %in32, %out32 : memref<16xi32> to memref<16xi32>
    memref.copy %in64, %out64 : memref<1x16xi64> to memref<1x16xi64>
    memref.copy %in8, %out8 : memref<32xi8> to memref<32xi8>
    return
  }
}

// -----

#params = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
  // CHECK-NOT: @__cerium_barrett_mu
  // CHECK: gpu.func @cerium_gpu_sub_deg16
  // CHECK: arith.cmpi uge
  // CHECK: arith.subi
  // CHECK: arith.select
  // CHECK: gpu.func @cerium_gpu_neg_deg16
  // CHECK: arith.cmpi eq
  // CHECK: arith.subi
  // CHECK: arith.select

  // CHECK-LABEL: func.func @sub_and_neg
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_sub_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_neg_deg16
  func.func @sub_and_neg(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>,
      %o0: memref<2x16xi32>, %o1: memref<2x16xi32>) {
    cerium_gpu.sub %a, %b outs(%o0) : memref<2x16xi32>
    cerium_gpu.neg %a outs(%o1) : memref<2x16xi32>
    return
  }
}

// -----

#params = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
  // CHECK-DAG: memref.global "private" constant @__cerium_barrett_mu : memref<2xi32> = dense<[1406924660, 1401544451]>
  // CHECK: gpu.func @cerium_gpu_mul_deg16
  // CHECK: arith.mului_extended
  // CHECK: llvm.intr.fshl
  // CHECK: gpu.func @cerium_gpu_mul_plain_deg16
  // CHECK: arith.mului_extended
  // CHECK: llvm.intr.fshl
  // CHECK: gpu.func @cerium_gpu_mul_scalar_deg16
  // CHECK: arith.mului_extended
  // CHECK: llvm.intr.fshl

  // COMPAT: gpu.module @cerium_kernels
  // COMPAT: gpu.func @cerium_gpu_mul_compat_ch_deg16
  // COMPAT: gpu.func @cerium_gpu_mul_plain_compat_ch_deg16
  // COMPAT: llvm.inline_asm has_side_effects "ld.global.u32 $0, [$1];", "=r,l"
  // COMPAT: llvm.inline_asm has_side_effects "ld.cs.global.nc.L2::256B.u32 $0, [$1];", "=r,l"
  // COMPAT: llvm.inline_asm has_side_effects "st.global.u32 [$0], $1;", "l,r"
  // COMPAT: gpu.func @cerium_gpu_mul_scalar_compat_ch_deg16

  // CHECK-LABEL: func.func @mul_variants
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_plain_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_scalar_deg16
  func.func @mul_variants(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>, %s: memref<2xi32>,
      %o0: memref<2x16xi32>, %o1: memref<2x16xi32>, %o2: memref<2x16xi32>) {
    cerium_gpu.mul %a, %b outs(%o0) : memref<2x16xi32>
    cerium_gpu.mul_plain %a, %b outs(%o1) : memref<2x16xi32>
    cerium_gpu.mul_scalar %a, %s outs(%o2) : memref<2x16xi32>, memref<2xi32>
    return
  }
}

// -----

#params = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
  // CHECK-DAG: memref.global "private" constant @__cerium_barrett_mu : memref<2xi32> = dense<[1406924660, 1401544451]>
  // CHECK: gpu.func @cerium_gpu_fused_0_deg16(%[[O0:.*]]: !llvm.ptr, %[[O1:.*]]: !llvm.ptr, %[[I0:.*]]: !llvm.ptr, %[[I1:.*]]: !llvm.ptr, %[[IS:.*]]: !llvm.ptr, %[[POFF:.*]]: i32) kernel
  // CHECK: arith.mului_extended
  // CHECK: llvm.intr.fshl
  // CHECK: gpu.return

  // CHECK-LABEL: func.func @fused_kernel_lowering
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_0_deg16
  // CHECK-NOT: cerium_gpu.fused_kernel
  func.func @fused_kernel_lowering(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>, %s: memref<2xi32>,
      %o0: memref<2x16xi32>, %o1: memref<2x16xi32>) {
    cerium_gpu.fused_kernel ins(%a, %b, %s : memref<2x16xi32>, memref<2x16xi32>, memref<2xi32>) outs(%o0, %o1 : memref<2x16xi32>, memref<2x16xi32>) {
    ^bb0(%va: i32, %vb: i32, %vs: i32):
      %sum = cerium_gpu.add_mod %va, %vb : i32
      %diff = cerium_gpu.sub_mod %va, %vb : i32
      %neg = cerium_gpu.neg_mod %diff : i32
      %prod = cerium_gpu.mul_lazy %sum, %vs : (i32, i32) -> i64
      %red = cerium_gpu.barrett_reduce %prod : i64 -> i32
      cerium_gpu.yield %red, %neg : i32, i32
    }
    return
  }
}

// -----

#params_64k = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 206307329],
  aux_start = 3,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_64k} {
  // CHECK: llvm.mlir.global internal @__cerium_ntt_twiddles_ptr(0 : i64) {addr_space = 0 : i32} : i64
  // CHECK: llvm.mlir.global internal @__cerium_intt_twiddles_ptr(0 : i64) {addr_space = 0 : i32} : i64
  // CHECK-NOT: dense<{{.*65536}}>
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_primes : memref<3xi32> = dense<[204865537, 205651969, 206307329]>
  // CHECK-DAG: memref.global "private" constant @__cerium_barrett_mu : memref<3xi32> = dense<[1406924660, 1401544451, 1397092277]>
  // CHECK-DAG: memref.global "private" constant @__cerium_sud_factors_drop2 : memref<3xi32> = dense<[130368836, 41130080, 0]>
  // CHECK: gpu.func @cerium_gpu_intt0_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<512xi32, #gpu.address_space<workgroup>>)
  // CHECK: gpu.barrier
  // CHECK: gpu.func @cerium_gpu_intt1_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<1096xi32, #gpu.address_space<workgroup>>)
  // CHECK: gpu.barrier
  // CHECK: gpu.func @cerium_gpu_ntt0_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<2048xi32, #gpu.address_space<workgroup>>)
  // CHECK: gpu.shuffle xor
  // CHECK: gpu.barrier
  // CHECK: gpu.func @cerium_gpu_ntt1_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<256xi32, #gpu.address_space<workgroup>>)
  // CHECK: gpu.shuffle xor
  // CHECK: gpu.barrier
  // CHECK: gpu.func @cerium_gpu_sud0_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<2048xi32, #gpu.address_space<workgroup>>)
  // CHECK: gpu.func @cerium_gpu_sud1_drop2_deg65536
  // CHECK-SAME: workgroup(%{{.*}} : memref<256xi32, #gpu.address_space<workgroup>>)

  // CHECK-LABEL: func.func @ntt_intt_sud_lowering
  // CHECK: memref.extract_strided_metadata
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_intt0_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_intt1_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_ntt0_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_ntt1_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_sud0_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_sud1_drop2_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}})

  // CHECK-LABEL: func.func @__cerium_set_ntt_tables
  // CHECK-SAME: (%{{.*}}: i64, %{{.*}}: i64) attributes {llvm.emit_c_interface}
  func.func @ntt_intt_sud_lowering(
      %src: memref<3x65536xi32>,
      %tmp_drop: memref<1x65536xi32>,
      %tmp_ntt: memref<1x65536xi32>,
      %out: memref<2x65536xi32>) {
    %drop = memref.subview %src[2, 0] [1, 65536] [1, 1] : memref<3x65536xi32> to memref<1x65536xi32, strided<[65536, 1], offset: 131072>>
    %base = memref.subview %src[0, 0] [2, 65536] [1, 1] : memref<3x65536xi32> to memref<2x65536xi32, strided<[65536, 1]>>
    cerium_gpu.intt %drop outs(%tmp_drop) <limb_indices = [2]> : memref<1x65536xi32, strided<[65536, 1], offset: 131072>>, memref<1x65536xi32>
    cerium_gpu.ntt %tmp_drop outs(%tmp_ntt) <limb_indices = [2]> : memref<1x65536xi32>, memref<1x65536xi32>
    cerium_gpu.sud %base, %tmp_drop outs(%out) <dropped_limb_index = 2, limb_indices = [0, 1]> : memref<2x65536xi32, strided<[65536, 1]>>, memref<1x65536xi32>, memref<2x65536xi32>
    return
  }
}

// -----

#params_m4 = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 256770049, 257949697],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_m4} {
  // CHECK-DAG: llvm.mlir.global internal @__cerium_evk_ptr_k0_s0_d0_p0(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_evk_ptr_k0_s0_d0_p1(0 : i64)
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_bconv_factors_s0_1_d2_3 : memref<4xi32>
  // CHECK-DAG: memref.global "private" constant @__cerium_bconv_mods_s0_1_d2_3 : memref<2xi32>
  // CHECK-DAG: memref.global "private" constant @__cerium_bconv_mu_s0_1_d2_3 : memref<2xi32>
  // CHECK-DAG: memref.global "private" constant @__cerium_pmu_factors_aux2_3 : memref<4xi32>
  // CHECK-DAG: memref.global "private" constant @__cerium_sud_factors_div2_3 : memref<4xi32>
  // CHECK-DAG: gpu.func @cerium_gpu_bco_k2_m2_s0_1_d2_3_behz_deg65536({{.*}}) workgroup(%{{.*}} : memref<4xi32, #gpu.address_space<workgroup>>, %{{.*}} : memref<512xi32, #gpu.address_space<workgroup>>)
  // CHECK-NOT: gpu.dynamic_shared_memory
  // CHECK: gpu.barrier
  // CHECK-DAG: gpu.func @cerium_gpu_evk_mul_deg65536
  // CHECK-DAG: gpu.func @cerium_gpu_evk_mad_deg65536
  // CHECK-DAG: gpu.func @cerium_gpu_mad_deg65536
  // CHECK-DAG: gpu.func @cerium_gpu_pmu_deg65536_aux2_3
  // CHECK-DAG: gpu.func @cerium_gpu_ntt0_deg65536
  // CHECK-DAG: gpu.func @cerium_gpu_sud1_div2_3_deg65536

  // CHECK-LABEL: func.func @m4_ops_lowering
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k2_m2_s0_1_d2_3_behz_deg65536 blocks in (%{{.*}}, %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args(
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_evk_mul_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_evk_mad_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mad_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_pmu_deg65536_aux2_3
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_ntt0_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_sud1_div2_3_deg65536

  // CHECK-LABEL: func.func @__cerium_register_evk
  // CHECK-SAME: (%{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i64) attributes {llvm.emit_c_interface}
  func.func @m4_ops_lowering(
      %main: memref<2x65536xi32>,
      %aux: memref<2x65536xi32>,
      %out_aux: memref<2x65536xi32>,
      %out_main: memref<2x65536xi32>) {
    cerium_gpu.bconv %main outs(%out_aux) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3]> : memref<2x65536xi32>, memref<2x65536xi32>
    cerium_gpu.evk_mul %main outs(%out_main) <key_kind = 0, digit_idx = 0, poly_idx = 0, limb_indices = [0, 1], evk_limb_indices = [0, 1]> : memref<2x65536xi32>
    cerium_gpu.evk_mad %aux, %out_aux outs(%out_aux) <key_kind = 0, digit_idx = 0, poly_idx = 1, limb_indices = [2, 3], evk_limb_indices = [2, 3]> : memref<2x65536xi32>
    cerium_gpu.mad %main, %out_main, %out_main outs(%out_main) <limb_indices = [0, 1]> : memref<2x65536xi32>
    cerium_gpu.pmu %out_main, %main outs(%out_main) <aux_limb_indices = [2, 3], limb_indices = [0, 1]> : memref<2x65536xi32>
    cerium_gpu.sud %main, %out_main outs(%out_main) <divide_limb_indices = [2, 3], limb_indices = [0, 1]> : memref<2x65536xi32>, memref<2x65536xi32>, memref<2x65536xi32>
    return
  }
}

// -----

#params_m5 = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 256770049, 257949697],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_m5} {
  // CHECK-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_s1(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_sm1(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_evk_ptr_k1_sm1_d0_p0(0 : i64)
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_rotate_limbs_deg65536
  // CHECK-DAG: gpu.func @cerium_gpu_evk_mul_deg65536
  // COMPAT-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_s1(0 : i64)
  // COMPAT-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_sm1(0 : i64)
  // COMPAT: gpu.module @cerium_kernels
  // COMPAT-DAG: gpu.func @cerium_gpu_rotate_limbs_compat_ch_deg65536
  // COMPAT: ld.global.nc.L1::evict_last.u32

  // CHECK-LABEL: func.func @m5_rotate_limbs_lowering
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rotate_limbs_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rotate_limbs_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_evk_mul_deg65536
  // COMPAT-LABEL: func.func @m5_rotate_limbs_lowering
  // COMPAT-NOT: gpu.memcpy %
  // COMPAT: gpu.wait async
  // COMPAT: gpu.memcpy async
  // COMPAT: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rotate_limbs_compat_ch_deg65536
  // COMPAT: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rotate_limbs_compat_ch_deg65536

  // CHECK-LABEL: func.func @__cerium_register_evk
  // CHECK-LABEL: func.func @__cerium_register_rot_map
  // CHECK-SAME: (%{{.*}}: i32, %{{.*}}: i64) attributes {llvm.emit_c_interface}
  // COMPAT-LABEL: func.func @__cerium_register_evk
  // COMPAT-LABEL: func.func @__cerium_register_rot_map
  func.func @m5_rotate_limbs_lowering(
      %src: memref<2x65536xi32>,
      %out0: memref<2x65536xi32>,
      %out1: memref<2x65536xi32>) {
    cerium_gpu.rotate_limbs %src outs(%out0) <limb_indices = [0, 1], rot_step = 1> : memref<2x65536xi32>
    cerium_gpu.rotate_limbs %src outs(%out1) <limb_indices = [0, 1], rot_step = -1> : memref<2x65536xi32>
    cerium_gpu.evk_mul %out1 outs(%out1) <key_kind = 1, key_step = -1, digit_idx = 0, poly_idx = 0, limb_indices = [0, 1], evk_limb_indices = [0, 1]> : memref<2x65536xi32>
    return
  }
}

// -----

#params_m6 = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_m6} {
  // CHECK-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_s1(0 : i64)
  // CHECK-DAG: llvm.mlir.global internal @__cerium_rot_map_ptr_s0(0 : i64)
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
  // CHECK-DAG: memref.global "private" constant @__cerium_primes_sq : memref<2xi64> = dense<[41969888250298369, 42292732353576961]>
  // CHECK-DAG: memref.global "private" constant @__cerium_barrett_mu : memref<2xi32>
  // CHECK: gpu.func @cerium_gpu_mul_periodic_deg16_p2
  // CHECK: arith.shli %{{.*}}, %c2_i64 : i64
  // CHECK: %[[SH2:.*]] = arith.constant 2 : i64
  // CHECK: arith.shrui %{{.*}}, %[[SH2]] : i64
  // CHECK: gpu.func @cerium_gpu_fused_0_deg16
  // CHECK: memref.load %{{.*}}[%{{.*}}] : memref<2xi64>
  // CHECK: gpu.func @cerium_gpu_fused_1_deg16
  // CHECK: arith.shli %{{.*}}, %c2_i64 : i64
  // CHECK: %[[PT_SH2:.*]] = arith.constant 2 : i64
  // CHECK: arith.shrui %{{.*}}, %[[PT_SH2]] : i64
  // COMPAT: gpu.func @cerium_gpu_fused_1_deg16
  // COMPAT: ld.global.nc.L1::evict_last.u32

  // CHECK-LABEL: func.func @m6_periodic_lazy_and_tail_rot_lowering
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mul_periodic_deg16_p2
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_0_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_1_deg16
  // CHECK-LABEL: func.func @__cerium_register_rot_map
  func.func @m6_periodic_lazy_and_tail_rot_lowering(
      %a: memref<2x16xi32>,
      %b: memref<2x16xi32>,
      %c: memref<2x16xi32>,
      %pt: memref<2x4xi32>,
      %out0: memref<2x16xi32>,
      %out1: memref<2x16xi32>,
      %out2: memref<2x16xi32>) {
    cerium_gpu.mul_periodic %a, %pt outs(%out0) <period = 2, limb_indices = [0, 1]> : memref<2x16xi32>, memref<2x4xi32>
    cerium_gpu.fused_kernel ins(%a, %b, %c : memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>) outs(%out0 : memref<2x16xi32>) <limb_indices = [0, 1]> {
    ^bb0(%va: i32, %vb: i32, %vc: i32):
      %m0 = cerium_gpu.mul_lazy %va, %vb : (i32, i32) -> i64
      %m1 = cerium_gpu.mul_lazy %vb, %vc : (i32, i32) -> i64
      %s = cerium_gpu.sub_lazy %m0, %m1 : i64
      %n = cerium_gpu.neg_lazy %s : i64
      %mad = cerium_gpu.mad_lazy %va, %vc, %n : (i32, i32, i64) -> i64
      %add = cerium_gpu.add_lazy %mad, %m0 : i64
      %red = cerium_gpu.barrett_reduce %add : i64 -> i32
      cerium_gpu.yield %red : i32
    }
    cerium_gpu.fused_kernel ins(%a, %pt : memref<2x16xi32>, memref<2x4xi32>) outs(%out1, %out2 : memref<2x16xi32>, memref<2x16xi32>) <limb_indices = [0, 1], input_periods = [0, 2], has_tail_rot = [true, true], tail_rot_steps = [1, 0]> {
    ^bb0(%vx: i32, %vp: i32):
      %m = cerium_gpu.mul_lazy %vx, %vp : (i32, i32) -> i64
      %r = cerium_gpu.barrett_reduce %m : i64 -> i32
      cerium_gpu.yield %r, %vx : i32, i32
    }
    return
  }
}

// -----

#params_m8a = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969, 206307329, 207880193],
  aux_start = 4,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_m8a} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_primes : memref<4xi32> = dense<[204865537, 205651969, 206307329, 207880193]>
  // CHECK-DAG: memref.global "private" constant @__cerium_barrett_mu : memref<4xi32>
  // CHECK-DAG: memref.global "private" constant @__cerium_mod_dst_0_3 : memref<2xi32> = dense<[0, 3]>
  // CHECK: gpu.func @cerium_gpu_rsv_s0_1_deg16
  // CHECK: arith.mului_extended {{.*}} : i64
  // CHECK: llvm.intr.fshl
  // COMPAT: gpu.func @cerium_gpu_rsv_s0_1_ch_deg16
  // COMPAT: st.global.u64
  // CHECK: gpu.func @cerium_gpu_mod_deg16
  // CHECK: arith.mului_extended {{.*}} : i32
  // CHECK: llvm.intr.fshl
  // COMPAT: gpu.func @cerium_gpu_mod_ch_deg16
  // COMPAT: ld.global.nc.L1::evict_last.L2::256B.u64
  // CHECK: gpu.func @cerium_gpu_mod_d0_3_deg16

  // CHECK-LABEL: func.func @m8a_rsv_and_mod_reduce_lowering
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rsv_s0_1_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mod_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mod_d0_3_deg16
  // COMPAT-LABEL: func.func @m8a_rsv_and_mod_reduce_lowering
  // COMPAT: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_rsv_s0_1_ch_deg16
  // COMPAT: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mod_ch_deg16
  // COMPAT: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_mod_d0_3_ch_deg16
  func.func @m8a_rsv_and_mod_reduce_lowering(
      %src: memref<2x16xi32>,
      %wide: memref<1x16xi64>,
      %out_contig: memref<2x16xi32>,
      %out_noncontig: memref<2x16xi32>) {
    cerium_gpu.rsv %src outs(%wide) <src_limb_indices = [0, 1]> : memref<2x16xi32>, memref<1x16xi64>
    cerium_gpu.mod_reduce %wide outs(%out_contig) <src_limb_indices = [0, 1], dst_limb_indices = [2, 3]> : memref<1x16xi64>, memref<2x16xi32>
    cerium_gpu.mod_reduce %wide outs(%out_noncontig) <src_limb_indices = [0, 1], dst_limb_indices = [0, 3]> : memref<1x16xi64>, memref<2x16xi32>
    return
  }
}

// -----

#params_m8a_strided = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 206307329, 207880193],
  aux_start = 4,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_m8a_strided} {
  // CHECK-DAG: memref.global "private" constant @__cerium_ntt_limbs_0_2 : memref<2xi32> = dense<[0, 2]>
  // CHECK-DAG: memref.global "private" constant @__cerium_ntt_limbs_1_3 : memref<2xi32> = dense<[1, 3]>
  // CHECK: gpu.func @cerium_gpu_intt0_m0_2_strided_deg65536
  // CHECK: gpu.func @cerium_gpu_intt1_m0_2_deg65536
  // CHECK: gpu.func @cerium_gpu_ntt0_m1_3_deg65536
  // CHECK: gpu.func @cerium_gpu_ntt1_m1_3_deg65536
  // CHECK: gpu.func @cerium_gpu_copy_strided_deg65536
  // CHECK-LABEL: func.func @dnum_strided_ntt_and_copy
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_intt0_m0_2_strided_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_intt1_m0_2_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_ntt0_m1_3_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_ntt1_m1_3_deg65536
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_strided_deg65536
  func.func @dnum_strided_ntt_and_copy(
      %src: memref<4x65536xi32>,
      %tmp: memref<2x65536xi32>,
      %dst: memref<4x65536xi32>) {
    %sub = memref.subview %src[0, 0] [2, 65536] [2, 1] : memref<4x65536xi32> to memref<2x65536xi32, strided<[131072, 1]>>
    cerium_gpu.intt %sub outs(%tmp) <limb_indices = [0, 2]> : memref<2x65536xi32, strided<[131072, 1]>>, memref<2x65536xi32>
    cerium_gpu.ntt %tmp outs(%tmp) <limb_indices = [1, 3]> : memref<2x65536xi32>, memref<2x65536xi32>
    %dst_sub = memref.subview %dst[1, 0] [2, 65536] [2, 1] : memref<4x65536xi32> to memref<2x65536xi32, strided<[131072, 1], offset: 65536>>
    memref.copy %tmp, %dst_sub : memref<2x65536xi32> to memref<2x65536xi32, strided<[131072, 1], offset: 65536>>
    return
  }
}

// -----

// Verify BEHZ BConv gating (behz-bconv=true vs false) and 58-bit Barrett
// checkpoint stride = 4 (K = 5 requires 2 Barrett reductions).
#params_bconv_k5 = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969, 206307329, 207880193, 209059841, 256770049],
  aux_start = 5,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_bconv_k5} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_bconv_factors_s0_1_2_3_4_d5 : memref<5xi32> = dense<[112175913, 244261875, 174071236, 133549149, 243368434]>
  // CHECK-DAG: memref.global "private" constant @__cerium_bconv_src_inv_s0_1_2_3_4 : memref<5xi32>
  // CHECK: gpu.func @cerium_gpu_bco_k5_m1_s0_1_2_3_4_d5_behz_deg16
  // CHECK-COUNT-6: arith.mului_extended
  // CHECK-NOT: arith.mului_extended
  // CHECK: gpu.return

  // NO_BEHZ-NOT: @__cerium_bconv_src_inv
  // NO_BEHZ: memref.global "private" constant @__cerium_bconv_factors_s0_1_2_3_4_d5 : memref<5xi32> = dense<[69925757, 104533839, 78220968, 131124408, 41393051]>
  // NO_BEHZ: gpu.func @cerium_gpu_bco_k5_m1_s0_1_2_3_4_d5_nobehz_deg16
  // NO_BEHZ-COUNT-4: arith.mului_extended
  // NO_BEHZ-NOT: arith.mului_extended
  // NO_BEHZ: gpu.return
  func.func @bconv_k5_checkpoint_and_behz(
      %src: memref<5x16xi32>, %out: memref<1x16xi32>) {
    cerium_gpu.bconv %src outs(%out) <src_limb_indices = [0, 1, 2, 3, 4], dst_limb_indices = [5]> : memref<5x16xi32>, memref<1x16xi32>
    return
  }
}

// -----

// Verify deallocateUnfreedGpuAllocs safety: cast/view escapes, indirect
// deallocs, and non-entry-block allocs must NOT receive synthetic gpu.dealloc.
#params_alloc = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_alloc} {
  func.func private @opaque_identity(%x: memref<2x16xi32>) -> memref<2x16xi32>
  func.func private @opaque_sink(%x: memref<2x16xi32>)

  // CHECK-LABEL: func.func @deallocate_unfreed_safety
  // CHECK-SAME: (%[[COND:.*]]: i1)
  // CHECK: %[[RET_A:.*]] = gpu.alloc () : memref<64xi8>
  // CHECK: %[[CALL_A:.*]] = gpu.alloc () : memref<128xi8>
  // CHECK: %[[FREED_A:.*]] = gpu.alloc () : memref<2x16xi32>
  // CHECK: %[[FREED_B:.*]] = gpu.alloc () : memref<2x16xi32>
  // CHECK: %[[SEL:.*]] = arith.select %[[COND]], %[[FREED_A]], %[[FREED_B]]
  // CHECK: gpu.dealloc %[[SEL]] : memref<2x16xi32>
  // CHECK: %[[ARENA_A:.*]] = gpu.alloc () : memref<128xi8>
  // CHECK: llvm.cond_br %[[COND]], ^bb1, ^bb2
  // CHECK: ^bb1:
  // CHECK: %[[NON_ENTRY:.*]] = gpu.alloc () : memref<32xi8>
  // CHECK: ^bb2:
  // CHECK: gpu.dealloc %[[ARENA_A]] : memref<128xi8>
  // CHECK-NEXT: return
  // CHECK-NOT: gpu.dealloc
  func.func @deallocate_unfreed_safety(%cond: i1) -> (memref<?xi8>, memref<2x16xi32>) {
    %ret_a = memref.alloc() : memref<64xi8>
    %ret_cast = memref.cast %ret_a : memref<64xi8> to memref<?xi8>

    %call_a = memref.alloc() : memref<128xi8>
    %c0 = arith.constant 0 : index
    %view = memref.view %call_a[%c0][] : memref<128xi8> to memref<2x16xi32>
    %escaped = func.call @opaque_identity(%view) : (memref<2x16xi32>) -> memref<2x16xi32>

    %freed_a = memref.alloc() : memref<2x16xi32>
    %freed_b = memref.alloc() : memref<2x16xi32>
    %sel = arith.select %cond, %freed_a, %freed_b : memref<2x16xi32>
    memref.dealloc %sel : memref<2x16xi32>

    %arena_a = memref.alloc() : memref<128xi8>
    %arena_view = memref.view %arena_a[%c0][] : memref<128xi8> to memref<2x16xi32>
    func.call @opaque_sink(%arena_view) : (memref<2x16xi32>) -> ()
    llvm.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %non_entry = memref.alloc() : memref<32xi8>
    llvm.br ^bb2
  ^bb2:
    return %ret_cast, %escaped : memref<?xi8>, memref<2x16xi32>
  }
}

// -----

// Verify fusedKernelCache distinguishes body op attributes (e.g. arith.constant)
// and canonicalizes tail_rot_steps to unique slot indices.
#params_fcache = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_fcache} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK: gpu.func @cerium_gpu_fused_0_deg16
  // CHECK: arith.constant 1 : i32
  // CHECK: gpu.func @cerium_gpu_fused_1_deg16
  // CHECK: arith.constant 2 : i32
  // CHECK: gpu.func @cerium_gpu_fused_2_deg16
  // CHECK-NOT: gpu.func @cerium_gpu_fused_3_deg16
  // CHECK-LABEL: func.func @fused_cache_key_attrs_and_rotslots
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_0_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_1_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_2_deg16
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_2_deg16
  func.func @fused_cache_key_attrs_and_rotslots(
      %a: memref<2x16xi32>, %o0: memref<2x16xi32>, %o1: memref<2x16xi32>,
      %o2: memref<2x16xi32>, %o3: memref<2x16xi32>) {
    cerium_gpu.fused_kernel ins(%a : memref<2x16xi32>) outs(%o0 : memref<2x16xi32>) <limb_indices = [0, 1]> {
    ^bb0(%va: i32):
      %c1 = arith.constant 1 : i32
      %s = cerium_gpu.add_mod %va, %c1 : i32
      cerium_gpu.yield %s : i32
    }
    cerium_gpu.fused_kernel ins(%a : memref<2x16xi32>) outs(%o1 : memref<2x16xi32>) <limb_indices = [0, 1]> {
    ^bb0(%va: i32):
      %c2 = arith.constant 2 : i32
      %s = cerium_gpu.add_mod %va, %c2 : i32
      cerium_gpu.yield %s : i32
    }
    cerium_gpu.fused_kernel ins(%a : memref<2x16xi32>) outs(%o2 : memref<2x16xi32>) <limb_indices = [0, 1], has_tail_rot = [true], tail_rot_steps = [1]> {
    ^bb0(%va: i32):
      cerium_gpu.yield %va : i32
    }
    cerium_gpu.fused_kernel ins(%a : memref<2x16xi32>) outs(%o3 : memref<2x16xi32>) <limb_indices = [0, 1], has_tail_rot = [true], tail_rot_steps = [-1]> {
    ^bb0(%va: i32):
      cerium_gpu.yield %va : i32
    }
    return
  }
}

// -----

// F6: Contiguous memref cast to dynamic strides must still lower cleanly after
// peeling memref.cast.
#params_cast = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_cast} {
  // CHECK-LABEL: func.func @peel_contiguous_memref_cast
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_add_deg16
  // CHECK-NOT: cerium_gpu.add
  func.func @peel_contiguous_memref_cast(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>, %out: memref<2x16xi32>) {
    %a_cast = memref.cast %a : memref<2x16xi32> to memref<2x16xi32, strided<[?, ?], offset: ?>>
    %b_cast = memref.cast %b : memref<2x16xi32> to memref<2x16xi32, strided<[?, ?], offset: ?>>
    %out_cast = memref.cast %out : memref<2x16xi32> to memref<2x16xi32, strided<[?, ?], offset: ?>>
    cerium_gpu.add %a_cast, %b_cast outs(%out_cast) : memref<2x16xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

#params_o1 = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969, 206045185, 207093761, 207486977],
  aux_start = 3,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_o1} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_elw_limbs_0_2 : memref<2xi32> = dense<[0, 2]>
  // CHECK-DAG: memref.global "private" constant @__cerium_pmu_factors_aux3_4
  // CHECK: gpu.func @cerium_gpu_fused_
  // CHECK: llvm.load %{{.*}} : !llvm.ptr -> i32
  // COMPAT: memref.global "private" constant @__cerium_elw_limbs_0_2
  // COMPAT: llvm.inline_asm has_side_effects "ld.global.nc.L1::evict_last.u32 $0, [$1];"
  // COMPAT-LABEL: func.func @o1_load_evk_pmu_strided_and_noncontig_lowering
  // CHECK-LABEL: func.func @o1_load_evk_pmu_strided_and_noncontig_lowering
  // CHECK-NOT: cerium_gpu.load_evk
  // CHECK-NOT: cerium_gpu.fused_kernel
  // CHECK-DAG: llvm.mlir.addressof @__cerium_evk_lvl_ptr_k1_l3_s1_d0_p0
  // CHECK-DAG: llvm.mlir.addressof @__cerium_evk_lvl_ptr_k1_l3_s1_d1_p0
  // CHECK-DAG: %[[EVK_OFF16:.*]] = arith.constant 16 : i64
  // CHECK-DAG: llvm.getelementptr inbounds %{{.*}}[%[[EVK_OFF16]]] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_
  func.func @o1_load_evk_pmu_strided_and_noncontig_lowering(
      %a: memref<3x16xi32>, %acc: memref<2x16xi32>,
      %out_full: memref<3x16xi32>) {
    %evk_c = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 0, evk_limb_indices = [0, 1], key_level = 3> : memref<2x16xi32>
    %evk_s = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 1, poly_idx = 0, evk_limb_indices = [1, 2], key_level = 3> : memref<2x16xi32>
    %evk_strided = cerium_gpu.load_evk <key_kind = 1, key_step = 1, digit_idx = 0, poly_idx = 1, evk_limb_indices = [0, 2], key_level = 3> : memref<2x16xi32, strided<[32, 1]>>
    %a_strided = memref.subview %a[0, 0] [2, 16] [2, 1] : memref<3x16xi32> to memref<2x16xi32, strided<[32, 1]>>
    %out_strided = memref.subview %out_full[0, 0] [2, 16] [2, 1] : memref<3x16xi32> to memref<2x16xi32, strided<[32, 1]>>
    cerium_gpu.fused_kernel
        ins(%a_strided, %acc, %evk_c, %evk_s, %evk_strided :
            memref<2x16xi32, strided<[32, 1]>>, memref<2x16xi32>,
            memref<2x16xi32>, memref<2x16xi32>,
            memref<2x16xi32, strided<[32, 1]>>)
        outs(%out_strided : memref<2x16xi32, strided<[32, 1]>>)
        <limb_indices = [0, 2]> {
    ^bb0(%va: i32, %vacc: i32, %ve0: i32, %ve1: i32, %ve2: i32):
      %m0 = cerium_gpu.mul_lazy %va, %ve0 : (i32, i32) -> i64
      %m1 = cerium_gpu.mul_lazy %va, %ve1 : (i32, i32) -> i64
      %m2 = cerium_gpu.mul_lazy %va, %ve2 : (i32, i32) -> i64
      %sum0 = cerium_gpu.add_lazy %m0, %m1 : i64
      %sum1 = cerium_gpu.add_lazy %sum0, %m2 : i64
      %pmu = cerium_gpu.pmu_lazy %vacc, %sum1 <aux_limb_indices = [3, 4]> : (i32, i64) -> i64
      %red = cerium_gpu.barrett_reduce %pmu : i64 -> i32
      cerium_gpu.yield %red : i32
    }
    return
  }
}

// -----

#params_o2_small = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969, 206045185, 207093761, 207486977, 207880193],
  aux_start = 4,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_o2_small} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: memref.global "private" constant @__cerium_batch_bco_
  // CHECK-DAG: memref.global "private" constant @__cerium_batch_rsv_
  // CHECK-DAG: memref.global "private" constant @__cerium_batch_meta_
  // CHECK: gpu.func @cerium_gpu_batched_bco_
  // CHECK: gpu.func @cerium_gpu_batched_rsv_
  // CHECK: gpu.func @cerium_gpu_batched_mod_
  // CHECK: gpu.func @cerium_gpu_batched_fused_
  // CHECK-LABEL: func.func @o2_batched_bconv_rsv_mod_fused_lowering
  // CHECK-NOT: gpu.alloc
  // CHECK-NOT: gpu.memcpy
  // CHECK-NOT: cerium_gpu.batched_
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_bco_
  // CHECK-SAME: blocks in (%{{.*}}, %c2{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_rsv_
  // CHECK-SAME: blocks in (%{{.*}}, %c2{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_mod_
  // CHECK-SAME: blocks in (%{{.*}}, %c5{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_fused_
  // CHECK-SAME: blocks in (%{{.*}}, %c5{{.*}}, %c1{{.*}})
  func.func @o2_batched_bconv_rsv_mod_fused_lowering(
      %in2a: memref<2x16xi32>, %in2b: memref<2x16xi32>,
      %out2a: memref<2x16xi32>, %out2b: memref<2x16xi32>,
      %w0: memref<1x16xi64>, %w1: memref<1x16xi64>,
      %out3: memref<3x16xi32>,
      %pt2: memref<2x4xi32>, %pt3: memref<3x4xi32>) {
    cerium_gpu.batched_bconv ins(%in2a, %in2b : memref<2x16xi32>, memref<2x16xi32>) outs(%out2a, %out2b : memref<2x16xi32>, memref<2x16xi32>) <dst_limb_indices_list = [array<i32: 2, 3>, array<i32: 4, 5>], src_limb_indices_list = [array<i32: 0, 1>, array<i32: 1, 2>]>
    cerium_gpu.batched_rsv ins(%in2a, %in2b : memref<2x16xi32>, memref<2x16xi32>) outs(%w0, %w1 : memref<1x16xi64>, memref<1x16xi64>) <src_limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3>]>
    cerium_gpu.batched_mod_reduce ins(%w0, %w1 : memref<1x16xi64>, memref<1x16xi64>) outs(%out2a, %out3 : memref<2x16xi32>, memref<3x16xi32>) <dst_limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3, 4>], src_limb_indices_list = [array<i32: 0, 1>, array<i32: 0, 1>]>
    cerium_gpu.batched_fused ins(%in2a, %pt2, %out3, %pt3 : memref<2x16xi32>, memref<2x4xi32>, memref<3x16xi32>, memref<3x4xi32>) outs(%out2a, %out3 : memref<2x16xi32>, memref<3x16xi32>) <input_periods = [0, 2], limb_indices_list = [array<i32: 0, 1>, array<i32: 2, 3, 4>], num_inputs_per_op = 2, num_outputs_per_op = 1> {
    ^bb0(%vx: i32, %vp: i32):
      %p = cerium_gpu.mul_lazy %vx, %vp : (i32, i32) -> i64
      %pm = cerium_gpu.pmu_lazy %vx, %p <aux_limb_indices = [4, 5]> : (i32, i64) -> i64
      %r = cerium_gpu.barrett_reduce %pm : i64 -> i32
      cerium_gpu.yield %r : i32
    }
    return
  }
}

// -----

#params_o2_64k = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 206045185, 207093761, 207486977, 207880193],
  aux_start = 4,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_o2_64k} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK: gpu.func @cerium_gpu_batched_intt0_
  // CHECK: gpu.func @cerium_gpu_batched_intt1_
  // CHECK: gpu.func @cerium_gpu_batched_ntt0_
  // CHECK: gpu.func @cerium_gpu_batched_ntt1_
  // CHECK: gpu.func @cerium_gpu_batched_ntt0_{{.*}}{{.*}}_mixb
  // CHECK: gpu.func @cerium_gpu_batched_sud1_
  // CHECK-LABEL: func.func @o2_batched_ntt_intt_sud_64k_lowering
  // CHECK-NOT: gpu.alloc
  // CHECK-NOT: gpu.memcpy
  // CHECK-NOT: cerium_gpu.batched_
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_intt0_
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_intt1_
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_ntt0_
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_ntt1_
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_ntt0_{{.*}}{{.*}}_mixb
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_sud1_
  // CHECK-SAME: blocks in (%{{.*}}, %c3{{.*}}, %c1{{.*}})
  func.func @o2_batched_ntt_intt_sud_64k_lowering(
      %in1: memref<1x65536xi32>, %in2: memref<2x65536xi32>,
      %out1: memref<1x65536xi32>, %out2: memref<2x65536xi32>,
      %b2: memref<2x65536xi32>, %b1: memref<1x65536xi32>) {
    cerium_gpu.batched_intt ins(%in1, %in2 : memref<1x65536xi32>, memref<2x65536xi32>) outs(%out1, %out2 : memref<1x65536xi32>, memref<2x65536xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 2, 3>]>
    cerium_gpu.batched_ntt ins(%out1, %out2 : memref<1x65536xi32>, memref<2x65536xi32>) outs(%in1, %in2 : memref<1x65536xi32>, memref<2x65536xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 2, 3>]>
    cerium_gpu.batched_sud ins(%b2, %b1 : memref<2x65536xi32>, memref<1x65536xi32>), (%in1, %in1 : memref<1x65536xi32>, memref<1x65536xi32>) outs(%out2, %out1 : memref<2x65536xi32>, memref<1x65536xi32>) <divide_limb_indices_list = [array<i32: 3>, array<i32: 4, 5>], dropped_is_broadcast = [true, false], limb_indices_list = [array<i32: 0, 1>, array<i32: 2>]>
    return
  }
}

// -----

// O3 Gap 0D Micro-Kernel Tests: convert1 (K==1 zero smem), static workgroup
// smem (K<=48) vs dynamic smem fallback (K>48), and NTT/INTT/SuD launch bounds.

#params_k1 = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969, 206307329],
  aux_start = 1,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_k1} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_bco_k1_m2_s0_d1_2_behz_deg16({{.*}}) kernel
  // CHECK-NOT: workgroup(
  // CHECK-NOT: gpu.dynamic_shared_memory
  // CHECK-NOT: gpu.barrier
  // CHECK: return
  // CHECK-DAG: gpu.func @cerium_gpu_batched_bco_g2_u1_k1_m2{{.*}}_deg16({{.*}}) kernel
  // CHECK-NOT: workgroup(
  // CHECK-NOT: gpu.dynamic_shared_memory
  // CHECK-NOT: gpu.barrier
  // CHECK: return

  // CHECK-LABEL: func.func @bconv_convert1_zero_smem
  // NO_BEHZ-LABEL: func.func @bconv_convert1_zero_smem
  // COMPAT-LABEL: func.func @bconv_convert1_zero_smem
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k1_m2_s0_d1_2_behz_deg16 {{.*}} args(
  // CHECK-NOT: dynamic_shared_memory_size
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_batched_bco_g2_u1_k1_m2{{.*}}_deg16 {{.*}} args(
  // CHECK-NOT: dynamic_shared_memory_size
  func.func @bconv_convert1_zero_smem(
      %src: memref<1x16xi32>, %out: memref<2x16xi32>,
      %in_a: memref<1x16xi32>, %in_b: memref<1x16xi32>,
      %out_a: memref<2x16xi32>, %out_b: memref<2x16xi32>) {
    cerium_gpu.bconv %src outs(%out) <src_limb_indices = [0], dst_limb_indices = [1, 2]> : memref<1x16xi32>, memref<2x16xi32>
    cerium_gpu.batched_bconv ins(%in_a, %in_b : memref<1x16xi32>, memref<1x16xi32>)
        outs(%out_a, %out_b : memref<2x16xi32>, memref<2x16xi32>)
        <src_limb_indices_list = [array<i32: 0>, array<i32: 0>],
         dst_limb_indices_list = [array<i32: 1, 2>, array<i32: 1, 2>]>
    return
  }
}

// -----

#params_k49 = #cerium_gpu.params<
  log_n = 4,
  primes = [
    204865537, 205651969, 206307329, 207880193, 209059841,
    210370561, 211025921, 211812353, 214171649, 215482369,
    215744513, 216137729, 216924161, 217317377, 218628097,
    219676673, 220594177, 221249537, 222035969, 222167041,
    222953473, 223215617, 224002049, 224133121, 225574913,
    228065281, 228458497, 228720641, 230424577, 230686721,
    230817793, 231473153, 232390657, 232652801, 234356737,
    235798529, 236584961, 236716033, 239337473, 239861761,
    240648193, 241827841, 244842497, 244973569, 245235713,
    245760001, 246415361, 249561089, 253100033, 253493249
  ],
  aux_start = 49,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_k49} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_bco_k49_m1_s{{.*}}_d49_behz_deg16({{.*}}) kernel
  // CHECK: gpu.dynamic_shared_memory
  // CHECK: gpu.barrier

  // CHECK-LABEL: func.func @bconv_large_k_dynamic_smem_fallback
  // NO_BEHZ-LABEL: func.func @bconv_large_k_dynamic_smem_fallback
  // COMPAT-LABEL: func.func @bconv_large_k_dynamic_smem_fallback
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k49_m1_s{{.*}}_d49_behz_deg16 {{.*}} dynamic_shared_memory_size %{{.*}}
  func.func @bconv_large_k_dynamic_smem_fallback(
      %src: memref<49x16xi32>, %out: memref<1x16xi32>) {
    cerium_gpu.bconv %src outs(%out) <
      src_limb_indices = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
        40, 41, 42, 43, 44, 45, 46, 47, 48
      ],
      dst_limb_indices = [49]> : memref<49x16xi32>, memref<1x16xi32>
    return
  }
}

// -----

#params_ntt_lb = #cerium_gpu.params<
  log_n = 16,
  primes = [204865537, 205651969, 206307329, 207880193],
  aux_start = 3,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_ntt_lb} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_ntt0_deg65536{{.*}} attributes {nvvm.minctasm = 4 : i32, known_block_size = array<i32: 512, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_ntt1_deg65536{{.*}} attributes {nvvm.minctasm = 16 : i32, known_block_size = array<i32: 64, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_intt0_deg65536{{.*}} attributes {nvvm.minctasm = 16 : i32, known_block_size = array<i32: 64, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_intt1_deg65536{{.*}} attributes {nvvm.minctasm = 8 : i32, known_block_size = array<i32: 64, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_sud0_deg65536{{.*}} attributes {nvvm.minctasm = 4 : i32, known_block_size = array<i32: 512, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_sud1_drop2_deg65536{{.*}} attributes {nvvm.minctasm = 16 : i32, known_block_size = array<i32: 64, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_batched_ntt0_g2_m0x{{.*}}_deg65536{{.*}} attributes {nvvm.minctasm = 4 : i32, known_block_size = array<i32: 512, 1, 1>}
  // CHECK-DAG: gpu.func @cerium_gpu_batched_ntt1_g2_m0x{{.*}}_deg65536{{.*}} attributes {nvvm.minctasm = 16 : i32, known_block_size = array<i32: 64, 1, 1>}

  // CHECK-LABEL: func.func @ntt_intt_sud_launch_bounds
  // NO_BEHZ-LABEL: func.func @ntt_intt_sud_launch_bounds
  // COMPAT-LABEL: func.func @ntt_intt_sud_launch_bounds
  func.func @ntt_intt_sud_launch_bounds(
      %p2: memref<2x65536xi32>, %p1: memref<1x65536xi32>,
      %o2a: memref<2x65536xi32>, %o2b: memref<2x65536xi32>) {
    cerium_gpu.ntt %p2 outs(%o2a) <limb_indices = [0, 1]> : memref<2x65536xi32>, memref<2x65536xi32>
    cerium_gpu.intt %p1 outs(%p1) <limb_indices = [2]> : memref<1x65536xi32>, memref<1x65536xi32>
    cerium_gpu.sud %p2, %p1 outs(%o2b) <dropped_limb_index = 2, limb_indices = [0, 1]> : memref<2x65536xi32>, memref<1x65536xi32>, memref<2x65536xi32>
    cerium_gpu.batched_ntt ins(%o2a, %o2b : memref<2x65536xi32>, memref<2x65536xi32>)
        outs(%o2a, %o2b : memref<2x65536xi32>, memref<2x65536xi32>)
        <limb_indices_list = [array<i32: 0, 1>, array<i32: 0, 1>]>
    return
  }
}

// -----

// Regression test: K = 49 BConv at degree = 256 (log_n = 8) requires 50176 B
// shared memory at blockDimX = 256 (> 49152 B), so blockDimX halves to 128.
#params_k49_deg256 = #cerium_gpu.params<
  log_n = 8,
  primes = [
    204865537, 205651969, 206307329, 207880193, 209059841,
    210370561, 211025921, 211812353, 214171649, 215482369,
    215744513, 216137729, 216924161, 217317377, 218628097,
    219676673, 220594177, 221249537, 222035969, 222167041,
    222953473, 223215617, 224002049, 224133121, 225574913,
    228065281, 228458497, 228720641, 230424577, 230686721,
    230817793, 231473153, 232390657, 232652801, 234356737,
    235798529, 236584961, 236716033, 239337473, 239861761,
    240648193, 241827841, 244842497, 244973569, 245235713,
    245760001, 246415361, 249561089, 253100033, 253493249
  ],
  aux_start = 49,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_k49_deg256} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_bco_k49_m1_s{{.*}}_d49_behz_deg256({{.*}}) kernel attributes {known_block_size = array<i32: 128, 1, 1>}
  // CHECK-LABEL: func.func @bconv_k49_deg256_halved_block
  // CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_bco_k49_m1_s{{.*}}_d49_behz_deg256
  // CHECK-SAME: threads in (%c128, %c1, %c1)
  // CHECK-SAME: dynamic_shared_memory_size %{{.*}}
  func.func @bconv_k49_deg256_halved_block(%src: memref<49x256xi32>, %dst: memref<1x256xi32>) {
    cerium_gpu.bconv %src outs(%dst)
        <src_limb_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48],
         dst_limb_indices = [49]> : memref<49x256xi32>, memref<1x256xi32>
    return
  }
}

// -----

// Regression test: single-row batched_rsv with [0, 1] vs [1, 0] must emit
// distinct kernel symbols (not collide on shape/group count).
module attributes {cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [268435399, 268435361, 268435289], aux_start = 2, digit_policy = "cerium_28b_1gpu">} {
  // CHECK: gpu.module @cerium_kernels
  // CHECK-DAG: gpu.func @cerium_gpu_batched_rsv_g1_u1_ts0_1_deg16
  // CHECK-DAG: gpu.func @cerium_gpu_batched_rsv_g1_u1_ts1_0_deg16
  // CHECK-LABEL: func.func @batched_rsv_single_row_symbol_uniqueness
  // CHECK: gpu.launch_func{{.*}}@cerium_kernels::@cerium_gpu_batched_rsv_g1_u1_ts0_1_deg16
  // CHECK: gpu.launch_func{{.*}}@cerium_kernels::@cerium_gpu_batched_rsv_g1_u1_ts1_0_deg16
  func.func @batched_rsv_single_row_symbol_uniqueness(
      %a: memref<2x16xi32>, %b: memref<2x16xi32>,
      %o0: memref<1x16xi64>, %o1: memref<1x16xi64>) {
    cerium_gpu.batched_rsv ins(%a : memref<2x16xi32>)
        outs(%o0 : memref<1x16xi64>)
        <src_limb_indices_list = [array<i32: 0, 1>]>
    cerium_gpu.batched_rsv ins(%b : memref<2x16xi32>)
        outs(%o1 : memref<1x16xi64>)
        <src_limb_indices_list = [array<i32: 1, 0>]>
    return
  }
}
