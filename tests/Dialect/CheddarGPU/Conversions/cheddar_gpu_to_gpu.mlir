// RUN: heir-opt %s --cheddar-gpu-to-gpu --split-input-file | FileCheck %s

// CHECK-NOT: cheddar_gpu.add
// CHECK-NOT: cheddar_gpu.sub

#eval = #cheddar_gpu.form<eval>
#coeff = #cheddar_gpu.form<coeff>
#params = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params} {

  // CHECK: gpu.module @cheddar_kernels attributes {dlti.dl_spec = #dlti.dl_spec<
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_add_w32_deg65536
  // CHECK-SAME: (%[[ARG0:.*]]: memref<?x65536xi32>, %[[ARG1:.*]]: memref<?x65536xi32>, %[[ARG2:.*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %[[ARG3:.*]]: i32, %[[ARG4:.*]]: i32, %[[ARG5:.*]]: i32) kernel {
  // CHECK:     %[[BX_IDX:.*]] = gpu.block_id x
  // CHECK:     %[[TX_IDX:.*]] = gpu.thread_id x
  // CHECK:     %[[BDIM_IDX:.*]] = gpu.block_dim x
  // CHECK:     %[[BX:.*]] = arith.index_cast %[[BX_IDX]] : index to i32
  // CHECK:     %[[TX:.*]] = arith.index_cast %[[TX_IDX]] : index to i32
  // CHECK:     %[[BDIM:.*]] = arith.index_cast %[[BDIM_IDX]] : index to i32
  // CHECK:     %[[BX_DIM:.*]] = arith.muli %[[BX]], %[[BDIM]] : i32
  // CHECK:     %[[TID:.*]] = arith.addi %[[BX_DIM]], %[[TX]] : i32
  // CHECK:     %[[LOCAL_LIMB:.*]] = arith.shrui %[[TID]], %{{.*}} : i32
  // CHECK:     %[[COEFF:.*]] = arith.andi %[[TID]], %{{.*}} : i32
  // CHECK:     %[[COEFF_IDX:.*]] = arith.index_cast %[[COEFF]] : i32 to index
  // CHECK:     %[[LOCAL_LIMB_IDX:.*]] = arith.index_cast %[[LOCAL_LIMB]] : i32 to index
  // CHECK:     %[[IS_AUX:.*]] = arith.cmpi sge, %[[LOCAL_LIMB]], %[[ARG4]] : i32
  // CHECK:     %[[Q_ABS_LIMB:.*]] = arith.addi %[[LOCAL_LIMB]], %[[ARG3]] : i32
  // CHECK:     %[[AUX_OFFSET:.*]] = arith.subi %[[LOCAL_LIMB]], %[[ARG4]] : i32
  // CHECK:     %[[AUX_ABS_LIMB:.*]] = arith.addi %[[AUX_OFFSET]], %[[ARG5]] : i32
  // CHECK:     %[[ABS_LIMB:.*]] = arith.select %[[IS_AUX]], %[[AUX_ABS_LIMB]], %[[Q_ABS_LIMB]] : i32
  // CHECK:     %[[ABS_LIMB_IDX:.*]] = arith.index_cast %[[ABS_LIMB]] : i32 to index
  // CHECK:     %[[PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[Q:.*]] = memref.load %[[PRIMES]][%[[ABS_LIMB_IDX]]] : memref<4xi32>
  // CHECK:     %[[LHS:.*]] = memref.load %[[ARG1]][%[[LOCAL_LIMB_IDX]], %[[COEFF_IDX]]]
  // CHECK:     %[[RHS:.*]] = memref.load %[[ARG2]][%[[LOCAL_LIMB_IDX]], %[[COEFF_IDX]]]
  // CHECK:     %[[SUM:.*]] = arith.addi %[[LHS]], %[[RHS]] : i32
  // CHECK:     %[[IS_GE:.*]] = arith.cmpi uge, %[[SUM]], %[[Q]] : i32
  // CHECK:     %[[SUM_SUB_Q:.*]] = arith.subi %[[SUM]], %[[Q]] : i32
  // CHECK:     %[[RES:.*]] = arith.select %[[IS_GE]], %[[SUM_SUB_Q]], %[[SUM]] : i32
  // CHECK:     memref.store %[[RES]], %[[ARG0]][%[[LOCAL_LIMB_IDX]], %[[COEFF_IDX]]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_sub_w32_deg65536
  // CHECK-SAME: (%[[S_ARG0:.*]]: memref<?x65536xi32>, %[[S_ARG1:.*]]: memref<?x65536xi32>, %[[S_ARG2:.*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[S_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[S_Q:.*]] = memref.load %[[S_PRIMES]][%{{.*}}] : memref<4xi32>
  // CHECK:     %[[S_LHS:.*]] = memref.load %[[S_ARG1]]
  // CHECK:     %[[S_RHS:.*]] = memref.load %[[S_ARG2]]
  // CHECK:     %[[DIFF:.*]] = arith.subi %[[S_LHS]], %[[S_RHS]] : i32
  // CHECK:     %[[IS_LT:.*]] = arith.cmpi ult, %[[S_LHS]], %[[S_RHS]] : i32
  // CHECK:     %[[DIFF_ADD_Q:.*]] = arith.addi %[[DIFF]], %[[S_Q]] : i32
  // CHECK:     %[[S_RES:.*]] = arith.select %[[IS_LT]], %[[DIFF_ADD_Q]], %[[DIFF]] : i32
  // CHECK:     memref.store %[[S_RES]], %[[S_ARG0]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK-NOT: gpu.func @cheddar_gpu_add_w32_deg65536
  // CHECK-NOT: gpu.func @cheddar_gpu_sub_w32_deg65536

  // CHECK:   gpu.func @cheddar_gpu_neg_w32_deg65536(%[[N_ARG0:.*]]: memref<?x65536xi32>, %[[N_ARG1:.*]]: memref<?x65536xi32>, %[[N_ARG2:.*]]: i32, %[[N_ARG3:.*]]: i32, %[[N_ARG4:.*]]: i32) kernel
  // CHECK:     %[[N_Q:.*]] = memref.load %{{.*}}[%{{.*}}] : memref<4xi32>
  // CHECK:     %[[N_IN:.*]] = memref.load %[[N_ARG1]]
  // CHECK:     %[[N_ZERO:.*]] = arith.constant 0 : i32
  // CHECK:     %[[N_GT:.*]] = arith.cmpi ugt, %[[N_IN]], %[[N_ZERO]] : i32
  // CHECK:     %[[N_SUB:.*]] = arith.subi %[[N_Q]], %[[N_IN]] : i32
  // CHECK:     %[[N_RES:.*]] = arith.select %[[N_GT]], %[[N_SUB]], %[[N_ZERO]] : i32
  // CHECK:     memref.store %[[N_RES]], %[[N_ARG0]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK:   gpu.func @cheddar_gpu_add_2_w32_deg65536
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK:   gpu.func @cheddar_gpu_sub_2_w32_deg65536
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK:   gpu.func @cheddar_gpu_neg_2_w32_deg65536
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_add_basic
  // CHECK: %[[C1:.*]] = arith.constant 1 : index
  // CHECK: %[[GRID:.*]] = arith.constant 1024 : index
  // CHECK: %[[BLOCK:.*]] = arith.constant 256 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_w32_deg65536 blocks in (%[[GRID]], %[[C1]], %[[C1]]) threads in (%[[BLOCK]], %[[C1]], %[[C1]]) args(
  func.func @test_add_basic(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_add_kernel_reuse
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_w32_deg65536
  func.func @test_add_kernel_reuse(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_add_with_aux
  // CHECK-DAG: %[[PRIME_OFFSET:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NUM_Q:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[AUX_START:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_w32_deg65536
  // CHECK-SAME: %[[PRIME_OFFSET]] : i32, %[[NUM_Q]] : i32, %[[AUX_START]] : i32)
  func.func @test_add_with_aux(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_sub_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_w32_deg65536
  func.func @test_sub_basic(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.sub %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_sub_kernel_reuse
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_w32_deg65536
  func.func @test_sub_kernel_reuse(%out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.sub %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_neg_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_neg_w32_deg65536
  func.func @test_neg_basic(%out: memref<4x65536xi32>, %in: memref<4x65536xi32>) {
    cheddar_gpu.neg %out, %in <{
      in_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_add_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_2_w32_deg65536
  func.func @test_add_2_basic(
      %out_bx: memref<4x65536xi32>, %out_ax: memref<4x65536xi32>,
      %lhs_bx: memref<4x65536xi32>, %lhs_ax: memref<4x65536xi32>,
      %rhs_bx: memref<4x65536xi32>, %rhs_ax: memref<4x65536xi32>) {
    cheddar_gpu.add_2 ins(%lhs_bx, %lhs_ax, %rhs_bx, %rhs_ax) outs(%out_bx, %out_ax) <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_sub_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_2_w32_deg65536
  func.func @test_sub_2_basic(
      %out_bx: memref<4x65536xi32>, %out_ax: memref<4x65536xi32>,
      %lhs_bx: memref<4x65536xi32>, %lhs_ax: memref<4x65536xi32>,
      %rhs_bx: memref<4x65536xi32>, %rhs_ax: memref<4x65536xi32>) {
    cheddar_gpu.sub_2 ins(%lhs_bx, %lhs_ax, %rhs_bx, %rhs_ax) outs(%out_bx, %out_ax) <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_neg_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_neg_2_w32_deg65536
  func.func @test_neg_2_basic(
      %out_bx: memref<4x65536xi32>, %out_ax: memref<4x65536xi32>,
      %in_bx: memref<4x65536xi32>, %in_ax: memref<4x65536xi32>) {
    cheddar_gpu.neg_2 ins(%in_bx, %in_ax) outs(%out_bx, %out_ax) <{
      in_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_add_and_sub
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_w32_deg65536
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_w32_deg65536
  func.func @test_add_and_sub(%out1: memref<4x65536xi32>, %out2: memref<4x65536xi32>, %lhs: memref<4x65536xi32>, %rhs: memref<4x65536xi32>) {
    cheddar_gpu.add %out1, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    cheddar_gpu.sub %out2, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_64} {

  // CHECK: gpu.module @cheddar_kernels
  // CHECK:   memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK:   gpu.func @cheddar_gpu_add_w64_deg65536
  // CHECK-SAME: (%[[ARG0:.*]]: memref<?x65536xi64>, %[[ARG1:.*]]: memref<?x65536xi64>, %[[ARG2:.*]]: memref<?x65536xi64>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi64>
  // CHECK:     %[[Q:.*]] = memref.load %[[PRIMES]]
  // CHECK:     %[[LHS:.*]] = memref.load %[[ARG1]]
  // CHECK:     %[[RHS:.*]] = memref.load %[[ARG2]]
  // CHECK:     %[[SUM:.*]] = arith.addi %[[LHS]], %[[RHS]] : i64
  // CHECK:     %[[IS_GE:.*]] = arith.cmpi uge, %[[SUM]], %[[Q]] : i64
  // CHECK:     %[[SUM_SUB_Q:.*]] = arith.subi %[[SUM]], %[[Q]] : i64
  // CHECK:     %[[RES:.*]] = arith.select %[[IS_GE]], %[[SUM_SUB_Q]], %[[SUM]] : i64
  // CHECK:     memref.store %[[RES]], %[[ARG0]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_add_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_w64_deg65536
  func.func @test_add_64bit(%out: memref<4x65536xi64>, %lhs: memref<4x65536xi64>, %rhs: memref<4x65536xi64>) {
    cheddar_gpu.add %out, %lhs, %rhs <{
      lhs_form = #eval,
      rhs_form = #eval,
      out_form = #eval,
      num_aux = 1 : i64
    }> : memref<4x65536xi64>
    return
  }
}

// -----

module {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK:   gpu.func @cheddar_gpu_copy_w32_deg65536
  // CHECK:     memref.load
  // CHECK:     memref.store
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_zero_pad_w32_deg65536
  // CHECK:     arith.constant 0 : i32
  // CHECK:     memref.store
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_copy_and_zero_pad
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_copy_w32_deg65536
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_zero_pad_w32_deg65536
  func.func @test_copy_and_zero_pad(
      %out: memref<4x65536xi32>, %in: memref<2x65536xi32>) {
    "cheddar_gpu.copy"(%out, %in) <{
      in_limb_range = array<i64: 0, 2>,
      out_limb_range = array<i64: 0, 2>
    }> : (memref<4x65536xi32>, memref<2x65536xi32>) -> ()
    "cheddar_gpu.zero_pad"(%out) <{
      limb_range = array<i64: 2, 4>
    }> : (memref<4x65536xi32>) -> ()
    return
  }
}

// -----

#eval = #cheddar_gpu.form<eval>
#params_const = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_const} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_add_const_w32_deg65536
  // CHECK:     memref.load %{{.*}}[%{{.*}}] : memref<?xi32>
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_sub_const_w32_deg65536
  // CHECK:     memref.load %{{.*}}[%{{.*}}] : memref<?xi32>
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_sub_opposite_const_w32_deg65536
  // CHECK:     memref.load %{{.*}}[%{{.*}}] : memref<?xi32>
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_const_ops
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_add_const_w32_deg65536
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_const_w32_deg65536
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_sub_opposite_const_w32_deg65536
  func.func @test_const_ops(
      %out: memref<3x65536xi32>, %in: memref<3x65536xi32>, %cst: memref<3xi32>) {
    cheddar_gpu.add_const %out, %in, %cst <{
      in_form = #eval,
      out_form = #eval
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    cheddar_gpu.sub_const %out, %in, %cst <{
      in_form = #eval,
      out_form = #eval
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    cheddar_gpu.sub_opposite_const %out, %in, %cst <{
      in_form = #eval,
      out_form = #eval
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.permute
// CHECK-NOT: cheddar_gpu.permute_2

#params_perm = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_perm} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-NOT: @__cheddar_primes
  // CHECK:   gpu.func @cheddar_gpu_permute_w32_deg65536
  // CHECK-SAME: (%[[P_OUT:.*]]: memref<?x65536xi32>, %[[P_IN:.*]]: memref<?x65536xi32>, %[[P_GAL:.*]]: i32, %[[P_OST:.*]]: index, %[[P_IST:.*]]: index) kernel {
  // CHECK:     %[[P_BREV0:.*]] = llvm.intr.bitreverse(%{{.*}}) : (i32) -> i32
  // CHECK:     %[[P_SH0:.*]] = arith.shrui %[[P_BREV0]], %{{.*}} : i32
  // CHECK:     %[[P_ONE:.*]] = arith.constant 1 : i32
  // CHECK:     %[[P_E:.*]] = arith.addi %[[P_SH0]], %[[P_ONE]] : i32
  // CHECK:     %[[P_PROD:.*]] = arith.muli %[[P_E]], %[[P_GAL]] : i32
  // CHECK:     %[[P_PM1:.*]] = arith.subi %[[P_PROD]], %[[P_ONE]] : i32
  // CHECK:     %[[P_BREV1:.*]] = llvm.intr.bitreverse(%[[P_PM1]]) : (i32) -> i32
  // CHECK:     %[[P_SH1:.*]] = arith.shrui %[[P_BREV1]], %{{.*}} : i32
  // CHECK:     %[[P_INL:.*]] = arith.addi %{{.*}}, %[[P_IST]] : index
  // CHECK:     %[[P_OUTL:.*]] = arith.addi %{{.*}}, %[[P_OST]] : index
  // CHECK:     %[[P_VAL:.*]] = memref.load %[[P_IN]][%[[P_INL]], %{{.*}}]
  // CHECK:     memref.store %[[P_VAL]], %[[P_OUT]][%[[P_OUTL]], %{{.*}}]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_permute_2_w32_deg65536
  // CHECK-SAME: (%[[P2_OBX:.*]]: memref<?x65536xi32>, %[[P2_OAX:.*]]: memref<?x65536xi32>, %[[P2_IBX:.*]]: memref<?x65536xi32>, %[[P2_IAX:.*]]: memref<?x65536xi32>, %{{.*}}: i32, %{{.*}}: index, %{{.*}}: index) kernel {
  // CHECK:     %[[P2_VBX:.*]] = memref.load %[[P2_IBX]]
  // CHECK:     memref.store %[[P2_VBX]], %[[P2_OBX]]
  // CHECK:     %[[P2_VAX:.*]] = memref.load %[[P2_IAX]]
  // CHECK:     memref.store %[[P2_VAX]], %[[P2_OAX]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_permute_galois
  // CHECK-DAG: %[[GAL5:.*]] = arith.constant 5 : i32
  // CHECK-DAG: %[[O0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[I0:.*]] = arith.constant 0 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_w32_deg65536
  // CHECK-SAME: %[[GAL5]] : i32, %[[O0]] : index, %[[I0]] : index)
  func.func @test_permute_galois(%out: memref<4x65536xi32>, %in: memref<4x65536xi32>) {
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_permute_conj
  // CHECK: %[[GAL_CONJ:.*]] = arith.constant 131071 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_w32_deg65536
  // CHECK-SAME: %[[GAL_CONJ]] : i32
  func.func @test_permute_conj(%out: memref<4x65536xi32>, %in: memref<4x65536xi32>) {
    cheddar_gpu.permute %out, %in <{
      conj
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_permute_limb_ranges
  // CHECK-DAG: %[[PR_GRID:.*]] = arith.constant 512 : index
  // CHECK-DAG: %[[PR_OST:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[PR_IST:.*]] = arith.constant 1 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_w32_deg65536 blocks in (%[[PR_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[PR_OST]] : index, %[[PR_IST]] : index)
  func.func @test_permute_limb_ranges(%out: memref<4x65536xi32>, %in: memref<4x65536xi32>) {
    cheddar_gpu.permute %out, %in <{
      galois = 5 : i64,
      in_limb_range = array<i64: 1, 2>,
      out_limb_range = array<i64: 2, 2>
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_permute_2_ops
  // CHECK: %[[GAL125:.*]] = arith.constant 125 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_2_w32_deg65536
  // CHECK-SAME: %[[GAL125]] : i32
  // CHECK: %[[GAL2_CONJ:.*]] = arith.constant 131071 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_2_w32_deg65536
  // CHECK-SAME: %[[GAL2_CONJ]] : i32
  func.func @test_permute_2_ops(
      %out_bx: memref<4x65536xi32>, %out_ax: memref<4x65536xi32>,
      %in_bx: memref<4x65536xi32>, %in_ax: memref<4x65536xi32>) {
    cheddar_gpu.permute_2 ins(%in_bx, %in_ax) outs(%out_bx, %out_ax) <{
      galois = 125 : i64
    }> : memref<4x65536xi32>
    cheddar_gpu.permute_2 ins(%in_bx, %in_ax) outs(%out_bx, %out_ax) <{
      conj
    }> : memref<4x65536xi32>
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.mul
// CHECK-NOT: cheddar_gpu.mul_const

#params_mul = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mul} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi32> = dense<
  // CHECK:   gpu.func @cheddar_gpu_mul_w32_deg65536
  // CHECK-SAME: (%[[M_OUT:.*]]: memref<?x65536xi32>, %[[M_LHS:.*]]: memref<?x65536xi32>, %[[M_RHS:.*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[M_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[M_Q:.*]] = memref.load %[[M_PRIMES]][%[[M_PIDX:.*]]] : memref<4xi32>
  // CHECK:     %[[M_QINVS:.*]] = memref.get_global @__cheddar_q_inv : memref<4xi32>
  // CHECK:     %[[M_QINV:.*]] = memref.load %[[M_QINVS]][%[[M_PIDX]]] : memref<4xi32>
  // CHECK:     %[[M_L:.*]] = memref.load %[[M_LHS]]
  // CHECK:     %[[M_R:.*]] = memref.load %[[M_RHS]]
  // CHECK:     %[[M_LO:.*]], %[[M_HI:.*]] = arith.mulsi_extended %[[M_L]], %[[M_R]] : i32
  // CHECK:     %[[M_M:.*]] = arith.muli %[[M_LO]], %[[M_QINV]] : i32
  // CHECK:     %{{.*}}, %[[M_T:.*]] = arith.mulsi_extended %[[M_M]], %[[M_Q]] : i32
  // CHECK:     %[[M_SUB:.*]] = arith.subi %[[M_HI]], %[[M_T]] : i32
  // CHECK:     %[[M_ZERO:.*]] = arith.constant 0 : i32
  // CHECK:     %[[M_NEG:.*]] = arith.cmpi slt, %[[M_SUB]], %[[M_ZERO]] : i32
  // CHECK:     %[[M_ADDQ:.*]] = arith.addi %[[M_SUB]], %[[M_Q]] : i32
  // CHECK:     %[[M_RES:.*]] = arith.select %[[M_NEG]], %[[M_ADDQ]], %[[M_SUB]] : i32
  // CHECK:     memref.store %[[M_RES]], %[[M_OUT]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_mul_const_w32_deg65536
  // CHECK-SAME: (%[[MC_OUT:.*]]: memref<?x65536xi32>, %[[MC_IN:.*]]: memref<?x65536xi32>, %[[MC_CST:.*]]: memref<?xi32>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[MC_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[MC_Q:.*]] = memref.load %[[MC_PRIMES]][%[[MC_PIDX:.*]]] : memref<4xi32>
  // CHECK:     %[[MC_QINVS:.*]] = memref.get_global @__cheddar_q_inv : memref<4xi32>
  // CHECK:     %[[MC_QINV:.*]] = memref.load %[[MC_QINVS]][%[[MC_PIDX]]] : memref<4xi32>
  // CHECK:     %[[MC_INVAL:.*]] = memref.load %[[MC_IN]]
  // CHECK:     %[[MC_CSTVAL:.*]] = memref.load %[[MC_CST]][%{{.*}}] : memref<?xi32>
  // CHECK:     %[[MC_LO:.*]], %[[MC_HI:.*]] = arith.mulsi_extended %[[MC_INVAL]], %[[MC_CSTVAL]] : i32
  // CHECK:     %[[MC_M:.*]] = arith.muli %[[MC_LO]], %[[MC_QINV]] : i32
  // CHECK:     %{{.*}}, %[[MC_T:.*]] = arith.mulsi_extended %[[MC_M]], %[[MC_Q]] : i32
  // CHECK:     %[[MC_SUB:.*]] = arith.subi %[[MC_HI]], %[[MC_T]] : i32
  // CHECK:     %[[MC_RES:.*]] = arith.select %{{.*}}, %{{.*}}, %[[MC_SUB]] : i32
  // CHECK:     memref.store %[[MC_RES]], %[[MC_OUT]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_mul_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_w32_deg65536
  func.func @test_mul_basic(
      %out: memref<4x65536xi32>, %lhs: memref<4x65536xi32>,
      %rhs: memref<4x65536xi32>) {
    cheddar_gpu.mul %out, %lhs, %rhs <{
      num_aux = 1 : i64
    }> : memref<4x65536xi32>
    return
  }

  // CHECK: func.func @test_mul_kernel_reuse
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_w32_deg65536
  func.func @test_mul_kernel_reuse(
      %out: memref<3x65536xi32>, %lhs: memref<3x65536xi32>,
      %rhs: memref<3x65536xi32>) {
    cheddar_gpu.mul %out, %lhs, %rhs : memref<3x65536xi32>
    return
  }

  // CHECK: func.func @test_mul_const_basic
  // CHECK-DAG: %[[MC0_POFF:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[MC0_NUMQ:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[MC0_AUX:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_const_w32_deg65536
  // CHECK-SAME: %[[MC0_POFF]] : i32, %[[MC0_NUMQ]] : i32, %[[MC0_AUX]] : i32)
  func.func @test_mul_const_basic(
      %out: memref<3x65536xi32>, %in: memref<3x65536xi32>,
      %cst: memref<3xi32>) {
    cheddar_gpu.mul_const %out, %in, %cst
        : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }

  // CHECK: func.func @test_mul_const_with_offset_and_aux
  // CHECK-DAG: %[[MC1_POFF:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[MC1_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[MC1_AUX:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_const_w32_deg65536
  // CHECK-SAME: %[[MC1_POFF]] : i32, %[[MC1_NUMQ]] : i32, %[[MC1_AUX]] : i32)
  func.func @test_mul_const_with_offset_and_aux(
      %out: memref<3x65536xi32>, %in: memref<3x65536xi32>,
      %cst: memref<3xi32>) {
    cheddar_gpu.mul_const %out, %in, %cst <{
      prime_offset = 1 : i64,
      num_aux = 1 : i64
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_mul_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mul_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi64> = dense<
  // CHECK:   gpu.func @cheddar_gpu_mul_w64_deg65536
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.muli %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_mul_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_w64_deg65536
  func.func @test_mul_64bit(
      %out: memref<4x65536xi64>, %lhs: memref<4x65536xi64>,
      %rhs: memref<4x65536xi64>) {
    cheddar_gpu.mul %out, %lhs, %rhs <{
      num_aux = 1 : i64
    }> : memref<4x65536xi64>
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.tensor
// CHECK-NOT: cheddar_gpu.tensor_square

#params_tensor = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_tensor} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi32> = dense<
  // CHECK:   gpu.func @cheddar_gpu_tensor_w32_deg65536
  // CHECK-SAME: (%[[T_OBX:[^:]*]]: memref<?x65536xi32>, %[[T_OAX:[^:]*]]: memref<?x65536xi32>, %[[T_ORX:[^:]*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %[[T_B1:[^:]*]]: memref<?x65536xi32>, %[[T_A1:[^:]*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %[[T_B2:[^:]*]]: memref<?x65536xi32>, %[[T_A2:[^:]*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[T_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[T_Q:.*]] = memref.load %[[T_PRIMES]][%[[T_PIDX:.*]]] : memref<4xi32>
  // CHECK:     %[[T_QINVS:.*]] = memref.get_global @__cheddar_q_inv : memref<4xi32>
  // CHECK:     %[[T_QINV:.*]] = memref.load %[[T_QINVS]][%[[T_PIDX]]] : memref<4xi32>
  // CHECK:     %[[T_VB1:.*]] = memref.load %[[T_B1]]
  // CHECK:     %[[T_VA1:.*]] = memref.load %[[T_A1]]
  // CHECK:     %[[T_VB2:.*]] = memref.load %[[T_B2]]
  // CHECK:     %[[T_VA2:.*]] = memref.load %[[T_A2]]
  // CHECK:     %[[T_B1SQ:.*]] = arith.subi %[[T_VB1]], %[[T_Q]] : i32
  // CHECK:     %[[T_S1:.*]] = arith.addi %[[T_B1SQ]], %[[T_VA1]] : i32
  // CHECK:     %[[T_B2SQ:.*]] = arith.subi %[[T_VB2]], %[[T_Q]] : i32
  // CHECK:     %[[T_S2:.*]] = arith.addi %[[T_B2SQ]], %[[T_VA2]] : i32
  // CHECK:     arith.mulsi_extended %[[T_S1]], %[[T_S2]] : i32
  // CHECK:     arith.mulsi_extended %[[T_VB1]], %[[T_VB2]] : i32
  // CHECK:     arith.mulsi_extended %[[T_VA1]], %[[T_VA2]] : i32
  // CHECK:     arith.cmpi ult, %{{.*}}, %{{.*}} : i32
  // CHECK:     arith.cmpi ult, %{{.*}}, %{{.*}} : i32
  // CHECK:     memref.store %{{.*}}, %[[T_OBX]]
  // CHECK:     memref.store %{{.*}}, %[[T_OAX]]
  // CHECK:     memref.store %{{.*}}, %[[T_ORX]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_tensor_square_w32_deg65536
  // CHECK-SAME: (%[[TS_OBX:[^:]*]]: memref<?x65536xi32>, %[[TS_OAX:[^:]*]]: memref<?x65536xi32>, %[[TS_ORX:[^:]*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %[[TS_B:[^:]*]]: memref<?x65536xi32>, %[[TS_A:[^:]*]]: memref<?x65536xi32>,
  // CHECK-SAME:  %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[TS_VB:.*]] = memref.load %[[TS_B]]
  // CHECK:     %[[TS_VA:.*]] = memref.load %[[TS_A]]
  // CHECK:     arith.mulsi_extended %[[TS_VB]], %[[TS_VB]] : i32
  // CHECK:     arith.mulsi_extended %[[TS_VB]], %[[TS_VA]] : i32
  // CHECK:     arith.addi %[[TS_BA:.*]], %[[TS_BA]] : i32
  // CHECK:     arith.mulsi_extended %[[TS_VA]], %[[TS_VA]] : i32
  // CHECK:     memref.store %{{.*}}, %[[TS_OBX]]
  // CHECK:     memref.store %{{.*}}, %[[TS_OAX]]
  // CHECK:     memref.store %{{.*}}, %[[TS_ORX]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_tensor_basic
  // CHECK-DAG: %[[T0_POFF:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[T0_NUMQ:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[T0_AUX:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_tensor_w32_deg65536
  // CHECK-SAME: %[[T0_POFF]] : i32, %[[T0_NUMQ]] : i32, %[[T0_AUX]] : i32)
  func.func @test_tensor_basic(
      %out_bx: memref<3x65536xi32>, %out_ax: memref<3x65536xi32>,
      %out_rx: memref<3x65536xi32>, %src1_bx: memref<3x65536xi32>,
      %src1_ax: memref<3x65536xi32>, %src2_bx: memref<3x65536xi32>,
      %src2_ax: memref<3x65536xi32>) {
    cheddar_gpu.tensor ins(%src1_bx, %src1_ax, %src2_bx, %src2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<3x65536xi32>
    return
  }

  // CHECK: func.func @test_tensor_kernel_reuse
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_tensor_w32_deg65536
  func.func @test_tensor_kernel_reuse(
      %out_bx: memref<2x65536xi32>, %out_ax: memref<2x65536xi32>,
      %out_rx: memref<2x65536xi32>, %src1_bx: memref<2x65536xi32>,
      %src1_ax: memref<2x65536xi32>, %src2_bx: memref<2x65536xi32>,
      %src2_ax: memref<2x65536xi32>) {
    cheddar_gpu.tensor ins(%src1_bx, %src1_ax, %src2_bx, %src2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<2x65536xi32>
    return
  }

  // CHECK: func.func @test_tensor_square_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_tensor_square_w32_deg65536
  func.func @test_tensor_square_basic(
      %out_bx: memref<3x65536xi32>, %out_ax: memref<3x65536xi32>,
      %out_rx: memref<3x65536xi32>, %src_bx: memref<3x65536xi32>,
      %src_ax: memref<3x65536xi32>) {
    cheddar_gpu.tensor_square ins(%src_bx, %src_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<3x65536xi32>
    return
  }
}

// -----

#params_tensor_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_tensor_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi64> = dense<
  // CHECK:   gpu.func @cheddar_gpu_tensor_w64_deg65536
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_tensor_square_w64_deg65536
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_tensor_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_tensor_w64_deg65536
  func.func @test_tensor_64bit(
      %out_bx: memref<3x65536xi64>, %out_ax: memref<3x65536xi64>,
      %out_rx: memref<3x65536xi64>, %src1_bx: memref<3x65536xi64>,
      %src1_ax: memref<3x65536xi64>, %src2_bx: memref<3x65536xi64>,
      %src2_ax: memref<3x65536xi64>) {
    cheddar_gpu.tensor ins(%src1_bx, %src1_ax, %src2_bx, %src2_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<3x65536xi64>
    return
  }

  // CHECK: func.func @test_tensor_square_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_tensor_square_w64_deg65536
  func.func @test_tensor_square_64bit(
      %out_bx: memref<3x65536xi64>, %out_ax: memref<3x65536xi64>,
      %out_rx: memref<3x65536xi64>, %src_bx: memref<3x65536xi64>,
      %src_ax: memref<3x65536xi64>) {
    cheddar_gpu.tensor_square ins(%src_bx, %src_ax)
        outs(%out_bx, %out_ax, %out_rx) : memref<3x65536xi64>
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.permute_accum
// CHECK-NOT: cheddar_gpu.permute_accum_2

#params_pa = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_w32_deg65536_k2
  // CHECK-SAME: (%[[PA_OUT:[^:]*]]: memref<?x65536xi32>, %[[PA_S0:[^:]*]]: memref<?x65536xi32>, %[[PA_S1:[^:]*]]: memref<?x65536xi32>, %[[PA_G0:[^:]*]]: i32, %[[PA_G1:[^:]*]]: i32, %[[PA_OST:[^:]*]]: i32, %[[PA_POFF:[^:]*]]: i32, %[[PA_NUMQ:[^:]*]]: i32, %[[PA_AUX:[^:]*]]: i32) kernel {
  // CHECK:     %[[PA_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[PA_Q:.*]] = memref.load %[[PA_PRIMES]]
  // CHECK:     %[[PA_OST_IDX:.*]] = arith.index_cast %[[PA_OST]] : i32 to index
  // CHECK:     %[[PA_LIMB:.*]] = arith.addi %{{.*}}, %[[PA_OST_IDX]] : index
  // CHECK:     %[[PA_BREV0:.*]] = llvm.intr.bitreverse(%{{.*}}) : (i32) -> i32
  // CHECK:     %[[PA_SH0:.*]] = arith.shrui %[[PA_BREV0]], %{{.*}} : i32
  // CHECK:     %[[PA_ONE:.*]] = arith.constant 1 : i32
  // CHECK:     %[[PA_E:.*]] = arith.addi %[[PA_SH0]], %[[PA_ONE]] : i32
  // CHECK:     %[[PA_P0:.*]] = arith.muli %[[PA_E]], %[[PA_G0]] : i32
  // CHECK:     %[[PA_PM1_0:.*]] = arith.subi %[[PA_P0]], %[[PA_ONE]] : i32
  // CHECK:     %[[PA_BREV1:.*]] = llvm.intr.bitreverse(%[[PA_PM1_0]]) : (i32) -> i32
  // CHECK:     %[[PA_SH1:.*]] = arith.shrui %[[PA_BREV1]], %{{.*}} : i32
  // CHECK:     %[[PA_V0:.*]] = memref.load %[[PA_S0]][%[[PA_LIMB]], %{{.*}}]
  // CHECK:     %[[PA_P1:.*]] = arith.muli %[[PA_E]], %[[PA_G1]] : i32
  // CHECK:     %[[PA_PM1_1:.*]] = arith.subi %[[PA_P1]], %[[PA_ONE]] : i32
  // CHECK:     %[[PA_BREV2:.*]] = llvm.intr.bitreverse(%[[PA_PM1_1]]) : (i32) -> i32
  // CHECK:     %[[PA_SH2:.*]] = arith.shrui %[[PA_BREV2]], %{{.*}} : i32
  // CHECK:     %[[PA_V1:.*]] = memref.load %[[PA_S1]][%[[PA_LIMB]], %{{.*}}]
  // CHECK:     %[[PA_SUM:.*]] = arith.addi %[[PA_V0]], %[[PA_V1]] : i32
  // CHECK:     %[[PA_GE:.*]] = arith.cmpi uge, %[[PA_SUM]], %[[PA_Q]] : i32
  // CHECK:     %[[PA_SUB:.*]] = arith.subi %[[PA_SUM]], %[[PA_Q]] : i32
  // CHECK:     %[[PA_RES:.*]] = arith.select %[[PA_GE]], %[[PA_SUB]], %[[PA_SUM]] : i32
  // CHECK:     memref.store %[[PA_RES]], %[[PA_OUT]][%[[PA_LIMB]], %{{.*}}]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_w32_deg65536_k2_acc
  // CHECK-SAME: (%[[PAA_OUT:[^:]*]]: memref<?x65536xi32>, %[[PAA_ACC:[^:]*]]: memref<?x65536xi32>, %[[PAA_S0:[^:]*]]: memref<?x65536xi32>, %[[PAA_S1:[^:]*]]: memref<?x65536xi32>, %{{.*}}: i32, %{{.*}}: i32, %[[PAA_OST:[^:]*]]: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[PAA_OST_IDX:.*]] = arith.index_cast %[[PAA_OST]] : i32 to index
  // CHECK:     %[[PAA_LIMB:.*]] = arith.addi %{{.*}}, %[[PAA_OST_IDX]] : index
  // CHECK:     %[[PAA_VA:.*]] = memref.load %[[PAA_ACC]][%[[PAA_LIMB]], %{{.*}}]
  // CHECK:     %[[PAA_V0:.*]] = memref.load %[[PAA_S0]][%[[PAA_LIMB]], %{{.*}}]
  // CHECK:     arith.addi %[[PAA_VA]], %[[PAA_V0]] : i32
  // CHECK:     %[[PAA_V1:.*]] = memref.load %[[PAA_S1]][%[[PAA_LIMB]], %{{.*}}]
  // CHECK:     arith.addi %{{.*}}, %[[PAA_V1]] : i32
  // CHECK:     memref.store %{{.*}}, %[[PAA_OUT]][%[[PAA_LIMB]], %{{.*}}]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_2_w32_deg65536_k2
  // CHECK-SAME: (%[[PA2_OBX:[^:]*]]: memref<?x65536xi32>, %[[PA2_OAX:[^:]*]]: memref<?x65536xi32>, %[[PA2_SB0:[^:]*]]: memref<?x65536xi32>, %[[PA2_SA0:[^:]*]]: memref<?x65536xi32>, %[[PA2_SB1:[^:]*]]: memref<?x65536xi32>, %[[PA2_SA1:[^:]*]]: memref<?x65536xi32>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     memref.load %[[PA2_SB0]]
  // CHECK:     memref.load %[[PA2_SA0]]
  // CHECK:     memref.load %[[PA2_SB1]]
  // CHECK:     memref.load %[[PA2_SA1]]
  // CHECK:     memref.store %{{.*}}, %[[PA2_OBX]]
  // CHECK:     memref.store %{{.*}}, %[[PA2_OAX]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_2_w32_deg65536_k2_acc
  // CHECK-SAME: (%{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: memref<?x65536xi32>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_permute_accum_basic
  // CHECK-DAG: %[[PA0_G0:.*]] = arith.constant 5 : i32
  // CHECK-DAG: %[[PA0_G1:.*]] = arith.constant 25 : i32
  // CHECK-DAG: %[[PA0_OST:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[PA0_POFF:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[PA0_NUMQ:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[PA0_AUX:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_w32_deg65536_k2
  // CHECK-SAME: %[[PA0_G0]] : i32, %[[PA0_G1]] : i32, %[[PA0_OST]] : i32, %[[PA0_POFF]] : i32, %[[PA0_NUMQ]] : i32, %[[PA0_AUX]] : i32)
  func.func @test_permute_accum_basic(
      %out: memref<3x65536xi32>, %s0: memref<3x65536xi32>,
      %s1: memref<3x65536xi32>) {
    cheddar_gpu.permute_accum %out, srcs(%s0, %s1) <{
      galois_factors = array<i64: 5, 25>
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>) -> ()
    return
  }

  // CHECK: func.func @test_permute_accum_with_acc_and_ranges
  // CHECK-DAG: %[[PAR_GRID:.*]] = arith.constant 768 : index
  // CHECK-DAG: %[[PAR_G0:.*]] = arith.constant 5 : i32
  // CHECK-DAG: %[[PAR_G1:.*]] = arith.constant 125 : i32
  // CHECK-DAG: %[[PAR_OST:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[PAR_POFF:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[PAR_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[PAR_AUX:.*]] = arith.constant 3 : i32
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_w32_deg65536_k2_acc blocks in (%[[PAR_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[PAR_G0]] : i32, %[[PAR_G1]] : i32, %[[PAR_OST]] : i32, %[[PAR_POFF]] : i32, %[[PAR_NUMQ]] : i32, %[[PAR_AUX]] : i32)
  func.func @test_permute_accum_with_acc_and_ranges(
      %out: memref<4x65536xi32>, %acc: memref<4x65536xi32>,
      %s0: memref<4x65536xi32>, %s1: memref<4x65536xi32>) {
    cheddar_gpu.permute_accum %out, acc(%acc), srcs(%s0, %s1) <{
      galois_factors = array<i64: 5, 125>,
      out_limb_range = array<i64: 1, 3>,
      prime_offset = 1 : i64,
      num_aux = 1 : i64
    }> : (memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>) -> ()
    return
  }

  // In-place accumulation (`acc == out`) is safe for any `out_limb_range`,
  // since `acc` and `out` are both indexed at `localLimb + outStart`.
  // CHECK: func.func @test_permute_accum_in_place_acc
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_w32_deg65536_k2_acc
  func.func @test_permute_accum_in_place_acc(
      %acc: memref<3x65536xi32>, %s0: memref<3x65536xi32>,
      %s1: memref<3x65536xi32>) {
    cheddar_gpu.permute_accum %acc, acc(%acc), srcs(%s0, %s1) <{
      galois_factors = array<i64: 5, 25>,
      out_limb_range = array<i64: 1, 2>
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>) -> ()
    return
  }

  // CHECK: func.func @test_permute_accum_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_2_w32_deg65536_k2
  func.func @test_permute_accum_2_basic(
      %out_bx: memref<3x65536xi32>, %out_ax: memref<3x65536xi32>,
      %sb0: memref<3x65536xi32>, %sa0: memref<3x65536xi32>,
      %sb1: memref<3x65536xi32>, %sa1: memref<3x65536xi32>) {
    cheddar_gpu.permute_accum_2 %out_bx, %out_ax, srcs_bx(%sb0, %sb1),
        srcs_ax(%sa0, %sa1) <{
      galois_factors = array<i64: 5, 125>
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>) -> ()
    return
  }

  // CHECK: func.func @test_permute_accum_2_with_acc
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_2_w32_deg65536_k2_acc
  func.func @test_permute_accum_2_with_acc(
      %out_bx: memref<4x65536xi32>, %out_ax: memref<4x65536xi32>,
      %acc_bx: memref<4x65536xi32>, %acc_ax: memref<4x65536xi32>,
      %sb0: memref<4x65536xi32>, %sa0: memref<4x65536xi32>,
      %sb1: memref<4x65536xi32>, %sa1: memref<4x65536xi32>) {
    cheddar_gpu.permute_accum_2 %out_bx, %out_ax, acc(%acc_bx, %acc_ax),
        srcs_bx(%sb0, %sb1), srcs_ax(%sa0, %sa1) <{
      galois_factors = array<i64: 5, 25>,
      num_aux = 1 : i64
    }> : (memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>) -> ()
    return
  }
}

// -----

#params_pa_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_pa_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_w64_deg65536_k2_acc
  // CHECK:     arith.addi %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.cmpi uge, %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_permute_accum_2_w64_deg65536_k2
  // CHECK:     arith.addi %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_permute_accum_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_w64_deg65536_k2_acc
  func.func @test_permute_accum_64bit(
      %out: memref<3x65536xi64>, %acc: memref<3x65536xi64>,
      %s0: memref<3x65536xi64>, %s1: memref<3x65536xi64>) {
    cheddar_gpu.permute_accum %out, acc(%acc), srcs(%s0, %s1) <{
      galois_factors = array<i64: 5, 25>
    }> : (memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>) -> ()
    return
  }

  // CHECK: func.func @test_permute_accum_2_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_permute_accum_2_w64_deg65536_k2
  func.func @test_permute_accum_2_64bit(
      %out_bx: memref<3x65536xi64>, %out_ax: memref<3x65536xi64>,
      %sb0: memref<3x65536xi64>, %sa0: memref<3x65536xi64>,
      %sb1: memref<3x65536xi64>, %sa1: memref<3x65536xi64>) {
    cheddar_gpu.permute_accum_2 %out_bx, %out_ax, srcs_bx(%sb0, %sb1),
        srcs_ax(%sa0, %sa1) <{
      galois_factors = array<i64: 5, 25>
    }> : (memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>) -> ()
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.cp_accum
// CHECK-NOT: cheddar_gpu.cp_accum_add
// CHECK-NOT: cheddar_gpu.cp_accum_2
// CHECK-NOT: cheddar_gpu.cp_accum_add_2

#params_cpa = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi32> = dense<
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_w32_deg65536_k2_r2_r1
  // CHECK-SAME: (%[[CPA_OUT:[^:]*]]: memref<?x65536xi32>, %[[CPA_C0:[^:]*]]: memref<?x65536xi32>, %[[CPA_P0:[^:]*]]: memref<?x65536xi32>, %[[CPA_C1:[^:]*]]: memref<?x65536xi32>, %[[CPA_P1:[^:]*]]: memref<?xi32>, %[[CPA_OST:[^:]*]]: i32, %[[CPA_POFF:[^:]*]]: i32, %[[CPA_NUMQ:[^:]*]]: i32, %[[CPA_AUX:[^:]*]]: i32, %[[CPA_COFF0:[^:]*]]: i32, %[[CPA_CAUX0:[^:]*]]: i32, %[[CPA_MOFF0:[^:]*]]: i32, %[[CPA_MAUX0:[^:]*]]: i32, %[[CPA_COFF1:[^:]*]]: i32, %[[CPA_CAUX1:[^:]*]]: i32, %[[CPA_MOFF1:[^:]*]]: i32, %[[CPA_MAUX1:[^:]*]]: i32) kernel {
  // CHECK:     %[[CPA_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[CPA_Q:.*]] = memref.load %[[CPA_PRIMES]][%[[CPA_PIDX:.*]]] : memref<4xi32>
  // CHECK:     %[[CPA_QINVS:.*]] = memref.get_global @__cheddar_q_inv : memref<4xi32>
  // CHECK:     %[[CPA_QINV:.*]] = memref.load %[[CPA_QINVS]][%[[CPA_PIDX]]] : memref<4xi32>
  // CHECK:     arith.select %{{.*}}, %[[CPA_CAUX0]], %[[CPA_COFF0]] : i32
  // CHECK:     arith.select %{{.*}}, %[[CPA_MAUX0]], %[[CPA_MOFF0]] : i32
  // CHECK:     %[[CPA_VP0:.*]] = memref.load %[[CPA_P0]]
  // CHECK:     %[[CPA_VC0:.*]] = memref.load %[[CPA_C0]]
  // CHECK:     arith.mulsi_extended %[[CPA_VC0]], %[[CPA_VP0]] : i32
  // CHECK:     arith.select %{{.*}}, %[[CPA_CAUX1]], %[[CPA_COFF1]] : i32
  // CHECK:     arith.select %{{.*}}, %[[CPA_MAUX1]], %[[CPA_MOFF1]] : i32
  // CHECK:     %[[CPA_VP1:.*]] = memref.load %[[CPA_P1]][%{{.*}}] : memref<?xi32>
  // CHECK:     %[[CPA_VC1:.*]] = memref.load %[[CPA_C1]]
  // CHECK:     arith.mulsi_extended %[[CPA_VC1]], %[[CPA_VP1]] : i32
  // CHECK:     arith.addi %{{.*}}, %{{.*}} : i32
  // CHECK:     arith.cmpi uge, %{{.*}}, %[[CPA_Q]] : i32
  // CHECK:     memref.store %{{.*}}, %[[CPA_OUT]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_add_w32_deg65536_k1_r1
  // CHECK-SAME: (%[[CPAA_OUT:[^:]*]]: memref<?x65536xi32>, %[[CPAA_ACC:[^:]*]]: memref<?x65536xi32>, %[[CPAA_C0:[^:]*]]: memref<?x65536xi32>, %[[CPAA_P0:[^:]*]]: memref<?xi32>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     %[[CPAA_VA:.*]] = memref.load %[[CPAA_ACC]]
  // CHECK:     %[[CPAA_VP0:.*]] = memref.load %[[CPAA_P0]][%{{.*}}] : memref<?xi32>
  // CHECK:     %[[CPAA_VC0:.*]] = memref.load %[[CPAA_C0]]
  // CHECK:     arith.mulsi_extended %[[CPAA_VC0]], %[[CPAA_VP0]] : i32
  // CHECK:     arith.addi %[[CPAA_VA]], %{{.*}} : i32
  // CHECK:     memref.store %{{.*}}, %[[CPAA_OUT]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_2_w32_deg65536_k2_r2_r1
  // CHECK-SAME: (%[[CPA2_OBX:[^:]*]]: memref<?x65536xi32>, %[[CPA2_OAX:[^:]*]]: memref<?x65536xi32>, %[[CPA2_CB0:[^:]*]]: memref<?x65536xi32>, %[[CPA2_CA0:[^:]*]]: memref<?x65536xi32>, %[[CPA2_P0:[^:]*]]: memref<?x65536xi32>, %[[CPA2_CB1:[^:]*]]: memref<?x65536xi32>, %[[CPA2_CA1:[^:]*]]: memref<?x65536xi32>, %[[CPA2_P1:[^:]*]]: memref<?xi32>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     memref.load %[[CPA2_P0]]
  // CHECK:     memref.load %[[CPA2_CB0]]
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i32
  // CHECK:     memref.load %[[CPA2_CA0]]
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i32
  // CHECK:     memref.store %{{.*}}, %[[CPA2_OBX]]
  // CHECK:     memref.store %{{.*}}, %[[CPA2_OAX]]
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_add_2_w32_deg65536_k1_r1
  // CHECK-SAME: (%[[CPAA2_OBX:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_OAX:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_ABX:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_AAX:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_CB0:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_CA0:[^:]*]]: memref<?x65536xi32>, %[[CPAA2_P0:[^:]*]]: memref<?xi32>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32) kernel {
  // CHECK:     memref.load %[[CPAA2_ABX]]
  // CHECK:     memref.load %[[CPAA2_AAX]]
  // CHECK:     memref.store %{{.*}}, %[[CPAA2_OBX]]
  // CHECK:     memref.store %{{.*}}, %[[CPAA2_OAX]]
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_cp_accum_full_ct_and_offsets
  // CHECK: %[[CPA0_OST:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPA0_POFF:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPA0_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK: %[[CPA0_AUX:.*]] = arith.constant 3 : i32
  // CHECK: %[[CPA0_COFF0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPA0_CAUX0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPA0_MOFF0:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPA0_MAUX0:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPA0_COFF1:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPA0_CAUX1:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPA0_MOFF1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPA0_MAUX1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPA0_GRID:.*]] = arith.constant 768 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_w32_deg65536_k2_r2_r1 blocks in (%[[CPA0_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[CPA0_OST]] : i32, %[[CPA0_POFF]] : i32, %[[CPA0_NUMQ]] : i32, %[[CPA0_AUX]] : i32, %[[CPA0_COFF0]] : i32, %[[CPA0_CAUX0]] : i32, %[[CPA0_MOFF0]] : i32, %[[CPA0_MAUX0]] : i32, %[[CPA0_COFF1]] : i32, %[[CPA0_CAUX1]] : i32, %[[CPA0_MOFF1]] : i32, %[[CPA0_MAUX1]] : i32)
  func.func @test_cp_accum_full_ct_and_offsets(
      %out: memref<3x65536xi32>, %c0_full: memref<4x65536xi32>,
      %p0: memref<3x65536xi32>, %c1: memref<3x65536xi32>, %p1_full: memref<4xi32>) {
    cheddar_gpu.cp_accum %out, ct_srcs(%c0_full, %c1), common_srcs(%p0, %p1_full) <{
      prime_offset = 1 : i64,
      num_aux = 1 : i64
    }> : (memref<3x65536xi32>, memref<4x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<4xi32>) -> ()
    return
  }

  // Full-sized ct and common buffers (dim0 == outTotalLimbs == 4 > outCount == 3)
  // must still receive prime_offset / aux-gap offsets when out_limb_range slices out.
  // CHECK: func.func @test_cp_accum_limb_range_with_full_srcs
  // CHECK: %[[CPALR_OST:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_POFF:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK: %[[CPALR_AUX:.*]] = arith.constant 3 : i32
  // CHECK: %[[CPALR_COFF0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_CAUX0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_MOFF0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_MAUX0:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_COFF1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_CAUX1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_MOFF1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_MAUX1:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPALR_GRID:.*]] = arith.constant 768 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_w32_deg65536_k2_r2_r1 blocks in (%[[CPALR_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[CPALR_OST]] : i32, %[[CPALR_POFF]] : i32, %[[CPALR_NUMQ]] : i32, %[[CPALR_AUX]] : i32, %[[CPALR_COFF0]] : i32, %[[CPALR_CAUX0]] : i32, %[[CPALR_MOFF0]] : i32, %[[CPALR_MAUX0]] : i32, %[[CPALR_COFF1]] : i32, %[[CPALR_CAUX1]] : i32, %[[CPALR_MOFF1]] : i32, %[[CPALR_MAUX1]] : i32)
  func.func @test_cp_accum_limb_range_with_full_srcs(
      %out: memref<4x65536xi32>, %c0: memref<4x65536xi32>,
      %p0: memref<4x65536xi32>, %c1: memref<4x65536xi32>, %p1: memref<4xi32>) {
    cheddar_gpu.cp_accum %out, ct_srcs(%c0, %c1), common_srcs(%p0, %p1) <{
      out_limb_range = array<i64: 1, 3>,
      prime_offset = 1 : i64,
      num_aux = 1 : i64
    }> : (memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4x65536xi32>, memref<4xi32>) -> ()
    return
  }

  // CHECK: func.func @test_cp_accum_add_with_limb_range
  // CHECK: %[[CPAA0_OST:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPAA0_POFF:.*]] = arith.constant 1 : i32
  // CHECK: %[[CPAA0_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK: %[[CPAA0_AUX:.*]] = arith.constant 3 : i32
  // CHECK: %[[CPAA0_Z0:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPAA0_Z1:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPAA0_Z2:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPAA0_Z3:.*]] = arith.constant 0 : i32
  // CHECK: %[[CPAA0_GRID:.*]] = arith.constant 512 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_add_w32_deg65536_k1_r1 blocks in (%[[CPAA0_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[CPAA0_OST]] : i32, %[[CPAA0_POFF]] : i32, %[[CPAA0_NUMQ]] : i32, %[[CPAA0_AUX]] : i32, %[[CPAA0_Z0]] : i32, %[[CPAA0_Z1]] : i32, %[[CPAA0_Z2]] : i32, %[[CPAA0_Z3]] : i32)
  func.func @test_cp_accum_add_with_limb_range(
      %out: memref<4x65536xi32>, %acc: memref<4x65536xi32>,
      %c0: memref<2x65536xi32>, %p0: memref<2xi32>) {
    cheddar_gpu.cp_accum_add %out, acc(%acc), ct_srcs(%c0), common_srcs(%p0) <{
      out_limb_range = array<i64: 1, 2>
    }> : (memref<4x65536xi32>, memref<4x65536xi32>, memref<2x65536xi32>, memref<2xi32>) -> ()
    return
  }

  // CHECK: func.func @test_cp_accum_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_2_w32_deg65536_k2_r2_r1
  func.func @test_cp_accum_2_basic(
      %out_bx: memref<3x65536xi32>, %out_ax: memref<3x65536xi32>,
      %cb0: memref<3x65536xi32>, %ca0: memref<3x65536xi32>,
      %p0: memref<3x65536xi32>, %cb1: memref<3x65536xi32>,
      %ca1: memref<3x65536xi32>, %p1: memref<3xi32>) {
    cheddar_gpu.cp_accum_2 %out_bx, %out_ax, ct_bx_srcs(%cb0, %cb1),
        ct_ax_srcs(%ca0, %ca1), common_srcs(%p0, %p1)
        : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }

  // CHECK: func.func @test_cp_accum_add_2_basic
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_add_2_w32_deg65536_k1_r1
  func.func @test_cp_accum_add_2_basic(
      %out_bx: memref<3x65536xi32>, %out_ax: memref<3x65536xi32>,
      %acc_bx: memref<3x65536xi32>, %acc_ax: memref<3x65536xi32>,
      %cb0: memref<3x65536xi32>, %ca0: memref<3x65536xi32>,
      %p0: memref<3xi32>) {
    cheddar_gpu.cp_accum_add_2 %out_bx, %out_ax, acc(%acc_bx, %acc_ax),
        ct_bx_srcs(%cb0), ct_ax_srcs(%ca0), common_srcs(%p0)
        : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_cpa_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_cpa_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi64> = dense<
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_w64_deg65536_k1_r2
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.muli %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK:   gpu.func @cheddar_gpu_cp_accum_add_2_w64_deg65536_k1_r1
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.addi %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_cp_accum_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_w64_deg65536_k1_r2
  func.func @test_cp_accum_64bit(
      %out: memref<3x65536xi64>, %c0: memref<3x65536xi64>,
      %p0: memref<3x65536xi64>) {
    cheddar_gpu.cp_accum %out, ct_srcs(%c0), common_srcs(%p0)
        : (memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>) -> ()
    return
  }

  // CHECK: func.func @test_cp_accum_add_2_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_cp_accum_add_2_w64_deg65536_k1_r1
  func.func @test_cp_accum_add_2_64bit(
      %out_bx: memref<3x65536xi64>, %out_ax: memref<3x65536xi64>,
      %acc_bx: memref<3x65536xi64>, %acc_ax: memref<3x65536xi64>,
      %cb0: memref<3x65536xi64>, %ca0: memref<3x65536xi64>,
      %p0: memref<3xi64>) {
    cheddar_gpu.cp_accum_add_2 %out_bx, %out_ax, acc(%acc_bx, %acc_ax),
        ct_bx_srcs(%cb0), ct_ax_srcs(%ca0), common_srcs(%p0)
        : (memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3x65536xi64>, memref<3xi64>) -> ()
    return
  }
}

// -----

// CHECK-NOT: cheddar_gpu.mul_imag_unit

#params_iunit = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iunit} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi32> = dense<
  // CHECK:   gpu.func @cheddar_gpu_mul_iunit_w32_deg65536
  // CHECK-SAME: (%[[IU_OUT:[^:]*]]: memref<?x65536xi32>, %[[IU_IN:[^:]*]]: memref<?x65536xi32>, %[[IU_VEC:[^:]*]]: memref<?xi32>, %[[IU_OST:[^:]*]]: index, %[[IU_IST:[^:]*]]: index) kernel {
  // CHECK:     %[[IU_COEFF:.*]] = arith.index_cast %{{.*}} : i32 to index
  // CHECK:     %[[IU_LLIMB:.*]] = arith.index_cast %{{.*}} : i32 to index
  // CHECK:     %[[IU_OLIMB:.*]] = arith.addi %[[IU_LLIMB]], %[[IU_OST]] : index
  // CHECK:     %[[IU_ILIMB:.*]] = arith.addi %[[IU_LLIMB]], %[[IU_IST]] : index
  // CHECK:     %[[IU_PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[IU_QINVS:.*]] = memref.get_global @__cheddar_q_inv : memref<4xi32>
  // CHECK:     %[[IU_Q:.*]] = memref.load %[[IU_PRIMES]][%[[IU_OLIMB]]] : memref<4xi32>
  // CHECK:     %[[IU_QINV:.*]] = memref.load %[[IU_QINVS]][%[[IU_OLIMB]]] : memref<4xi32>
  // CHECK:     %[[IU_VAL:.*]] = memref.load %[[IU_IN]][%[[IU_ILIMB]], %[[IU_COEFF]]] : memref<?x65536xi32>
  // CHECK:     %[[IU_PSI:.*]] = memref.load %[[IU_VEC]][%[[IU_OLIMB]]] : memref<?xi32>
  // CHECK:     %[[IU_HALF:.*]] = arith.constant 32768 : index
  // CHECK:     %[[IU_SEC:.*]] = arith.cmpi uge, %[[IU_COEFF]], %[[IU_HALF]] : index
  // CHECK:     %[[IU_GT0:.*]] = arith.cmpi ugt, %[[IU_PSI]], %{{.*}} : i32
  // CHECK:     %[[IU_QSUB:.*]] = arith.subi %[[IU_Q]], %[[IU_PSI]] : i32
  // CHECK:     %[[IU_NEG:.*]] = arith.select %[[IU_GT0]], %[[IU_QSUB]], %{{.*}} : i32
  // CHECK:     %[[IU_FAC:.*]] = arith.select %[[IU_SEC]], %[[IU_NEG]], %[[IU_PSI]] : i32
  // CHECK:     arith.mulsi_extended %[[IU_VAL]], %[[IU_FAC]] : i32
  // CHECK:     memref.store %{{.*}}, %[[IU_OUT]][%[[IU_OLIMB]], %[[IU_COEFF]]] : memref<?x65536xi32>
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK-NOT: gpu.func @cheddar_gpu_mul_iunit_w32_deg65536

  // CHECK: func.func @test_mul_imag_unit_basic
  // CHECK-DAG: %[[IU0_OST:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[IU0_IST:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[IU0_GRID:.*]] = arith.constant 768 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_iunit_w32_deg65536 blocks in (%[[IU0_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[IU0_OST]] : index, %[[IU0_IST]] : index)
  func.func @test_mul_imag_unit_basic(
      %out: memref<3x65536xi32>, %in: memref<3x65536xi32>,
      %i_unit: memref<3xi32>) {
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }

  // CHECK: func.func @test_mul_imag_unit_limb_ranges
  // CHECK-DAG: %[[IU1_OST:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[IU1_IST:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[IU1_GRID:.*]] = arith.constant 512 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_iunit_w32_deg65536 blocks in (%[[IU1_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[IU1_OST]] : index, %[[IU1_IST]] : index)
  func.func @test_mul_imag_unit_limb_ranges(
      %out: memref<3x65536xi32>, %in: memref<3x65536xi32>,
      %i_unit: memref<3xi32>) {
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit <{
      in_limb_range = array<i64: 0, 2>,
      out_limb_range = array<i64: 1, 2>
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }

  // CHECK: func.func @test_mul_imag_unit_in_place
  // CHECK-DAG: %[[IU2_OST:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[IU2_IST:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[IU2_GRID:.*]] = arith.constant 512 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_iunit_w32_deg65536 blocks in (%[[IU2_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[IU2_OST]] : index, %[[IU2_IST]] : index)
  func.func @test_mul_imag_unit_in_place(
      %buf: memref<3x65536xi32>, %i_unit: memref<3xi32>) {
    cheddar_gpu.mul_imag_unit %buf, %buf, %i_unit <{
      in_limb_range = array<i64: 1, 2>,
      out_limb_range = array<i64: 1, 2>
    }> : (memref<3x65536xi32>, memref<3x65536xi32>, memref<3xi32>) -> ()
    return
  }
}

// -----

#params_iunit_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_iunit_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-DAG: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-DAG: memref.global "private" constant @__cheddar_q_inv : memref<4xi64> = dense<
  // CHECK:   gpu.func @cheddar_gpu_mul_iunit_w64_deg65536
  // CHECK:     arith.cmpi ugt, %{{.*}}, %{{.*}} : i64
  // CHECK:     arith.mulsi_extended %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_mul_imag_unit_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mul_iunit_w64_deg65536
  func.func @test_mul_imag_unit_64bit(
      %out: memref<3x65536xi64>, %in: memref<3x65536xi64>,
      %i_unit: memref<3xi64>) {
    cheddar_gpu.mul_imag_unit %out, %in, %i_unit
        : (memref<3x65536xi64>, memref<3x65536xi64>, memref<3xi64>) -> ()
    return
  }
}

// -----

#params_mutm_32 = #cheddar_gpu.params<word = 32, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_32} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK: memref.global "private" constant @__cheddar_primes : memref<4xi32> = dense<[17, 97, 193, 257]>
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_mod_up_to_max_w32_deg65536
  // CHECK-SAME: (%[[ARG0:[^:]*]]: memref<?x65536xi32>, %[[ARG1:[^:]*]]: memref<?x65536xi32>, %[[ARG2:[^:]*]]: index, %[[ARG3:[^:]*]]: i32, %[[ARG4:[^:]*]]: i32, %[[ARG5:[^:]*]]: i32) kernel
  // CHECK:     %[[COEFF:.*]] = arith.index_cast %{{.*}} : i32 to index
  // CHECK:     %[[LLIMB:.*]] = arith.index_cast %{{.*}} : i32 to index
  // CHECK:     %[[PRIMES:.*]] = memref.get_global @__cheddar_primes : memref<4xi32>
  // CHECK:     %[[Q:.*]] = memref.load %[[PRIMES]][%{{.*}}] : memref<4xi32>
  // CHECK:     %[[OLIMB:.*]] = arith.addi %[[LLIMB]], %[[ARG2]] : index
  // CHECK:     %[[C0:.*]] = arith.constant 0 : index
  // CHECK:     %[[IN_VAL:.*]] = memref.load %[[ARG1]][%[[C0]], %[[COEFF]]] : memref<?x65536xi32>
  // CHECK:     %[[RES:.*]] = arith.remui %[[IN_VAL]], %[[Q]] : i32
  // CHECK:     memref.store %[[RES]], %[[ARG0]][%[[OLIMB]], %[[COEFF]]] : memref<?x65536xi32>
  // CHECK:     gpu.return
  // CHECK:   }
  // CHECK-NOT: gpu.func @cheddar_gpu_mod_up_to_max_w32_deg65536

  // CHECK: func.func @test_mod_up_to_max_basic
  // CHECK-DAG: %[[M0_OST:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[M0_POFF:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[M0_NUMQ:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[M0_AUX:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[M0_GRID:.*]] = arith.constant 1024 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mod_up_to_max_w32_deg65536 blocks in (%[[M0_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[M0_OST]] : index, %[[M0_POFF]] : i32, %[[M0_NUMQ]] : i32, %[[M0_AUX]] : i32)
  func.func @test_mod_up_to_max_basic(
      %out: memref<4x65536xi32>, %in: memref<1x65536xi32>) {
    cheddar_gpu.mod_up_to_max %out, %in <{
      num_aux = 1 : i64,
      prime_offset = 0 : i64
    }> : (memref<4x65536xi32>, memref<1x65536xi32>) -> ()
    return
  }

  // CHECK: func.func @test_mod_up_to_max_out_limb_range
  // CHECK-DAG: %[[M1_OST:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[M1_POFF:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[M1_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[M1_AUX:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[M1_GRID:.*]] = arith.constant 512 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mod_up_to_max_w32_deg65536 blocks in (%[[M1_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[M1_OST]] : index, %[[M1_POFF]] : i32, %[[M1_NUMQ]] : i32, %[[M1_AUX]] : i32)
  func.func @test_mod_up_to_max_out_limb_range(
      %out: memref<4x65536xi32>, %in: memref<1x65536xi32>) {
    cheddar_gpu.mod_up_to_max %out, %in <{
      out_limb_range = array<i64: 1, 2>
    }> : (memref<4x65536xi32>, memref<1x65536xi32>) -> ()
    return
  }

  // CHECK: func.func @test_mod_up_to_max_in_place_disjoint
  // CHECK-DAG: %[[M2_OST:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[M2_POFF:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[M2_NUMQ:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[M2_AUX:.*]] = arith.constant 3 : i32
  // CHECK-DAG: %[[M2_GRID:.*]] = arith.constant 512 : index
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mod_up_to_max_w32_deg65536 blocks in (%[[M2_GRID]], %{{.*}}, %{{.*}}) threads in (%{{.*}}, %{{.*}}, %{{.*}}) args({{.*}}%[[M2_OST]] : index, %[[M2_POFF]] : i32, %[[M2_NUMQ]] : i32, %[[M2_AUX]] : i32)
  func.func @test_mod_up_to_max_in_place_disjoint(
      %buf: memref<4x65536xi32>) {
    cheddar_gpu.mod_up_to_max %buf, %buf <{
      out_limb_range = array<i64: 1, 2>
    }> : (memref<4x65536xi32>, memref<4x65536xi32>) -> ()
    return
  }
}

// -----

#params_mutm_64 = #cheddar_gpu.params<word = 64, log_n = 16, ter = [17], main = [97, 193], aux = [257], level_config = [[[2 : i32, 1 : i32]]], alpha = 1, dnum = 0>

module attributes {cheddar_gpu.params = #params_mutm_64} {
  // CHECK: gpu.module @cheddar_kernels
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK: memref.global "private" constant @__cheddar_primes : memref<4xi64> = dense<[17, 97, 193, 257]>
  // CHECK-NOT: @__cheddar_q_inv
  // CHECK:   gpu.func @cheddar_gpu_mod_up_to_max_w64_deg65536
  // CHECK:     arith.remui %{{.*}}, %{{.*}} : i64
  // CHECK:     gpu.return
  // CHECK:   }

  // CHECK: func.func @test_mod_up_to_max_64bit
  // CHECK: gpu.launch_func @cheddar_kernels::@cheddar_gpu_mod_up_to_max_w64_deg65536
  func.func @test_mod_up_to_max_64bit(
      %out: memref<3x65536xi64>, %in: memref<1x65536xi64>) {
    cheddar_gpu.mod_up_to_max %out, %in
        : (memref<3x65536xi64>, memref<1x65536xi64>) -> ()
    return
  }
}
