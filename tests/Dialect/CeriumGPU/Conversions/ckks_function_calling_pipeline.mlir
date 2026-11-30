// RUN: heir-opt --ckks-to-cerium-gpu --cerium-gpu-horizontal-fuse --cerium-gpu-vertical-fuse --cerium-gpu-lazy-barrett --cerium-gpu-bufferize --cerium-gpu-to-gpu %s | FileCheck %s

!Z204865537 = !mod_arith.int<204865537 : i32>
!Z205651969 = !mod_arith.int<205651969 : i32>
!rns_L1 = !rns.rns<!Z204865537, !Z205651969>
#ring_L1 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**16>>
#enc = #lwe.inverse_canonical_encoding<scaling_factor = 56>
#key = #lwe.key<>
#mc = #lwe.modulus_chain<elements = <204865537 : i32, 205651969 : i32>, current = 1>
#ct_space = #lwe.ciphertext_space<ring = #ring_L1, encryption_type = ckks>
!ct = !lwe.lwe_ciphertext<encoding = #enc, ciphertext_space = #ct_space, key = #key, modulus_chain = #mc>

// Verify singleton gpu.module @cerium_kernels, horizontal fusion in @double,
// preserved func.call @double (not inlined), cerium_gpu.remapable arg attrs,
// and external workspace arg0 with zero gpu.alloc / gpu.dealloc.
// CHECK: gpu.module @cerium_kernels
// CHECK: memref.global "private" constant @__cerium_primes : memref<2xi32> = dense<[204865537, 205651969]>
// CHECK: gpu.func @cerium_gpu_fused_0_deg16
// CHECK-NOT: gpu.module
//
// CHECK-LABEL: func.func @double
// CHECK-SAME: (%[[V0:.*]]: memref<2x16xi32> {cerium_gpu.remapable}, %[[V1:.*]]: memref<2x16xi32> {cerium_gpu.remapable}, %[[DOUT0:.*]]: memref<2x16xi32> {bufferize.result}, %[[DOUT1:.*]]: memref<2x16xi32> {bufferize.result})
// CHECK-NOT: gpu.alloc
// CHECK-NOT: gpu.dealloc
// CHECK: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_fused_0_deg16
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[ARENA:.*]]: memref<256xi8>, %[[X0:.*]]: memref<2x16xi32>, %[[X1:.*]]: memref<2x16xi32>, %[[MOUT0:.*]]: memref<2x16xi32> {bufferize.result}, %[[MOUT1:.*]]: memref<2x16xi32> {bufferize.result}) attributes {cerium_gpu.workspace_bytes = 256 : i64}
// CHECK-NOT: gpu.alloc
// CHECK-NOT: gpu.dealloc
// CHECK-DAG: %[[T0:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<256xi8> to memref<2x16xi32>
// CHECK-DAG: %[[T1:.*]] = memref.view %[[ARENA]][%{{.*}}][] : memref<256xi8> to memref<2x16xi32>
// CHECK: call @double(%[[X0]], %[[X1]], %[[T0]], %[[T1]]) : (memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>, memref<2x16xi32>) -> ()
// CHECK-COUNT-2: gpu.launch_func async [%{{.*}}] @cerium_kernels::@cerium_gpu_copy_deg16
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func @__cerium_workspace_bytes_main() -> i64
// CHECK-SAME: attributes {llvm.emit_c_interface}
// CHECK: %[[C256:.*]] = arith.constant 256 : i64
// CHECK: return %[[C256]] : i64
module {
  func.func @double(%value: !ct {cerium_gpu.remapable}) -> !ct {
    %doubled = ckks.add %value, %value : (!ct, !ct) -> !ct
    return %doubled : !ct
  }

  func.func @main(%x: !ct) -> !ct {
    %result = func.call @double(%x) : (!ct) -> !ct
    return %result : !ct
  }
}
