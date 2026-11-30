// RUN: heir-opt --cerium-gpu-to-gpu --verify-diagnostics --split-input-file %s

// F6: Non-unit inner-stride subview cast to dynamic strides must be rejected after peeling memref.cast.
#params = #cerium_gpu.params<
  log_n = 3,
  primes = [204865537, 205651969, 206307329, 207880193],
  aux_start = 4,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  func.func @reject_cast_strided_subview(
      %buf: memref<4x16xi32>, %rhs: memref<2x8xi32>, %out: memref<2x8xi32>) {
    %sub = memref.subview %buf[0, 0] [2, 8] [2, 2] : memref<4x16xi32> to memref<2x8xi32, strided<[32, 2]>>
    %cast = memref.cast %sub : memref<2x8xi32, strided<[32, 2]>> to memref<2x8xi32, strided<[?, ?], offset: ?>>
    %rhs_cast = memref.cast %rhs : memref<2x8xi32> to memref<2x8xi32, strided<[?, ?], offset: ?>>
    %out_cast = memref.cast %out : memref<2x8xi32> to memref<2x8xi32, strided<[?, ?], offset: ?>>
    // expected-error @below {{requires contiguous row-major memrefs in default memory space for input, got 'memref<2x8xi32, strided<[?, ?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.add'}}
    cerium_gpu.add %cast, %rhs_cast outs(%out_cast) : memref<2x8xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

// F6: Bare dynamic-strided argument without contiguous memref.cast must be rejected.
#params = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params} {
  func.func @reject_dynamic_stride_arg(
      %lhs: memref<2x16xi32>, %rhs: memref<2x16xi32>,
      %out: memref<2x16xi32, strided<[?, ?], offset: ?>>) {
    %lhs_cast = memref.cast %lhs : memref<2x16xi32> to memref<2x16xi32, strided<[?, ?], offset: ?>>
    %rhs_cast = memref.cast %rhs : memref<2x16xi32> to memref<2x16xi32, strided<[?, ?], offset: ?>>
    // expected-error @below {{requires contiguous row-major memrefs in default memory space for operand, got 'memref<2x16xi32, strided<[?, ?], offset: ?>>'}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.add'}}
    cerium_gpu.add %lhs_cast, %rhs_cast outs(%out) : memref<2x16xi32, strided<[?, ?], offset: ?>>
    return
  }
}

// -----

// F10: bconv must cleanly reject primes outside [2^26 + 1, 2^28 - 1] instead of asserting.
#params_small = #cerium_gpu.params<
  log_n = 4,
  primes = [17, 31],
  aux_start = 1,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_small} {
  func.func @reject_bconv_small_prime(%src: memref<1x16xi32>, %out: memref<1x16xi32>) {
    // expected-error @below {{prime 17 must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.bconv'}}
    cerium_gpu.bconv %src outs(%out) <src_limb_indices = [0], dst_limb_indices = [1]> : memref<1x16xi32>, memref<1x16xi32>
    return
  }
}

// -----

// F10: mod_reduce must cleanly reject primes outside [2^26 + 1, 2^28 - 1].
#params_small_mod = #cerium_gpu.params<
  log_n = 4,
  primes = [17, 204865537],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_small_mod} {
  func.func @reject_mod_reduce_small_prime(%src: memref<1x16xi64>, %out: memref<1x16xi32>) {
    // expected-error @below {{prime 17 must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.mod_reduce'}}
    cerium_gpu.mod_reduce %src outs(%out) <src_limb_indices = [0, 1], dst_limb_indices = [1]> : memref<1x16xi64>, memref<1x16xi32>
    return
  }
}

// -----

#params_small_batched = #cerium_gpu.params<
  log_n = 4,
  primes = [17, 204865537],
  aux_start = 1,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_small_batched} {
  func.func @reject_batched_bconv_small_prime(%src: memref<1x16xi32>, %out: memref<1x16xi32>) {
    // expected-error @below {{prime 17 must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.batched_bconv'}}
    cerium_gpu.batched_bconv ins(%src, %src : memref<1x16xi32>, memref<1x16xi32>) outs(%out, %out : memref<1x16xi32>, memref<1x16xi32>) <dst_limb_indices_list = [array<i32: 1>, array<i32: 1>], src_limb_indices_list = [array<i32: 0>, array<i32: 0>]>
    return
  }
}

// -----

#params_batched_deg = #cerium_gpu.params<
  log_n = 4,
  primes = [204865537, 205651969],
  aux_start = 2,
  digit_policy = "cerium_28b_1gpu"
>

module attributes {cerium_gpu.params = #params_batched_deg} {
  func.func @reject_batched_intt_wrong_degree(%src: memref<1x16xi32>, %out: memref<1x16xi32>) {
    // expected-error @below {{NTT/INTT/SuD kernels require degree 65536, got 16}}
    // expected-error @below {{failed to legalize operation 'cerium_gpu.batched_intt'}}
    cerium_gpu.batched_intt ins(%src, %src : memref<1x16xi32>, memref<1x16xi32>) outs(%out, %out : memref<1x16xi32>, memref<1x16xi32>) <limb_indices_list = [array<i32: 0>, array<i32: 1>]>
    return
  }
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 16,
    primes = [204865537, 205651969],
    aux_start = 1,
    digit_policy = "cerium_28b_1gpu"
  >
} {
  func.func @remapable_load_plain_intt(%out: memref<1x65536xi32>) {
    // expected-error@+1 {{pool = "remapable" is not supported by this operation}}
    %pt = cerium_gpu.load_plain <plain_id = 0, pool = "remapable"> : memref<1x65536xi32>
    // expected-error@+1 {{failed to legalize operation 'cerium_gpu.intt'}}
    cerium_gpu.intt %pt outs(%out) <limb_indices = [0]> : memref<1x65536xi32>, memref<1x65536xi32>
    return
  }
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [268435399, 268435361],
    aux_start = 1,
    digit_policy = "cerium_28b_1gpu"
  >
} {
  func.func @remapable_load_plain_bconv(%out: memref<1x16xi32>) {
    // expected-error@+1 {{pool = "remapable" is not supported by this operation}}
    %pt = cerium_gpu.load_plain <plain_id = 0, pool = "remapable"> : memref<1x16xi32>
    // expected-error@+1 {{failed to legalize operation 'cerium_gpu.bconv'}}
    cerium_gpu.bconv %pt outs(%out) <src_limb_indices = [0], dst_limb_indices = [1]> : memref<1x16xi32>, memref<1x16xi32>
    return
  }
}

// -----

module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 4,
    primes = [268435399, 268435361],
    aux_start = 1,
    digit_policy = "cerium_28b_1gpu"
  >
} {
  func.func @remapable_load_plain_copy(%out: memref<1x16xi32>) {
    %pt = cerium_gpu.load_plain <plain_id = 0, pool = "remapable"> : memref<1x16xi32>
    // expected-error@+2 {{memref.copy from pool = "remapable" load_plain is not supported}}
    // expected-error@+1 {{failed to legalize operation 'memref.copy'}}
    memref.copy %pt, %out : memref<1x16xi32> to memref<1x16xi32>
    return
  }
}
