// RUN: heir-opt --verify-roundtrip %s | FileCheck %s

// CHECK: module attributes
// CHECK-SAME: cerium_gpu.params = #cerium_gpu.params<log_n = 16, primes = [268369921, 267976705, 267780097, 267583489], aux_start = 3, digit_policy = "cerium_28b_1gpu">
module attributes {
  cerium_gpu.params = #cerium_gpu.params<
    log_n = 16,
    primes = [268369921, 267976705, 267780097, 267583489],
    aux_start = 3,
    digit_policy = "cerium_28b_1gpu"
  >
} {
  // CHECK: func.func @test_attributes()
  // CHECK-SAME: bp = #cerium_gpu.bootstrap_params<preset = "cerium_32k_33levels", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>
  // CHECK-SAME: ek_boot = #cerium_gpu.eval_key_kind<bootstrap>
  // CHECK-SAME: ek_boot2 = #cerium_gpu.eval_key_kind<bootstrap2>
  // CHECK-SAME: ek_conj = #cerium_gpu.eval_key_kind<conjugation>
  // CHECK-SAME: ek_eph = #cerium_gpu.eval_key_kind<ephemeral>
  // CHECK-SAME: ek_relin = #cerium_gpu.eval_key_kind<relinearization>
  // CHECK-SAME: ek_rot = #cerium_gpu.eval_key_kind<rotation>
  // CHECK-SAME: ek_rot_inv = #cerium_gpu.eval_key_kind<rotation_inv>
  // CHECK-SAME: pool_pinned = #cerium_gpu.plain_pool_kind<pinned>
  // CHECK-SAME: pool_remappable = #cerium_gpu.plain_pool_kind<remappable>
  func.func @test_attributes() attributes {
    bp = #cerium_gpu.bootstrap_params<
      preset = "cerium_32k_33levels",
      in_limbs = 2,
      out_limbs = 3,
      eval_limbs = 5,
      num_c2s_stages = 4,
      num_s2c_stages = 3
    >,
    ek_boot = #cerium_gpu.eval_key_kind<bootstrap>,
    ek_boot2 = #cerium_gpu.eval_key_kind<bootstrap2>,
    ek_conj = #cerium_gpu.eval_key_kind<conjugation>,
    ek_eph = #cerium_gpu.eval_key_kind<ephemeral>,
    ek_relin = #cerium_gpu.eval_key_kind<relinearization>,
    ek_rot = #cerium_gpu.eval_key_kind<rotation>,
    ek_rot_inv = #cerium_gpu.eval_key_kind<rotation_inv>,
    pool_pinned = #cerium_gpu.plain_pool_kind<pinned>,
    pool_remappable = #cerium_gpu.plain_pool_kind<remappable>
  } {
    return
  }
}
