// RUN: heir-opt --verify-diagnostics --split-input-file %s

// ParamsAttr: log_n must be >= 1
module attributes {
  // expected-error @below {{failed to verify that 'log_n' is in [1, 30]}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 0, primes = [17], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: log_n must be <= 30
module attributes {
  // expected-error @below {{failed to verify that 'log_n' is in [1, 30]}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 31, primes = [17], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: primes must be non-empty
module attributes {
  // expected-error @below {{failed to verify that 'primes' has 1 to 64 entries}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [], aux_start = 0, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: primes must have at most 64 entries
module attributes {
  // expected-error @below {{failed to verify that 'primes' has 1 to 64 entries}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17], aux_start = 64, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: prime must be > 1
module attributes {
  // expected-error @below {{failed to verify that every entry of 'primes' is in (1, 2^28)}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [1], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: prime must be < 2^28
module attributes {
  // expected-error @below {{failed to verify that every entry of 'primes' is in (1, 2^28)}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [268435456], aux_start = 1, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: aux_start must be <= primes.size()
module attributes {
  // expected-error @below {{failed to verify that 'aux_start' is <= primes.size()}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17, 31], aux_start = 3, digit_policy = "cerium_28b_1gpu">
} {}

// -----

// ParamsAttr: digit_policy must be non-empty
module attributes {
  // expected-error @below {{failed to verify that 'digit_policy' is non-empty}}
  cerium_gpu.params = #cerium_gpu.params<log_n = 4, primes = [17], aux_start = 1, digit_policy = "">
} {}

// -----

// BootstrapParamsAttr: preset must be non-empty
module attributes {
  // expected-error @below {{failed to verify that 'preset' is non-empty}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>
} {}

// -----

// BootstrapParamsAttr: in_limbs must be positive
module attributes {
  // expected-error @below {{failed to verify that 'in_limbs' is positive}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "p", in_limbs = 0, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>
} {}

// -----

// BootstrapParamsAttr: out_limbs must be positive
module attributes {
  // expected-error @below {{failed to verify that 'out_limbs' is positive}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "p", in_limbs = 2, out_limbs = 0, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 3>
} {}

// -----

// BootstrapParamsAttr: eval_limbs must be >= out_limbs
module attributes {
  // expected-error @below {{failed to verify that 'eval_limbs' is >= 'out_limbs'}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "p", in_limbs = 2, out_limbs = 5, eval_limbs = 4, num_c2s_stages = 4, num_s2c_stages = 3>
} {}

// -----

// BootstrapParamsAttr: num_c2s_stages must be positive
module attributes {
  // expected-error @below {{failed to verify that 'num_c2s_stages' is positive}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "p", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 0, num_s2c_stages = 3>
} {}

// -----

// BootstrapParamsAttr: num_s2c_stages must be positive
module attributes {
  // expected-error @below {{failed to verify that 'num_s2c_stages' is positive}}
  cerium_gpu.bp = #cerium_gpu.bootstrap_params<preset = "p", in_limbs = 2, out_limbs = 3, eval_limbs = 5, num_c2s_stages = 4, num_s2c_stages = 0>
} {}
