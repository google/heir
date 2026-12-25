#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_DIALECT_TD_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_DIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def CeriumGPU_Dialect : Dialect {
  let name = "cerium_gpu";
  let description = [{
    The `cerium_gpu` dialect models GPU-accelerated CKKS operations targeting
    Cerium's 28-bit RNS CUDA backend (`N = 2^log_n`, up to 64 primes with
    `q < 2^28`).

    Data representation contract:
    - Polynomials are statically shaped limb-major 2D values
      `tensor<L x N x i32>` (pre-bufferization) or `memref<L x N x i32>`
      (post-bufferization), where `L > 0` is the number of active limbs and
      `N = 2^log_n >= 2` is a power of two.
    - Wide CRT intermediate polynomials use `i64` elements
      (`tensor/memref<L x N x i64>`).
    - Per-limb scalar arrays use 1D `i32` (`tensor/memref<L x i32>`).
    - Periodic plaintexts use 2D `i32` (`tensor/memref<L x (2*P) x i32>`).
    - Low-level kernel operations follow dual tensor/memref destination-passing
      style (DPS): in tensor form they implement `DestinationStyleOpInterface`
      with one result tied to each init operand; in memref form they write to
      the init operands in place with zero results.
    - High-level CKKS and bootstrapping macro operations are `Pure` tensor-only
      operations expanded into low-level DPS primitives prior to bufferization.
  }];

  let cppNamespace = "::mlir::heir::cerium_gpu";

  let extraClassDeclaration = [{
    /// Name of the module attribute that holds the scheme parameters, a
    /// `ParamsAttr`.
    static constexpr ::llvm::StringLiteral kCeriumGpuParamsAttr =
        "cerium_gpu.params";
  }];

  let useDefaultAttributePrinterParser = 1;
  let hasInitializer = 1;
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_DIALECT_TD_
