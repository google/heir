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
    - Polynomials are limb-major 2D values `tensor<L x N x i32>` (pre-bufferization)
      or `memref<L x N x i32>` (post-bufferization), where `L` is the number of
      active limbs and `N = 2^log_n` is a power of two.
    - Wide accumulator polynomials use `i64` elements (`tensor/memref<L x N x i64>`).
    - Per-limb scalar arrays use 1D `i32` (`tensor/memref<L x i32>`).
    - Operations follow dual tensor/memref destination-passing style (DPS): in
      tensor form they implement `DestinationStyleOpInterface` with a single
      result tied to `$out`; in memref form they write to `$out` in place with
      zero results.
  }];

  let cppNamespace = "::mlir::heir::cerium_gpu";

  let extraClassDeclaration = [{
    /// Name of the module attribute that holds the scheme parameters, a
    /// `ParamsAttr`.
    static constexpr ::llvm::StringLiteral kCeriumGpuParamsAttr =
        "cerium_gpu.params";
  }];

  let useDefaultAttributePrinterParser = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_DIALECT_TD_
