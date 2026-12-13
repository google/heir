#ifndef LIB_DIALECT_CHEDDARGPU_CONVERSIONS_CHEDDARGPUTOGPU_KERNELBUILDERS_H_
#define LIB_DIALECT_CHEDDARGPU_CONVERSIONS_CHEDDARGPUTOGPU_KERNELBUILDERS_H_

#include <cstdint>
#include <optional>

#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"
#include "llvm/include/llvm/ADT/StringRef.h"              // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"              // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar_gpu {

/// Module-level parameter struct extracted from module attribute.
struct ModuleParams {
  ParamsAttr params;
  uint32_t word;
  uint32_t logN;
  int64_t degree;
};

/// Name of the singleton GPU module that collects all CheddarGPU kernels.
inline constexpr StringLiteral kCheddarGpuModuleName = "cheddar_kernels";

/// Extracts module-level parameters from the module containing `op`.
std::optional<ModuleParams> getModuleParams(Operation* op);

/// Helper to cast the outermost dimension of a MemRef to dynamic.
Value castToDynamicFirstDim(OpBuilder& b, Location loc, Value val);

/// Attaches NVPTX64 data layout specification to the GPU module so that 64-bit
/// memory accesses are properly aligned and lowered to 64-bit PTX memory ops.
void attachNvptxDataLayout(gpu::GPUModuleOp gpuMod);

/// Finds or creates the singleton gpu.module named `kCheddarGpuModuleName`
/// in the given parent ModuleOp, and marks the parent module as a container
/// module.
gpu::GPUModuleOp getOrCreateGpuModule(
    ModuleOp module, StringRef moduleName = kCheddarGpuModuleName);

/// Computes the Montgomery inverse q^(-1) mod 2^`word` for an odd modulus `q`
/// (with `q * qInv == 1 (mod 2^word)`), matching Cheddar's signed Montgomery
/// reduction convention (`hi - mulhi(lo * qInv, q)`).
uint64_t computeQInv(uint64_t q, uint32_t word);

/// Finds or creates the global memref for primes inside gpuMod.
memref::GlobalOp getOrCreateDevicePrimesGlobal(gpu::GPUModuleOp gpuMod,
                                               const ParamsAttr& params,
                                               uint32_t word);

/// Helper to get Value handle to the device prime global inside a GPU kernel.
Value getDevicePrimesGlobal(ImplicitLocOpBuilder& b, uint32_t word,
                            size_t totalLimbs = 0);

/// Finds or creates the global memref for Montgomery inverses
/// (`__cheddar_q_inv`) inside `gpuMod`.
memref::GlobalOp getOrCreateDeviceQInvGlobal(gpu::GPUModuleOp gpuMod,
                                             const ParamsAttr& params,
                                             uint32_t word);

/// Helper to get Value handle to the device `qInv` global inside a GPU kernel.
Value getDeviceQInvGlobal(ImplicitLocOpBuilder& b, uint32_t word,
                          int64_t totalLimbs = 0);

/// Emits runtime Montgomery multiplication in [0, q) matching Cheddar's signed
/// reduction core:
///   prod = sext(a) * sext(bVal)
///   m = trunc(prod) * qInv
///   r = hi(prod) - mulhi_s(m, q)
///   return (r < 0) ? (r + q) : r
Value buildMontMulRuntime(ImplicitLocOpBuilder& b, Value a, Value bVal, Value q,
                          Value qInv);

/// Finds or creates a memoized gpu.func kernel in `gpuMod`.
gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock)>
        bodyBuilder);

/// Emits a 1-D gpu.launch_func for `kernelFunc` with `totalThreads` threads
/// partitioned into blocks of `blockDim` threads.
void emit1DLaunch(ImplicitLocOpBuilder& b, gpu::GPUFuncOp kernelFunc,
                  int64_t totalThreads, ValueRange launchArgs,
                  int64_t blockDim = 256);

/// Emits bit reversal of the low `numBits` bits of an `i32` value
/// (`0 < numBits <= 32`) via `llvm.intr.bitreverse`, discarding higher bits
/// and zero-extending to `i32`.
Value buildBitReverse(ImplicitLocOpBuilder& b, Value val, uint32_t numBits);

}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CHEDDARGPU_CONVERSIONS_CHEDDARGPUTOGPU_KERNELBUILDERS_H_
