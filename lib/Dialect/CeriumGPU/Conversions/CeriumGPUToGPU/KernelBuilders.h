#ifndef LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_KERNELBUILDERS_H_
#define LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_KERNELBUILDERS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"    // from @llvm-project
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
#include "mlir/include/mlir/Support/LogicalResult.h"      // from @llvm-project

namespace mlir::heir::cerium_gpu {

struct ModuleParams {
  ParamsAttr params;
  uint32_t logN;
  int64_t degree;
};

inline constexpr StringLiteral kCeriumGpuModuleName = "cerium_kernels";
inline constexpr StringLiteral kDevicePrimesGlobalName = "__cerium_primes";
inline constexpr StringLiteral kDevicePrimesSqGlobalName = "__cerium_primes_sq";
inline constexpr StringLiteral kDeviceBarrettMuGlobalName =
    "__cerium_barrett_mu";
inline constexpr StringLiteral kHostNttTwiddlesPtrName =
    "__cerium_ntt_twiddles_ptr";
inline constexpr StringLiteral kHostInttTwiddlesPtrName =
    "__cerium_intt_twiddles_ptr";
inline constexpr StringLiteral kHostSetNttTablesFuncName =
    "__cerium_set_ntt_tables";
inline constexpr StringLiteral kHostEvkPtrPrefix = "__cerium_evk_ptr_";
inline constexpr StringLiteral kHostRegisterEvkFuncName =
    "__cerium_register_evk";
inline constexpr StringLiteral kHostEvkWithLevelPtrPrefix =
    "__cerium_evk_lvl_ptr_";
inline constexpr StringLiteral kHostRegisterEvkWithLevelFuncName =
    "__cerium_register_evk_with_level";
inline constexpr StringLiteral kHostRotMapPtrPrefix = "__cerium_rot_map_ptr_";
inline constexpr StringLiteral kHostRegisterRotMapFuncName =
    "__cerium_register_rot_map";
inline constexpr StringLiteral kHostPlainPtrPrefix = "__cerium_plain_ptr_";
inline constexpr StringLiteral kHostRegisterPlainFuncName =
    "__cerium_register_plain";
inline constexpr StringLiteral kHostActiveStreamPtrName =
    "__cerium_active_stream";
inline constexpr StringLiteral kHostSetStreamFuncName = "__cerium_set_stream";
inline constexpr StringLiteral kHostRemapablePoolSlotName =
    "__cerium_remapable_pool_slot";
inline constexpr StringLiteral kHostSetRemapablePoolSlotFuncName =
    "__cerium_set_remapable_pool_slot";
inline constexpr StringLiteral kHostRemapableOffsetPrefix =
    "__cerium_remapable_offset_";
inline constexpr StringLiteral kHostRegisterRemapablePlainOffsetFuncName =
    "__cerium_register_remapable_plain_offset";

/// Extracts `cerium_gpu.params` from the enclosing `ModuleOp`.
std::optional<ModuleParams> getModuleParams(Operation* op);

/// Attaches NVPTX64 `dlti.dl_spec` data layout to `gpuMod` if not present.
void attachNvptxDataLayout(gpu::GPUModuleOp gpuMod);

/// Finds or creates the singleton `gpu.module @cerium_kernels` in `module`.
gpu::GPUModuleOp getOrCreateGpuModule(
    ModuleOp module, StringRef moduleName = kCeriumGpuModuleName);

/// Materializes private constant `@__cerium_primes` inside `gpuMod`.
memref::GlobalOp getOrCreateDevicePrimesGlobal(gpu::GPUModuleOp gpuMod,
                                               ParamsAttr params);

/// Returns a `memref.get_global` handle to `@__cerium_primes`.
Value getDevicePrimesGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs);

/// Materializes private constant `@__cerium_primes_sq` (`i64` q_l^2) inside
/// `gpuMod` using `computePrimeSquared`.
memref::GlobalOp getOrCreateDevicePrimesSqGlobal(gpu::GPUModuleOp gpuMod,
                                                 ParamsAttr params);

/// Returns a `memref.get_global` handle to `@__cerium_primes_sq`.
Value getDevicePrimesSqGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs);

/// Materializes private constant `@__cerium_barrett_mu` inside `gpuMod` using
/// `computeBarrettMu` for each prime in `params`.
memref::GlobalOp getOrCreateDeviceBarrettMuGlobal(gpu::GPUModuleOp gpuMod,
                                                  ParamsAttr params);

/// Returns a `memref.get_global` handle to `@__cerium_barrett_mu`.
Value getDeviceBarrettMuGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs);

/// Materializes private constant `@__cerium_sud_factors_drop<dropIdx>` inside
/// `gpuMod` using `computeSudFactors` for `params`.
memref::GlobalOp getOrCreateDeviceSudFactorsGlobal(gpu::GPUModuleOp gpuMod,
                                                   ParamsAttr params,
                                                   size_t dropIdx);

/// Returns a `memref.get_global` handle to
/// `@__cerium_sud_factors_drop<dropIdx>`.
Value getDeviceSudFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                size_t dropIdx);

/// Formats limb indices `[a, b, c]` as `"a_b_c"` for symbol suffixes.
std::string formatLimbIndicesSuffix(ArrayRef<int32_t> indices);

/// Materializes private constant `@__cerium_sud_factors_div<suffix>` inside
/// `gpuMod` using `computeMultiSudFactors` for `divideLimbs`.
memref::GlobalOp getOrCreateDeviceMultiSudFactorsGlobal(
    gpu::GPUModuleOp gpuMod, ParamsAttr params, ArrayRef<int32_t> divideLimbs);

/// Returns a `memref.get_global` handle to
/// `@__cerium_sud_factors_div<suffix>`.
Value getDeviceMultiSudFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                     ArrayRef<int32_t> divideLimbs);

/// Materializes private constant `@__cerium_pmu_factors_aux<suffix>` inside
/// `gpuMod` using `computePmuFactors` for `auxLimbs`.
memref::GlobalOp getOrCreateDevicePmuFactorsGlobal(gpu::GPUModuleOp gpuMod,
                                                   ParamsAttr params,
                                                   ArrayRef<int32_t> auxLimbs);

/// Returns a `memref.get_global` handle to
/// `@__cerium_pmu_factors_aux<suffix>`.
Value getDevicePmuFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                ArrayRef<int32_t> auxLimbs);

/// Materializes `@__cerium_bconv_{factors,mods,mu}_s<src>_d<dst>` (and BEHZ
/// source pre-scaling tables `@__cerium_bconv_src_{inv,mods,mu}_s<src>` when
/// `useBehzBConv && srcLimbs.size() > 1`) inside `gpuMod`.
void getOrCreateDeviceBConvTables(gpu::GPUModuleOp gpuMod, ParamsAttr params,
                                  ArrayRef<int32_t> srcLimbs,
                                  ArrayRef<int32_t> dstLimbs,
                                  bool useBehzBConv = true);

/// Returns handles to the BConv device globals inside `gpuMod`.
Value getDeviceBConvFactorsGlobal(ImplicitLocOpBuilder& b,
                                  ArrayRef<int32_t> srcLimbs,
                                  ArrayRef<int32_t> dstLimbs);
Value getDeviceBConvModsGlobal(ImplicitLocOpBuilder& b,
                               ArrayRef<int32_t> srcLimbs,
                               ArrayRef<int32_t> dstLimbs);
Value getDeviceBConvMuGlobal(ImplicitLocOpBuilder& b,
                             ArrayRef<int32_t> srcLimbs,
                             ArrayRef<int32_t> dstLimbs);
Value getDeviceBConvSrcInvGlobal(ImplicitLocOpBuilder& b,
                                 ArrayRef<int32_t> srcLimbs);
Value getDeviceBConvSrcModsGlobal(ImplicitLocOpBuilder& b,
                                  ArrayRef<int32_t> srcLimbs);
Value getDeviceBConvSrcMuGlobal(ImplicitLocOpBuilder& b,
                                ArrayRef<int32_t> srcLimbs);

/// Ensures host-side `@__cerium_ntt_twiddles_ptr`,
/// `@__cerium_intt_twiddles_ptr`, and `@__cerium_set_ntt_tables(%ntt, %intt)`
/// exist on `module`.
void getOrCreateHostTwiddleGlobals(ModuleOp module);

/// Loads the device pointer stored in `@__cerium_ntt_twiddles_ptr` or
/// `@__cerium_intt_twiddles_ptr` as `!llvm.ptr`.
Value loadHostTwiddlePtr(ImplicitLocOpBuilder& b, ModuleOp module,
                         bool isInverse);

/// Ensures host global `@__cerium_evk_ptr_k<kind>_s<step>_d<digit>_p<poly>`
/// exists on `module` and loads its stored pointer as `!llvm.ptr`.
Value loadHostEvkPtr(ImplicitLocOpBuilder& b, ModuleOp module, int32_t keyKind,
                     int32_t keyStep, int32_t digitIdx, int32_t polyIdx);

/// If any host EVK globals exist in `module`, builds `@__cerium_register_evk(
/// key_kind: i32, key_step: i32, digit_idx: i32, poly_idx: i32, ptr: i64)`
/// dispatching stores to all registered EVK globals.
void buildOrUpdateHostRegisterEvkFunc(ModuleOp module);

/// Ensures host global
/// `@__cerium_evk_lvl_ptr_k<kind>_l<level>_<step>_d<digit>_p<poly>` exists on
/// `module` and loads its stored pointer as `!llvm.ptr`.
Value loadHostEvkPtrWithLevel(ImplicitLocOpBuilder& b, ModuleOp module,
                              int32_t keyKind, int32_t keyLevel,
                              int32_t keyStep, int32_t digitIdx,
                              int32_t polyIdx);

/// If any host leveled EVK globals exist in `module`, builds
/// `@__cerium_register_evk_with_level(key_kind: i32, key_level: i32,
/// key_step: i32, digit_idx: i32, poly_idx: i32, ptr: i64)`.
void buildOrUpdateHostRegisterEvkWithLevelFunc(ModuleOp module);

/// Ensures host global `@__cerium_plain_ptr_<id>` exists on `module` and
/// loads its stored device pointer as `!llvm.ptr`.
Value loadHostPlainPtr(ImplicitLocOpBuilder& b, ModuleOp module,
                       int32_t plainId);

/// If any host plaintext globals exist in `module`, builds
/// `@__cerium_register_plain(plain_id: i32, ptr: i64)`.
void buildOrUpdateHostRegisterPlainFunc(ModuleOp module);

/// Ensures host global `@__cerium_active_stream : !llvm.ptr` (default null =
/// CUDA default stream 0) and `@__cerium_set_stream(stream_ptr: i64)` exist on
/// `module`.
void getOrCreateHostActiveStreamGlobal(ModuleOp module);

/// Ensures host global `@__cerium_remapable_pool_slot : i64` exists on `module`
/// and loads its stored device address (uint32_t**) as `!llvm.ptr`.
Value loadHostRemapablePoolSlotPtr(ImplicitLocOpBuilder& b, ModuleOp module);

/// Ensures host global `@__cerium_remapable_offset_<plainId> : i64` exists on
/// `module` and loads its stored byte offset as `i64`.
Value loadHostRemapablePlainOffset(ImplicitLocOpBuilder& b, ModuleOp module,
                                   int32_t plainId);

/// If `@__cerium_remapable_pool_slot` or any `@__cerium_remapable_offset_*`
/// globals exist in `module`, builds `@__cerium_set_remapable_pool_slot(i64)`
/// and `@__cerium_register_remapable_plain_offset(plain_id: i32, offset: i64)`.
void buildOrUpdateHostRemapablePoolFuncs(ModuleOp module);

/// Ensures host global `@__cerium_rot_map_ptr_{s,sm}<step>` exists on
/// `module` and loads its stored device pointer as `!llvm.ptr`.
Value loadHostRotMapPtr(ImplicitLocOpBuilder& b, ModuleOp module,
                        int32_t rotStep);

/// If any host rotation-map globals exist in `module`, builds
/// `@__cerium_register_rot_map(rot_step: i32, ptr: i64)` dispatching stores to
/// all registered rotation-map globals.
void buildOrUpdateHostRegisterRotMapFunc(ModuleOp module);

/// Finds or creates a memoized `gpu.func kernel` inside `gpuMod`.
gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    ArrayRef<int32_t> knownBlockSize,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock,
                            gpu::GPUFuncOp kernelFunc)>
        bodyBuilder);

/// Backward-compatible overload without `kernelFunc` parameter.
gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    ArrayRef<int32_t> knownBlockSize,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock)>
        bodyBuilder);

/// Returns true iff `memrefVal` (peeling `memref.cast`) is a rank-2 integer
/// memref of width `expectedBitWidth` (32 for PolyLike, 64 for WidePolyLike)
/// in default memory space with row-major contiguous rows (`stride[1] == 1`)
/// and `stride[0] == degree` (or `stride[0] >= degree` when
/// `allowStridedRows == true`).
bool isContiguousRowMajorPolyMemRef(Value memrefVal, int64_t expectedDegree,
                                    unsigned expectedBitWidth = 32,
                                    bool allowStridedRows = false);

/// Emits a host-synchronized `gpu.wait async` -> `gpu.memcpy async` ->
/// `gpu.wait` sequence (required by `GPUToLLVM` for H2D/D2H transfers).
void emitSyncGpuMemcpy(ImplicitLocOpBuilder& b, Value dst, Value src);

/// Returns true iff `memrefVal` (peeling `memref.cast`) has unit outer row
/// stride (`stride[0] == degree`, identity layout, or `dim[0] == 1`).
bool hasUnitRowStride(Value memrefVal, int64_t expectedDegree);

/// Extracts the effective row stride (`strides[0]`, in elements) as `i64`.
Value extractMemRefRowStride(ImplicitLocOpBuilder& b, Value memrefVal);

/// Extracts the effective bare `!llvm.ptr` (aligned pointer + strided element
/// offset) from a host `memref` value. Fails cleanly if `memrefVal` originates
/// from a `pool = "remapable"` `cerium_gpu.load_plain`.
FailureOr<Value> extractMemRefBarePtr(ImplicitLocOpBuilder& b, Value memrefVal);

/// Emits a PTX load (`ld.cs.global.nc.L2::256B.u32` or `llvm.load`) at
/// `basePtr[elemIdx]`.
Value emitLoadU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  bool useCacheHints);

/// Emits a PTX load (`ld.global.nc.L1::evict_last.u32` or `llvm.load`) at
/// `basePtr[elemIdx]`.
Value emitLoadU32EvictLast(ImplicitLocOpBuilder& b, Value basePtr,
                           Value elemIdx, bool useCacheHints);

/// Emits a PTX load (`ld.global.nc.L1::evict_last.u64` or `llvm.load`) at
/// `basePtr[elemIdx]`.
Value emitLoadU64EvictLast(ImplicitLocOpBuilder& b, Value basePtr,
                           Value elemIdx, bool useCacheHints);

/// Emits a PTX store (`st.global.u64` or `llvm.store`) to `basePtr[elemIdx]`.
void emitStoreU64(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  Value val, bool useCacheHints);

/// Materializes private constant `@__cerium_mod_dst_<suffix>` inside `gpuMod`.
memref::GlobalOp getOrCreateDeviceModDstMapGlobal(gpu::GPUModuleOp gpuMod,
                                                  ArrayRef<int32_t> dstLimbs);

/// Returns a `memref.get_global` handle to `@__cerium_mod_dst_<suffix>`.
Value getDeviceModDstMapGlobal(ImplicitLocOpBuilder& b,
                               ArrayRef<int32_t> dstLimbs);

/// Materializes private constant `<prefix><suffix>` inside `gpuMod` holding
/// `i32` limb indices.
memref::GlobalOp getOrCreateDeviceLimbMapGlobal(gpu::GPUModuleOp gpuMod,
                                                StringRef prefix,
                                                ArrayRef<int32_t> limbs);

/// Returns a `memref.get_global` handle to `<prefix><suffix>`.
Value getDeviceLimbMapGlobal(ImplicitLocOpBuilder& b, StringRef prefix,
                             ArrayRef<int32_t> limbs);

/// 128-bit Barrett reduction `(xLo, xHi) mod modulus` matching Cerium's
/// `barrett_reduce_u128_u64` in `fhe_bconv.cuh`.
Value buildBarrettReduceU128U64(ImplicitLocOpBuilder& b, Value xLo, Value xHi,
                                uint64_t modulus, uint64_t barrettRatio,
                                uint32_t barrettK);

/// Dynamic-modulus overload of 128-bit Barrett reduction for batched CRT ops.
Value buildBarrettReduceU128U64(ImplicitLocOpBuilder& b, Value xLo, Value xHi,
                                Value modVal, Value muVal, Value barrettKVal);

/// Selects `values[idx32]` using a balanced binary tree of `llvm.select` ops
/// (works uniformly on `!llvm.ptr`, `i32`, and `i64` values with zero memory
/// allocation).
Value emitSelectByIndex(ImplicitLocOpBuilder& b, Value idx32,
                        ArrayRef<Value> values);

/// Packs `(opIdx, localLimb, primeIdx, flag)` into one `uint32_t` entry for
/// `@__cerium_batch_meta_*` device constant tables (`<= 1024` entries).
inline uint32_t packBatchMetaEntry(uint32_t opIdx, uint32_t localLimb,
                                   uint32_t primeIdx, bool flag = false) {
  return ((flag ? 1u : 0u) << 30) | ((opIdx & 0x3ffu) << 20) |
         ((localLimb & 0x3ffu) << 10) | (primeIdx & 0x3ffu);
}

/// Unpacks `(opIdx, localLimb, primeIdx, flag)` from an `i32` batch meta
/// entry loaded from `@__cerium_batch_meta_*`.
struct UnpackedBatchMeta {
  Value opIdx32;
  Value localLimb32;
  Value primeIdx;
  Value flag32;
};
UnpackedBatchMeta unpackBatchMetaEntry(ImplicitLocOpBuilder& b, Value packed32);

/// Materializes (or reuses with collision check) a private constant `i32`
/// array global inside `gpuMod` named `<prefix><hash>[_collision]` and returns
/// its symbol name.
std::string getOrCreateUniqueDeviceI32ArrayGlobal(gpu::GPUModuleOp gpuMod,
                                                  StringRef prefix,
                                                  ArrayRef<uint32_t> values);

/// Returns a `memref.get_global` handle to a `<count> x i32` global.
Value getDeviceI32ArrayGlobal(ImplicitLocOpBuilder& b, StringRef symName,
                              size_t count);

/// Materializes (or reuses with collision check) a private constant `i64`
/// array global inside `gpuMod` named `<prefix><hash>[_collision]` and returns
/// its symbol name.
std::string getOrCreateUniqueDeviceI64ArrayGlobal(gpu::GPUModuleOp gpuMod,
                                                  StringRef prefix,
                                                  ArrayRef<uint64_t> values);

/// Returns a `memref.get_global` handle to a `<count> x i64` global.
Value getDeviceI64ArrayGlobal(ImplicitLocOpBuilder& b, StringRef symName,
                              size_t count);

/// Emits a PTX vectorized load (`ld.cs.global.nc.L2::256B.v4.u32` or
/// `vector<4xi32>` load) at `basePtr[elemIdx]` (4-element index or `i32`
/// index — `elemIdx` is an `i32` element index!).
SmallVector<Value, 4> emitLoadU32x4(ImplicitLocOpBuilder& b, Value basePtr,
                                    Value elemIdx, bool useCacheHints);

/// Emits a PTX twiddle pair load (`ld.global.nc.L1::evict_last.L2::256B.v2.u32`
/// or `vector<2xi32>` load) at `twiddleBasePtr[twIdx]` (`uint2` index).
std::pair<Value, Value> emitLoadTwiddlePair(ImplicitLocOpBuilder& b,
                                            Value twiddleBasePtr, Value twIdx,
                                            bool useCacheHints);

/// Emits a PTX store (`st.global.u32` or `llvm.store`) to `basePtr[elemIdx]`.
void emitStoreU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  Value val, bool useCacheHints);

/// Emits a PTX vectorized store (`st.global.v4.u32` or `vector<4xi32>` store)
/// to `basePtr[elemIdx]` (`elemIdx` is an `i32` element index).
void emitStoreU32x4(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                    ValueRange vals, bool useCacheHints);

/// Emits an uncached/uniform PTX load (`ld.global.u32`) at `basePtr[elemIdx]`.
Value emitLduU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx);

/// Emits an uncached/uniform PTX pointer load (`ld.global.u64`) at
/// `ptrTable[elemIdx]`.
Value emitLduPtr(ImplicitLocOpBuilder& b, Value ptrTable, Value elemIdx);

/// Scalar modular addition `(lhs + rhs) mod q` for 32-bit unsigned residues.
Value buildAddMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q);

/// Scalar modular subtraction `(lhs - rhs) mod q` matching `fhe_arith.cuh`.
Value buildSubMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q);

/// Scalar modular negation `(-src) mod q` matching `fhe_arith.cuh`.
Value buildNegMod(ImplicitLocOpBuilder& b, Value src, Value q);

/// 58-bit Barrett reduction `(x mod q)` for `i64 -> i32`, matching
/// `barrett_reduce_u64_u32` in `fhe_arith.cuh` using `arith.mului_extended`
/// and `llvm.intr.fshl`.
Value buildBarrettReduceU64U32(ImplicitLocOpBuilder& b, Value x, Value q,
                               Value mu);

/// Scalar modular multiplication `(lhs * rhs) mod q` using 58-bit Barrett
/// reduction.
Value buildMulMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q,
                  Value mu);

/// Scalar 64-bit lazy addition `(lhs + rhs) mod q^2`.
Value buildAddLazy64(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value qSq);

/// Scalar 64-bit lazy subtraction `(lhs - rhs) mod q^2`.
Value buildSubLazy64(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value qSq);

/// Scalar 64-bit lazy negation `(-src) mod q^2`.
Value buildNegLazy64(ImplicitLocOpBuilder& b, Value src, Value qSq);

/// Scalar 64-bit lazy multiply-add `(a * bv + acc) mod q^2`.
Value buildMadLazy64(ImplicitLocOpBuilder& b, Value a, Value bv, Value acc,
                     Value qSq);

}  // namespace mlir::heir::cerium_gpu

#endif  // LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_KERNELBUILDERS_H_
