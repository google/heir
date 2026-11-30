#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/NTTKernels.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"               // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"             // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"               // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

constexpr int64_t kDegree64K = 65536;
constexpr int64_t kLogDegree64K = 16;

constexpr int64_t kNtt0BlockDimX = 512;
constexpr int64_t kNtt0GridDimX = 32;
constexpr int64_t kNtt0ShmemSize = 2048;
constexpr int32_t kNtt0MinCtaSm = 4;

constexpr int64_t kNtt1BlockDimX = 64;
constexpr int64_t kNtt1GridDimX = 256;
constexpr int64_t kNtt1ShmemSize = 256;
constexpr int32_t kNtt1MinCtaSm = 16;

constexpr int64_t kInt0BlockDimX = 64;
constexpr int64_t kInt0GridDimX = 128;
constexpr int64_t kInt0ShmemSize = 512;
constexpr int32_t kInt0MinCtaSm = 16;

constexpr int64_t kInt1BlockDimX = 64;
constexpr int64_t kInt1GridDimX = 64;
constexpr int64_t kInt1ShmemSize = 1096;
constexpr int32_t kInt1MinCtaSm = 8;

void attachLaunchBounds(gpu::GPUFuncOp kernelFunc, int32_t minCtaSm) {
  Builder b(kernelFunc.getContext());
  kernelFunc->setAttr("nvvm.minctasm", b.getI32IntegerAttr(minCtaSm));
}

struct NttLaunchInfo {
  ModuleParams modParams;
  int64_t outCount = 0;
  size_t totalLimbs = 0;
  int64_t primeOffset = 0;
  bool isContiguous = true;
  SmallVector<int32_t> limbIndices;
  bool inHasUnitStride = true;
  bool outHasUnitStride = true;
  bool baseHasUnitStride = true;
};

FailureOr<NttLaunchInfo> validateNttLaunch(
    Operation* op, Value refOut, Value primaryIn, Value optBase,
    std::optional<ArrayRef<int32_t>> limbIndices, bool needsBarrett) {
  auto dstOp = cast<DestinationStyleOpInterface>(op);
  if (!dstOp.hasPureBufferSemantics()) {
    return op->emitOpError(
        "requires buffer operands; run --cerium-gpu-bufferize before "
        "--cerium-gpu-to-gpu");
  }

  auto modParams = getModuleParams(op);
  if (!modParams) {
    return op->emitOpError("missing cerium_gpu.params on enclosing module");
  }
  if (modParams->degree != kDegree64K) {
    return op->emitOpError("NTT/INTT/SuD kernels require degree 65536, got ")
           << modParams->degree;
  }

  auto checkMemRef = [&](Value v) -> LogicalResult {
    if (!isContiguousRowMajorPolyMemRef(v, kDegree64K,
                                        /*expectedBitWidth=*/32,
                                        /*allowStridedRows=*/true)) {
      return op->emitOpError(
                 "requires contiguous row-major i32 memref<L x 65536> in "
                 "default memory space, got ")
             << v.getType();
    }
    return success();
  };

  if (failed(checkMemRef(refOut))) return failure();
  if (failed(checkMemRef(primaryIn))) return failure();
  if (optBase && failed(checkMemRef(optBase))) return failure();

  auto outType = llvm::cast<MemRefType>(refOut.getType());
  int64_t outCount = outType.getDimSize(0);
  if (optBase) {
    if (llvm::cast<MemRefType>(optBase.getType()).getDimSize(0) != outCount) {
      return op->emitOpError("base limb count (")
             << llvm::cast<MemRefType>(optBase.getType()).getDimSize(0)
             << ") must match out limb count (" << outCount << ")";
    }
  } else {
    if (llvm::cast<MemRefType>(primaryIn.getType()).getDimSize(0) != outCount) {
      return op->emitOpError("src limb count (")
             << llvm::cast<MemRefType>(primaryIn.getType()).getDimSize(0)
             << ") must match out limb count (" << outCount << ")";
    }
  }
  size_t totalLimbs = modParams->params.getNumLimbs();

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (outCount <= 0 || outCount > kMaxI32 || outCount * kDegree64K > kMaxI32 ||
      static_cast<size_t>(outCount) > totalLimbs) {
    return op->emitOpError("invalid active limb count (")
           << outCount << ") for module params (" << totalLimbs << " primes)";
  }

  int64_t primeOffset = 0;
  bool isContiguous = true;
  SmallVector<int32_t> resolvedLimbs;
  if (limbIndices) {
    if (static_cast<int64_t>(limbIndices->size()) != outCount) {
      return op->emitOpError("limb_indices size mismatch");
    }
    resolvedLimbs.assign(limbIndices->begin(), limbIndices->end());
    primeOffset = resolvedLimbs[0];
    for (int64_t i = 0; i < outCount; ++i) {
      int32_t idx = resolvedLimbs[i];
      if (idx < 0 || static_cast<size_t>(idx) >= totalLimbs) {
        return op->emitOpError(
            "limb_indices range exceeds module params primes");
      }
      if (idx != primeOffset + i) {
        isContiguous = false;
      }
    }
  } else {
    resolvedLimbs.reserve(outCount);
    for (int64_t i = 0; i < outCount; ++i) {
      resolvedLimbs.push_back(static_cast<int32_t>(i));
    }
  }

  if (needsBarrett) {
    for (size_t i = 0; i < totalLimbs; ++i) {
      uint32_t q = modParams->params.getPrimeAt(i);
      if (!isValidBarrett28BitPrime(q)) {
        return op->emitOpError("prime ")
               << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
      }
    }
  }

  bool inHasUnitStride = hasUnitRowStride(primaryIn, kDegree64K);
  bool outHasUnitStride = hasUnitRowStride(refOut, kDegree64K);
  bool baseHasUnitStride = !optBase || hasUnitRowStride(optBase, kDegree64K);

  return NttLaunchInfo{
      *modParams,      outCount,         totalLimbs,
      primeOffset,     isContiguous,     std::move(resolvedLimbs),
      inHasUnitStride, outHasUnitStride, baseHasUnitStride};
}

Value cI32(ImplicitLocOpBuilder& b, int64_t v) {
  return arith::ConstantIntOp::create(b, v, 32);
}

Value cI64(ImplicitLocOpBuilder& b, int64_t v) {
  return arith::ConstantIntOp::create(b, v, 64);
}

Value add32(ImplicitLocOpBuilder& b, Value a, Value c) {
  return arith::AddIOp::create(b, a, c);
}

Value sub32(ImplicitLocOpBuilder& b, Value a, Value c) {
  return arith::SubIOp::create(b, a, c);
}

Value mul32(ImplicitLocOpBuilder& b, Value a, Value c) {
  return arith::MulIOp::create(b, a, c);
}

Value and32(ImplicitLocOpBuilder& b, Value a, int64_t mask) {
  return arith::AndIOp::create(b, a, cI32(b, mask));
}

Value shr32(ImplicitLocOpBuilder& b, Value a, int64_t shift) {
  if (shift == 0) return a;
  return arith::ShRUIOp::create(b, a, cI32(b, shift));
}

Value shl32(ImplicitLocOpBuilder& b, Value a, int64_t shift) {
  if (shift == 0) return a;
  return arith::ShLIOp::create(b, a, cI32(b, shift));
}

Value shl64(ImplicitLocOpBuilder& b, Value a, int64_t shift) {
  if (shift == 0) return a;
  return arith::ShLIOp::create(b, a, cI64(b, shift));
}

Value zext64(ImplicitLocOpBuilder& b, Value a32) {
  return arith::ExtUIOp::create(b, b.getI64Type(), a32);
}

Value toIndex(ImplicitLocOpBuilder& b, Value a32) {
  return arith::IndexCastOp::create(b, b.getIndexType(), a32);
}

Value addWorkgroupShmem(ImplicitLocOpBuilder& b, gpu::GPUFuncOp kernelFunc,
                        int64_t numElems) {
  auto workgroupSpace =
      gpu::AddressSpaceAttr::get(b.getContext(), gpu::AddressSpace::Workgroup);
  auto memTy = MemRefType::get({numElems}, b.getI32Type(),
                               MemRefLayoutAttrInterface{}, workgroupSpace);
  return kernelFunc.addWorkgroupAttribution(memTy, b.getLoc());
}

Value loadShmem(ImplicitLocOpBuilder& b, Value shmem, Value idx32) {
  return memref::LoadOp::create(b, shmem, ValueRange{toIndex(b, idx32)});
}

void storeShmem(ImplicitLocOpBuilder& b, Value shmem, Value idx32, Value val) {
  memref::StoreOp::create(b, val, shmem, ValueRange{toIndex(b, idx32)});
}

Value gepU32Ptr(ImplicitLocOpBuilder& b, Value basePtr, Value elemOffset64) {
  return LLVM::GEPOp::create(b, LLVM::LLVMPointerType::get(b.getContext()),
                             b.getI32Type(), basePtr, ValueRange{elemOffset64},
                             LLVM::GEPNoWrapFlags::inbounds);
}

struct KernelContext {
  Value tx;
  Value bx;
  Value by;
  Value globalTid;
  Value absLimb;
  Value primeIdx;
  Value q;
  Value q2;
  Value twiddlesPtr;
  Value limbOffset64;
};

KernelContext emitKernelContext(ImplicitLocOpBuilder& ib, Value twiddlesBase,
                                Value primeOffsetArg, size_t totalLimbs,
                                int64_t blockDimX,
                                ArrayRef<int32_t> nonContigLimbMap = {}) {
  Type i32Type = ib.getI32Type();
  Value tx = arith::IndexCastOp::create(
      ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
  Value bx = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
  Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
  Value by = arith::IndexCastOp::create(ib, i32Type, byIdx);
  Value globalTid = add32(ib, mul32(ib, bx, cI32(ib, blockDimX)), tx);

  Value absLimb;
  if (nonContigLimbMap.empty()) {
    absLimb = add32(ib, by, primeOffsetArg);
  } else {
    Value mapMemref =
        getDeviceLimbMapGlobal(ib, "__cerium_ntt_limbs_", nonContigLimbMap);
    absLimb = memref::LoadOp::create(ib, mapMemref, ValueRange{byIdx});
  }
  Value primeIdx = toIndex(ib, absLimb);
  Value primesMemref = getDevicePrimesGlobal(ib, totalLimbs);
  Value q = memref::LoadOp::create(ib, primesMemref, ValueRange{primeIdx});
  Value q2 = shl32(ib, q, 1);

  Value twOffI32 = shl64(ib, zext64(ib, absLimb), kLogDegree64K + 1);
  Value twiddlesPtr = gepU32Ptr(ib, twiddlesBase, twOffI32);
  Value limbOffset64 = shl64(ib, zext64(ib, by), kLogDegree64K);

  return {tx,       bx, by, globalTid,   absLimb,
          primeIdx, q,  q2, twiddlesPtr, limbOffset64};
}

Value computeStridedLimbPtr(ImplicitLocOpBuilder& ib, Value basePtr, Value by,
                            Value defaultOffset64, Value optRowStride) {
  if (!optRowStride) return gepU32Ptr(ib, basePtr, defaultOffset64);
  Value offset64 = arith::MulIOp::create(ib, zext64(ib, by), optRowStride);
  return gepU32Ptr(ib, basePtr, offset64);
}

Value emitShoupMultiplyReduce(ImplicitLocOpBuilder& b, Value x, Value w,
                              Value wShoup, Value mod) {
  Value mulHi = arith::MulUIExtendedOp::create(b, wShoup, x).getHigh();
  Value wx = mul32(b, x, w);
  Value qm = mul32(b, mulHi, mod);
  return sub32(b, wx, qm);
}

void emitNttPairStep(ImplicitLocOpBuilder& b, Value& a, Value& bVal, Value twW,
                     Value twShoup, Value mod, Value mod2) {
  Value t = emitShoupMultiplyReduce(b, bVal, twW, twShoup, mod);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, a, mod2);
  Value lo = arith::SelectOp::create(b, isGe, sub32(b, a, mod2), a);
  Value hi = sub32(b, mod2, t);
  a = add32(b, lo, t);
  bVal = add32(b, lo, hi);
}

void emitNttButterfly4(ImplicitLocOpBuilder& b, MutableArrayRef<Value> local,
                       Value twiddlesPtr, int64_t m, Value mIdx, Value mod,
                       Value mod2, bool useCacheHints) {
  Value mIdx64 = zext64(b, mIdx);
  Value twIdx0 = arith::AddIOp::create(b, cI64(b, m), mIdx64);
  auto [w0, ws0] = emitLoadTwiddlePair(b, twiddlesPtr, twIdx0, useCacheHints);
  for (int j = 0; j < 2; ++j) {
    emitNttPairStep(b, local[j], local[j + 2], w0, ws0, mod, mod2);
  }
  for (int j = 0; j < 2; ++j) {
    Value twIdx = arith::AddIOp::create(b, cI64(b, (2 + j) * m), mIdx64);
    auto [wj, wsj] = emitLoadTwiddlePair(b, twiddlesPtr, twIdx, useCacheHints);
    emitNttPairStep(b, local[2 * j], local[2 * j + 1], wj, wsj, mod, mod2);
  }
}

void emitTranspose2_4(ImplicitLocOpBuilder& b, MutableArrayRef<Value> local,
                      Value tx, int64_t pad) {
  Value c32 = cI32(b, 32);
  Value c0 = cI32(b, 0);
  Value cPad = cI32(b, pad);
  Value cond0 =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, and32(b, tx, pad), c0);
  for (int k = 0; k < 4; k += 2) {
    Value send = arith::SelectOp::create(b, cond0, local[k + 1], local[k]);
    Value recv =
        gpu::ShuffleOp::create(b, send, cPad, c32, gpu::ShuffleMode::XOR)
            .getShuffleResult();
    local[k] = arith::SelectOp::create(b, cond0, local[k], recv);
    local[k + 1] = arith::SelectOp::create(b, cond0, recv, local[k + 1]);
  }

  Value c2Pad = cI32(b, 2 * pad);
  Value cond1 = arith::CmpIOp::create(b, arith::CmpIPredicate::eq,
                                      and32(b, tx, 2 * pad), c0);
  for (int j = 0; j < 2; ++j) {
    Value send = arith::SelectOp::create(b, cond1, local[2 + j], local[j]);
    Value recv =
        gpu::ShuffleOp::create(b, send, c2Pad, c32, gpu::ShuffleMode::XOR)
            .getShuffleResult();
    local[j] = arith::SelectOp::create(b, cond1, local[j], recv);
    local[2 + j] = arith::SelectOp::create(b, cond1, recv, local[2 + j]);
  }
}

void emitInttPairStep(ImplicitLocOpBuilder& b, Value& x, Value& y, Value twW,
                      Value twShoup, Value mod, Value mod2) {
  Value diff = sub32(b, add32(b, mod2, x), y);
  Value rawSum = add32(b, x, y);
  Value isGe =
      arith::CmpIOp::create(b, arith::CmpIPredicate::uge, rawSum, mod2);
  Value sum = arith::SelectOp::create(b, isGe, sub32(b, rawSum, mod2), rawSum);
  Value isOdd = arith::CmpIOp::create(b, arith::CmpIPredicate::ne,
                                      and32(b, diff, 1), cI32(b, 0));
  Value sumAdj = arith::SelectOp::create(b, isOdd, add32(b, sum, mod), sum);
  x = shr32(b, sumAdj, 1);
  y = emitShoupMultiplyReduce(b, diff, twW, twShoup, mod);
}

void emitInttButterfly8(ImplicitLocOpBuilder& b, MutableArrayRef<Value> local,
                        Value twiddlesPtr, int64_t m, Value mIdx, Value mod,
                        Value mod2, bool useCacheHints) {
  Value mIdx64 = zext64(b, mIdx);
  for (int j = 0; j < 4; ++j) {
    Value twIdx = arith::AddIOp::create(b, cI64(b, (4 + j) * m), mIdx64);
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, twIdx, useCacheHints);
    emitInttPairStep(b, local[2 * j], local[2 * j + 1], w, ws, mod, mod2);
  }
  for (int j = 0; j < 2; ++j) {
    Value twIdx = arith::AddIOp::create(b, cI64(b, (2 + j) * m), mIdx64);
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, twIdx, useCacheHints);
    emitInttPairStep(b, local[4 * j], local[4 * j + 2], w, ws, mod, mod2);
    emitInttPairStep(b, local[4 * j + 1], local[4 * j + 3], w, ws, mod, mod2);
  }
  Value twIdxLast = arith::AddIOp::create(b, cI64(b, m), mIdx64);
  auto [wLast, wsLast] =
      emitLoadTwiddlePair(b, twiddlesPtr, twIdxLast, useCacheHints);
  for (int j = 0; j < 4; ++j) {
    emitInttPairStep(b, local[j], local[j + 4], wLast, wsLast, mod, mod2);
  }
}

void emitInttButterfly16(ImplicitLocOpBuilder& b, MutableArrayRef<Value> local,
                         Value twiddlesPtr, Value twIdx, Value mod, Value mod2,
                         bool useCacheHints) {
  Value twIdx64 = zext64(b, twIdx);
  Value tw8 = shl64(b, twIdx64, 3);
  for (int j = 0; j < 8; ++j) {
    Value idx = arith::AddIOp::create(b, tw8, cI64(b, j));
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, idx, useCacheHints);
    emitInttPairStep(b, local[2 * j], local[2 * j + 1], w, ws, mod, mod2);
  }
  Value tw4 = shl64(b, twIdx64, 2);
  for (int j = 0; j < 4; ++j) {
    Value idx = arith::AddIOp::create(b, tw4, cI64(b, j));
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, idx, useCacheHints);
    emitInttPairStep(b, local[4 * j], local[4 * j + 2], w, ws, mod, mod2);
    emitInttPairStep(b, local[4 * j + 1], local[4 * j + 3], w, ws, mod, mod2);
  }
  Value tw2 = shl64(b, twIdx64, 1);
  for (int j = 0; j < 2; ++j) {
    Value idx = arith::AddIOp::create(b, tw2, cI64(b, j));
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, idx, useCacheHints);
    for (int r = 0; r < 4; ++r) {
      emitInttPairStep(b, local[8 * j + r], local[8 * j + 4 + r], w, ws, mod,
                       mod2);
    }
  }
  auto [wLast, wsLast] =
      emitLoadTwiddlePair(b, twiddlesPtr, twIdx64, useCacheHints);
  for (int j = 0; j < 8; ++j) {
    emitInttPairStep(b, local[j], local[j + 8], wLast, wsLast, mod, mod2);
  }
}

void emitInttButterfly8x2(ImplicitLocOpBuilder& b, MutableArrayRef<Value> local,
                          Value twiddlesPtr, Value twIdx, Value mod, Value mod2,
                          bool useCacheHints) {
  Value twIdx64 = zext64(b, twIdx);
  Value tw4 = shl64(b, twIdx64, 2);
  for (int j = 0; j < 4; ++j) {
    Value idx = arith::AddIOp::create(b, tw4, cI64(b, j));
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, idx, useCacheHints);
    emitInttPairStep(b, local[4 * j], local[4 * j + 2], w, ws, mod, mod2);
    emitInttPairStep(b, local[4 * j + 1], local[4 * j + 3], w, ws, mod, mod2);
  }
  Value tw2 = shl64(b, twIdx64, 1);
  for (int j = 0; j < 2; ++j) {
    Value idx = arith::AddIOp::create(b, tw2, cI64(b, j));
    auto [w, ws] = emitLoadTwiddlePair(b, twiddlesPtr, idx, useCacheHints);
    for (int r = 0; r < 4; ++r) {
      emitInttPairStep(b, local[8 * j + r], local[8 * j + 4 + r], w, ws, mod,
                       mod2);
    }
  }
  auto [wLast, wsLast] =
      emitLoadTwiddlePair(b, twiddlesPtr, twIdx64, useCacheHints);
  for (int j = 0; j < 8; ++j) {
    emitInttPairStep(b, local[j], local[j + 8], wLast, wsLast, mod, mod2);
  }
}

// Emits `ntt0` butterfly body into `ib`.
void emitNtt0Body(ImplicitLocOpBuilder& ib, Value shmem, Value tx,
                  Value globalTid, Value q, Value q2, Value twiddlesPtr,
                  Value outLimbPtr, Value inLimbPtr, bool useCacheHints) {
  Value padSlot = and32(ib, globalTid, 7);
  Value laneGroup = and32(ib, shr32(ib, globalTid, 3), 3);
  Value tileIdx = shr32(ib, globalTid, 5);
  Value blockSlot = and32(ib, tileIdx, 15);
  Value blockGroup = shr32(ib, tileIdx, 4);

  Value readIdx =
      add32(ib, add32(ib, padSlot, shl32(ib, laneGroup, 12)),
            add32(ib, shl32(ib, blockSlot, 8), shl32(ib, blockGroup, 3)));

  SmallVector<Value, 4> local(4);
  for (int j = 0; j < 4; ++j) {
    Value idx64 = zext64(ib, add32(ib, readIdx, cI32(ib, j * 16384)));
    local[j] = emitLoadU32EvictLast(ib, inLimbPtr, idx64, useCacheHints);
  }

  emitNttButterfly4(ib, local, twiddlesPtr, 1, cI32(ib, 0), q, q2,
                    useCacheHints);
  emitTranspose2_4(ib, local, tx, /*pad=*/8);
  emitNttButterfly4(ib, local, twiddlesPtr, 4, and32(ib, shr32(ib, tx, 3), 3),
                    q, q2, useCacheHints);

  auto swizzleNtt0 = [&](Value bankIdx) -> Value {
    Value hi = and32(ib, bankIdx, ~31);
    Value row8 = shl32(ib, shr32(ib, bankIdx, 5), 3);
    Value lo = and32(ib, add32(ib, row8, bankIdx), 31);
    return add32(ib, hi, lo);
  };

  for (int j = 0; j < 4; ++j) {
    Value rawIdx = add32(ib, tx, cI32(ib, 512 * j));
    storeShmem(ib, shmem, swizzleNtt0(rawIdx), local[j]);
  }

  gpu::BarrierOp::create(ib);

  Value shIdx = add32(
      ib,
      add32(ib, and32(ib, tx, 7), shl32(ib, and32(ib, shr32(ib, tx, 3), 3), 5)),
      add32(ib, shl32(ib, and32(ib, shr32(ib, tx, 5), 3), 9),
            shl32(ib, shr32(ib, tx, 7), 3)));
  for (int j = 0; j < 4; ++j) {
    Value rawIdx = add32(ib, shIdx, cI32(ib, 128 * j));
    local[j] = loadShmem(ib, shmem, swizzleNtt0(rawIdx));
  }

  emitNttButterfly4(ib, local, twiddlesPtr, 16, shr32(ib, tx, 5), q, q2,
                    useCacheHints);
  emitTranspose2_4(ib, local, tx, /*pad=*/8);
  emitNttButterfly4(ib, local, twiddlesPtr, 64, shr32(ib, tx, 3), q, q2,
                    useCacheHints);

  Value writeIdx =
      add32(ib, add32(ib, padSlot, shl32(ib, laneGroup, 10)),
            add32(ib, shl32(ib, blockSlot, 12), shl32(ib, blockGroup, 3)));
  for (int j = 0; j < 4; ++j) {
    Value idx64 = zext64(ib, add32(ib, writeIdx, cI32(ib, 256 * j)));
    emitStoreU32(ib, outLimbPtr, idx64, local[j], useCacheHints);
  }
}

// Emits `ntt1` / `sud1` butterfly body into `ib`.
void emitNtt1OrSud1Body(ImplicitLocOpBuilder& ib, Value shmem, Value tx,
                        Value globalTid, Value q, Value q2, Value twiddlesPtr,
                        Value outLimbPtr, Value optBaseLimbPtr, Value optMu,
                        Value optSudFactor, bool useCacheHints) {
  Value padSlot = and32(ib, globalTid, 7);
  Value laneGroup = and32(ib, shr32(ib, globalTid, 3), 3);
  Value tileIdx = shr32(ib, globalTid, 5);
  Value blockSlot = and32(ib, tileIdx, 1);
  Value blockGroup = shr32(ib, tileIdx, 1);

  Value readIdx =
      add32(ib, add32(ib, padSlot, shl32(ib, laneGroup, 4)),
            add32(ib, shl32(ib, blockSlot, 3), shl32(ib, blockGroup, 8)));

  SmallVector<Value, 4> local(4);
  for (int j = 0; j < 4; ++j) {
    Value idx64 = zext64(ib, add32(ib, readIdx, cI32(ib, j * 64)));
    local[j] = emitLoadU32EvictLast(ib, outLimbPtr, idx64, useCacheHints);
  }

  emitNttButterfly4(ib, local, twiddlesPtr, 256, shr32(ib, globalTid, 6), q, q2,
                    useCacheHints);
  emitTranspose2_4(ib, local, tx, /*pad=*/8);

  Value stageIdx = add32(ib, and32(ib, shr32(ib, globalTid, 3), 3),
                         shl32(ib, shr32(ib, globalTid, 6), 2));
  emitNttButterfly4(ib, local, twiddlesPtr, 1024, stageIdx, q, q2,
                    useCacheHints);

  auto swizzleNtt1 = [&](Value idx) -> Value {
    Value hi = and32(ib, idx, ~31);
    Value row4 = shl32(ib, shr32(ib, idx, 5), 2);
    Value lo = and32(ib, add32(ib, idx, row4), 31);
    return add32(ib, hi, lo);
  };

  Value lanePadSlot = and32(ib, tx, 7);
  Value laneGroupSlot = and32(ib, shr32(ib, tx, 3), 3);
  Value laneBlockSlot = and32(ib, shr32(ib, tx, 5), 1);
  Value shIdxW = add32(ib, add32(ib, lanePadSlot, shl32(ib, laneGroupSlot, 6)),
                       shl32(ib, laneBlockSlot, 3));
  for (int j = 0; j < 4; ++j) {
    Value rawIdx = add32(ib, shIdxW, cI32(ib, 16 * j));
    storeShmem(ib, shmem, swizzleNtt1(rawIdx), local[j]);
  }

  gpu::BarrierOp::create(ib);

  Value laneSubslot = and32(ib, tx, 3);
  Value laneSubgroup = shr32(ib, tx, 2);
  Value shIdxR = add32(ib, laneSubslot, shl32(ib, laneSubgroup, 4));
  for (int j = 0; j < 4; ++j) {
    Value rawIdx = add32(ib, shIdxR, cI32(ib, 4 * j));
    local[j] = loadShmem(ib, shmem, swizzleNtt1(rawIdx));
  }

  emitNttButterfly4(ib, local, twiddlesPtr, 4 * 1024, shr32(ib, globalTid, 2),
                    q, q2, useCacheHints);
  emitTranspose2_4(ib, local, tx, /*pad=*/1);
  emitNttButterfly4(ib, local, twiddlesPtr, 16 * 1024, globalTid, q, q2,
                    useCacheHints);

  Value outVecIdx64 = zext64(ib, shl32(ib, globalTid, 2));
  if (!optBaseLimbPtr) {
    for (int j = 0; j < 4; ++j) {
      for (Value modulus : {q2, q}) {
        Value isGe = arith::CmpIOp::create(ib, arith::CmpIPredicate::uge,
                                           local[j], modulus);
        local[j] = arith::SelectOp::create(
            ib, isGe, sub32(ib, local[j], modulus), local[j]);
      }
    }
    emitStoreU32x4(ib, outLimbPtr, outVecIdx64, local, useCacheHints);
  } else {
    SmallVector<Value, 4> baseVec =
        emitLoadU32x4(ib, optBaseLimbPtr, outVecIdx64, useCacheHints);
    Value q4 = shl32(ib, q, 2);
    SmallVector<Value, 4> outVec(4);
    for (int j = 0; j < 4; ++j) {
      Value sub3 = sub32(ib, add32(ib, q4, baseVec[j]), local[j]);
      outVec[j] = buildMulMod(ib, sub3, optSudFactor, q, optMu);
    }
    emitStoreU32x4(ib, outLimbPtr, outVecIdx64, outVec, useCacheHints);
  }
}

// Emits `intt0` butterfly body into `ib`.
void emitIntt0Body(ImplicitLocOpBuilder& ib, Value shmem, Value globalTid,
                   Value q, Value q2, Value twiddlesPtr, Value outLimbPtr,
                   Value inLimbPtr, bool useCacheHints) {
  Value coeffIdx = globalTid;
  Value twiddleBlock = shr32(ib, coeffIdx, 6);
  Value laneOffset = and32(ib, coeffIdx, 63);
  Value baseIdx = add32(ib, shl32(ib, twiddleBlock, 9), laneOffset);

  SmallVector<Value, 8> local(8);
  Value tidMul8 = shl32(ib, globalTid, 3);
  for (int l = 0; l < 8; ++l) {
    Value idx64 = zext64(ib, add32(ib, tidMul8, cI32(ib, l)));
    local[l] = emitLoadU32(ib, inLimbPtr, idx64, useCacheHints);
  }

  emitInttButterfly8(ib, local, twiddlesPtr, 8192, coeffIdx, q, q2,
                     useCacheHints);

  gpu::BarrierOp::create(ib);
  Value laneMul8 = shl32(ib, laneOffset, 3);
  for (int l = 0; l < 8; ++l) {
    storeShmem(ib, shmem, add32(ib, laneMul8, cI32(ib, l)), local[l]);
  }
  gpu::BarrierOp::create(ib);

  Value stage0Block = shr32(ib, laneOffset, 3);
  Value stage0Lane = and32(ib, laneOffset, 7);
  Value stage0Base = add32(ib, shl32(ib, stage0Block, 6), stage0Lane);
  for (int l = 0; l < 8; ++l) {
    local[l] = loadShmem(ib, shmem, add32(ib, stage0Base, cI32(ib, 8 * l)));
  }
  emitInttButterfly8(ib, local, twiddlesPtr, 1024, shr32(ib, coeffIdx, 3), q,
                     q2, useCacheHints);
  for (int l = 0; l < 8; ++l) {
    storeShmem(ib, shmem, add32(ib, stage0Base, cI32(ib, 8 * l)), local[l]);
  }
  gpu::BarrierOp::create(ib);

  for (int l = 0; l < 8; ++l) {
    local[l] = loadShmem(ib, shmem, add32(ib, laneOffset, cI32(ib, 64 * l)));
  }
  emitInttButterfly8(ib, local, twiddlesPtr, 128, shr32(ib, coeffIdx, 6), q, q2,
                     useCacheHints);

  for (int j = 0; j < 8; ++j) {
    Value idx64 = zext64(ib, add32(ib, baseIdx, cI32(ib, 64 * j)));
    emitStoreU32(ib, outLimbPtr, idx64, local[j], useCacheHints);
  }
}

// Emits `intt1` butterfly body into `ib`.
void emitIntt1Body(ImplicitLocOpBuilder& ib, Value shmem, Value tx,
                   Value globalTid, Value q, Value q2, Value twiddlesPtr,
                   Value outLimbPtr, bool useCacheHints) {
  Value warpLane = and32(ib, tx, 7);
  Value warpGroup = shr32(ib, tx, 3);
  Value coeffIdx = globalTid;
  Value twiddleBlock = shr32(ib, coeffIdx, 12);
  Value laneOffset = and32(ib, coeffIdx, 4095);
  Value laneChunk = shl32(ib, shr32(ib, laneOffset, 6), 3);

  Value readIdx =
      add32(ib, add32(ib, shl32(ib, warpGroup, 13), warpLane), laneChunk);
  SmallVector<Value, 16> local(16);
  for (int j = 0; j < 16; ++j) {
    Value idx64 = zext64(ib, add32(ib, readIdx, cI32(ib, 512 * j)));
    local[j] = emitLoadU32(ib, outLimbPtr, idx64, useCacheHints);
  }

  Value twIdx = add32(ib, cI32(ib, 1), twiddleBlock);
  Value twIdx3 = add32(ib, shl32(ib, twIdx, 3), warpGroup);
  emitInttButterfly16(ib, local, twiddlesPtr, twIdx3, q, q2, useCacheHints);

  Value shRowBase = mul32(ib, warpLane, cI32(ib, 136));
  Value shWriteBase = add32(ib, shRowBase, shl32(ib, warpGroup, 4));
  for (int j = 0; j < 16; ++j) {
    storeShmem(ib, shmem, add32(ib, shWriteBase, cI32(ib, j)), local[j]);
  }
  gpu::BarrierOp::create(ib);

  Value shReadBase = add32(ib, shRowBase, warpGroup);
  for (int l = 0; l < 16; ++l) {
    local[l] = loadShmem(ib, shmem, add32(ib, shReadBase, cI32(ib, 8 * l)));
  }

  emitInttButterfly8x2(ib, local, twiddlesPtr, twIdx, q, q2, useCacheHints);

  for (int j = 0; j < 16; ++j) {
    Value isGe =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::uge, local[j], q);
    local[j] =
        arith::SelectOp::create(ib, isGe, sub32(ib, local[j], q), local[j]);
  }

  Value writeIdx =
      add32(ib, add32(ib, shl32(ib, warpGroup, 9), warpLane), laneChunk);
  for (int j = 0; j < 16; ++j) {
    Value idx64 = zext64(ib, add32(ib, writeIdx, cI32(ib, 4096 * j)));
    emitStoreU32(ib, outLimbPtr, idx64, local[j], useCacheHints);
  }
}

// Emits `ntt0` (when `sharedInputAcrossBatch == false`) or `sud0` (when
// `sharedInputAcrossBatch == true`, where `in` is a 1-limb buffer shared by all
// `blockIdx.y`).
gpu::GPUFuncOp getOrCreateNtt0Kernel(gpu::GPUModuleOp gpuMod,
                                     const NttLaunchInfo& info,
                                     bool sharedInputAcrossBatch,
                                     bool useCacheHints) {
  bool needStrides = !info.inHasUnitStride || !info.outHasUnitStride;
  std::string kernelName =
      sharedInputAcrossBatch ? "cerium_gpu_sud0" : "cerium_gpu_ntt0";
  if (!info.isContiguous) {
    getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_ntt_limbs_",
                                   info.limbIndices);
    kernelName += "_m" + formatLimbIndicesSuffix(info.limbIndices);
  }
  if (needStrides) kernelName += "_strided";
  if (useCacheHints) kernelName += "_ch";
  kernelName += "_deg65536";

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i32Type = IntegerType::get(gpuMod.getContext(), 32);
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType};
  if (info.isContiguous) paramTypes.push_back(i32Type);
  if (needStrides) {
    paramTypes.push_back(i64Type);
    paramTypes.push_back(i64Type);
  }
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  ArrayRef<int32_t> limbMapRef = info.isContiguous
                                     ? ArrayRef<int32_t>{}
                                     : ArrayRef<int32_t>(info.limbIndices);
  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kNtt0BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        unsigned argIdx = 0;
        Value outBase = entryBlock->getArgument(argIdx++);
        Value inBase = entryBlock->getArgument(argIdx++);
        Value twiddlesBase = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg =
            info.isContiguous ? entryBlock->getArgument(argIdx++) : Value();
        Value outRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();
        Value inRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kNtt0ShmemSize);
        attachLaunchBounds(kernelFunc, kNtt0MinCtaSm);
        KernelContext ctx =
            emitKernelContext(ib, twiddlesBase, primeOffsetArg, info.totalLimbs,
                              kNtt0BlockDimX, limbMapRef);

        Value inLimbPtr =
            sharedInputAcrossBatch
                ? inBase
                : computeStridedLimbPtr(ib, inBase, ctx.by, ctx.limbOffset64,
                                        inRowStride);
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.by, ctx.limbOffset64, outRowStride);
        emitNtt0Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                     ctx.twiddlesPtr, outLimbPtr, inLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

// Shared stage-1 NTT kernel body (`ntt1` when `droppedLimbIndex ==
// std::nullopt`, `sud1` when `droppedLimbIndex` is provided).
gpu::GPUFuncOp getOrCreateNtt1OrSud1Kernel(
    gpu::GPUModuleOp gpuMod, const NttLaunchInfo& info,
    std::optional<int32_t> droppedLimbIndex,
    std::optional<ArrayRef<int32_t>> divideLimbIndices, bool useCacheHints) {
  bool isSud = droppedLimbIndex.has_value() || divideLimbIndices.has_value();
  bool needStrides =
      !info.outHasUnitStride || (isSud && !info.baseHasUnitStride);
  std::string kernelName;
  if (droppedLimbIndex) {
    kernelName =
        llvm::formatv("cerium_gpu_sud1_drop{0}", *droppedLimbIndex).str();
  } else if (divideLimbIndices) {
    kernelName = llvm::formatv("cerium_gpu_sud1_div{0}",
                               formatLimbIndicesSuffix(*divideLimbIndices))
                     .str();
  } else {
    kernelName = "cerium_gpu_ntt1";
  }
  if (!info.isContiguous) {
    getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_ntt_limbs_",
                                   info.limbIndices);
    kernelName += "_m" + formatLimbIndicesSuffix(info.limbIndices);
  }
  if (needStrides) kernelName += "_strided";
  if (useCacheHints) kernelName += "_ch";
  kernelName += "_deg65536";

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i32Type = IntegerType::get(gpuMod.getContext(), 32);
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes = {ptrType};
  if (isSud) paramTypes.push_back(ptrType);
  paramTypes.push_back(ptrType);
  if (info.isContiguous) paramTypes.push_back(i32Type);
  if (needStrides) {
    paramTypes.push_back(i64Type);
    if (isSud) paramTypes.push_back(i64Type);
  }
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  ArrayRef<int32_t> limbMapRef = info.isContiguous
                                     ? ArrayRef<int32_t>{}
                                     : ArrayRef<int32_t>(info.limbIndices);
  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kNtt1BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        unsigned argIdx = 0;
        Value outBase = entryBlock->getArgument(argIdx++);
        Value in2Base = isSud ? entryBlock->getArgument(argIdx++) : Value();
        Value twiddlesBase = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg =
            info.isContiguous ? entryBlock->getArgument(argIdx++) : Value();
        Value outRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();
        Value baseRowStride = (needStrides && isSud)
                                  ? entryBlock->getArgument(argIdx++)
                                  : Value();

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kNtt1ShmemSize);
        attachLaunchBounds(kernelFunc, kNtt1MinCtaSm);
        KernelContext ctx =
            emitKernelContext(ib, twiddlesBase, primeOffsetArg, info.totalLimbs,
                              kNtt1BlockDimX, limbMapRef);

        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.by, ctx.limbOffset64, outRowStride);
        Value in2LimbPtr;
        Value mu;
        Value sudFactor;
        if (isSud) {
          in2LimbPtr = computeStridedLimbPtr(ib, in2Base, ctx.by,
                                             ctx.limbOffset64, baseRowStride);
          Value muMemref = getDeviceBarrettMuGlobal(ib, info.totalLimbs);
          mu = memref::LoadOp::create(ib, muMemref, ValueRange{ctx.primeIdx});
          Value sudMemref = droppedLimbIndex
                                ? getDeviceSudFactorsGlobal(ib, info.totalLimbs,
                                                            *droppedLimbIndex)
                                : getDeviceMultiSudFactorsGlobal(
                                      ib, info.totalLimbs, *divideLimbIndices);
          sudFactor =
              memref::LoadOp::create(ib, sudMemref, ValueRange{ctx.primeIdx});
        }
        emitNtt1OrSud1Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                           ctx.twiddlesPtr, outLimbPtr, in2LimbPtr, mu,
                           sudFactor, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateIntt0Kernel(gpu::GPUModuleOp gpuMod,
                                      const NttLaunchInfo& info,
                                      bool useCacheHints) {
  bool needStrides = !info.inHasUnitStride || !info.outHasUnitStride;
  std::string kernelName = "cerium_gpu_intt0";
  if (!info.isContiguous) {
    getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_ntt_limbs_",
                                   info.limbIndices);
    kernelName += "_m" + formatLimbIndicesSuffix(info.limbIndices);
  }
  if (needStrides) kernelName += "_strided";
  if (useCacheHints) kernelName += "_ch";
  kernelName += "_deg65536";

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i32Type = IntegerType::get(gpuMod.getContext(), 32);
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType};
  if (info.isContiguous) paramTypes.push_back(i32Type);
  if (needStrides) {
    paramTypes.push_back(i64Type);
    paramTypes.push_back(i64Type);
  }
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  ArrayRef<int32_t> limbMapRef = info.isContiguous
                                     ? ArrayRef<int32_t>{}
                                     : ArrayRef<int32_t>(info.limbIndices);
  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kInt0BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        unsigned argIdx = 0;
        Value outBase = entryBlock->getArgument(argIdx++);
        Value inBase = entryBlock->getArgument(argIdx++);
        Value twiddlesBase = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg =
            info.isContiguous ? entryBlock->getArgument(argIdx++) : Value();
        Value outRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();
        Value inRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kInt0ShmemSize);
        attachLaunchBounds(kernelFunc, kInt0MinCtaSm);
        KernelContext ctx =
            emitKernelContext(ib, twiddlesBase, primeOffsetArg, info.totalLimbs,
                              kInt0BlockDimX, limbMapRef);

        Value inLimbPtr = computeStridedLimbPtr(ib, inBase, ctx.by,
                                                ctx.limbOffset64, inRowStride);
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.by, ctx.limbOffset64, outRowStride);
        emitIntt0Body(ib, shmem, ctx.globalTid, ctx.q, ctx.q2, ctx.twiddlesPtr,
                      outLimbPtr, inLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateIntt1Kernel(gpu::GPUModuleOp gpuMod,
                                      const NttLaunchInfo& info,
                                      bool useCacheHints) {
  bool needStrides = !info.outHasUnitStride;
  std::string kernelName = "cerium_gpu_intt1";
  if (!info.isContiguous) {
    getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_ntt_limbs_",
                                   info.limbIndices);
    kernelName += "_m" + formatLimbIndicesSuffix(info.limbIndices);
  }
  if (needStrides) kernelName += "_strided";
  if (useCacheHints) kernelName += "_ch";
  kernelName += "_deg65536";

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i32Type = IntegerType::get(gpuMod.getContext(), 32);
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes = {ptrType, ptrType};
  if (info.isContiguous) paramTypes.push_back(i32Type);
  if (needStrides) paramTypes.push_back(i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  ArrayRef<int32_t> limbMapRef = info.isContiguous
                                     ? ArrayRef<int32_t>{}
                                     : ArrayRef<int32_t>(info.limbIndices);
  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kInt1BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        unsigned argIdx = 0;
        Value outBase = entryBlock->getArgument(argIdx++);
        Value twiddlesBase = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg =
            info.isContiguous ? entryBlock->getArgument(argIdx++) : Value();
        Value outRowStride =
            needStrides ? entryBlock->getArgument(argIdx++) : Value();

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kInt1ShmemSize);
        attachLaunchBounds(kernelFunc, kInt1MinCtaSm);
        KernelContext ctx =
            emitKernelContext(ib, twiddlesBase, primeOffsetArg, info.totalLimbs,
                              kInt1BlockDimX, limbMapRef);

        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.by, ctx.limbOffset64, outRowStride);
        emitIntt1Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                      ctx.twiddlesPtr, outLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

void emitStageLaunch(ImplicitLocOpBuilder& b, Location loc,
                     gpu::GPUFuncOp kernelFunc, int64_t gridDimX,
                     int64_t gridDimY, int64_t blockDimX,
                     ValueRange kernelArgs) {
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  gpu::LaunchFuncOp::create(
      b, loc, kernelFunc,
      gpu::KernelDim3{arith::ConstantIndexOp::create(b, gridDimX),
                      arith::ConstantIndexOp::create(b, gridDimY), c1},
      gpu::KernelDim3{arith::ConstantIndexOp::create(b, blockDimX), c1, c1},
      /*dynamicSharedMemorySize=*/Value(), kernelArgs);
}

struct BatchedNttLaunchInfo {
  ModuleParams modParams;
  size_t numGroups = 0;
  int64_t totalOutLimbs = 0;
  size_t totalModuleLimbs = 0;
  bool anyInStride = false;
  bool anyOutStride = false;
  bool anyBaseStride = false;
  bool allBroadcast = false;
  bool anyBroadcast = false;
  SmallVector<uint32_t> packedMeta;
  std::string metaSymName;
  SmallVector<uint32_t> sudFactors;
  std::string sudSymName;
};

StringRef stripPrefix(StringRef full, StringRef prefix) {
  return full.starts_with(prefix) ? full.drop_front(prefix.size()) : full;
}

FailureOr<BatchedNttLaunchInfo> validateBatchedNttLaunch(
    Operation* op, ValueRange outs, ValueRange ins, ValueRange optBases,
    ArrayAttr limbIndicesList, ArrayAttr optDivideList,
    std::optional<ArrayRef<bool>> optBcastFlags, bool needsBarrett) {
  auto dstOp = cast<DestinationStyleOpInterface>(op);
  if (!dstOp.hasPureBufferSemantics()) {
    return op->emitOpError(
        "requires buffer operands; run --cerium-gpu-bufferize before "
        "--cerium-gpu-to-gpu");
  }
  auto modParams = getModuleParams(op);
  if (!modParams) {
    return op->emitOpError("missing cerium_gpu.params on enclosing module");
  }
  if (modParams->degree != kDegree64K) {
    return op->emitOpError("NTT/INTT/SuD kernels require degree 65536, got ")
           << modParams->degree;
  }

  size_t numGroups = outs.size();
  if (numGroups == 0 || numGroups >= 1024 || ins.size() != numGroups ||
      limbIndicesList.size() != numGroups) {
    return op->emitOpError("invalid batched op group count");
  }
  if (!optBases.empty() && optBases.size() != numGroups) {
    return op->emitOpError("batched bases size mismatch");
  }
  if (optDivideList && optDivideList.size() != numGroups) {
    return op->emitOpError("batched divide_limb_indices_list size mismatch");
  }
  if (optBcastFlags && optBcastFlags->size() != numGroups) {
    return op->emitOpError("batched dropped_is_broadcast size mismatch");
  }

  size_t totalModuleLimbs = modParams->params.getNumLimbs();
  if (totalModuleLimbs == 0 || totalModuleLimbs >= 1024) {
    return op->emitOpError("total module primes must be in [1, 1023]");
  }
  if (needsBarrett) {
    for (size_t i = 0; i < totalModuleLimbs; ++i) {
      uint32_t q = modParams->params.getPrimeAt(i);
      if (!isValidBarrett28BitPrime(q)) {
        return op->emitOpError("prime ")
               << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
      }
    }
  }

  BatchedNttLaunchInfo info;
  info.modParams = *modParams;
  info.numGroups = numGroups;
  info.totalModuleLimbs = totalModuleLimbs;
  info.allBroadcast = optBcastFlags.has_value();

  SmallVector<uint32_t> allPrimes;
  allPrimes.reserve(totalModuleLimbs);
  for (size_t i = 0; i < totalModuleLimbs; ++i) {
    allPrimes.push_back(modParams->params.getPrimeAt(i));
  }
  llvm::SmallDenseMap<DenseI32ArrayAttr, std::vector<uint32_t>> sudCache;

  for (size_t g = 0; g < numGroups; ++g) {
    Value out = outs[g];
    Value in = ins[g];
    Value base = optBases.empty() ? Value() : optBases[g];
    for (Value v : {out, in, base}) {
      if (v && !isContiguousRowMajorPolyMemRef(v, kDegree64K,
                                               /*expectedBitWidth=*/32,
                                               /*allowStridedRows=*/true)) {
        return op->emitOpError(
                   "requires contiguous row-major i32 memref<L x 65536> in "
                   "default memory space, got ")
               << v.getType();
      }
    }
    int64_t outLimbs = llvm::cast<MemRefType>(out.getType()).getDimSize(0);
    auto limbAttr = llvm::dyn_cast<DenseI32ArrayAttr>(limbIndicesList[g]);
    if (!limbAttr || static_cast<int64_t>(limbAttr.size()) != outLimbs ||
        outLimbs <= 0 || outLimbs >= 1024) {
      return op->emitOpError("batched limb_indices_list[")
             << g << "] size mismatch or invalid limb count";
    }
    if (info.totalOutLimbs + outLimbs > 1024) {
      return op->emitOpError("batched total output limbs exceeds maximum 1024");
    }
    bool isBcast = optBcastFlags ? (*optBcastFlags)[g] : false;
    int64_t expectedInLimbs = isBcast ? 1 : outLimbs;
    int64_t inLimbs = llvm::cast<MemRefType>(in.getType()).getDimSize(0);
    if (inLimbs != expectedInLimbs) {
      return op->emitOpError("batched input[")
             << g << "] limb count (" << inLimbs << ") must equal "
             << expectedInLimbs;
    }
    if (base) {
      int64_t baseLimbs = llvm::cast<MemRefType>(base.getType()).getDimSize(0);
      if (baseLimbs != outLimbs) {
        return op->emitOpError("batched base[")
               << g << "] limb count (" << baseLimbs
               << ") must match out limb count (" << outLimbs << ")";
      }
    }
    info.anyBroadcast |= isBcast;
    info.allBroadcast &= isBcast;
    info.anyOutStride |= !hasUnitRowStride(out, kDegree64K);
    info.anyInStride |= !hasUnitRowStride(in, kDegree64K);
    if (base) info.anyBaseStride |= !hasUnitRowStride(base, kDegree64K);

    const std::vector<uint32_t>* groupSudFactors = nullptr;
    if (optDivideList) {
      auto divAttr = llvm::cast<DenseI32ArrayAttr>(optDivideList[g]);
      auto it = sudCache.find(divAttr);
      if (it == sudCache.end()) {
        for (int32_t idx : divAttr.asArrayRef()) {
          if (idx < 0 || static_cast<size_t>(idx) >= totalModuleLimbs) {
            return op->emitOpError("divide_limb_indices entry out of bounds");
          }
        }
        std::vector<uint32_t> computed;
        if (divAttr.size() == 1) {
          computed =
              computeSudFactors(allPrimes, static_cast<size_t>(divAttr[0]));
        } else {
          SmallVector<uint32_t> auxPrimes;
          auxPrimes.reserve(divAttr.size());
          for (int32_t idx : divAttr.asArrayRef()) {
            auxPrimes.push_back(allPrimes[idx]);
          }
          computed = computeMultiSudFactors(auxPrimes, allPrimes);
        }
        it = sudCache.try_emplace(divAttr, std::move(computed)).first;
      }
      groupSudFactors = &it->second;
    }

    ArrayRef<int32_t> limbs = limbAttr.asArrayRef();
    for (int64_t l = 0; l < outLimbs; ++l) {
      int32_t primeIdx = limbs[l];
      if (primeIdx < 0 || static_cast<size_t>(primeIdx) >= totalModuleLimbs) {
        return op->emitOpError("limb index out of bounds");
      }
      info.packedMeta.push_back(
          packBatchMetaEntry(static_cast<uint32_t>(g), static_cast<uint32_t>(l),
                             static_cast<uint32_t>(primeIdx), isBcast));
      if (groupSudFactors) {
        info.sudFactors.push_back((*groupSudFactors)[primeIdx]);
      }
    }
    info.totalOutLimbs += outLimbs;
  }

  return info;
}

struct BatchedKernelContext {
  Value tx;
  Value globalTid;
  Value byIdx;
  UnpackedBatchMeta meta;
  Value q;
  Value q2;
  Value twiddlesPtr;
  Value limbOffset64;
};

BatchedKernelContext emitBatchedKernelContext(ImplicitLocOpBuilder& ib,
                                              Value twiddlesBase,
                                              const BatchedNttLaunchInfo& info,
                                              int64_t blockDimX) {
  Type i32Type = ib.getI32Type();
  Value tx = arith::IndexCastOp::create(
      ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
  Value bx = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
  Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
  Value globalTid = add32(ib, mul32(ib, bx, cI32(ib, blockDimX)), tx);

  Value metaMemref =
      getDeviceI32ArrayGlobal(ib, info.metaSymName, info.packedMeta.size());
  Value packed = memref::LoadOp::create(ib, metaMemref, ValueRange{byIdx});
  UnpackedBatchMeta meta = unpackBatchMetaEntry(ib, packed);

  Value primesMemref = getDevicePrimesGlobal(ib, info.totalModuleLimbs);
  Value q = memref::LoadOp::create(ib, primesMemref, ValueRange{meta.primeIdx});
  Value q2 = shl32(ib, q, 1);

  Value primeIdx32 = arith::IndexCastOp::create(ib, i32Type, meta.primeIdx);
  Value twOffI32 = shl64(ib, zext64(ib, primeIdx32), kLogDegree64K + 1);
  Value twiddlesPtr = gepU32Ptr(ib, twiddlesBase, twOffI32);
  Value limbOffset64 = shl64(ib, zext64(ib, meta.localLimb32), kLogDegree64K);
  return {tx, globalTid, byIdx, meta, q, q2, twiddlesPtr, limbOffset64};
}

gpu::GPUFuncOp getOrCreateBatchedIntt0Kernel(gpu::GPUModuleOp gpuMod,
                                             const BatchedNttLaunchInfo& info,
                                             bool useCacheHints) {
  bool needStrides = info.anyInStride || info.anyOutStride;
  std::string kernelName =
      llvm::formatv("cerium_gpu_batched_intt0_g{0}_m{1}{2}{3}_deg65536",
                    info.numGroups,
                    stripPrefix(info.metaSymName, "__cerium_batch_meta_"),
                    needStrides ? "_strided" : "", useCacheHints ? "_ch" : "")
          .str();

  size_t G = info.numGroups;
  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(2 * G + 1, ptrType);
  if (needStrides) paramTypes.append(2 * G, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kInt0BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(entryBlock->getArguments().begin(),
                                   entryBlock->getArguments().begin() + G);
        SmallVector<Value> inPtrs(entryBlock->getArguments().begin() + G,
                                  entryBlock->getArguments().begin() + 2 * G);
        Value twiddlesBase = entryBlock->getArgument(2 * G);
        SmallVector<Value> outStrides, inStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + 2 * G + 1,
                            entryBlock->getArguments().begin() + 3 * G + 1);
          inStrides.assign(entryBlock->getArguments().begin() + 3 * G + 1,
                           entryBlock->getArguments().begin() + 4 * G + 1);
        }

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kInt0ShmemSize);
        attachLaunchBounds(kernelFunc, kInt0MinCtaSm);
        BatchedKernelContext ctx =
            emitBatchedKernelContext(ib, twiddlesBase, info, kInt0BlockDimX);

        Value outBase = emitSelectByIndex(ib, ctx.meta.opIdx32, outPtrs);
        Value inBase = emitSelectByIndex(ib, ctx.meta.opIdx32, inPtrs);
        Value outStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, outStrides)
                        : Value();
        Value inStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, inStrides)
                        : Value();
        Value inLimbPtr = computeStridedLimbPtr(
            ib, inBase, ctx.meta.localLimb32, ctx.limbOffset64, inStride);
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.meta.localLimb32, ctx.limbOffset64, outStride);
        emitIntt0Body(ib, shmem, ctx.globalTid, ctx.q, ctx.q2, ctx.twiddlesPtr,
                      outLimbPtr, inLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateBatchedIntt1Kernel(gpu::GPUModuleOp gpuMod,
                                             const BatchedNttLaunchInfo& info,
                                             bool useCacheHints) {
  bool needStrides = info.anyOutStride;
  std::string kernelName =
      llvm::formatv("cerium_gpu_batched_intt1_g{0}_m{1}{2}{3}_deg65536",
                    info.numGroups,
                    stripPrefix(info.metaSymName, "__cerium_batch_meta_"),
                    needStrides ? "_strided" : "", useCacheHints ? "_ch" : "")
          .str();

  size_t G = info.numGroups;
  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(G + 1, ptrType);
  if (needStrides) paramTypes.append(G, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kInt1BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(entryBlock->getArguments().begin(),
                                   entryBlock->getArguments().begin() + G);
        Value twiddlesBase = entryBlock->getArgument(G);
        SmallVector<Value> outStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + G + 1,
                            entryBlock->getArguments().begin() + 2 * G + 1);
        }

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kInt1ShmemSize);
        attachLaunchBounds(kernelFunc, kInt1MinCtaSm);
        BatchedKernelContext ctx =
            emitBatchedKernelContext(ib, twiddlesBase, info, kInt1BlockDimX);

        Value outBase = emitSelectByIndex(ib, ctx.meta.opIdx32, outPtrs);
        Value outStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, outStrides)
                        : Value();
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.meta.localLimb32, ctx.limbOffset64, outStride);
        emitIntt1Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                      ctx.twiddlesPtr, outLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateBatchedNtt0Kernel(gpu::GPUModuleOp gpuMod,
                                            const BatchedNttLaunchInfo& info,
                                            bool useCacheHints) {
  bool needStrides = info.anyInStride || info.anyOutStride;
  StringRef bcastMode =
      info.allBroadcast ? "_allb" : (info.anyBroadcast ? "_mixb" : "");
  std::string kernelName =
      llvm::formatv(
          "cerium_gpu_batched_ntt0_g{0}_m{1}{2}{3}{4}_deg65536", info.numGroups,
          stripPrefix(info.metaSymName, "__cerium_batch_meta_"), bcastMode,
          needStrides ? "_strided" : "", useCacheHints ? "_ch" : "")
          .str();

  size_t G = info.numGroups;
  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(2 * G + 1, ptrType);
  if (needStrides) paramTypes.append(2 * G, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kNtt0BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(entryBlock->getArguments().begin(),
                                   entryBlock->getArguments().begin() + G);
        SmallVector<Value> inPtrs(entryBlock->getArguments().begin() + G,
                                  entryBlock->getArguments().begin() + 2 * G);
        Value twiddlesBase = entryBlock->getArgument(2 * G);
        SmallVector<Value> outStrides, inStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + 2 * G + 1,
                            entryBlock->getArguments().begin() + 3 * G + 1);
          inStrides.assign(entryBlock->getArguments().begin() + 3 * G + 1,
                           entryBlock->getArguments().begin() + 4 * G + 1);
        }

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kNtt0ShmemSize);
        attachLaunchBounds(kernelFunc, kNtt0MinCtaSm);
        BatchedKernelContext ctx =
            emitBatchedKernelContext(ib, twiddlesBase, info, kNtt0BlockDimX);

        Value outBase = emitSelectByIndex(ib, ctx.meta.opIdx32, outPtrs);
        Value inBase = emitSelectByIndex(ib, ctx.meta.opIdx32, inPtrs);
        Value outStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, outStrides)
                        : Value();
        Value inStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, inStrides)
                        : Value();

        Value inLimbPtr;
        if (info.allBroadcast) {
          inLimbPtr = inBase;
        } else if (info.anyBroadcast) {
          Value isBcast = arith::CmpIOp::create(ib, arith::CmpIPredicate::ne,
                                                ctx.meta.flag32, cI32(ib, 0));
          Value effInLimb = arith::SelectOp::create(ib, isBcast, cI32(ib, 0),
                                                    ctx.meta.localLimb32);
          Value effInOff = shl64(ib, zext64(ib, effInLimb), kLogDegree64K);
          inLimbPtr =
              computeStridedLimbPtr(ib, inBase, effInLimb, effInOff, inStride);
        } else {
          inLimbPtr = computeStridedLimbPtr(ib, inBase, ctx.meta.localLimb32,
                                            ctx.limbOffset64, inStride);
        }
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.meta.localLimb32, ctx.limbOffset64, outStride);
        emitNtt0Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                     ctx.twiddlesPtr, outLimbPtr, inLimbPtr, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateBatchedNtt1OrSud1Kernel(
    gpu::GPUModuleOp gpuMod, const BatchedNttLaunchInfo& info, bool isSud,
    bool useCacheHints) {
  bool needStrides = info.anyOutStride || (isSud && info.anyBaseStride);
  std::string kernelName =
      llvm::formatv(
          "cerium_gpu_batched_{0}_g{1}_m{2}{3}{4}{5}_deg65536",
          isSud ? "sud1" : "ntt1", info.numGroups,
          stripPrefix(info.metaSymName, "__cerium_batch_meta_"),
          isSud ? ("_s" +
                   stripPrefix(info.sudSymName, "__cerium_batch_sud_").str())
                : std::string(),
          needStrides ? "_strided" : "", useCacheHints ? "_ch" : "")
          .str();

  size_t G = info.numGroups;
  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes((isSud ? 2 * G : G) + 1, ptrType);
  if (needStrides) paramTypes.append(isSud ? 2 * G : G, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      {static_cast<int32_t>(kNtt1BlockDimX), 1, 1},
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(entryBlock->getArguments().begin(),
                                   entryBlock->getArguments().begin() + G);
        size_t nextArg = G;
        SmallVector<Value> basePtrs;
        if (isSud) {
          basePtrs.assign(entryBlock->getArguments().begin() + nextArg,
                          entryBlock->getArguments().begin() + nextArg + G);
          nextArg += G;
        }
        Value twiddlesBase = entryBlock->getArgument(nextArg++);
        SmallVector<Value> outStrides, baseStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + nextArg,
                            entryBlock->getArguments().begin() + nextArg + G);
          nextArg += G;
          if (isSud) {
            baseStrides.assign(
                entryBlock->getArguments().begin() + nextArg,
                entryBlock->getArguments().begin() + nextArg + G);
          }
        }

        Value shmem = addWorkgroupShmem(ib, kernelFunc, kNtt1ShmemSize);
        attachLaunchBounds(kernelFunc, kNtt1MinCtaSm);
        BatchedKernelContext ctx =
            emitBatchedKernelContext(ib, twiddlesBase, info, kNtt1BlockDimX);

        Value outBase = emitSelectByIndex(ib, ctx.meta.opIdx32, outPtrs);
        Value outStride =
            needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, outStrides)
                        : Value();
        Value outLimbPtr = computeStridedLimbPtr(
            ib, outBase, ctx.meta.localLimb32, ctx.limbOffset64, outStride);

        Value in2LimbPtr, mu, sudFactor;
        if (isSud) {
          Value baseBase = emitSelectByIndex(ib, ctx.meta.opIdx32, basePtrs);
          Value baseStride =
              needStrides ? emitSelectByIndex(ib, ctx.meta.opIdx32, baseStrides)
                          : Value();
          in2LimbPtr = computeStridedLimbPtr(ib, baseBase, ctx.meta.localLimb32,
                                             ctx.limbOffset64, baseStride);
          Value muMemref = getDeviceBarrettMuGlobal(ib, info.totalModuleLimbs);
          mu = memref::LoadOp::create(ib, muMemref,
                                      ValueRange{ctx.meta.primeIdx});
          Value sudMemref = getDeviceI32ArrayGlobal(ib, info.sudSymName,
                                                    info.sudFactors.size());
          sudFactor =
              memref::LoadOp::create(ib, sudMemref, ValueRange{ctx.byIdx});
        }
        emitNtt1OrSud1Body(ib, shmem, ctx.tx, ctx.globalTid, ctx.q, ctx.q2,
                           ctx.twiddlesPtr, outLimbPtr, in2LimbPtr, mu,
                           sudFactor, useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

}  // namespace

LogicalResult lowerInttOp(InttOp op, PatternRewriter& rewriter,
                          bool useCacheHints) {
  auto infoOr = validateNttLaunch(op.getOperation(), op.getOut(), op.getSrc(),
                                  /*optBase=*/Value(), op.getLimbIndices(),
                                  /*needsBarrett=*/false);
  if (failed(infoOr)) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto inPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(inPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);

  gpu::GPUFuncOp k0 = getOrCreateIntt0Kernel(gpuMod, *infoOr, useCacheHints);
  gpu::GPUFuncOp k1 = getOrCreateIntt1Kernel(gpuMod, *infoOr, useCacheHints);

  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/true);
  Value pOff = infoOr->isContiguous
                   ? arith::ConstantIntOp::create(b, infoOr->primeOffset, 32)
                   : Value();

  SmallVector<Value> k0Args = {*outPtr, *inPtr, twPtr};
  if (pOff) k0Args.push_back(pOff);
  if (!infoOr->inHasUnitStride || !infoOr->outHasUnitStride) {
    k0Args.push_back(extractMemRefRowStride(b, op.getOut()));
    k0Args.push_back(extractMemRefRowStride(b, op.getSrc()));
  }
  SmallVector<Value> k1Args = {*outPtr, twPtr};
  if (pOff) k1Args.push_back(pOff);
  if (!infoOr->outHasUnitStride) {
    k1Args.push_back(extractMemRefRowStride(b, op.getOut()));
  }

  emitStageLaunch(b, op.getLoc(), k0, kInt0GridDimX, infoOr->outCount,
                  kInt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kInt1GridDimX, infoOr->outCount,
                  kInt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerNttOp(NttOp op, PatternRewriter& rewriter,
                         bool useCacheHints) {
  auto infoOr = validateNttLaunch(op.getOperation(), op.getOut(), op.getSrc(),
                                  /*optBase=*/Value(), op.getLimbIndices(),
                                  /*needsBarrett=*/false);
  if (failed(infoOr)) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto inPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(inPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);

  gpu::GPUFuncOp k0 = getOrCreateNtt0Kernel(
      gpuMod, *infoOr, /*sharedInputAcrossBatch=*/false, useCacheHints);
  gpu::GPUFuncOp k1 = getOrCreateNtt1OrSud1Kernel(
      gpuMod, *infoOr, /*droppedLimbIndex=*/std::nullopt,
      /*divideLimbIndices=*/std::nullopt, useCacheHints);

  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/false);
  Value pOff = infoOr->isContiguous
                   ? arith::ConstantIntOp::create(b, infoOr->primeOffset, 32)
                   : Value();

  SmallVector<Value> k0Args = {*outPtr, *inPtr, twPtr};
  if (pOff) k0Args.push_back(pOff);
  if (!infoOr->inHasUnitStride || !infoOr->outHasUnitStride) {
    k0Args.push_back(extractMemRefRowStride(b, op.getOut()));
    k0Args.push_back(extractMemRefRowStride(b, op.getSrc()));
  }
  SmallVector<Value> k1Args = {*outPtr, twPtr};
  if (pOff) k1Args.push_back(pOff);
  if (!infoOr->outHasUnitStride) {
    k1Args.push_back(extractMemRefRowStride(b, op.getOut()));
  }

  emitStageLaunch(b, op.getLoc(), k0, kNtt0GridDimX, infoOr->outCount,
                  kNtt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kNtt1GridDimX, infoOr->outCount,
                  kNtt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerSudOp(SudOp op, PatternRewriter& rewriter,
                         bool useCacheHints) {
  auto infoOr =
      validateNttLaunch(op.getOperation(), op.getOut(), op.getDroppedIntt(),
                        op.getBase(), op.getLimbIndices(),
                        /*needsBarrett=*/true);
  if (failed(infoOr)) return failure();

  std::optional<int32_t> dropIdxOpt = op.getDroppedLimbIndex();
  std::optional<ArrayRef<int32_t>> divideOpt = op.getDivideLimbIndices();
  if (dropIdxOpt.has_value() == divideOpt.has_value()) {
    return op.emitOpError(
        "sud requires exactly one of dropped_limb_index or "
        "divide_limb_indices");
  }
  int64_t expectedDroppedLimbs = dropIdxOpt ? 1 : infoOr->outCount;
  int64_t droppedLimbs =
      llvm::cast<MemRefType>(op.getDroppedIntt().getType()).getDimSize(0);
  if (droppedLimbs != expectedDroppedLimbs) {
    return op.emitOpError("dropped_intt limb count (")
           << droppedLimbs << ") must equal " << expectedDroppedLimbs;
  }

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto basePtr = extractMemRefBarePtr(b, op.getBase());
  auto droppedPtr = extractMemRefBarePtr(b, op.getDroppedIntt());
  if (failed(outPtr) || failed(basePtr) || failed(droppedPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);
  getOrCreateDeviceBarrettMuGlobal(gpuMod, infoOr->modParams.params);

  bool sharedInputAcrossBatch = false;
  if (dropIdxOpt) {
    int32_t dropIdx = *dropIdxOpt;
    if (dropIdx < 0 || static_cast<size_t>(dropIdx) >= infoOr->totalLimbs) {
      return op.emitOpError("dropped_limb_index out of bounds");
    }
    getOrCreateDeviceSudFactorsGlobal(gpuMod, infoOr->modParams.params,
                                      static_cast<size_t>(dropIdx));
    sharedInputAcrossBatch = true;
  } else {
    for (int32_t idx : *divideOpt) {
      if (idx < 0 || static_cast<size_t>(idx) >= infoOr->totalLimbs) {
        return op.emitOpError("divide_limb_indices entry out of bounds");
      }
    }
    getOrCreateDeviceMultiSudFactorsGlobal(gpuMod, infoOr->modParams.params,
                                           *divideOpt);
    sharedInputAcrossBatch = false;
  }

  gpu::GPUFuncOp k0 = getOrCreateNtt0Kernel(
      gpuMod, *infoOr, sharedInputAcrossBatch, useCacheHints);
  gpu::GPUFuncOp k1 = getOrCreateNtt1OrSud1Kernel(gpuMod, *infoOr, dropIdxOpt,
                                                  divideOpt, useCacheHints);

  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/false);
  Value pOff = infoOr->isContiguous
                   ? arith::ConstantIntOp::create(b, infoOr->primeOffset, 32)
                   : Value();

  SmallVector<Value> k0Args = {*outPtr, *droppedPtr, twPtr};
  if (pOff) k0Args.push_back(pOff);
  if (!infoOr->inHasUnitStride || !infoOr->outHasUnitStride) {
    k0Args.push_back(extractMemRefRowStride(b, op.getOut()));
    k0Args.push_back(extractMemRefRowStride(b, op.getDroppedIntt()));
  }
  SmallVector<Value> k1Args = {*outPtr, *basePtr, twPtr};
  if (pOff) k1Args.push_back(pOff);
  if (!infoOr->outHasUnitStride || !infoOr->baseHasUnitStride) {
    k1Args.push_back(extractMemRefRowStride(b, op.getOut()));
    k1Args.push_back(extractMemRefRowStride(b, op.getBase()));
  }

  emitStageLaunch(b, op.getLoc(), k0, kNtt0GridDimX, infoOr->outCount,
                  kNtt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kNtt1GridDimX, infoOr->outCount,
                  kNtt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedInttOp(BatchedInttOp op, PatternRewriter& rewriter,
                                 bool useCacheHints) {
  auto infoOr = validateBatchedNttLaunch(
      op.getOperation(), op.getOuts(), op.getSrcs(), ValueRange{},
      op.getLimbIndicesList(), /*optDivideList=*/nullptr,
      /*optBcastFlags=*/std::nullopt, /*needsBarrett=*/false);
  if (failed(infoOr)) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);
  infoOr->metaSymName = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_meta_", infoOr->packedMeta);

  gpu::GPUFuncOp k0 =
      getOrCreateBatchedIntt0Kernel(gpuMod, *infoOr, useCacheHints);
  gpu::GPUFuncOp k1 =
      getOrCreateBatchedIntt1Kernel(gpuMod, *infoOr, useCacheHints);

  SmallVector<Value> outPtrs, inPtrs, outStrides, inStrides;
  bool needK0Strides = infoOr->anyInStride || infoOr->anyOutStride;
  bool needK1Strides = infoOr->anyOutStride;
  for (size_t g = 0; g < infoOr->numGroups; ++g) {
    auto outPtr = extractMemRefBarePtr(b, op.getOuts()[g]);
    auto inPtr = extractMemRefBarePtr(b, op.getSrcs()[g]);
    if (failed(outPtr) || failed(inPtr)) return failure();
    outPtrs.push_back(*outPtr);
    inPtrs.push_back(*inPtr);
    if (needK0Strides || needK1Strides) {
      outStrides.push_back(extractMemRefRowStride(b, op.getOuts()[g]));
    }
    if (needK0Strides) {
      inStrides.push_back(extractMemRefRowStride(b, op.getSrcs()[g]));
    }
  }
  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/true);

  SmallVector<Value> k0Args;
  k0Args.append(outPtrs.begin(), outPtrs.end());
  k0Args.append(inPtrs.begin(), inPtrs.end());
  k0Args.push_back(twPtr);
  if (needK0Strides) {
    k0Args.append(outStrides.begin(), outStrides.end());
    k0Args.append(inStrides.begin(), inStrides.end());
  }

  SmallVector<Value> k1Args;
  k1Args.append(outPtrs.begin(), outPtrs.end());
  k1Args.push_back(twPtr);
  if (needK1Strides) {
    k1Args.append(outStrides.begin(), outStrides.end());
  }

  emitStageLaunch(b, op.getLoc(), k0, kInt0GridDimX, infoOr->totalOutLimbs,
                  kInt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kInt1GridDimX, infoOr->totalOutLimbs,
                  kInt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedNttOp(BatchedNttOp op, PatternRewriter& rewriter,
                                bool useCacheHints) {
  auto infoOr = validateBatchedNttLaunch(
      op.getOperation(), op.getOuts(), op.getSrcs(), ValueRange{},
      op.getLimbIndicesList(), /*optDivideList=*/nullptr,
      /*optBcastFlags=*/std::nullopt, /*needsBarrett=*/false);
  if (failed(infoOr)) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);
  infoOr->metaSymName = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_meta_", infoOr->packedMeta);

  gpu::GPUFuncOp k0 =
      getOrCreateBatchedNtt0Kernel(gpuMod, *infoOr, useCacheHints);
  gpu::GPUFuncOp k1 = getOrCreateBatchedNtt1OrSud1Kernel(
      gpuMod, *infoOr, /*isSud=*/false, useCacheHints);

  SmallVector<Value> outPtrs, inPtrs, outStrides, inStrides;
  bool needK0Strides = infoOr->anyInStride || infoOr->anyOutStride;
  bool needK1Strides = infoOr->anyOutStride;
  for (size_t g = 0; g < infoOr->numGroups; ++g) {
    auto outPtr = extractMemRefBarePtr(b, op.getOuts()[g]);
    auto inPtr = extractMemRefBarePtr(b, op.getSrcs()[g]);
    if (failed(outPtr) || failed(inPtr)) return failure();
    outPtrs.push_back(*outPtr);
    inPtrs.push_back(*inPtr);
    if (needK0Strides || needK1Strides) {
      outStrides.push_back(extractMemRefRowStride(b, op.getOuts()[g]));
    }
    if (needK0Strides) {
      inStrides.push_back(extractMemRefRowStride(b, op.getSrcs()[g]));
    }
  }
  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/false);

  SmallVector<Value> k0Args;
  k0Args.append(outPtrs.begin(), outPtrs.end());
  k0Args.append(inPtrs.begin(), inPtrs.end());
  k0Args.push_back(twPtr);
  if (needK0Strides) {
    k0Args.append(outStrides.begin(), outStrides.end());
    k0Args.append(inStrides.begin(), inStrides.end());
  }

  SmallVector<Value> k1Args;
  k1Args.append(outPtrs.begin(), outPtrs.end());
  k1Args.push_back(twPtr);
  if (needK1Strides) {
    k1Args.append(outStrides.begin(), outStrides.end());
  }

  emitStageLaunch(b, op.getLoc(), k0, kNtt0GridDimX, infoOr->totalOutLimbs,
                  kNtt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kNtt1GridDimX, infoOr->totalOutLimbs,
                  kNtt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedSudOp(BatchedSudOp op, PatternRewriter& rewriter,
                                bool useCacheHints) {
  auto infoOr = validateBatchedNttLaunch(
      op.getOperation(), op.getOuts(), op.getDroppedIntts(), op.getBases(),
      op.getLimbIndicesList(), op.getDivideLimbIndicesList(),
      op.getDroppedIsBroadcast(), /*needsBarrett=*/true);
  if (failed(infoOr)) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);
  getOrCreateDeviceBarrettMuGlobal(gpuMod, infoOr->modParams.params);
  infoOr->metaSymName = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_meta_", infoOr->packedMeta);
  infoOr->sudSymName = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_sud_", infoOr->sudFactors);

  gpu::GPUFuncOp k0 =
      getOrCreateBatchedNtt0Kernel(gpuMod, *infoOr, useCacheHints);
  gpu::GPUFuncOp k1 = getOrCreateBatchedNtt1OrSud1Kernel(
      gpuMod, *infoOr, /*isSud=*/true, useCacheHints);

  SmallVector<Value> outPtrs, droppedPtrs, basePtrs;
  SmallVector<Value> outStrides, droppedStrides, baseStrides;
  bool needK0Strides = infoOr->anyInStride || infoOr->anyOutStride;
  bool needK1Strides = infoOr->anyOutStride || infoOr->anyBaseStride;
  for (size_t g = 0; g < infoOr->numGroups; ++g) {
    auto outPtr = extractMemRefBarePtr(b, op.getOuts()[g]);
    auto droppedPtr = extractMemRefBarePtr(b, op.getDroppedIntts()[g]);
    auto basePtr = extractMemRefBarePtr(b, op.getBases()[g]);
    if (failed(outPtr) || failed(droppedPtr) || failed(basePtr))
      return failure();
    outPtrs.push_back(*outPtr);
    droppedPtrs.push_back(*droppedPtr);
    basePtrs.push_back(*basePtr);
    if (needK0Strides || needK1Strides) {
      outStrides.push_back(extractMemRefRowStride(b, op.getOuts()[g]));
    }
    if (needK0Strides) {
      droppedStrides.push_back(
          extractMemRefRowStride(b, op.getDroppedIntts()[g]));
    }
    if (needK1Strides) {
      baseStrides.push_back(extractMemRefRowStride(b, op.getBases()[g]));
    }
  }
  Value twPtr = loadHostTwiddlePtr(b, module, /*isInverse=*/false);

  SmallVector<Value> k0Args;
  k0Args.append(outPtrs.begin(), outPtrs.end());
  k0Args.append(droppedPtrs.begin(), droppedPtrs.end());
  k0Args.push_back(twPtr);
  if (needK0Strides) {
    k0Args.append(outStrides.begin(), outStrides.end());
    k0Args.append(droppedStrides.begin(), droppedStrides.end());
  }

  SmallVector<Value> k1Args;
  k1Args.append(outPtrs.begin(), outPtrs.end());
  k1Args.append(basePtrs.begin(), basePtrs.end());
  k1Args.push_back(twPtr);
  if (needK1Strides) {
    k1Args.append(outStrides.begin(), outStrides.end());
    k1Args.append(baseStrides.begin(), baseStrides.end());
  }

  emitStageLaunch(b, op.getLoc(), k0, kNtt0GridDimX, infoOr->totalOutLimbs,
                  kNtt0BlockDimX, k0Args);
  emitStageLaunch(b, op.getLoc(), k1, kNtt1GridDimX, infoOr->totalOutLimbs,
                  kNtt1BlockDimX, k1Args);

  rewriter.eraseOp(op);
  return success();
}

}  // namespace mlir::heir::cerium_gpu
