#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/BConvKernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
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
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"                // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"       // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

constexpr int64_t kBConvMaxBlockDimX = 256;
constexpr int64_t kBConvStaticShmemMaxSrcLimbs = 48;
constexpr int64_t kBConvStaticShmemMaxBytes = 48 * 1024;
// Four unreduced 28-bit products satisfy 4 * (2^28 - 1)^2 < 2^58, keeping
// every Barrett checkpoint strictly within the exact 58-bit reduction domain.
constexpr int64_t kBConvBarrettCheckpointStride = 4;

struct BConvLaunchLayout {
  int64_t blockDimX = 0;
  bool isOneLimb = false;
  bool useStaticShmem = false;
  int32_t dynShmemBytes = 0;
};

FailureOr<BConvLaunchLayout> computeBConvLaunchLayout(Operation* op,
                                                      int64_t degree,
                                                      size_t numIn,
                                                      size_t numOut) {
  BConvLaunchLayout layout;
  layout.blockDimX = std::min<int64_t>(kBConvMaxBlockDimX, degree);
  layout.isOneLimb = (numIn == 1);
  if (layout.isOneLimb) {
    return layout;
  }
  int64_t factorCount = static_cast<int64_t>(numIn * numOut);
  if (numIn <= static_cast<size_t>(kBConvStaticShmemMaxSrcLimbs)) {
    int64_t staticBytes =
        (factorCount + static_cast<int64_t>(numIn) * layout.blockDimX) * 4;
    if (staticBytes > kBConvStaticShmemMaxBytes && degree >= 128 &&
        layout.blockDimX > 128) {
      layout.blockDimX = 128;
      staticBytes =
          (factorCount + static_cast<int64_t>(numIn) * layout.blockDimX) * 4;
    }
    if (staticBytes <= kBConvStaticShmemMaxBytes) {
      layout.useStaticShmem = true;
      return layout;
    }
  }
  int64_t alignedFactorCount = (factorCount / 32 + 1) * 32;
  auto calcDynBytes = [&](int64_t bdim) -> int64_t {
    return (alignedFactorCount + static_cast<int64_t>(numIn) * bdim) * 4;
  };
  int64_t dynBytes = calcDynBytes(layout.blockDimX);
  while (dynBytes > kBConvStaticShmemMaxBytes && layout.blockDimX >= 64) {
    layout.blockDimX /= 2;
    dynBytes = calcDynBytes(layout.blockDimX);
  }
  if (dynBytes > kBConvStaticShmemMaxBytes) {
    return op->emitOpError("BConv dynamic shared memory (")
           << dynBytes << " bytes) exceeds 49152-byte limit even at blockDimX="
           << layout.blockDimX;
  }
  layout.dynShmemBytes = static_cast<int32_t>(dynBytes);
  return layout;
}

StringRef stripBConvPrefix(StringRef full, StringRef prefix) {
  return full.starts_with(prefix) ? full.drop_front(prefix.size()) : full;
}

struct BConvTableHandles {
  Value factorsGlobal;
  Value dstModsGlobal;
  Value dstMuGlobal;
  Value srcInvGlobal;
  Value srcModsGlobal;
  Value srcMuGlobal;
  Value rowIdx;  // null when U == 1 / unbatched
};

void emitBConvBody(ImplicitLocOpBuilder& ib, Location loc, Block* entryBlock,
                   gpu::GPUFuncOp kernelFunc, Value outBase, Value inBase,
                   int64_t degree, const BConvLaunchLayout& layout,
                   size_t numIn, size_t numOut, const BConvTableHandles& tables,
                   Value optOutStride, Value optInStride, bool useCacheHints,
                   bool useBehzBConv) {
  Type i32Type = ib.getI32Type();
  Type i64Type = ib.getI64Type();
  Type idxType = ib.getIndexType();
  auto ptrType = LLVM::LLVMPointerType::get(ib.getContext());
  int64_t blockDimX = layout.blockDimX;

  Value txIdx = gpu::ThreadIdOp::create(ib, gpu::Dimension::x);
  Value bxIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::x);
  Value tx = arith::IndexCastOp::create(ib, i32Type, txIdx);
  Value bx = arith::IndexCastOp::create(ib, i32Type, bxIdx);
  Value coeffIdx = arith::AddIOp::create(
      ib,
      arith::MulIOp::create(ib, bx,
                            arith::ConstantIntOp::create(ib, blockDimX, 32)),
      tx);
  Value coeff64 = arith::ExtUIOp::create(ib, i64Type, coeffIdx);
  Value c0_32 = arith::ConstantIntOp::create(ib, 0, 32);
  Value c1_32 = arith::ConstantIntOp::create(ib, 1, 32);
  Value cDegree64 = arith::ConstantIntOp::create(ib, degree, 64);
  Value inRowStride = optInStride ? optInStride : cDegree64;
  Value outRowStride = optOutStride ? optOutStride : cDegree64;

  Value rowDstOffIdx =
      tables.rowIdx
          ? arith::MulIOp::create(ib, tables.rowIdx,
                                  arith::ConstantIndexOp::create(ib, numOut))
          : Value();

  // 1-limb `convert1` shortcut: skip shared memory, factor staging, and
  // barriers; load the single input limb directly into a register and reduce
  // modulo each output prime.
  if (layout.isOneLimb) {
    (void)inRowStride;
    Value loaded = emitLoadU32(ib, inBase, coeff64, useCacheHints);
    Value loaded64 = arith::ExtUIOp::create(ib, i64Type, loaded);
    Value cNumOut32 = arith::ConstantIntOp::create(ib, numOut, 32);

    Block* outHeader =
        ib.createBlock(entryBlock->getParent(), {}, {i32Type}, {loc});
    Block* outBody = ib.createBlock(entryBlock->getParent(), {}, {}, {});
    Block* exitBlock = ib.createBlock(entryBlock->getParent(), {}, {}, {});

    ib.setInsertionPointToEnd(entryBlock);
    LLVM::BrOp::create(ib, ValueRange{c0_32}, outHeader);

    ib.setInsertionPointToStart(outHeader);
    Value outIdx32 = outHeader->getArgument(0);
    Value outCond = arith::CmpIOp::create(ib, arith::CmpIPredicate::slt,
                                          outIdx32, cNumOut32);
    LLVM::CondBrOp::create(ib, outCond, outBody, exitBlock);

    ib.setInsertionPointToStart(outBody);
    Value outIdx = arith::IndexCastOp::create(ib, idxType, outIdx32);
    Value dstTblIdx =
        rowDstOffIdx ? arith::AddIOp::create(ib, rowDstOffIdx, outIdx) : outIdx;
    Value dstQ =
        memref::LoadOp::create(ib, tables.dstModsGlobal, ValueRange{dstTblIdx});
    Value dstMu =
        memref::LoadOp::create(ib, tables.dstMuGlobal, ValueRange{dstTblIdx});
    Value finalRes = buildBarrettReduceU64U32(ib, loaded64, dstQ, dstMu);
    Value outIdx64 = arith::ExtUIOp::create(ib, i64Type, outIdx32);
    Value outOff64 = arith::AddIOp::create(
        ib, arith::MulIOp::create(ib, outIdx64, outRowStride), coeff64);
    emitStoreU32(ib, outBase, outOff64, finalRes, useCacheHints);

    Value nextOutIdx = arith::AddIOp::create(ib, outIdx32, c1_32);
    LLVM::BrOp::create(ib, ValueRange{nextOutIdx}, outHeader);

    ib.setInsertionPointToStart(exitBlock);
    gpu::ReturnOp::create(ib);
    return;
  }

  int64_t factorCount = static_cast<int64_t>(numIn * numOut);
  int64_t alignedFactorCount = (factorCount / 32 + 1) * 32;
  int64_t inputShmCount = static_cast<int64_t>(numIn) * blockDimX;

  auto workgroupMemSpace =
      gpu::AddressSpaceAttr::get(ib.getContext(), gpu::AddressSpace::Workgroup);
  auto factorsShmType = MemRefType::get(
      {factorCount}, i32Type, MemRefLayoutAttrInterface{}, workgroupMemSpace);
  auto inputsShmType = MemRefType::get(
      {inputShmCount}, i32Type, MemRefLayoutAttrInterface{}, workgroupMemSpace);

  Value factorsShm;
  Value inputsShm;
  if (layout.useStaticShmem) {
    factorsShm = kernelFunc.addWorkgroupAttribution(factorsShmType, loc);
    inputsShm = kernelFunc.addWorkgroupAttribution(inputsShmType, loc);
  } else {
    auto dynI8ShmType =
        MemRefType::get({ShapedType::kDynamic}, ib.getI8Type(),
                        MemRefLayoutAttrInterface{}, workgroupMemSpace);
    Value dynShm =
        gpu::DynamicSharedMemoryOp::create(ib, dynI8ShmType).getResult();
    Value c0Idx = arith::ConstantIndexOp::create(ib, 0);
    Value cInputsByteOff =
        arith::ConstantIndexOp::create(ib, alignedFactorCount * 4);
    factorsShm =
        memref::ViewOp::create(ib, factorsShmType, dynShm, c0Idx, ValueRange{});
    inputsShm = memref::ViewOp::create(ib, inputsShmType, dynShm,
                                       cInputsByteOff, ValueRange{});
  }

  Value rowFactorOff32 =
      tables.rowIdx
          ? arith::MulIOp::create(
                ib, arith::IndexCastOp::create(ib, i32Type, tables.rowIdx),
                arith::ConstantIntOp::create(ib, factorCount, 32))
          : Value();
  Value rowFactorOffIdx =
      tables.rowIdx ? arith::IndexCastOp::create(ib, idxType, rowFactorOff32)
                    : Value();
  Value rowSrcOffIdx =
      tables.rowIdx
          ? arith::MulIOp::create(ib, tables.rowIdx,
                                  arith::ConstantIndexOp::create(ib, numIn))
          : Value();

  // Stage BConv factor matrix into shared memory using a loop over
  // `i = tx; i < factorCount; i += blockDimX`.
  Value cFactorCount = arith::ConstantIntOp::create(ib, factorCount, 32);
  Value cBlockDimX32 = arith::ConstantIntOp::create(ib, blockDimX, 32);

  Block* factorHeader =
      ib.createBlock(entryBlock->getParent(), {}, {i32Type}, {loc});
  Block* factorBody = ib.createBlock(entryBlock->getParent(), {}, {}, {});
  Block* postFactorBlock = ib.createBlock(entryBlock->getParent(), {}, {}, {});

  ib.setInsertionPointToEnd(entryBlock);
  LLVM::BrOp::create(ib, ValueRange{tx}, factorHeader);

  ib.setInsertionPointToStart(factorHeader);
  Value factorIter = factorHeader->getArgument(0);
  Value factorCond = arith::CmpIOp::create(ib, arith::CmpIPredicate::slt,
                                           factorIter, cFactorCount);
  LLVM::CondBrOp::create(ib, factorCond, factorBody, postFactorBlock);

  ib.setInsertionPointToStart(factorBody);
  Value factorIterIdx = arith::IndexCastOp::create(ib, idxType, factorIter);
  Value globalFactorIdx =
      rowFactorOffIdx
          ? arith::AddIOp::create(ib, rowFactorOffIdx, factorIterIdx)
          : factorIterIdx;
  Value factorVal;
  if (useCacheHints) {
    Value factorsBaseIdx = memref::ExtractAlignedPointerAsIndexOp::create(
        ib, tables.factorsGlobal);
    Value factorsBaseI64 =
        arith::IndexCastOp::create(ib, i64Type, factorsBaseIdx);
    Value factorsPtr = LLVM::IntToPtrOp::create(ib, ptrType, factorsBaseI64);
    Value globalFactor32 =
        rowFactorOff32 ? arith::AddIOp::create(ib, rowFactorOff32, factorIter)
                       : factorIter;
    Value globalFactor64 = arith::ExtUIOp::create(ib, i64Type, globalFactor32);
    factorVal = emitLoadU32EvictLast(ib, factorsPtr, globalFactor64,
                                     /*useCacheHints=*/true);
  } else {
    factorVal = memref::LoadOp::create(ib, tables.factorsGlobal,
                                       ValueRange{globalFactorIdx});
  }
  memref::StoreOp::create(ib, factorVal, factorsShm, ValueRange{factorIterIdx});
  Value nextFactorIter = arith::AddIOp::create(ib, factorIter, cBlockDimX32);
  LLVM::BrOp::create(ib, ValueRange{nextFactorIter}, factorHeader);

  // Stage K input limbs for this block's coefficients into shared memory.
  // When `useBehzBConv && numIn > 1`, apply per-limb BEHZ pre-scaling
  // `(x_i * (Q_i^*)^{-1}) mod q_i` in a runtime loop so CRT overflow
  // stays bounded in [0, K - 1] while keeping kernel PTX compact.
  ib.setInsertionPointToStart(postFactorBlock);
  Value cNumIn32 = arith::ConstantIntOp::create(ib, numIn, 32);

  if (useBehzBConv && numIn > 1) {
    Value cBlockDimXIdx = arith::ConstantIndexOp::create(ib, blockDimX);

    Block* stageHeader =
        ib.createBlock(entryBlock->getParent(), {}, {i32Type}, {loc});
    Block* stageBody = ib.createBlock(entryBlock->getParent(), {}, {}, {});
    Block* postStageBlock = ib.createBlock(entryBlock->getParent(), {}, {}, {});

    ib.setInsertionPointToEnd(postFactorBlock);
    LLVM::BrOp::create(ib, ValueRange{c0_32}, stageHeader);

    ib.setInsertionPointToStart(stageHeader);
    Value inIdx32 = stageHeader->getArgument(0);
    Value stageCond =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::slt, inIdx32, cNumIn32);
    LLVM::CondBrOp::create(ib, stageCond, stageBody, postStageBlock);

    ib.setInsertionPointToStart(stageBody);
    Value inIdx = arith::IndexCastOp::create(ib, idxType, inIdx32);
    Value srcTblIdx =
        rowSrcOffIdx ? arith::AddIOp::create(ib, rowSrcOffIdx, inIdx) : inIdx;
    Value inIdx64 = arith::ExtUIOp::create(ib, i64Type, inIdx32);
    Value inOff64 = arith::AddIOp::create(
        ib, arith::MulIOp::create(ib, inIdx64, inRowStride), coeff64);
    Value loaded = emitLoadU32(ib, inBase, inOff64, useCacheHints);
    Value invVal =
        memref::LoadOp::create(ib, tables.srcInvGlobal, ValueRange{srcTblIdx});
    Value srcQ =
        memref::LoadOp::create(ib, tables.srcModsGlobal, ValueRange{srcTblIdx});
    Value srcMu =
        memref::LoadOp::create(ib, tables.srcMuGlobal, ValueRange{srcTblIdx});
    Value scaled = buildMulMod(ib, loaded, invVal, srcQ, srcMu);
    Value shmSlot = arith::MulIOp::create(ib, inIdx, cBlockDimXIdx);
    Value shmIdx = arith::AddIOp::create(ib, shmSlot, txIdx);
    memref::StoreOp::create(ib, scaled, inputsShm, ValueRange{shmIdx});
    Value nextInIdx = arith::AddIOp::create(ib, inIdx32, c1_32);
    LLVM::BrOp::create(ib, ValueRange{nextInIdx}, stageHeader);

    ib.setInsertionPointToStart(postStageBlock);
    postFactorBlock = postStageBlock;
  } else {
    for (size_t inIdx = 0; inIdx < numIn; ++inIdx) {
      Value inIdx64 = arith::ConstantIntOp::create(ib, inIdx, 64);
      Value inOff64 = arith::AddIOp::create(
          ib, arith::MulIOp::create(ib, inIdx64, inRowStride), coeff64);
      Value loaded = emitLoadU32(ib, inBase, inOff64, useCacheHints);
      Value shmSlot = arith::ConstantIndexOp::create(
          ib, static_cast<int64_t>(inIdx) * blockDimX);
      Value shmIdx = arith::AddIOp::create(ib, shmSlot, txIdx);
      memref::StoreOp::create(ib, loaded, inputsShm, ValueRange{shmIdx});
    }
  }
  gpu::BarrierOp::create(ib);

  // Loop over out_idx in 0..M-1 (kept as a runtime loop so instruction
  // count stays bounded and matches Cerium's _kernel_bco).
  Value cNumOut32 = arith::ConstantIntOp::create(ib, numOut, 32);

  Block* outHeader =
      ib.createBlock(entryBlock->getParent(), {}, {i32Type}, {loc});
  Block* outBody = ib.createBlock(entryBlock->getParent(), {}, {}, {});
  Block* exitBlock = ib.createBlock(entryBlock->getParent(), {}, {}, {});

  ib.setInsertionPointToEnd(postFactorBlock);
  LLVM::BrOp::create(ib, ValueRange{c0_32}, outHeader);

  ib.setInsertionPointToStart(outHeader);
  Value outIdx32 = outHeader->getArgument(0);
  Value outCond =
      arith::CmpIOp::create(ib, arith::CmpIPredicate::slt, outIdx32, cNumOut32);
  LLVM::CondBrOp::create(ib, outCond, outBody, exitBlock);

  ib.setInsertionPointToStart(outBody);
  Value outIdx = arith::IndexCastOp::create(ib, idxType, outIdx32);
  Value dstTblIdx =
      rowDstOffIdx ? arith::AddIOp::create(ib, rowDstOffIdx, outIdx) : outIdx;
  Value dstQ =
      memref::LoadOp::create(ib, tables.dstModsGlobal, ValueRange{dstTblIdx});
  Value dstMu =
      memref::LoadOp::create(ib, tables.dstMuGlobal, ValueRange{dstTblIdx});
  Value factorRowBase = arith::MulIOp::create(ib, outIdx32, cNumIn32);

  Value acc;
  for (size_t inIdx = 0; inIdx < numIn; ++inIdx) {
    Value shmSlot = arith::ConstantIndexOp::create(
        ib, static_cast<int64_t>(inIdx) * blockDimX);
    Value shmIdx = arith::AddIOp::create(ib, shmSlot, txIdx);
    Value term = memref::LoadOp::create(ib, inputsShm, ValueRange{shmIdx});

    Value factorIdx = arith::IndexCastOp::create(
        ib, idxType,
        arith::AddIOp::create(ib, factorRowBase,
                              arith::ConstantIntOp::create(ib, inIdx, 32)));
    Value factor =
        memref::LoadOp::create(ib, factorsShm, ValueRange{factorIdx});

    Value term64 = arith::ExtUIOp::create(ib, i64Type, term);
    Value factor64 = arith::ExtUIOp::create(ib, i64Type, factor);
    Value prod = arith::MulIOp::create(ib, term64, factor64);

    if (inIdx == 0) {
      acc = prod;
    } else {
      if ((inIdx % kBConvBarrettCheckpointStride) == 0) {
        Value reduced = buildBarrettReduceU64U32(ib, acc, dstQ, dstMu);
        acc = arith::ExtUIOp::create(ib, i64Type, reduced);
      }
      acc = arith::AddIOp::create(ib, acc, prod);
    }
  }

  Value finalRes = buildBarrettReduceU64U32(ib, acc, dstQ, dstMu);
  Value outIdx64 = arith::ExtUIOp::create(ib, i64Type, outIdx32);
  Value outOff64 = arith::AddIOp::create(
      ib, arith::MulIOp::create(ib, outIdx64, outRowStride), coeff64);
  emitStoreU32(ib, outBase, outOff64, finalRes, useCacheHints);

  Value nextOutIdx = arith::AddIOp::create(ib, outIdx32, c1_32);
  LLVM::BrOp::create(ib, ValueRange{nextOutIdx}, outHeader);

  ib.setInsertionPointToStart(exitBlock);
  gpu::ReturnOp::create(ib);
}

gpu::GPUFuncOp getOrCreateBConvKernel(gpu::GPUModuleOp gpuMod,
                                      ParamsAttr params, int64_t degree,
                                      ArrayRef<int32_t> srcLimbs,
                                      ArrayRef<int32_t> dstLimbs,
                                      const BConvLaunchLayout& layout,
                                      bool useCacheHints, bool useBehzBConv) {
  size_t numIn = srcLimbs.size();
  size_t numOut = dstLimbs.size();

  std::string srcSuffix = formatLimbIndicesSuffix(srcLimbs);
  std::string dstSuffix = formatLimbIndicesSuffix(dstLimbs);
  std::string kernelName =
      llvm::formatv("cerium_gpu_bco_k{0}_m{1}_s{2}_d{3}{4}{5}_deg{6}", numIn,
                    numOut, srcSuffix, dstSuffix,
                    useBehzBConv ? "_behz" : "_nobehz",
                    useCacheHints ? "_ch" : "", degree)
          .str();

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  auto kernelType =
      FunctionType::get(gpuMod.getContext(), {ptrType, ptrType}, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(layout.blockDimX),
                                         1, 1};

  getOrCreateDeviceBConvTables(gpuMod, params, srcLimbs, dstLimbs,
                               useBehzBConv);

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value outBase = entryBlock->getArgument(0);
        Value inBase = entryBlock->getArgument(1);
        BConvTableHandles tables;
        if (!layout.isOneLimb) {
          tables.factorsGlobal =
              getDeviceBConvFactorsGlobal(ib, srcLimbs, dstLimbs);
        }
        tables.dstModsGlobal = getDeviceBConvModsGlobal(ib, srcLimbs, dstLimbs);
        tables.dstMuGlobal = getDeviceBConvMuGlobal(ib, srcLimbs, dstLimbs);
        if (useBehzBConv && numIn > 1) {
          tables.srcInvGlobal = getDeviceBConvSrcInvGlobal(ib, srcLimbs);
          tables.srcModsGlobal = getDeviceBConvSrcModsGlobal(ib, srcLimbs);
          tables.srcMuGlobal = getDeviceBConvSrcMuGlobal(ib, srcLimbs);
        }
        emitBConvBody(ib, loc, entryBlock, kernelFunc, outBase, inBase, degree,
                      layout, numIn, numOut, tables, /*optOutStride=*/Value(),
                      /*optInStride=*/Value(), useCacheHints, useBehzBConv);
      });
}

struct BatchedBConvTablesInfo {
  size_t numGroups = 0;
  size_t numRows = 0;
  size_t numIn = 0;
  size_t numOut = 0;
  std::string factorsSym;
  std::string dstModsSym;
  std::string dstMuSym;
  std::string srcInvSym;
  std::string srcModsSym;
  std::string srcMuSym;
  std::string rowForOpSym;
  size_t factorsLen = 0;
  size_t dstLen = 0;
  size_t srcLen = 0;
};

gpu::GPUFuncOp getOrCreateBatchedBConvKernel(
    gpu::GPUModuleOp gpuMod, int64_t degree, const BatchedBConvTablesInfo& info,
    const BConvLaunchLayout& layout, bool needStrides, bool useCacheHints,
    bool useBehzBConv) {
  std::string kernelName =
      llvm::formatv(
          "cerium_gpu_batched_bco_g{0}_u{1}_k{2}_m{3}_t{4}_d{5}{6}{7}{8}{9}{10}"
          "_deg{11}",
          info.numGroups, info.numRows, info.numIn, info.numOut,
          stripBConvPrefix(info.factorsSym, "__cerium_batch_bco_fac_"),
          stripBConvPrefix(info.dstModsSym, "__cerium_batch_bco_dmod_"),
          info.numRows > 1 ? ("_r" + stripBConvPrefix(info.rowForOpSym,
                                                      "__cerium_batch_bco_row_")
                                         .str())
                           : std::string(),
          (useBehzBConv && info.numIn > 1)
              ? ("_s" +
                 stripBConvPrefix(info.srcModsSym, "__cerium_batch_bco_smod_")
                     .str())
              : std::string(),
          useBehzBConv ? "_behz" : "_nobehz", needStrides ? "_strided" : "",
          useCacheHints ? "_ch" : "", degree)
          .str();

  size_t G = info.numGroups;
  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(2 * G, ptrType);
  if (needStrides) paramTypes.append(2 * G, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(layout.blockDimX),
                                         1, 1};

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock,
          gpu::GPUFuncOp kernelFunc) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(entryBlock->getArguments().begin(),
                                   entryBlock->getArguments().begin() + G);
        SmallVector<Value> inPtrs(entryBlock->getArguments().begin() + G,
                                  entryBlock->getArguments().begin() + 2 * G);
        SmallVector<Value> outStrides, inStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + 2 * G,
                            entryBlock->getArguments().begin() + 3 * G);
          inStrides.assign(entryBlock->getArguments().begin() + 3 * G,
                           entryBlock->getArguments().begin() + 4 * G);
        }

        Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
        Value opIdx32 = arith::IndexCastOp::create(ib, ib.getI32Type(), byIdx);
        Value outBase = emitSelectByIndex(ib, opIdx32, outPtrs);
        Value inBase = emitSelectByIndex(ib, opIdx32, inPtrs);
        Value outStride =
            needStrides ? emitSelectByIndex(ib, opIdx32, outStrides) : Value();
        Value inStride =
            needStrides ? emitSelectByIndex(ib, opIdx32, inStrides) : Value();

        BConvTableHandles tables;
        if (!layout.isOneLimb) {
          tables.factorsGlobal =
              getDeviceI32ArrayGlobal(ib, info.factorsSym, info.factorsLen);
        }
        tables.dstModsGlobal =
            getDeviceI32ArrayGlobal(ib, info.dstModsSym, info.dstLen);
        tables.dstMuGlobal =
            getDeviceI32ArrayGlobal(ib, info.dstMuSym, info.dstLen);
        if (useBehzBConv && info.numIn > 1) {
          tables.srcInvGlobal =
              getDeviceI32ArrayGlobal(ib, info.srcInvSym, info.srcLen);
          tables.srcModsGlobal =
              getDeviceI32ArrayGlobal(ib, info.srcModsSym, info.srcLen);
          tables.srcMuGlobal =
              getDeviceI32ArrayGlobal(ib, info.srcMuSym, info.srcLen);
        }
        if (info.numRows > 1) {
          Value rowMap =
              getDeviceI32ArrayGlobal(ib, info.rowForOpSym, info.numGroups);
          Value row32 = memref::LoadOp::create(ib, rowMap, ValueRange{byIdx});
          tables.rowIdx =
              arith::IndexCastOp::create(ib, ib.getIndexType(), row32);
        }

        emitBConvBody(ib, loc, entryBlock, kernelFunc, outBase, inBase, degree,
                      layout, info.numIn, info.numOut, tables, outStride,
                      inStride, useCacheHints, useBehzBConv);
      });
}

}  // namespace

LogicalResult lowerBConvOp(BConvOp op, PatternRewriter& rewriter,
                           bool useCacheHints, bool useBehzBConv) {
  auto modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing valid cerium_gpu.params");
  }
  if (!isContiguousRowMajorPolyMemRef(op.getSrc(), modParams->degree) ||
      !isContiguousRowMajorPolyMemRef(op.getOut(), modParams->degree)) {
    return op.emitOpError(
        "expected contiguous row-major memref operands matching params degree");
  }

  ArrayRef<int32_t> srcLimbs = op.getSrcLimbIndices();
  ArrayRef<int32_t> dstLimbs = op.getDstLimbIndices();
  if (srcLimbs.empty() || dstLimbs.empty()) {
    return op.emitOpError(
        "src_limb_indices and dst_limb_indices must be non-empty");
  }

  size_t totalLimbs = modParams->params.getNumLimbs();
  auto validateLimbPrimes = [&](ArrayRef<int32_t> limbs) -> LogicalResult {
    for (int32_t idx : limbs) {
      if (idx < 0 || static_cast<size_t>(idx) >= totalLimbs) {
        return op.emitOpError("limb index ")
               << idx << " out of bounds for module params (" << totalLimbs
               << " primes)";
      }
      uint32_t q = modParams->params.getPrimeAt(static_cast<size_t>(idx));
      if (!isValidBarrett28BitPrime(q)) {
        return op.emitOpError("prime ")
               << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
      }
    }
    return success();
  };
  if (failed(validateLimbPrimes(srcLimbs)) ||
      failed(validateLimbPrimes(dstLimbs))) {
    return failure();
  }

  auto layoutOr = computeBConvLaunchLayout(op.getOperation(), modParams->degree,
                                           srcLimbs.size(), dstLimbs.size());
  if (failed(layoutOr)) return failure();
  const BConvLaunchLayout& layout = *layoutOr;

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto inPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(inPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  gpu::GPUFuncOp kernelFunc = getOrCreateBConvKernel(
      gpuMod, modParams->params, modParams->degree, srcLimbs, dstLimbs, layout,
      useCacheHints, useBehzBConv);

  int64_t gridDimX = modParams->degree / layout.blockDimX;

  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cBlockX = arith::ConstantIndexOp::create(b, layout.blockDimX);
  Value dynShmemBytes =
      layout.dynShmemBytes > 0
          ? arith::ConstantIntOp::create(b, layout.dynShmemBytes, 32)
                .getResult()
          : Value();
  gpu::LaunchFuncOp::create(b, op.getLoc(), kernelFunc,
                            gpu::KernelDim3{cGridX, c1, c1},
                            gpu::KernelDim3{cBlockX, c1, c1}, dynShmemBytes,
                            ValueRange{*outPtr, *inPtr});

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedBConvOp(BatchedBConvOp op, PatternRewriter& rewriter,
                                  bool useCacheHints, bool useBehzBConv) {
  if (!op.hasPureBufferSemantics()) {
    return op.emitOpError(
        "requires buffer operands; run --cerium-gpu-bufferize before "
        "--cerium-gpu-to-gpu");
  }
  auto modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing valid cerium_gpu.params");
  }

  size_t G = op.getOuts().size();
  if (G == 0 || op.getSrcs().size() != G ||
      op.getSrcLimbIndicesList().size() != G ||
      op.getDstLimbIndicesList().size() != G) {
    return op.emitOpError("batched_bconv operand/attribute length mismatch");
  }

  bool needStrides = false;
  for (size_t g = 0; g < G; ++g) {
    Value src = op.getSrcs()[g];
    Value out = op.getOuts()[g];
    if (!isContiguousRowMajorPolyMemRef(src, modParams->degree,
                                        /*expectedBitWidth=*/32,
                                        /*allowStridedRows=*/true) ||
        !isContiguousRowMajorPolyMemRef(out, modParams->degree,
                                        /*expectedBitWidth=*/32,
                                        /*allowStridedRows=*/true)) {
      return op.emitOpError(
          "expected contiguous row-major memref operands matching params "
          "degree");
    }
    needStrides |= !hasUnitRowStride(src, modParams->degree);
    needStrides |= !hasUnitRowStride(out, modParams->degree);
  }

  size_t totalLimbs = modParams->params.getNumLimbs();
  auto validateLimbPrimes = [&](ArrayRef<int32_t> limbs) -> LogicalResult {
    for (int32_t idx : limbs) {
      if (idx < 0 || static_cast<size_t>(idx) >= totalLimbs) {
        return op.emitOpError("limb index ")
               << idx << " out of bounds for module params (" << totalLimbs
               << " primes)";
      }
      uint32_t q = modParams->params.getPrimeAt(static_cast<size_t>(idx));
      if (!isValidBarrett28BitPrime(q)) {
        return op.emitOpError("prime ")
               << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
      }
    }
    return success();
  };

  auto firstSrcLimbs =
      llvm::cast<DenseI32ArrayAttr>(op.getSrcLimbIndicesList()[0]).asArrayRef();
  auto firstDstLimbs =
      llvm::cast<DenseI32ArrayAttr>(op.getDstLimbIndicesList()[0]).asArrayRef();
  size_t numIn = firstSrcLimbs.size();
  size_t numOut = firstDstLimbs.size();
  if (numIn == 0 || numOut == 0) {
    return op.emitOpError(
        "src_limb_indices and dst_limb_indices must be non-empty");
  }

  llvm::DenseMap<std::pair<Attribute, Attribute>, uint32_t> rowMap;
  SmallVector<uint32_t> rowForOp;
  SmallVector<uint32_t> packedFactors, packedDstMods, packedDstMu;
  SmallVector<uint32_t> packedSrcInv, packedSrcMods, packedSrcMu;
  rowForOp.reserve(G);

  auto collectPrimes = [&](ArrayRef<int32_t> limbs) {
    std::vector<uint32_t> ps;
    ps.reserve(limbs.size());
    for (int32_t idx : limbs) {
      ps.push_back(modParams->params.getPrimeAt(static_cast<size_t>(idx)));
    }
    return ps;
  };

  for (size_t g = 0; g < G; ++g) {
    auto srcAttr = op.getSrcLimbIndicesList()[g];
    auto dstAttr = op.getDstLimbIndicesList()[g];
    auto srcLimbs = llvm::cast<DenseI32ArrayAttr>(srcAttr).asArrayRef();
    auto dstLimbs = llvm::cast<DenseI32ArrayAttr>(dstAttr).asArrayRef();
    if (srcLimbs.size() != numIn || dstLimbs.size() != numOut) {
      return op.emitOpError(
          "all groups in batched_bconv must share (numIn, numOut)");
    }
    if (failed(validateLimbPrimes(srcLimbs)) ||
        failed(validateLimbPrimes(dstLimbs))) {
      return failure();
    }
    auto key = std::make_pair(srcAttr, dstAttr);
    auto it = rowMap.find(key);
    if (it != rowMap.end()) {
      rowForOp.push_back(it->second);
      continue;
    }
    uint32_t rowIdx = static_cast<uint32_t>(rowMap.size());
    rowMap.try_emplace(key, rowIdx);
    rowForOp.push_back(rowIdx);

    std::vector<uint32_t> srcPrimes = collectPrimes(srcLimbs);
    std::vector<uint32_t> dstPrimes = collectPrimes(dstLimbs);
    std::vector<uint32_t> factors =
        useBehzBConv ? computeBehzBConvFactors(srcPrimes, dstPrimes)
                     : computeBConvFactors(srcPrimes, dstPrimes);
    packedFactors.append(factors.begin(), factors.end());
    packedDstMods.append(dstPrimes.begin(), dstPrimes.end());
    for (uint32_t q : dstPrimes) packedDstMu.push_back(computeBarrettMu(q));

    if (useBehzBConv && numIn > 1) {
      std::vector<uint32_t> srcInv = computeBehzBConvInvFactors(srcPrimes);
      packedSrcInv.append(srcInv.begin(), srcInv.end());
      packedSrcMods.append(srcPrimes.begin(), srcPrimes.end());
      for (uint32_t q : srcPrimes) packedSrcMu.push_back(computeBarrettMu(q));
    }
  }

  auto layoutOr = computeBConvLaunchLayout(op.getOperation(), modParams->degree,
                                           numIn, numOut);
  if (failed(layoutOr)) return failure();
  const BConvLaunchLayout& layout = *layoutOr;

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> kernelArgs;
  kernelArgs.reserve(needStrides ? 4 * G : 2 * G);
  for (size_t g = 0; g < G; ++g) {
    auto p = extractMemRefBarePtr(b, op.getOuts()[g]);
    if (failed(p)) return failure();
    kernelArgs.push_back(*p);
  }
  for (size_t g = 0; g < G; ++g) {
    auto p = extractMemRefBarePtr(b, op.getSrcs()[g]);
    if (failed(p)) return failure();
    kernelArgs.push_back(*p);
  }
  if (needStrides) {
    for (size_t g = 0; g < G; ++g) {
      kernelArgs.push_back(extractMemRefRowStride(b, op.getOuts()[g]));
    }
    for (size_t g = 0; g < G; ++g) {
      kernelArgs.push_back(extractMemRefRowStride(b, op.getSrcs()[g]));
    }
  }

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  BatchedBConvTablesInfo info;
  info.numGroups = G;
  info.numRows = rowMap.size();
  info.numIn = numIn;
  info.numOut = numOut;
  info.factorsLen = packedFactors.size();
  info.dstLen = packedDstMods.size();
  info.srcLen = packedSrcInv.size();
  info.factorsSym = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_bco_fac_", packedFactors);
  info.dstModsSym = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_bco_dmod_", packedDstMods);
  info.dstMuSym = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_bco_dmu_", packedDstMu);
  if (useBehzBConv && numIn > 1) {
    info.srcInvSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_bco_sinv_", packedSrcInv);
    info.srcModsSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_bco_smod_", packedSrcMods);
    info.srcMuSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_bco_smu_", packedSrcMu);
  }
  if (info.numRows > 1) {
    info.rowForOpSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_bco_row_", rowForOp);
  }

  gpu::GPUFuncOp kernelFunc =
      getOrCreateBatchedBConvKernel(gpuMod, modParams->degree, info, layout,
                                    needStrides, useCacheHints, useBehzBConv);

  int64_t gridDimX = modParams->degree / layout.blockDimX;

  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cGridY = arith::ConstantIndexOp::create(b, G);
  Value cBlockX = arith::ConstantIndexOp::create(b, layout.blockDimX);
  Value dynShmemBytes =
      layout.dynShmemBytes > 0
          ? arith::ConstantIntOp::create(b, layout.dynShmemBytes, 32)
                .getResult()
          : Value();
  gpu::LaunchFuncOp::create(
      b, op.getLoc(), kernelFunc, gpu::KernelDim3{cGridX, cGridY, c1},
      gpu::KernelDim3{cBlockX, c1, c1}, dynShmemBytes, kernelArgs);

  rewriter.eraseOp(op);
  return success();
}

}  // namespace mlir::heir::cerium_gpu
