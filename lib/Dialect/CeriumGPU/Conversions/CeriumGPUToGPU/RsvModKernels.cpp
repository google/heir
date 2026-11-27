#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/RsvModKernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"              // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"            // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"                // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"      // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

constexpr int64_t kRsvModMaxBlockDimX = 256;

StringRef stripRsvModPrefix(StringRef full, StringRef prefix) {
  return full.starts_with(prefix) ? full.drop_front(prefix.size()) : full;
}

bool isContiguousIndexRange(ArrayRef<int32_t> indices) {
  if (indices.empty()) return false;
  int32_t base = indices[0];
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] != base + static_cast<int32_t>(i)) return false;
  }
  return true;
}

std::vector<uint32_t> collectModulePrimes(ParamsAttr params) {
  std::vector<uint32_t> allPrimes;
  allPrimes.reserve(params.getNumLimbs());
  for (size_t i = 0; i < params.getNumLimbs(); ++i) {
    allPrimes.push_back(params.getPrimeAt(i));
  }
  return allPrimes;
}

Value computeGlobalCoeffIdx64(ImplicitLocOpBuilder& ib, int64_t blockDimX) {
  Type i32Type = ib.getI32Type();
  Type i64Type = ib.getI64Type();
  Value tx = arith::IndexCastOp::create(
      ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
  Value bx = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
  Value coeff = arith::AddIOp::create(
      ib,
      arith::MulIOp::create(ib, bx,
                            arith::ConstantIntOp::create(ib, blockDimX, 32)),
      tx);
  return arith::ExtUIOp::create(ib, i64Type, coeff);
}

void emitRsvBody(ImplicitLocOpBuilder& ib, Value outBase, Value inBase,
                 int64_t degree, int64_t blockDimX, Value optSrcStride,
                 Value f0Val, Value f1Val, Value baseProdVal, Value ratioVal,
                 Value barrettKVal, const RsvParams* constRsv,
                 bool useCacheHints) {
  Type i64Type = ib.getI64Type();
  Value coeff64 = computeGlobalCoeffIdx64(ib, blockDimX);
  Value srcStride = optSrcStride ? optSrcStride
                                 : arith::ConstantIntOp::create(ib, degree, 64);

  Value s0 = emitLoadU32(ib, inBase, coeff64, useCacheHints);
  Value s1Idx = arith::AddIOp::create(ib, coeff64, srcStride);
  Value s1 = emitLoadU32(ib, inBase, s1Idx, useCacheHints);

  Value inputs[2] = {s0, s1};
  Value factors[2] = {f0Val, f1Val};
  Value acc;
  for (int i = 0; i < 2; ++i) {
    Value s64 = arith::ExtUIOp::create(ib, i64Type, inputs[i]);
    Value fVal =
        constRsv ? arith::ConstantIntOp::create(ib, constRsv->factors[i], 64)
                 : factors[i];
    auto wide = arith::MulUIExtendedOp::create(ib, s64, fVal);
    Value r =
        constRsv
            ? buildBarrettReduceU128U64(
                  ib, wide.getLow(), wide.getHigh(), constRsv->rnsBaseProd,
                  constRsv->barrettRatio, constRsv->barrettK)
            : buildBarrettReduceU128U64(ib, wide.getLow(), wide.getHigh(),
                                        baseProdVal, ratioVal, barrettKVal);
    if (i == 0) {
      acc = r;
    } else {
      Value sum = arith::AddIOp::create(ib, acc, r);
      Value isGe = arith::CmpIOp::create(ib, arith::CmpIPredicate::uge, sum,
                                         baseProdVal);
      Value wrapped = arith::SubIOp::create(ib, sum, baseProdVal);
      acc = arith::SelectOp::create(ib, isGe, wrapped, sum);
    }
  }
  emitStoreU64(ib, outBase, coeff64, acc, useCacheHints);
}

void emitModReduceBody(ImplicitLocOpBuilder& ib, Value outBase, Value inBase,
                       int64_t degree, int64_t blockDimX, size_t totalLimbs,
                       Value localLimb32, Value primeIdx, Value optOutStride,
                       bool useCacheHints) {
  Type i64Type = ib.getI64Type();
  Value coeff64 = computeGlobalCoeffIdx64(ib, blockDimX);
  Value primesMemref = getDevicePrimesGlobal(ib, totalLimbs);
  Value muMemref = getDeviceBarrettMuGlobal(ib, totalLimbs);
  Value q = memref::LoadOp::create(ib, primesMemref, ValueRange{primeIdx});
  Value mu = memref::LoadOp::create(ib, muMemref, ValueRange{primeIdx});

  Value wideVal = emitLoadU64EvictLast(ib, inBase, coeff64, useCacheHints);
  Value res32 = buildBarrettReduceU64U32(ib, wideVal, q, mu);

  Value localLimb64 = arith::ExtUIOp::create(ib, i64Type, localLimb32);
  Value rowStride = optOutStride ? optOutStride
                                 : arith::ConstantIntOp::create(ib, degree, 64);
  Value outIdx = arith::AddIOp::create(
      ib, arith::MulIOp::create(ib, localLimb64, rowStride), coeff64);
  emitStoreU32(ib, outBase, outIdx, res32, useCacheHints);
}

gpu::GPUFuncOp getOrCreateRsvKernel(gpu::GPUModuleOp gpuMod, ParamsAttr params,
                                    int64_t degree, ArrayRef<int32_t> srcLimbs,
                                    bool useCacheHints) {
  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, degree);
  std::string suffix = formatLimbIndicesSuffix(srcLimbs);
  std::string kernelName =
      llvm::formatv("cerium_gpu_rsv_s{0}{1}_deg{2}", suffix,
                    useCacheHints ? "_ch" : "", degree)
          .str();

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  auto kernelType =
      FunctionType::get(gpuMod.getContext(), {ptrType, ptrType}, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  RsvParams rsv = computeRsvParams(collectModulePrimes(params), srcLimbs);

  return getOrCreateKernel(gpuMod, kernelName, kernelType, knownBlockSize,
                           [&](OpBuilder& kb, Location loc, Block* entryBlock) {
                             ImplicitLocOpBuilder ib(loc, kb);
                             Value outBase = entryBlock->getArgument(0);
                             Value inBase = entryBlock->getArgument(1);
                             Value baseProdVal = arith::ConstantIntOp::create(
                                 ib, rsv.rnsBaseProd, 64);
                             emitRsvBody(ib, outBase, inBase, degree, blockDimX,
                                         Value(), Value(), Value(), baseProdVal,
                                         Value(), Value(), &rsv, useCacheHints);
                             gpu::ReturnOp::create(ib);
                           });
}

gpu::GPUFuncOp getOrCreateBatchedRsvKernel(
    gpu::GPUModuleOp gpuMod, int64_t degree, size_t numGroups, size_t numRows,
    ArrayRef<int32_t> firstSrcLimbs, const RsvParams& singleRsv,
    StringRef tableSym, size_t tableLen, StringRef rowSym, bool needStrides,
    bool useCacheHints) {
  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, degree);
  std::string kernelName =
      llvm::formatv(
          "cerium_gpu_batched_rsv_g{0}_u{1}_t{2}{3}{4}{5}_deg{6}", numGroups,
          numRows,
          numRows == 1
              ? ("s" + formatLimbIndicesSuffix(firstSrcLimbs))
              : stripRsvModPrefix(tableSym, "__cerium_batch_rsv_tbl_").str(),
          numRows > 1
              ? ("_r" +
                 stripRsvModPrefix(rowSym, "__cerium_batch_rsv_row_").str())
              : std::string(),
          needStrides ? "_strided" : "", useCacheHints ? "_ch" : "", degree)
          .str();

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(2 * numGroups, ptrType);
  if (needStrides) paramTypes.append(numGroups, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(
            entryBlock->getArguments().begin(),
            entryBlock->getArguments().begin() + numGroups);
        SmallVector<Value> inPtrs(
            entryBlock->getArguments().begin() + numGroups,
            entryBlock->getArguments().begin() + 2 * numGroups);
        SmallVector<Value> srcStrides;
        if (needStrides) {
          srcStrides.assign(entryBlock->getArguments().begin() + 2 * numGroups,
                            entryBlock->getArguments().begin() + 3 * numGroups);
        }

        Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
        Value opIdx32 = arith::IndexCastOp::create(ib, ib.getI32Type(), byIdx);
        Value outBase = emitSelectByIndex(ib, opIdx32, outPtrs);
        Value inBase = emitSelectByIndex(ib, opIdx32, inPtrs);
        Value srcStride =
            needStrides ? emitSelectByIndex(ib, opIdx32, srcStrides) : Value();

        if (numRows == 1) {
          Value baseProdVal =
              arith::ConstantIntOp::create(ib, singleRsv.rnsBaseProd, 64);
          emitRsvBody(ib, outBase, inBase, degree, blockDimX, srcStride,
                      Value(), Value(), baseProdVal, Value(), Value(),
                      &singleRsv, useCacheHints);
        } else {
          Value rowMap = getDeviceI32ArrayGlobal(ib, rowSym, numGroups);
          Value row32 = memref::LoadOp::create(ib, rowMap, ValueRange{byIdx});
          Value rowIdx =
              arith::IndexCastOp::create(ib, ib.getIndexType(), row32);
          Value tblBase = arith::MulIOp::create(
              ib, rowIdx, arith::ConstantIndexOp::create(ib, 5));
          Value tbl = getDeviceI64ArrayGlobal(ib, tableSym, tableLen);
          auto loadField = [&](int64_t off) {
            Value idx = arith::AddIOp::create(
                ib, tblBase, arith::ConstantIndexOp::create(ib, off));
            return memref::LoadOp::create(ib, tbl, ValueRange{idx});
          };
          Value f0Val = loadField(0);
          Value f1Val = loadField(1);
          Value baseProdVal = loadField(2);
          Value ratioVal = loadField(3);
          Value barrettKVal = loadField(4);
          emitRsvBody(ib, outBase, inBase, degree, blockDimX, srcStride, f0Val,
                      f1Val, baseProdVal, ratioVal, barrettKVal,
                      /*constRsv=*/nullptr, useCacheHints);
        }
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateModReduceKernel(gpu::GPUModuleOp gpuMod,
                                          ParamsAttr params, int64_t degree,
                                          ArrayRef<int32_t> dstLimbs,
                                          bool contiguous, bool useCacheHints) {
  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, degree);
  size_t totalLimbs = params.getNumLimbs();

  getOrCreateDevicePrimesGlobal(gpuMod, params);
  getOrCreateDeviceBarrettMuGlobal(gpuMod, params);
  if (!contiguous) {
    getOrCreateDeviceModDstMapGlobal(gpuMod, dstLimbs);
  }

  std::string kernelName =
      contiguous ? llvm::formatv("cerium_gpu_mod{0}_deg{1}",
                                 useCacheHints ? "_ch" : "", degree)
                       .str()
                 : llvm::formatv("cerium_gpu_mod_d{0}{1}_deg{2}",
                                 formatLimbIndicesSuffix(dstLimbs),
                                 useCacheHints ? "_ch" : "", degree)
                       .str();

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i32Type = IntegerType::get(gpuMod.getContext(), 32);
  SmallVector<Type> paramTypes =
      contiguous ? SmallVector<Type>{ptrType, ptrType, i32Type}
                 : SmallVector<Type>{ptrType, ptrType};
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value outBase = entryBlock->getArgument(0);
        Value inBase = entryBlock->getArgument(1);

        Type idxType = ib.getIndexType();
        Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
        Value by32 = arith::IndexCastOp::create(ib, i32Type, byIdx);

        Value primeIdx;
        if (contiguous) {
          Value primeOffset = entryBlock->getArgument(2);
          Value absLimb32 = arith::AddIOp::create(ib, by32, primeOffset);
          primeIdx = arith::IndexCastOp::create(ib, idxType, absLimb32);
        } else {
          Value dstMap = getDeviceModDstMapGlobal(ib, dstLimbs);
          Value mapped32 =
              memref::LoadOp::create(ib, dstMap, ValueRange{byIdx});
          primeIdx = arith::IndexCastOp::create(ib, idxType, mapped32);
        }
        emitModReduceBody(ib, outBase, inBase, degree, blockDimX, totalLimbs,
                          by32, primeIdx, /*optOutStride=*/Value(),
                          useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

gpu::GPUFuncOp getOrCreateBatchedModReduceKernel(
    gpu::GPUModuleOp gpuMod, ParamsAttr params, int64_t degree,
    size_t numGroups, StringRef metaSym, size_t metaLen, bool needStrides,
    bool useCacheHints) {
  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, degree);
  size_t totalLimbs = params.getNumLimbs();

  getOrCreateDevicePrimesGlobal(gpuMod, params);
  getOrCreateDeviceBarrettMuGlobal(gpuMod, params);

  std::string kernelName =
      llvm::formatv("cerium_gpu_batched_mod_g{0}_m{1}{2}{3}_deg{4}", numGroups,
                    stripRsvModPrefix(metaSym, "__cerium_batch_meta_"),
                    needStrides ? "_strided" : "", useCacheHints ? "_ch" : "",
                    degree)
          .str();

  auto ptrType = LLVM::LLVMPointerType::get(gpuMod.getContext());
  Type i64Type = IntegerType::get(gpuMod.getContext(), 64);
  SmallVector<Type> paramTypes(2 * numGroups, ptrType);
  if (needStrides) paramTypes.append(numGroups, i64Type);
  auto kernelType = FunctionType::get(gpuMod.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        SmallVector<Value> outPtrs(
            entryBlock->getArguments().begin(),
            entryBlock->getArguments().begin() + numGroups);
        SmallVector<Value> inPtrs(
            entryBlock->getArguments().begin() + numGroups,
            entryBlock->getArguments().begin() + 2 * numGroups);
        SmallVector<Value> outStrides;
        if (needStrides) {
          outStrides.assign(entryBlock->getArguments().begin() + 2 * numGroups,
                            entryBlock->getArguments().begin() + 3 * numGroups);
        }

        Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
        Value metaMemref = getDeviceI32ArrayGlobal(ib, metaSym, metaLen);
        Value packed =
            memref::LoadOp::create(ib, metaMemref, ValueRange{byIdx});
        UnpackedBatchMeta meta = unpackBatchMetaEntry(ib, packed);

        Value outBase = emitSelectByIndex(ib, meta.opIdx32, outPtrs);
        Value inBase = emitSelectByIndex(ib, meta.opIdx32, inPtrs);
        Value outStride = needStrides
                              ? emitSelectByIndex(ib, meta.opIdx32, outStrides)
                              : Value();
        emitModReduceBody(ib, outBase, inBase, degree, blockDimX, totalLimbs,
                          meta.localLimb32, meta.primeIdx, outStride,
                          useCacheHints);
        gpu::ReturnOp::create(ib);
      });
}

}  // namespace

LogicalResult lowerRsvOp(RsvOp op, PatternRewriter& rewriter,
                         bool useCacheHints) {
  auto modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing valid cerium_gpu.params");
  }
  auto srcTy = llvm::dyn_cast<MemRefType>(op.getSrc().getType());
  auto outTy = llvm::dyn_cast<MemRefType>(op.getOut().getType());
  if (!srcTy || !outTy ||
      !isContiguousRowMajorPolyMemRef(op.getSrc(), modParams->degree, 32) ||
      !isContiguousRowMajorPolyMemRef(op.getOut(), modParams->degree, 64) ||
      srcTy.getDimSize(0) != 2 || outTy.getDimSize(0) != 1) {
    return op.emitOpError(
        "expected contiguous 2xN i32 src and 1xN i64 out memrefs matching "
        "params degree");
  }

  ArrayRef<int32_t> srcLimbs = op.getSrcLimbIndices();
  if (srcLimbs.size() != 2) {
    return op.emitOpError("src_limb_indices must have length 2");
  }
  size_t totalLimbs = modParams->params.getNumLimbs();
  for (int32_t idx : srcLimbs) {
    if (idx < 0 || static_cast<size_t>(idx) >= totalLimbs) {
      return op.emitOpError("src_limb_indices entry ")
             << idx << " out of bounds for module params (" << totalLimbs
             << " primes)";
    }
  }

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto inPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(inPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  gpu::GPUFuncOp kernelFunc = getOrCreateRsvKernel(
      gpuMod, modParams->params, modParams->degree, srcLimbs, useCacheHints);

  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, modParams->degree);
  int64_t gridDimX = modParams->degree / blockDimX;
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cBlockX = arith::ConstantIndexOp::create(b, blockDimX);
  gpu::LaunchFuncOp::create(
      b, op.getLoc(), kernelFunc, gpu::KernelDim3{cGridX, c1, c1},
      gpu::KernelDim3{cBlockX, c1, c1}, Value(), ValueRange{*outPtr, *inPtr});

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerModReduceOp(ModReduceOp op, PatternRewriter& rewriter,
                               bool useCacheHints) {
  auto modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing valid cerium_gpu.params");
  }
  auto srcTy = llvm::dyn_cast<MemRefType>(op.getSrc().getType());
  auto outTy = llvm::dyn_cast<MemRefType>(op.getOut().getType());
  if (!srcTy || !outTy ||
      !isContiguousRowMajorPolyMemRef(op.getSrc(), modParams->degree, 64) ||
      !isContiguousRowMajorPolyMemRef(op.getOut(), modParams->degree, 32) ||
      srcTy.getDimSize(0) != 1 || ShapedType::isDynamic(outTy.getDimSize(0))) {
    return op.emitOpError(
        "expected contiguous 1xN i64 src and MxN i32 out memrefs matching "
        "params degree");
  }

  for (size_t i = 0; i < modParams->params.getNumLimbs(); ++i) {
    uint32_t q = modParams->params.getPrimeAt(i);
    if (!isValidBarrett28BitPrime(q)) {
      return op.emitOpError("prime ")
             << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
    }
  }

  ArrayRef<int32_t> dstLimbs = op.getDstLimbIndices();
  int64_t outLimbs = outTy.getDimSize(0);
  if (static_cast<int64_t>(dstLimbs.size()) != outLimbs || dstLimbs.empty()) {
    return op.emitOpError(
        "dst_limb_indices must be non-empty and match out limb count");
  }

  bool contiguous = isContiguousIndexRange(dstLimbs);
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto inPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(inPtr)) return failure();

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  gpu::GPUFuncOp kernelFunc =
      getOrCreateModReduceKernel(gpuMod, modParams->params, modParams->degree,
                                 dstLimbs, contiguous, useCacheHints);

  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, modParams->degree);
  int64_t gridDimX = modParams->degree / blockDimX;
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cGridY = arith::ConstantIndexOp::create(b, outLimbs);
  Value cBlockX = arith::ConstantIndexOp::create(b, blockDimX);

  SmallVector<Value> args = {*outPtr, *inPtr};
  if (contiguous) {
    args.push_back(arith::ConstantIntOp::create(b, dstLimbs[0], 32));
  }
  gpu::LaunchFuncOp::create(b, op.getLoc(), kernelFunc,
                            gpu::KernelDim3{cGridX, cGridY, c1},
                            gpu::KernelDim3{cBlockX, c1, c1}, Value(), args);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedRsvOp(BatchedRsvOp op, PatternRewriter& rewriter,
                                bool useCacheHints) {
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
      op.getSrcLimbIndicesList().size() != G) {
    return op.emitOpError("batched_rsv operand/attribute length mismatch");
  }

  bool needStrides = false;
  for (size_t g = 0; g < G; ++g) {
    Value src = op.getSrcs()[g];
    Value out = op.getOuts()[g];
    auto srcTy = llvm::dyn_cast<MemRefType>(src.getType());
    auto outTy = llvm::dyn_cast<MemRefType>(out.getType());
    if (!srcTy || !outTy ||
        !isContiguousRowMajorPolyMemRef(src, modParams->degree, 32,
                                        /*allowStridedRows=*/true) ||
        !isContiguousRowMajorPolyMemRef(out, modParams->degree, 64,
                                        /*allowStridedRows=*/true) ||
        srcTy.getDimSize(0) != 2 || outTy.getDimSize(0) != 1) {
      return op.emitOpError(
          "expected contiguous 2xN i32 src and 1xN i64 out memrefs matching "
          "params degree");
    }
    needStrides |= !hasUnitRowStride(src, modParams->degree);
  }

  size_t totalLimbs = modParams->params.getNumLimbs();
  std::vector<uint32_t> allPrimes = collectModulePrimes(modParams->params);
  llvm::DenseMap<Attribute, uint32_t> rowMap;
  SmallVector<uint32_t> rowForOp;
  SmallVector<uint64_t> packedRows;
  rowForOp.reserve(G);
  RsvParams singleRsv;

  for (size_t g = 0; g < G; ++g) {
    Attribute limbsAttr = op.getSrcLimbIndicesList()[g];
    auto limbs = llvm::cast<DenseI32ArrayAttr>(limbsAttr).asArrayRef();
    if (limbs.size() != 2) {
      return op.emitOpError("src_limb_indices must have length 2");
    }
    for (int32_t idx : limbs) {
      if (idx < 0 || static_cast<size_t>(idx) >= totalLimbs) {
        return op.emitOpError("limb index out of bounds");
      }
    }
    auto it = rowMap.find(limbsAttr);
    if (it != rowMap.end()) {
      rowForOp.push_back(it->second);
      continue;
    }
    uint32_t rowIdx = static_cast<uint32_t>(rowMap.size());
    rowMap.try_emplace(limbsAttr, rowIdx);
    rowForOp.push_back(rowIdx);

    RsvParams rsv = computeRsvParams(allPrimes, limbs);
    if (rowIdx == 0) singleRsv = rsv;
    packedRows.push_back(rsv.factors[0]);
    packedRows.push_back(rsv.factors[1]);
    packedRows.push_back(rsv.rnsBaseProd);
    packedRows.push_back(rsv.barrettRatio);
    packedRows.push_back(static_cast<uint64_t>(rsv.barrettK));
  }

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> kernelArgs;
  kernelArgs.reserve(needStrides ? 3 * G : 2 * G);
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
      kernelArgs.push_back(extractMemRefRowStride(b, op.getSrcs()[g]));
    }
  }

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  std::string tableSym, rowSym;
  if (rowMap.size() > 1) {
    tableSym = getOrCreateUniqueDeviceI64ArrayGlobal(
        gpuMod, "__cerium_batch_rsv_tbl_", packedRows);
    rowSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_rsv_row_", rowForOp);
  }

  ArrayRef<int32_t> firstSrcLimbs =
      llvm::cast<DenseI32ArrayAttr>(op.getSrcLimbIndicesList()[0]).asArrayRef();
  gpu::GPUFuncOp kernelFunc = getOrCreateBatchedRsvKernel(
      gpuMod, modParams->degree, G, rowMap.size(), firstSrcLimbs, singleRsv,
      tableSym, packedRows.size(), rowSym, needStrides, useCacheHints);

  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, modParams->degree);
  int64_t gridDimX = modParams->degree / blockDimX;
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cGridY = arith::ConstantIndexOp::create(b, G);
  Value cBlockX = arith::ConstantIndexOp::create(b, blockDimX);
  gpu::LaunchFuncOp::create(
      b, op.getLoc(), kernelFunc, gpu::KernelDim3{cGridX, cGridY, c1},
      gpu::KernelDim3{cBlockX, c1, c1}, Value(), kernelArgs);

  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerBatchedModReduceOp(BatchedModReduceOp op,
                                      PatternRewriter& rewriter,
                                      bool useCacheHints) {
  if (!op.hasPureBufferSemantics()) {
    return op.emitOpError(
        "requires buffer operands; run --cerium-gpu-bufferize before "
        "--cerium-gpu-to-gpu");
  }
  auto modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing valid cerium_gpu.params");
  }

  size_t totalLimbs = modParams->params.getNumLimbs();
  if (totalLimbs == 0 || totalLimbs >= 1024) {
    return op.emitOpError("total module primes must be in [1, 1023]");
  }
  for (size_t i = 0; i < totalLimbs; ++i) {
    uint32_t q = modParams->params.getPrimeAt(i);
    if (!isValidBarrett28BitPrime(q)) {
      return op.emitOpError("prime ")
             << q << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett";
    }
  }

  size_t G = op.getOuts().size();
  if (G == 0 || G >= 1024 || op.getSrcs().size() != G ||
      op.getDstLimbIndicesList().size() != G) {
    return op.emitOpError(
        "batched_mod_reduce operand/attribute length mismatch");
  }

  bool needStrides = false;
  int64_t totalOutLimbs = 0;
  SmallVector<uint32_t> packedMeta;

  for (size_t g = 0; g < G; ++g) {
    Value src = op.getSrcs()[g];
    Value out = op.getOuts()[g];
    auto srcTy = llvm::dyn_cast<MemRefType>(src.getType());
    auto outTy = llvm::dyn_cast<MemRefType>(out.getType());
    if (!srcTy || !outTy ||
        !isContiguousRowMajorPolyMemRef(src, modParams->degree, 64,
                                        /*allowStridedRows=*/true) ||
        !isContiguousRowMajorPolyMemRef(out, modParams->degree, 32,
                                        /*allowStridedRows=*/true) ||
        srcTy.getDimSize(0) != 1 ||
        ShapedType::isDynamic(outTy.getDimSize(0))) {
      return op.emitOpError(
          "expected contiguous 1xN i64 src and MxN i32 out memrefs matching "
          "params degree");
    }
    needStrides |= !hasUnitRowStride(out, modParams->degree);
    int64_t outLimbs = outTy.getDimSize(0);
    ArrayRef<int32_t> dstLimbs =
        llvm::cast<DenseI32ArrayAttr>(op.getDstLimbIndicesList()[g])
            .asArrayRef();
    if (static_cast<int64_t>(dstLimbs.size()) != outLimbs || dstLimbs.empty() ||
        outLimbs >= 1024 || totalOutLimbs + outLimbs > 1024) {
      return op.emitOpError(
          "batched dst_limb_indices mismatch or exceeds 1024 total limbs");
    }
    for (int64_t l = 0; l < outLimbs; ++l) {
      int32_t pIdx = dstLimbs[l];
      if (pIdx < 0 || static_cast<size_t>(pIdx) >= totalLimbs) {
        return op.emitOpError("dst_limb_indices entry out of bounds");
      }
      packedMeta.push_back(packBatchMetaEntry(static_cast<uint32_t>(g),
                                              static_cast<uint32_t>(l),
                                              static_cast<uint32_t>(pIdx)));
    }
    totalOutLimbs += outLimbs;
  }

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> kernelArgs;
  kernelArgs.reserve(needStrides ? 3 * G : 2 * G);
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
  }

  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  std::string metaSym = getOrCreateUniqueDeviceI32ArrayGlobal(
      gpuMod, "__cerium_batch_meta_", packedMeta);

  gpu::GPUFuncOp kernelFunc = getOrCreateBatchedModReduceKernel(
      gpuMod, modParams->params, modParams->degree, G, metaSym,
      packedMeta.size(), needStrides, useCacheHints);

  int64_t blockDimX = std::min<int64_t>(kRsvModMaxBlockDimX, modParams->degree);
  int64_t gridDimX = modParams->degree / blockDimX;
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value cGridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value cGridY = arith::ConstantIndexOp::create(b, totalOutLimbs);
  Value cBlockX = arith::ConstantIndexOp::create(b, blockDimX);
  gpu::LaunchFuncOp::create(
      b, op.getLoc(), kernelFunc, gpu::KernelDim3{cGridX, cGridY, c1},
      gpu::KernelDim3{cBlockX, c1, c1}, Value(), kernelArgs);

  rewriter.eraseOp(op);
  return success();
}

}  // namespace mlir::heir::cerium_gpu
