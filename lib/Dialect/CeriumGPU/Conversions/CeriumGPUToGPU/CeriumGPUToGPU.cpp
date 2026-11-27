#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/CeriumGPUToGPU.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/AutomorphismKernels.h"
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/BConvKernels.h"
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/NTTKernels.h"
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/RsvModKernels.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallString.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/StringMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"               // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"             // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"      // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"                // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"     // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"              // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"               // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CastInterfaces.h"   // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/ViewLikeInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_CERIUMGPUTOGPU
#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/CeriumGPUToGPU.h.inc"

namespace {

constexpr int64_t kMaxBlockDimX = 256;

struct ValidatedLaunchInfo {
  ModuleParams modParams;
  int64_t outCount = 0;
  int64_t degree = 0;
  size_t totalLimbs = 0;
  int64_t primeOffset = 0;
  bool isContiguous = true;
  SmallVector<int32_t> limbIndices;
  int64_t blockDimX = 0;
  int64_t gridDimX = 0;
  int64_t gridDimY = 0;
};

bool isLoadEvkMemRef(Value v) {
  while (auto castOp = v.getDefiningOp<memref::CastOp>()) {
    v = castOp.getSource();
  }
  return llvm::isa_and_nonnull<LoadEvkOp>(v.getDefiningOp());
}

LoadPlainOp getRemapableLoadPlainOp(Value v) {
  while (auto castOp = v.getDefiningOp<memref::CastOp>()) {
    v = castOp.getSource();
  }
  if (auto lpOp = v.getDefiningOp<LoadPlainOp>()) {
    if (auto pool = lpOp.getPool(); pool && *pool == "remapable") {
      return lpOp;
    }
  }
  return nullptr;
}

Value resolveDeviceRemapablePtr(ImplicitLocOpBuilder& ib, Value slotPtr,
                                Value byteOffset) {
  auto ptrType = LLVM::LLVMPointerType::get(ib.getContext());
  Value zero64 = arith::ConstantIntOp::create(ib, 0, 64);
  Value basePtr = emitLduPtr(ib, slotPtr, zero64);
  return LLVM::GEPOp::create(ib, ptrType, ib.getI8Type(), basePtr,
                             ValueRange{byteOffset},
                             LLVM::GEPNoWrapFlags::inbounds);
}

FailureOr<Value> extractInputHostArg(ImplicitLocOpBuilder& b, ModuleOp module,
                                     Value val) {
  if (getRemapableLoadPlainOp(val)) {
    return loadHostRemapablePoolSlotPtr(b, module);
  }
  return extractMemRefBarePtr(b, val);
}

Value resolveMaybeRemapablePtr(ImplicitLocOpBuilder& ib, Value rawBase,
                               Value byteOffset, Value isRemap32) {
  auto ptrType = LLVM::LLVMPointerType::get(ib.getContext());
  Block* curBlock = ib.getInsertionBlock();
  Value zero32 = arith::ConstantIntOp::create(ib, 0, 32);
  Value cond =
      arith::CmpIOp::create(ib, arith::CmpIPredicate::ne, isRemap32, zero32);
  Region* region = curBlock->getParent();
  Block* thenBlock = ib.createBlock(region, {}, {}, {});
  Block* elseBlock = ib.createBlock(region, {}, {}, {});
  Block* mergeBlock = ib.createBlock(region, {}, {ptrType}, {ib.getLoc()});

  ib.setInsertionPointToEnd(curBlock);
  LLVM::CondBrOp::create(ib, cond, thenBlock, elseBlock);

  ib.setInsertionPointToStart(thenBlock);
  Value resolved = resolveDeviceRemapablePtr(ib, rawBase, byteOffset);
  LLVM::BrOp::create(ib, ValueRange{resolved}, mergeBlock);

  ib.setInsertionPointToStart(elseBlock);
  LLVM::BrOp::create(ib, ValueRange{rawBase}, mergeBlock);

  ib.setInsertionPointToStart(mergeBlock);
  return mergeBlock->getArgument(0);
}

LogicalResult validatePolyMemRef(Operation* op, Value val, int64_t degree,
                                 StringRef role,
                                 bool allowStridedRows = false) {
  auto memrefTy = llvm::dyn_cast<MemRefType>(val.getType());
  if (!memrefTy || memrefTy.getRank() != 2 ||
      memrefTy.getDimSize(1) != degree) {
    return op->emitOpError(role)
           << " degree ("
           << (memrefTy && memrefTy.getRank() == 2 ? memrefTy.getDimSize(1)
                                                   : -1)
           << ") does not match module params degree (" << degree << ")";
  }
  if (memrefTy.getElementTypeBitWidth() != 32) {
    return op->emitOpError("expected 32-bit RNS limb elements in ")
           << role << ", got i" << memrefTy.getElementTypeBitWidth();
  }
  if (!isContiguousRowMajorPolyMemRef(val, degree, /*expectedBitWidth=*/32,
                                      allowStridedRows)) {
    return op->emitOpError(
               "requires contiguous row-major memrefs in default memory space "
               "for ")
           << role << ", got " << memrefTy;
  }
  return success();
}

FailureOr<ValidatedLaunchInfo> validateLaunchSetup(
    Operation* op, Value refOut, std::optional<ArrayRef<int32_t>> limbIndices,
    bool needsBarrett, bool allowStridedOut = false,
    bool allowNonContiguousLimbs = false) {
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

  if (failed(validatePolyMemRef(op, refOut, modParams->degree, "operand",
                                allowStridedOut))) {
    return failure();
  }

  auto outType = llvm::cast<MemRefType>(refOut.getType());
  int64_t outCount = outType.getDimSize(0);
  int64_t degree = modParams->degree;
  size_t totalLimbs = modParams->params.getNumLimbs();

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (outCount <= 0 || outCount > kMaxI32 || degree <= 0 || degree > kMaxI32 ||
      outCount * degree > kMaxI32) {
    return op->emitOpError("limb count or degree exceeds 32-bit range");
  }
  if (static_cast<size_t>(outCount) > totalLimbs) {
    return op->emitOpError("active limb count (")
           << outCount << ") exceeds module params primes (" << totalLimbs
           << ")";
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
    if (!isContiguous && !allowNonContiguousLimbs) {
      return op->emitOpError(
          "non-contiguous limb_indices not yet supported in "
          "--cerium-gpu-to-gpu");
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
               << q
               << " must be in [2^26 + 1, 2^28 - 1] for 58-bit Barrett "
                  "reduction";
      }
    }
  }

  int64_t blockDimX = std::min<int64_t>(degree, kMaxBlockDimX);
  if (degree % blockDimX != 0) {
    return op->emitOpError("degree (")
           << degree << ") must be divisible by block_dim_x (" << blockDimX
           << ")";
  }

  ValidatedLaunchInfo info;
  info.modParams = *modParams;
  info.outCount = outCount;
  info.degree = degree;
  info.totalLimbs = totalLimbs;
  info.primeOffset = primeOffset;
  info.isContiguous = isContiguous;
  info.limbIndices = std::move(resolvedLimbs);
  info.blockDimX = blockDimX;
  info.gridDimX = degree / blockDimX;
  info.gridDimY = outCount;
  return info;
}

struct ThreadIndices {
  Value coeff;
  Value by;
  Value absLimb;
  Value primeIdx;
  Value linearIdx;
  Value limb64;
  Value coeff64;
  Value limbOffset64;
};

ThreadIndices emitThreadIndices(ImplicitLocOpBuilder& ib, Value primeOffsetArg,
                                int64_t degree, Value limbMapMemref = Value()) {
  Type i32Type = ib.getI32Type();
  Type i64Type = ib.getI64Type();
  Value bx = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
  Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
  Value by = arith::IndexCastOp::create(ib, i32Type, byIdx);
  Value bdim = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
  Value tx = arith::IndexCastOp::create(
      ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));

  Value coeff =
      arith::AddIOp::create(ib, arith::MulIOp::create(ib, bx, bdim), tx);
  Value absLimb =
      limbMapMemref
          ? Value(memref::LoadOp::create(ib, limbMapMemref, ValueRange{byIdx}))
          : Value(arith::AddIOp::create(ib, by, primeOffsetArg));
  Value primeIdx = arith::IndexCastOp::create(ib, ib.getIndexType(), absLimb);

  assert(llvm::isPowerOf2_64(degree) && "degree must be power of 2");
  int64_t log2Degree = llvm::Log2_64(degree);
  Value limb64 = arith::ExtUIOp::create(ib, i64Type, by);
  Value coeff64 = arith::ExtUIOp::create(ib, i64Type, coeff);
  Value shift = arith::ConstantIntOp::create(ib, log2Degree, 64);
  Value limbOffset64 = arith::ShLIOp::create(ib, limb64, shift);
  Value linearIdx = arith::AddIOp::create(ib, limbOffset64, coeff64);

  return {coeff,     by,     absLimb, primeIdx,
          linearIdx, limb64, coeff64, limbOffset64};
}

void emitLaunchKernel(ImplicitLocOpBuilder& b, Location loc,
                      gpu::GPUFuncOp kernelFunc,
                      const ValidatedLaunchInfo& info, ValueRange kernelArgs) {
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value gridX = arith::ConstantIndexOp::create(b, info.gridDimX);
  Value gridY = arith::ConstantIndexOp::create(b, info.gridDimY);
  Value blockX = arith::ConstantIndexOp::create(b, info.blockDimX);
  gpu::LaunchFuncOp::create(b, loc, kernelFunc,
                            gpu::KernelDim3{gridX, gridY, c1},
                            gpu::KernelDim3{blockX, c1, c1},
                            /*dynamicSharedMemorySize=*/Value(), kernelArgs);
}

/// Inserts `_ch` immediately before `_deg` when present so elementwise kernel
/// names share the `<op>_ch_deg<N>` convention used by NTT/BConv/Rsv kernels.
void appendCacheHintSuffix(std::string& kernelName) {
  size_t degPos = kernelName.find("_deg");
  if (degPos != std::string::npos) {
    kernelName.insert(degPos, "_ch");
  } else {
    kernelName += "_ch";
  }
}

// Emits a bare-pointer elementwise (or fused/periodic/tail-rot) kernel with
// signature `(out0..outM, polyIn0..polyInK, scalarIn0..scalarInS,
//             rotMapPtr0..rotMapPtrR, [primeOffset: i32],
//             [outStride0.., inStride0..])`.
LogicalResult lowerBarePtrElementwise(
    Operation* op, PatternRewriter& rewriter, const ValidatedLaunchInfo& info,
    StringRef kernelName, bool needsBarrett, bool needsPrimesSq,
    bool useCacheHints, ValueRange polyOuts, ValueRange polyInputs,
    ArrayRef<int32_t> polyInputPeriods, ValueRange scalarInputs,
    ArrayRef<std::optional<int32_t>> outTailRotSteps,
    llvm::function_ref<
        void(ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
             ArrayRef<Value> loadedScalars, Value q, Value mu, Value qSq,
             Value primeIdx, SmallVectorImpl<Value>& outputs)>
        scalarBody) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, info.modParams.params);
  if (needsBarrett) {
    getOrCreateDeviceBarrettMuGlobal(gpuMod, info.modParams.params);
  }
  if (needsPrimesSq) {
    getOrCreateDevicePrimesSqGlobal(gpuMod, info.modParams.params);
  }
  if (!info.isContiguous) {
    getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_elw_limbs_",
                                   info.limbIndices);
  }

  SmallVector<int32_t> uniqueRotSteps;
  DenseMap<int32_t, size_t> rotStepToArgOffset;
  for (const std::optional<int32_t>& stepOpt : outTailRotSteps) {
    if (stepOpt && !rotStepToArgOffset.contains(*stepOpt)) {
      rotStepToArgOffset[*stepOpt] = uniqueRotSteps.size();
      uniqueRotSteps.push_back(*stepOpt);
    }
  }

  size_t numOuts = polyOuts.size();
  size_t numPolyIns = polyInputs.size();
  size_t numScalarIns = scalarInputs.size();
  size_t numRotMaps = uniqueRotSteps.size();

  SmallVector<bool> outIsStrided(numOuts, false);
  SmallVector<int> outStrideArgIdx(numOuts, -1);
  bool anyOutStrided = false;
  for (size_t i = 0; i < numOuts; ++i) {
    outIsStrided[i] = !hasUnitRowStride(polyOuts[i], info.degree);
    if (outIsStrided[i]) anyOutStrided = true;
  }

  SmallVector<bool> polyInIsStrided(numPolyIns, false);
  SmallVector<int> inStrideArgIdx(numPolyIns, -1);
  SmallVector<bool> polyInEvictLast(numPolyIns, false);
  SmallVector<bool> polyInIsRemapable(numPolyIns, false);
  SmallVector<int> polyInOffsetArgIdx(numPolyIns, -1);
  SmallVector<bool> scalarInIsRemapable(numScalarIns, false);
  SmallVector<int> scalarInOffsetArgIdx(numScalarIns, -1);
  bool anyInStrided = false;
  bool anyEvictLast = false;
  bool anyRemapable = false;
  for (size_t i = 0; i < numPolyIns; ++i) {
    int32_t period = i < polyInputPeriods.size() ? polyInputPeriods[i] : 0;
    int64_t expectedDeg = period > 0 ? 2LL * period : info.degree;
    polyInIsStrided[i] = !hasUnitRowStride(polyInputs[i], expectedDeg);
    if (polyInIsStrided[i]) anyInStrided = true;
    polyInEvictLast[i] = isLoadEvkMemRef(polyInputs[i]);
    if (polyInEvictLast[i]) anyEvictLast = true;
    polyInIsRemapable[i] = (getRemapableLoadPlainOp(polyInputs[i]) != nullptr);
    if (polyInIsRemapable[i]) anyRemapable = true;
  }
  for (size_t i = 0; i < numScalarIns; ++i) {
    scalarInIsRemapable[i] =
        (getRemapableLoadPlainOp(scalarInputs[i]) != nullptr);
    if (scalarInIsRemapable[i]) anyRemapable = true;
  }

  std::string effectiveKernelName = kernelName.str();
  if (!llvm::isa<FusedKernelOp>(op)) {
    if (!info.isContiguous) {
      effectiveKernelName += "_m" + formatLimbIndicesSuffix(info.limbIndices);
    }
    if (anyOutStrided || anyInStrided) {
      effectiveKernelName += "_st";
      for (bool st : outIsStrided) effectiveKernelName += (st ? '1' : '0');
      effectiveKernelName += '_';
      for (bool st : polyInIsStrided) effectiveKernelName += (st ? '1' : '0');
    }
    if (anyEvictLast) {
      effectiveKernelName += "_ev";
      for (bool ev : polyInEvictLast) effectiveKernelName += (ev ? '1' : '0');
    }
    if (anyRemapable) {
      effectiveKernelName += "_rm";
      for (bool rm : polyInIsRemapable) effectiveKernelName += (rm ? '1' : '0');
      effectiveKernelName += '_';
      for (bool rm : scalarInIsRemapable)
        effectiveKernelName += (rm ? '1' : '0');
    }
    if (useCacheHints) {
      appendCacheHintSuffix(effectiveKernelName);
    }
  }

  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  Type i32Type = b.getI32Type();
  Type i64Type = b.getI64Type();

  SmallVector<Type> paramTypes(numOuts + numPolyIns + numScalarIns + numRotMaps,
                               ptrType);
  int primeOffsetArgIdx = -1;
  if (info.isContiguous) {
    primeOffsetArgIdx = static_cast<int>(paramTypes.size());
    paramTypes.push_back(i32Type);
  }
  for (size_t i = 0; i < numOuts; ++i) {
    if (outIsStrided[i]) {
      outStrideArgIdx[i] = static_cast<int>(paramTypes.size());
      paramTypes.push_back(i64Type);
    }
  }
  for (size_t i = 0; i < numPolyIns; ++i) {
    if (polyInIsStrided[i]) {
      inStrideArgIdx[i] = static_cast<int>(paramTypes.size());
      paramTypes.push_back(i64Type);
    }
  }
  for (size_t i = 0; i < numPolyIns; ++i) {
    if (polyInIsRemapable[i]) {
      polyInOffsetArgIdx[i] = static_cast<int>(paramTypes.size());
      paramTypes.push_back(i64Type);
    }
  }
  for (size_t i = 0; i < numScalarIns; ++i) {
    if (scalarInIsRemapable[i]) {
      scalarInOffsetArgIdx[i] = static_cast<int>(paramTypes.size());
      paramTypes.push_back(i64Type);
    }
  }

  auto kernelType = FunctionType::get(b.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(info.blockDimX),
                                         1, 1};

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, effectiveKernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value primeOffsetArg = primeOffsetArgIdx >= 0
                                   ? entryBlock->getArgument(primeOffsetArgIdx)
                                   : Value();
        Value limbMapMemref = info.isContiguous ? Value()
                                                : getDeviceLimbMapGlobal(
                                                      ib, "__cerium_elw_limbs_",
                                                      info.limbIndices);
        ThreadIndices tidx =
            emitThreadIndices(ib, primeOffsetArg, info.degree, limbMapMemref);

        Value primesMemref = getDevicePrimesGlobal(ib, info.totalLimbs);
        Value q =
            memref::LoadOp::create(ib, primesMemref, ValueRange{tidx.primeIdx});
        Value mu;
        if (needsBarrett) {
          Value muMemref = getDeviceBarrettMuGlobal(ib, info.totalLimbs);
          mu = memref::LoadOp::create(ib, muMemref, ValueRange{tidx.primeIdx});
        }
        Value qSq;
        if (needsPrimesSq) {
          Value primesSqMemref = getDevicePrimesSqGlobal(ib, info.totalLimbs);
          qSq = memref::LoadOp::create(ib, primesSqMemref,
                                       ValueRange{tidx.primeIdx});
        }

        int64_t log2Degree = llvm::Log2_64(info.degree);
        SmallVector<Value> loadedPolys;
        loadedPolys.reserve(numPolyIns);
        for (size_t i = 0; i < numPolyIns; ++i) {
          Value rawPtr = entryBlock->getArgument(numOuts + i);
          Value ptr = polyInIsRemapable[i]
                          ? resolveDeviceRemapablePtr(
                                ib, rawPtr,
                                entryBlock->getArgument(polyInOffsetArgIdx[i]))
                          : rawPtr;
          int32_t period =
              i < polyInputPeriods.size() ? polyInputPeriods[i] : 0;
          Value elemIdx;
          if (period > 0) {
            int64_t log2Period = llvm::Log2_32(period);
            int64_t ptShift = log2Degree - 1 - log2Period;
            int64_t rowShift = 1 + log2Period;
            Value ptLimbOff =
                polyInIsStrided[i]
                    ? Value(arith::MulIOp::create(
                          ib, tidx.limb64,
                          entryBlock->getArgument(inStrideArgIdx[i])))
                    : Value(arith::ShLIOp::create(
                          ib, tidx.limb64,
                          arith::ConstantIntOp::create(ib, rowShift, 64)));
            Value ptCoeff =
                ptShift > 0 ? arith::ShRUIOp::create(
                                  ib, tidx.coeff64,
                                  arith::ConstantIntOp::create(ib, ptShift, 64))
                            : tidx.coeff64;
            elemIdx = arith::AddIOp::create(ib, ptLimbOff, ptCoeff);
          } else if (polyInIsStrided[i]) {
            Value rowOff = arith::MulIOp::create(
                ib, tidx.limb64, entryBlock->getArgument(inStrideArgIdx[i]));
            elemIdx = arith::AddIOp::create(ib, rowOff, tidx.coeff64);
          } else {
            elemIdx = tidx.linearIdx;
          }
          Value loaded =
              polyInEvictLast[i]
                  ? emitLoadU32EvictLast(ib, ptr, elemIdx, useCacheHints)
                  : emitLoadU32(ib, ptr, elemIdx, useCacheHints);
          loadedPolys.push_back(loaded);
        }

        SmallVector<Value> loadedScalars;
        loadedScalars.reserve(numScalarIns);
        for (size_t i = 0; i < numScalarIns; ++i) {
          Value rawPtr = entryBlock->getArgument(numOuts + numPolyIns + i);
          Value ptr =
              scalarInIsRemapable[i]
                  ? resolveDeviceRemapablePtr(
                        ib, rawPtr,
                        entryBlock->getArgument(scalarInOffsetArgIdx[i]))
                  : rawPtr;
          loadedScalars.push_back(emitLduU32(ib, ptr, tidx.limb64));
        }

        SmallVector<Value> rotDstCoeffs64;
        rotDstCoeffs64.reserve(numRotMaps);
        for (size_t r = 0; r < numRotMaps; ++r) {
          Value rotPtr =
              entryBlock->getArgument(numOuts + numPolyIns + numScalarIns + r);
          Value dstCoeff32 =
              emitLoadU32EvictLast(ib, rotPtr, tidx.coeff64, useCacheHints);
          rotDstCoeffs64.push_back(
              arith::ExtUIOp::create(ib, i64Type, dstCoeff32));
        }

        SmallVector<Value> outVals;
        scalarBody(ib, loadedPolys, loadedScalars, q, mu, qSq, tidx.primeIdx,
                   outVals);
        for (size_t i = 0; i < numOuts; ++i) {
          Value dstLimbOff =
              outIsStrided[i]
                  ? Value(arith::MulIOp::create(
                        ib, tidx.limb64,
                        entryBlock->getArgument(outStrideArgIdx[i])))
                  : tidx.limbOffset64;
          Value dstIdx;
          if (i < outTailRotSteps.size() && outTailRotSteps[i].has_value()) {
            Value dstCoeff64 =
                rotDstCoeffs64[rotStepToArgOffset.lookup(*outTailRotSteps[i])];
            dstIdx = arith::AddIOp::create(ib, dstLimbOff, dstCoeff64);
          } else if (outIsStrided[i]) {
            dstIdx = arith::AddIOp::create(ib, dstLimbOff, tidx.coeff64);
          } else {
            dstIdx = tidx.linearIdx;
          }
          emitStoreU32(ib, entryBlock->getArgument(i), dstIdx, outVals[i],
                       useCacheHints);
        }
        gpu::ReturnOp::create(ib);
      });

  SmallVector<Value> launchArgs;
  launchArgs.reserve(paramTypes.size());
  for (Value v : polyOuts) {
    auto ptr = extractMemRefBarePtr(b, v);
    if (failed(ptr)) return failure();
    launchArgs.push_back(*ptr);
  }
  for (Value v : polyInputs) {
    auto ptr = extractInputHostArg(b, module, v);
    if (failed(ptr)) return failure();
    launchArgs.push_back(*ptr);
  }
  for (Value v : scalarInputs) {
    auto ptr = extractInputHostArg(b, module, v);
    if (failed(ptr)) return failure();
    launchArgs.push_back(*ptr);
  }
  for (int32_t step : uniqueRotSteps) {
    launchArgs.push_back(loadHostRotMapPtr(b, module, step));
  }
  if (info.isContiguous) {
    launchArgs.push_back(arith::ConstantIntOp::create(b, info.primeOffset, 32));
  }
  for (size_t i = 0; i < numOuts; ++i) {
    if (outIsStrided[i]) {
      launchArgs.push_back(extractMemRefRowStride(b, polyOuts[i]));
    }
  }
  for (size_t i = 0; i < numPolyIns; ++i) {
    if (polyInIsStrided[i]) {
      launchArgs.push_back(extractMemRefRowStride(b, polyInputs[i]));
    }
  }
  for (size_t i = 0; i < numPolyIns; ++i) {
    if (polyInIsRemapable[i]) {
      LoadPlainOp lp = getRemapableLoadPlainOp(polyInputs[i]);
      launchArgs.push_back(
          loadHostRemapablePlainOffset(b, module, lp.getPlainId()));
    }
  }
  for (size_t i = 0; i < numScalarIns; ++i) {
    if (scalarInIsRemapable[i]) {
      LoadPlainOp lp = getRemapableLoadPlainOp(scalarInputs[i]);
      launchArgs.push_back(
          loadHostRemapablePlainOffset(b, module, lp.getPlainId()));
    }
  }

  emitLaunchKernel(b, op->getLoc(), kernelFunc, info, launchArgs);
  rewriter.eraseOp(op);
  return success();
}

// Emits a Cerium compatibility ABI 10-argument uint32_t** pointer-table kernel
// matching `cuda_kernel.cc` (`write_kernel_generic`).
LogicalResult lowerCompatAbiElementwise(
    Operation* op, PatternRewriter& rewriter, const ValidatedLaunchInfo& info,
    StringRef kernelName, bool needsBarrett, bool useCacheHints,
    ValueRange polyOuts, ValueRange polyInputs, Value scalarInput,
    llvm::function_ref<Value(ImplicitLocOpBuilder& ib,
                             ArrayRef<Value> loadedPolys, Value loadedScalar,
                             Value q, Value mu)>
        scalarBody) {
  assert(polyOuts.size() == 1 && "compat ABI helper expects 1 output poly");
  if ((scalarInput && getRemapableLoadPlainOp(scalarInput)) ||
      llvm::any_of(polyInputs, [](Value v) {
        return getRemapableLoadPlainOp(v) != nullptr;
      })) {
    return op->emitOpError(
        "pool = \"remapable\" is not supported with cerium-compat-abi=true");
  }
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, info.modParams.params);
  if (needsBarrett) {
    getOrCreateDeviceBarrettMuGlobal(gpuMod, info.modParams.params);
  }

  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  Type i32Type = b.getI32Type();
  Type i64Type = b.getI64Type();
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(info.blockDimX),
                                         1, 1};

  SmallVector<Type, 10> compatParams(10, ptrType);
  auto kernelType = FunctionType::get(b.getContext(), compatParams, {});
  int64_t numPolyIns = static_cast<int64_t>(polyInputs.size());
  bool hasScalar = scalarInput != Value();
  std::string effectiveKernelName = kernelName.str();
  if (useCacheHints) {
    appendCacheHintSuffix(effectiveKernelName);
  }

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, effectiveKernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value argsOutputs = entryBlock->getArgument(0);
        Value argsInputs = entryBlock->getArgument(1);
        Value argsScalars = entryBlock->getArgument(2);
        Value bases = entryBlock->getArgument(5);
        Value modulii = entryBlock->getArgument(6);
        Value barrettRatios = entryBlock->getArgument(7);

        Value j32 = arith::IndexCastOp::create(
            ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::y));
        Value j64 = arith::ExtUIOp::create(ib, i64Type, j32);
        Value limbIdx = emitLduU32(ib, bases, j64);
        Value limbIdx64 = arith::ExtUIOp::create(ib, i64Type, limbIdx);
        Value modulus = emitLduU32(ib, modulii, limbIdx64);
        Value barrettRatio;
        if (needsBarrett) {
          barrettRatio = emitLduU32(ib, barrettRatios, limbIdx64);
        }

        Value numInsVal = arith::ConstantIntOp::create(ib, numPolyIns, 64);
        Value inBaseIdx = arith::MulIOp::create(ib, j64, numInsVal);
        SmallVector<Value> inPtrs;
        inPtrs.reserve(numPolyIns);
        for (int64_t k = 0; k < numPolyIns; ++k) {
          Value idx = arith::AddIOp::create(
              ib, inBaseIdx, arith::ConstantIntOp::create(ib, k, 64));
          inPtrs.push_back(emitLduPtr(ib, argsInputs, idx));
        }

        Value scalarVal;
        if (hasScalar) {
          scalarVal = emitLduU32(ib, argsScalars, j64);
        }

        Value vOut = emitLduPtr(ib, argsOutputs, j64);

        Value bx = arith::IndexCastOp::create(
            ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
        Value bdim = arith::IndexCastOp::create(
            ib, i32Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
        Value tx = arith::IndexCastOp::create(
            ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
        Value i32Val =
            arith::AddIOp::create(ib, tx, arith::MulIOp::create(ib, bdim, bx));
        Value i64Val = arith::ExtUIOp::create(ib, i64Type, i32Val);

        SmallVector<Value> loadedPolys;
        loadedPolys.reserve(numPolyIns);
        for (Value p : inPtrs) {
          loadedPolys.push_back(emitLoadU32(ib, p, i64Val, useCacheHints));
        }

        Value outVal =
            scalarBody(ib, loadedPolys, scalarVal, modulus, barrettRatio);
        emitStoreU32(ib, vOut, i64Val, outVal, useCacheHints);
        gpu::ReturnOp::create(ib);
      });

  int64_t outCount = info.outCount;
  auto ptrMemref1D = MemRefType::get({outCount}, i64Type);
  auto inPtrMemref1D = MemRefType::get({numPolyIns * outCount}, i64Type);
  auto basesMemref1D = MemRefType::get({outCount}, i32Type);

  Value hostOutTbl = memref::AllocaOp::create(b, ptrMemref1D);
  Value hostInTbl = memref::AllocaOp::create(b, inPtrMemref1D);
  Value hostBasesTbl = memref::AllocaOp::create(b, basesMemref1D);

  auto outBase = extractMemRefBarePtr(b, polyOuts[0]);
  if (failed(outBase)) return failure();
  SmallVector<Value> inBases;
  inBases.reserve(numPolyIns);
  for (Value v : polyInputs) {
    auto inBase = extractMemRefBarePtr(b, v);
    if (failed(inBase)) return failure();
    inBases.push_back(*inBase);
  }

  for (int64_t l = 0; l < outCount; ++l) {
    Value idxL = arith::ConstantIndexOp::create(b, l);
    Value coeffOff = arith::ConstantIntOp::create(b, l * info.degree, 64);

    Value outL = LLVM::GEPOp::create(b, ptrType, i32Type, *outBase,
                                     ValueRange{coeffOff});
    memref::StoreOp::create(b, LLVM::PtrToIntOp::create(b, i64Type, outL),
                            hostOutTbl, ValueRange{idxL});

    for (int64_t k = 0; k < numPolyIns; ++k) {
      Value idxIn = arith::ConstantIndexOp::create(b, numPolyIns * l + k);
      Value inL = LLVM::GEPOp::create(b, ptrType, i32Type, inBases[k],
                                      ValueRange{coeffOff});
      memref::StoreOp::create(b, LLVM::PtrToIntOp::create(b, i64Type, inL),
                              hostInTbl, ValueRange{idxIn});
    }

    Value absLimb = arith::ConstantIntOp::create(b, info.primeOffset + l, 32);
    memref::StoreOp::create(b, absLimb, hostBasesTbl, ValueRange{idxL});
  }

  Value devOutTbl = gpu::AllocOp::create(b, ptrMemref1D, Type(), ValueRange{},
                                         ValueRange{}, ValueRange{}, false)
                        .getMemref();
  Value devInTbl = gpu::AllocOp::create(b, inPtrMemref1D, Type(), ValueRange{},
                                        ValueRange{}, ValueRange{}, false)
                       .getMemref();
  Value devBasesTbl =
      gpu::AllocOp::create(b, basesMemref1D, Type(), ValueRange{}, ValueRange{},
                           ValueRange{}, false)
          .getMemref();
  emitSyncGpuMemcpy(b, devOutTbl, hostOutTbl);
  emitSyncGpuMemcpy(b, devInTbl, hostInTbl);
  emitSyncGpuMemcpy(b, devBasesTbl, hostBasesTbl);

  auto tableType =
      MemRefType::get({static_cast<int64_t>(info.totalLimbs)}, i32Type);
  Value hostModulii = memref::AllocaOp::create(b, tableType);
  for (size_t i = 0; i < info.totalLimbs; ++i) {
    Value idx = arith::ConstantIndexOp::create(b, i);
    Value q = arith::ConstantIntOp::create(
        b, static_cast<int64_t>(info.modParams.params.getPrimeAt(i)), 32);
    memref::StoreOp::create(b, q, hostModulii, ValueRange{idx});
  }
  Value devModulii = gpu::AllocOp::create(b, tableType, Type(), ValueRange{},
                                          ValueRange{}, ValueRange{}, false)
                         .getMemref();
  emitSyncGpuMemcpy(b, devModulii, hostModulii);

  Value devBarrettRatios;
  Value nullPtr = LLVM::ZeroOp::create(b, ptrType);
  Value barrettRatiosPtr = nullPtr;
  if (needsBarrett) {
    Value hostBarrett = memref::AllocaOp::create(b, tableType);
    for (size_t i = 0; i < info.totalLimbs; ++i) {
      Value idx = arith::ConstantIndexOp::create(b, i);
      uint32_t q = info.modParams.params.getPrimeAt(i);
      Value mu = arith::ConstantIntOp::create(
          b, static_cast<int64_t>(computeBarrettMu(q)), 32);
      memref::StoreOp::create(b, mu, hostBarrett, ValueRange{idx});
    }
    devBarrettRatios = gpu::AllocOp::create(b, tableType, Type(), ValueRange{},
                                            ValueRange{}, ValueRange{}, false)
                           .getMemref();
    emitSyncGpuMemcpy(b, devBarrettRatios, hostBarrett);
    auto ratioPtrOr = extractMemRefBarePtr(b, devBarrettRatios);
    if (failed(ratioPtrOr)) return failure();
    barrettRatiosPtr = *ratioPtrOr;
  }

  auto argsOutputsPtr = extractMemRefBarePtr(b, devOutTbl);
  auto argsInputsPtr = extractMemRefBarePtr(b, devInTbl);
  auto basesPtr = extractMemRefBarePtr(b, devBasesTbl);
  auto moduliiPtr = extractMemRefBarePtr(b, devModulii);
  if (failed(argsOutputsPtr) || failed(argsInputsPtr) || failed(basesPtr) ||
      failed(moduliiPtr)) {
    return failure();
  }
  Value argsScalarsPtr = nullPtr;
  if (hasScalar) {
    auto scalarPtrOr = extractMemRefBarePtr(b, scalarInput);
    if (failed(scalarPtrOr)) return failure();
    argsScalarsPtr = *scalarPtrOr;
  }

  emitLaunchKernel(b, op->getLoc(), kernelFunc, info,
                   ValueRange{*argsOutputsPtr, *argsInputsPtr, argsScalarsPtr,
                              nullPtr, nullPtr, *basesPtr, *moduliiPtr,
                              barrettRatiosPtr, nullPtr, nullPtr});

  if (needsBarrett) {
    gpu::DeallocOp::create(b, Type(), ValueRange{}, devBarrettRatios);
  }
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devModulii);
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devBasesTbl);
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devInTbl);
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devOutTbl);

  rewriter.eraseOp(op);
  return success();
}

struct ConvertMemRefAllocOp : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter& rewriter) const override {
    if (op->getParentOfType<gpu::GPUModuleOp>()) return failure();
    auto gpuAlloc = gpu::AllocOp::create(
        rewriter, op.getLoc(), op.getType(), /*asyncToken=*/Type(),
        /*asyncDependencies=*/ValueRange{}, op.getDynamicSizes(),
        op.getSymbolOperands(), /*hostShared=*/false);
    rewriter.replaceOp(op, gpuAlloc.getMemref());
    return success();
  }
};

struct ConvertMemRefDeallocOp : public OpRewritePattern<memref::DeallocOp> {
  using OpRewritePattern<memref::DeallocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::DeallocOp op,
                                PatternRewriter& rewriter) const override {
    if (op->getParentOfType<gpu::GPUModuleOp>()) return failure();
    rewriter.replaceOpWithNewOp<gpu::DeallocOp>(
        op, /*asyncToken=*/Type(), /*asyncDependencies=*/ValueRange{},
        op.getMemref());
    return success();
  }
};

struct ConvertMemRefCopyOp : public OpRewritePattern<memref::CopyOp> {
  ConvertMemRefCopyOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<memref::CopyOp>(ctx), useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter& rewriter) const override {
    if (op->getParentOfType<gpu::GPUModuleOp>()) return failure();
    if (getRemapableLoadPlainOp(op.getSource())) {
      return op.emitOpError(
          "memref.copy from pool = \"remapable\" load_plain is not supported");
    }
    auto srcTy = llvm::dyn_cast<MemRefType>(op.getSource().getType());
    auto dstTy = llvm::dyn_cast<MemRefType>(op.getTarget().getType());
    if (!srcTy || !dstTy) return failure();

    if (srcTy.getShape() == dstTy.getShape() &&
        isContiguousRowMajorPolyMemRef(op.getSource(), -1,
                                       /*expectedBitWidth=*/32,
                                       /*allowStridedRows=*/true) &&
        isContiguousRowMajorPolyMemRef(op.getTarget(), -1,
                                       /*expectedBitWidth=*/32,
                                       /*allowStridedRows=*/true)) {
      int64_t limbs = srcTy.getDimSize(0);
      int64_t degree = srcTy.getDimSize(1);
      if (!ShapedType::isDynamic(limbs) && !ShapedType::isDynamic(degree) &&
          limbs > 0 && degree >= 2 &&
          llvm::isPowerOf2_64(static_cast<uint64_t>(degree))) {
        int64_t blockDimX = std::min<int64_t>(degree, kMaxBlockDimX);
        int64_t gridDimX = degree / blockDimX;
        int64_t log2Degree = llvm::Log2_64(static_cast<uint64_t>(degree));
        bool unitStrides = hasUnitRowStride(op.getSource(), degree) &&
                           hasUnitRowStride(op.getTarget(), degree);

        ImplicitLocOpBuilder b(op.getLoc(), rewriter);
        ModuleOp module = op->getParentOfType<ModuleOp>();
        gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
        std::string kernelName =
            unitStrides ? llvm::formatv("cerium_gpu_copy{0}_deg{1}",
                                        useCacheHints_ ? "_ch" : "", degree)
                              .str()
                        : llvm::formatv("cerium_gpu_copy_strided{0}_deg{1}",
                                        useCacheHints_ ? "_ch" : "", degree)
                              .str();
        auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
        Type i64Type = b.getI64Type();
        SmallVector<Type> paramTypes =
            unitStrides ? SmallVector<Type>{ptrType, ptrType}
                        : SmallVector<Type>{ptrType, ptrType, i64Type, i64Type};
        auto kernelType = FunctionType::get(b.getContext(), paramTypes, {});

        gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
            gpuMod, kernelName, kernelType,
            {static_cast<int32_t>(blockDimX), 1, 1},
            [&](OpBuilder& kb, Location loc, Block* entryBlock) {
              ImplicitLocOpBuilder ib(loc, kb);
              Type i32Type = ib.getI32Type();
              Type kI64Type = ib.getI64Type();
              Value bx = arith::IndexCastOp::create(
                  ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
              Value by = arith::IndexCastOp::create(
                  ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::y));
              Value bdim = arith::IndexCastOp::create(
                  ib, i32Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
              Value tx = arith::IndexCastOp::create(
                  ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
              Value coeff = arith::AddIOp::create(
                  ib, arith::MulIOp::create(ib, bx, bdim), tx);
              Value limb64 = arith::ExtUIOp::create(ib, kI64Type, by);
              Value coeff64 = arith::ExtUIOp::create(ib, kI64Type, coeff);
              Value srcIdx;
              Value dstIdx;
              if (unitStrides) {
                Value shift = arith::ConstantIntOp::create(ib, log2Degree, 64);
                srcIdx = arith::AddIOp::create(
                    ib, arith::ShLIOp::create(ib, limb64, shift), coeff64);
                dstIdx = srcIdx;
              } else {
                Value dstStride = entryBlock->getArgument(2);
                Value srcStride = entryBlock->getArgument(3);
                dstIdx = arith::AddIOp::create(
                    ib, arith::MulIOp::create(ib, limb64, dstStride), coeff64);
                srcIdx = arith::AddIOp::create(
                    ib, arith::MulIOp::create(ib, limb64, srcStride), coeff64);
              }
              Value val = emitLoadU32(ib, entryBlock->getArgument(1), srcIdx,
                                      useCacheHints_);
              emitStoreU32(ib, entryBlock->getArgument(0), dstIdx, val,
                           useCacheHints_);
              gpu::ReturnOp::create(ib);
            });

        auto dstPtr = extractMemRefBarePtr(b, op.getTarget());
        auto srcPtr = extractMemRefBarePtr(b, op.getSource());
        if (failed(dstPtr) || failed(srcPtr)) return failure();
        SmallVector<Value> args = {*dstPtr, *srcPtr};
        if (!unitStrides) {
          args.push_back(extractMemRefRowStride(b, op.getTarget()));
          args.push_back(extractMemRefRowStride(b, op.getSource()));
        }
        Value c1 = arith::ConstantIndexOp::create(b, 1);
        gpu::LaunchFuncOp::create(
            b, op.getLoc(), kernelFunc,
            gpu::KernelDim3{arith::ConstantIndexOp::create(b, gridDimX),
                            arith::ConstantIndexOp::create(b, limbs), c1},
            gpu::KernelDim3{arith::ConstantIndexOp::create(b, blockDimX), c1,
                            c1},
            /*dynamicSharedMemorySize=*/Value(), args);
        rewriter.eraseOp(op);
        return success();
      }
    }

    if (srcTy.getLayout().isIdentity() && dstTy.getLayout().isIdentity() &&
        srcTy.hasStaticShape() && srcTy.getShape() == dstTy.getShape() &&
        !srcTy.getMemorySpace() && !dstTy.getMemorySpace() &&
        (srcTy.getElementType().isInteger(8) ||
         srcTy.getElementType().isInteger(32) ||
         srcTy.getElementType().isInteger(64))) {
      int64_t totalElems = srcTy.getNumElements();
      if (totalElems == 0) {
        rewriter.eraseOp(op);
        return success();
      }
      unsigned bitWidth = srcTy.getElementTypeBitWidth();
      ImplicitLocOpBuilder b(op.getLoc(), rewriter);
      ModuleOp module = op->getParentOfType<ModuleOp>();
      gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
      std::string kernelName =
          llvm::formatv("cerium_gpu_copy_flat_i{0}", bitWidth).str();
      auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
      Type i64Type = b.getI64Type();
      Type elemType = IntegerType::get(b.getContext(), bitWidth);
      auto kernelType =
          FunctionType::get(b.getContext(), {ptrType, ptrType, i64Type}, {});

      gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
          gpuMod, kernelName, kernelType,
          {static_cast<int32_t>(kMaxBlockDimX), 1, 1},
          [&](OpBuilder& kb, Location loc, Block* entryBlock) {
            ImplicitLocOpBuilder ib(loc, kb);
            Value dstBase = entryBlock->getArgument(0);
            Value srcBase = entryBlock->getArgument(1);
            Value numElemsArg = entryBlock->getArgument(2);

            Value bx = arith::IndexCastOp::create(
                ib, i64Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
            Value bdim = arith::IndexCastOp::create(
                ib, i64Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
            Value tx = arith::IndexCastOp::create(
                ib, i64Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
            Value idx = arith::AddIOp::create(
                ib, arith::MulIOp::create(ib, bx, bdim), tx);
            Value inBounds = arith::CmpIOp::create(
                ib, arith::CmpIPredicate::ult, idx, numElemsArg);

            Block* copyBlock =
                ib.createBlock(entryBlock->getParent(), {}, {}, {});
            Block* exitBlock =
                ib.createBlock(entryBlock->getParent(), {}, {}, {});
            ib.setInsertionPointToEnd(entryBlock);
            LLVM::CondBrOp::create(ib, inBounds, copyBlock, exitBlock);

            ib.setInsertionPointToStart(copyBlock);
            Value srcAddr = LLVM::GEPOp::create(ib, ptrType, elemType, srcBase,
                                                ValueRange{idx},
                                                LLVM::GEPNoWrapFlags::inbounds);
            Value dstAddr = LLVM::GEPOp::create(ib, ptrType, elemType, dstBase,
                                                ValueRange{idx},
                                                LLVM::GEPNoWrapFlags::inbounds);
            Value loaded = LLVM::LoadOp::create(ib, elemType, srcAddr);
            LLVM::StoreOp::create(ib, loaded, dstAddr);
            LLVM::BrOp::create(ib, ValueRange{}, exitBlock);

            ib.setInsertionPointToStart(exitBlock);
            gpu::ReturnOp::create(ib);
          });

      auto dstPtr = extractMemRefBarePtr(b, op.getTarget());
      auto srcPtr = extractMemRefBarePtr(b, op.getSource());
      if (failed(dstPtr) || failed(srcPtr)) return failure();
      Value numElemsVal = arith::ConstantIntOp::create(b, totalElems, 64);
      int64_t gridDimX = llvm::divideCeil(totalElems, kMaxBlockDimX);
      Value c1 = arith::ConstantIndexOp::create(b, 1);
      gpu::LaunchFuncOp::create(
          b, op.getLoc(), kernelFunc,
          gpu::KernelDim3{arith::ConstantIndexOp::create(b, gridDimX), c1, c1},
          gpu::KernelDim3{arith::ConstantIndexOp::create(b, kMaxBlockDimX), c1,
                          c1},
          /*dynamicSharedMemorySize=*/Value(),
          ValueRange{*dstPtr, *srcPtr, numElemsVal});
      rewriter.eraseOp(op);
      return success();
    }

    return rewriter.notifyMatchFailure(op,
                                       "non-identity memref.copy requires "
                                       "matching contiguous 2D i32 memrefs");
  }

 private:
  bool useCacheHints_;
};

template <typename OpTy>
struct ConvertElementwisePolyOp : public OpRewritePattern<OpTy> {
  ConvertElementwisePolyOp(MLIRContext* ctx, StringRef baseName,
                           bool needsBarrett, bool ceriumCompatAbi,
                           bool useCacheHints)
      : OpRewritePattern<OpTy>(ctx),
        baseName_(baseName),
        needsBarrett_(needsBarrett),
        ceriumCompatAbi_(ceriumCompatAbi),
        useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter& rewriter) const override {
    bool allowBareExtensions = !ceriumCompatAbi_;
    auto infoOr = validateLaunchSetup(
        op.getOperation(), op.getOut(), op.getLimbIndices(), needsBarrett_,
        /*allowStridedOut=*/allowBareExtensions,
        /*allowNonContiguousLimbs=*/allowBareExtensions);
    if (failed(infoOr)) return failure();

    SmallVector<Value> polyInputs;
    if constexpr (std::is_same_v<OpTy, NegOp>) {
      polyInputs.push_back(op.getSrc());
    } else if constexpr (std::is_same_v<OpTy, MulPlainOp>) {
      polyInputs.push_back(op.getCt());
      polyInputs.push_back(op.getPt());
    } else {
      polyInputs.push_back(op.getLhs());
      polyInputs.push_back(op.getRhs());
    }
    for (Value in : polyInputs) {
      if (failed(validatePolyMemRef(op.getOperation(), in, infoOr->degree,
                                    "input", allowBareExtensions))) {
        return failure();
      }
    }

    auto emitScalar = [](ImplicitLocOpBuilder& ib, ArrayRef<Value> ins, Value q,
                         Value mu) -> Value {
      if constexpr (std::is_same_v<OpTy, AddOp>) {
        return buildAddMod(ib, ins[0], ins[1], q);
      } else if constexpr (std::is_same_v<OpTy, SubOp>) {
        return buildSubMod(ib, ins[0], ins[1], q);
      } else if constexpr (std::is_same_v<OpTy, NegOp>) {
        return buildNegMod(ib, ins[0], q);
      } else {
        return buildMulMod(ib, ins[0], ins[1], q, mu);
      }
    };

    if (!ceriumCompatAbi_) {
      std::string kernelName =
          llvm::formatv("cerium_gpu_{0}_deg{1}", baseName_, infoOr->degree);
      return lowerBarePtrElementwise(
          op.getOperation(), rewriter, *infoOr, kernelName, needsBarrett_,
          /*needsPrimesSq=*/false, useCacheHints_, ValueRange{op.getOut()},
          polyInputs, /*polyInputPeriods=*/{}, ValueRange{},
          /*outTailRotSteps=*/{},
          [&](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
              ArrayRef<Value>, Value q, Value mu, Value, Value,
              SmallVectorImpl<Value>& outputs) {
            outputs.push_back(emitScalar(ib, loadedPolys, q, mu));
          });
    }

    std::string kernelName = llvm::formatv("cerium_gpu_{0}_compat_deg{1}",
                                           baseName_, infoOr->degree);
    return lowerCompatAbiElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName, needsBarrett_,
        useCacheHints_, ValueRange{op.getOut()}, polyInputs, Value(),
        [&](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys, Value,
            Value q, Value mu) { return emitScalar(ib, loadedPolys, q, mu); });
  }

 private:
  StringRef baseName_;
  bool needsBarrett_;
  bool ceriumCompatAbi_;
  bool useCacheHints_;
};

struct ConvertMulScalarOp : public OpRewritePattern<MulScalarOp> {
  ConvertMulScalarOp(MLIRContext* ctx, bool ceriumCompatAbi, bool useCacheHints)
      : OpRewritePattern<MulScalarOp>(ctx),
        ceriumCompatAbi_(ceriumCompatAbi),
        useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(MulScalarOp op,
                                PatternRewriter& rewriter) const override {
    bool allowBareExtensions = !ceriumCompatAbi_;
    auto infoOr = validateLaunchSetup(
        op.getOperation(), op.getOut(), op.getLimbIndices(),
        /*needsBarrett=*/true, /*allowStridedOut=*/allowBareExtensions,
        /*allowNonContiguousLimbs=*/allowBareExtensions);
    if (failed(infoOr)) return failure();
    if (failed(validatePolyMemRef(op.getOperation(), op.getSrc(),
                                  infoOr->degree, "input",
                                  allowBareExtensions))) {
      return failure();
    }

    auto scalarTy = llvm::cast<MemRefType>(op.getScalar().getType());
    if (scalarTy.getDimSize(0) != infoOr->outCount ||
        !scalarTy.getLayout().isIdentity() || scalarTy.getMemorySpace()) {
      return op.emitOpError(
          "requires identity-layout 1D memref scalar in default memory space "
          "matching out limb count");
    }

    if (!ceriumCompatAbi_) {
      std::string kernelName =
          llvm::formatv("cerium_gpu_mul_scalar_deg{0}", infoOr->degree);
      return lowerBarePtrElementwise(
          op.getOperation(), rewriter, *infoOr, kernelName,
          /*needsBarrett=*/true, /*needsPrimesSq=*/false, useCacheHints_,
          ValueRange{op.getOut()}, ValueRange{op.getSrc()},
          /*polyInputPeriods=*/{}, ValueRange{op.getScalar()},
          /*outTailRotSteps=*/{},
          [](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
             ArrayRef<Value> loadedScalars, Value q, Value mu, Value, Value,
             SmallVectorImpl<Value>& outputs) {
            outputs.push_back(
                buildMulMod(ib, loadedPolys[0], loadedScalars[0], q, mu));
          });
    }

    std::string kernelName =
        llvm::formatv("cerium_gpu_mul_scalar_compat_deg{0}", infoOr->degree);
    return lowerCompatAbiElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName,
        /*needsBarrett=*/true, useCacheHints_, ValueRange{op.getOut()},
        ValueRange{op.getSrc()}, op.getScalar(),
        [](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
           Value loadedScalar, Value q, Value mu) {
          return buildMulMod(ib, loadedPolys[0], loadedScalar, q, mu);
        });
  }

 private:
  bool ceriumCompatAbi_;
  bool useCacheHints_;
};

template <typename ScalarOpTy, bool IsSub>
struct ConvertScalarModOp : public OpRewritePattern<ScalarOpTy> {
  ConvertScalarModOp(MLIRContext* ctx, llvm::StringRef kernelPrefix,
                     bool useCacheHints)
      : OpRewritePattern<ScalarOpTy>(ctx),
        kernelPrefix_(kernelPrefix),
        useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(ScalarOpTy op,
                                PatternRewriter& rewriter) const override {
    auto infoOr =
        validateLaunchSetup(op.getOperation(), op.getOut(), op.getLimbIndices(),
                            /*needsBarrett=*/false, /*allowStridedOut=*/true,
                            /*allowNonContiguousLimbs=*/true);
    if (failed(infoOr)) return failure();
    if (failed(validatePolyMemRef(op.getOperation(), op.getSrc(),
                                  infoOr->degree, "input",
                                  /*allowStridedRows=*/true))) {
      return failure();
    }

    auto scalarTy = llvm::cast<MemRefType>(op.getScalar().getType());
    if (scalarTy.getDimSize(0) != infoOr->outCount ||
        !scalarTy.getLayout().isIdentity() || scalarTy.getMemorySpace()) {
      return op.emitOpError(
          "requires identity-layout 1D memref scalar in default memory space "
          "matching out limb count");
    }

    std::string kernelName =
        llvm::formatv("cerium_gpu_{0}_deg{1}", kernelPrefix_, infoOr->degree);
    return lowerBarePtrElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName,
        /*needsBarrett=*/false, /*needsPrimesSq=*/false, useCacheHints_,
        ValueRange{op.getOut()}, ValueRange{op.getSrc()},
        /*polyInputPeriods=*/{}, ValueRange{op.getScalar()},
        /*outTailRotSteps=*/{},
        [](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
           ArrayRef<Value> loadedScalars, Value q, Value, Value, Value,
           SmallVectorImpl<Value>& outputs) {
          outputs.push_back(
              IsSub ? buildSubMod(ib, loadedPolys[0], loadedScalars[0], q)
                    : buildAddMod(ib, loadedPolys[0], loadedScalars[0], q));
        });
  }

 private:
  llvm::StringRef kernelPrefix_;
  bool useCacheHints_;
};

using ConvertAddScalarOp = ConvertScalarModOp<AddScalarOp, /*IsSub=*/false>;
using ConvertSubScalarOp = ConvertScalarModOp<SubScalarOp, /*IsSub=*/true>;

struct ConvertMulPeriodicOp : public OpRewritePattern<MulPeriodicOp> {
  ConvertMulPeriodicOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<MulPeriodicOp>(ctx), useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(MulPeriodicOp op,
                                PatternRewriter& rewriter) const override {
    auto infoOr =
        validateLaunchSetup(op.getOperation(), op.getOut(), op.getLimbIndices(),
                            /*needsBarrett=*/true, /*allowStridedOut=*/true,
                            /*allowNonContiguousLimbs=*/true);
    if (failed(infoOr)) return failure();

    if (failed(validatePolyMemRef(op.getOperation(), op.getCt(), infoOr->degree,
                                  "ct", /*allowStridedRows=*/true)) ||
        llvm::cast<MemRefType>(op.getCt().getType()).getDimSize(0) !=
            infoOr->outCount) {
      return op.emitOpError("ct limb count mismatch");
    }

    int32_t period = op.getPeriod();
    if (period <= 0 || !llvm::isPowerOf2_32(period) ||
        period > infoOr->degree / 2) {
      return op.emitOpError("invalid period attribute for degree ")
             << infoOr->degree;
    }
    int64_t expectedPtLen = 2LL * period;
    if (failed(validatePolyMemRef(op.getOperation(), op.getPt(), expectedPtLen,
                                  "pt", /*allowStridedRows=*/true)) ||
        llvm::cast<MemRefType>(op.getPt().getType()).getDimSize(0) !=
            infoOr->outCount) {
      return op.emitOpError("pt shape mismatch");
    }

    std::string kernelName = llvm::formatv(
        "cerium_gpu_mul_periodic_deg{0}_p{1}", infoOr->degree, period);
    return lowerBarePtrElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName,
        /*needsBarrett=*/true, /*needsPrimesSq=*/false, useCacheHints_,
        ValueRange{op.getOut()}, ValueRange{op.getCt(), op.getPt()},
        ArrayRef<int32_t>{0, period}, ValueRange{}, /*outTailRotSteps=*/{},
        [](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
           ArrayRef<Value>, Value q, Value mu, Value, Value,
           SmallVectorImpl<Value>& outputs) {
          outputs.push_back(
              buildMulMod(ib, loadedPolys[0], loadedPolys[1], q, mu));
        });
  }

 private:
  bool useCacheHints_;
};

LogicalResult scanFusedBodyCapabilities(Operation* op, Region& body,
                                        bool& needsBarrett, bool& needsPrimesSq,
                                        SmallVectorImpl<PmuLazyOp>& pmuOps) {
  needsBarrett = false;
  needsPrimesSq = false;
  pmuOps.clear();
  body.walk([&](Operation* inner) {
    if (llvm::isa<BarrettReduceOp>(inner)) needsBarrett = true;
    if (llvm::isa<AddLazyOp, SubLazyOp, NegLazyOp, MadLazyOp>(inner)) {
      needsPrimesSq = true;
    }
    if (auto pmu = llvm::dyn_cast<PmuLazyOp>(inner)) {
      needsPrimesSq = true;
      pmuOps.push_back(pmu);
    }
  });
  for (PmuLazyOp pmu : pmuOps) {
    if (pmu.getAuxLimbIndices().empty()) {
      return op->emitOpError("pmu_lazy aux_limb_indices must be non-empty");
    }
  }
  return success();
}

void appendFusedBodySignature(llvm::raw_ostream& os, Block& bodyBlock) {
  os << ";body{";
  DenseMap<Value, unsigned> slotMap;
  unsigned nextSlot = 0;
  for (BlockArgument arg : bodyBlock.getArguments()) {
    unsigned slot = nextSlot++;
    slotMap[arg] = slot;
    os << '%' << slot << ':' << arg.getType() << ',';
  }
  for (Operation& bodyOp : bodyBlock) {
    os << bodyOp.getName().getStringRef() << '(';
    for (Value operand : bodyOp.getOperands()) {
      auto it = slotMap.find(operand);
      if (it != slotMap.end()) {
        os << '%' << it->second << ',';
      } else {
        os << "ext:" << operand.getType() << ',';
      }
    }
    if (!bodyOp.getAttrs().empty()) os << bodyOp.getAttrDictionary();
    if (bodyOp.getPropertiesStorageSize() > 0) {
      os << bodyOp.getPropertiesAsAttribute();
    }
    os << ")->(";
    for (Value res : bodyOp.getResults()) {
      unsigned slot = nextSlot++;
      slotMap[res] = slot;
      os << '%' << slot << ':' << res.getType() << ',';
    }
    os << ");";
  }
  os << '}';
}

void emitFusedScalarBodyOps(ImplicitLocOpBuilder& ib, Block& bodyBlock,
                            ArrayRef<std::pair<bool, size_t>> inputOrder,
                            ArrayRef<Value> loadedPolys,
                            ArrayRef<Value> loadedScalars, Value q, Value mu,
                            Value qSq, Value primeIdx, size_t totalLimbs,
                            SmallVectorImpl<Value>& outputs) {
  IRMapping mapping;
  for (auto [argIdx, entry] : llvm::enumerate(inputOrder)) {
    Value loaded =
        entry.first ? loadedPolys[entry.second] : loadedScalars[entry.second];
    mapping.map(bodyBlock.getArgument(argIdx), loaded);
  }

  Type i64Type = ib.getI64Type();
  for (Operation& bodyOp : bodyBlock) {
    if (auto addOp = llvm::dyn_cast<AddModOp>(&bodyOp)) {
      mapping.map(addOp.getResult(),
                  buildAddMod(ib, mapping.lookup(addOp.getLhs()),
                              mapping.lookup(addOp.getRhs()), q));
    } else if (auto subOp = llvm::dyn_cast<SubModOp>(&bodyOp)) {
      mapping.map(subOp.getResult(),
                  buildSubMod(ib, mapping.lookup(subOp.getLhs()),
                              mapping.lookup(subOp.getRhs()), q));
    } else if (auto negOp = llvm::dyn_cast<NegModOp>(&bodyOp)) {
      mapping.map(negOp.getResult(),
                  buildNegMod(ib, mapping.lookup(negOp.getSrc()), q));
    } else if (auto mulOp = llvm::dyn_cast<MulLazyOp>(&bodyOp)) {
      Value lhs64 =
          arith::ExtUIOp::create(ib, i64Type, mapping.lookup(mulOp.getLhs()));
      Value rhs64 =
          arith::ExtUIOp::create(ib, i64Type, mapping.lookup(mulOp.getRhs()));
      mapping.map(mulOp.getResult(), arith::MulIOp::create(ib, lhs64, rhs64));
    } else if (auto addLazy = llvm::dyn_cast<AddLazyOp>(&bodyOp)) {
      mapping.map(addLazy.getResult(),
                  buildAddLazy64(ib, mapping.lookup(addLazy.getLhs()),
                                 mapping.lookup(addLazy.getRhs()), qSq));
    } else if (auto subLazy = llvm::dyn_cast<SubLazyOp>(&bodyOp)) {
      mapping.map(subLazy.getResult(),
                  buildSubLazy64(ib, mapping.lookup(subLazy.getLhs()),
                                 mapping.lookup(subLazy.getRhs()), qSq));
    } else if (auto negLazy = llvm::dyn_cast<NegLazyOp>(&bodyOp)) {
      mapping.map(negLazy.getResult(),
                  buildNegLazy64(ib, mapping.lookup(negLazy.getSrc()), qSq));
    } else if (auto madLazy = llvm::dyn_cast<MadLazyOp>(&bodyOp)) {
      mapping.map(madLazy.getResult(),
                  buildMadLazy64(ib, mapping.lookup(madLazy.getA()),
                                 mapping.lookup(madLazy.getB()),
                                 mapping.lookup(madLazy.getAcc()), qSq));
    } else if (auto pmuLazy = llvm::dyn_cast<PmuLazyOp>(&bodyOp)) {
      Value pmuMemref = getDevicePmuFactorsGlobal(ib, totalLimbs,
                                                  pmuLazy.getAuxLimbIndices());
      Value pmuFactor =
          memref::LoadOp::create(ib, pmuMemref, ValueRange{primeIdx});
      mapping.map(
          pmuLazy.getResult(),
          buildMadLazy64(ib, mapping.lookup(pmuLazy.getPoly()), pmuFactor,
                         mapping.lookup(pmuLazy.getAcc()), qSq));
    } else if (auto redOp = llvm::dyn_cast<BarrettReduceOp>(&bodyOp)) {
      mapping.map(
          redOp.getResult(),
          buildBarrettReduceU64U32(ib, mapping.lookup(redOp.getSrc()), q, mu));
    } else if (auto yieldOp = llvm::dyn_cast<YieldOp>(&bodyOp)) {
      for (Value v : yieldOp.getValues()) {
        outputs.push_back(mapping.lookup(v));
      }
    } else {
      ib.clone(bodyOp, mapping);
    }
  }
}

struct ConvertFusedKernelOp : public OpRewritePattern<FusedKernelOp> {
  using KernelCache = llvm::StringMap<std::string>;

  ConvertFusedKernelOp(MLIRContext* ctx, bool useCacheHints,
                       std::shared_ptr<KernelCache> kernelCache)
      : OpRewritePattern<FusedKernelOp>(ctx),
        useCacheHints_(useCacheHints),
        kernelCache_(std::move(kernelCache)) {}

  LogicalResult matchAndRewrite(FusedKernelOp op,
                                PatternRewriter& rewriter) const override {
    bool needsBarrett = false;
    bool needsPrimesSq = false;
    SmallVector<PmuLazyOp> pmuOps;
    if (failed(scanFusedBodyCapabilities(op.getOperation(), op.getBody(),
                                         needsBarrett, needsPrimesSq,
                                         pmuOps))) {
      return failure();
    }

    auto infoOr = validateLaunchSetup(
        op.getOperation(), op.getOuts().front(), op.getLimbIndices(),
        needsBarrett || needsPrimesSq, /*allowStridedOut=*/true,
        /*allowNonContiguousLimbs=*/true);
    if (failed(infoOr)) return failure();

    for (Value out : op.getOuts()) {
      if (failed(validatePolyMemRef(op.getOperation(), out, infoOr->degree,
                                    "out", /*allowStridedRows=*/true))) {
        return failure();
      }
      if (llvm::cast<MemRefType>(out.getType()).getDimSize(0) !=
          infoOr->outCount) {
        return op.emitOpError("all outs must have matching limb count");
      }
    }

    SmallVector<Value> polyInputs;
    SmallVector<int32_t> polyInputPeriods;
    SmallVector<Value> scalarInputs;
    SmallVector<std::pair<bool, size_t>> inputOrder;
    inputOrder.reserve(op.getInputs().size());

    for (auto [idx, in] : llvm::enumerate(op.getInputs())) {
      int32_t period = op.getInputPeriod(idx);
      auto memTy = llvm::dyn_cast<MemRefType>(in.getType());
      if (!memTy || memTy.getMemorySpace() ||
          memTy.getElementTypeBitWidth() != 32 ||
          memTy.getDimSize(0) != infoOr->outCount) {
        return op.emitOpError(
            "fused_kernel inputs must be i32 memrefs in default memory space "
            "matching outs limb count");
      }
      if (period > 0) {
        if (!llvm::isPowerOf2_32(period) || period > infoOr->degree / 2 ||
            failed(validatePolyMemRef(op.getOperation(), in, 2LL * period,
                                      "periodic_pt",
                                      /*allowStridedRows=*/true))) {
          return op.emitOpError("periodic input shape mismatch");
        }
        inputOrder.emplace_back(true, polyInputs.size());
        polyInputs.push_back(in);
        polyInputPeriods.push_back(period);
      } else if (memTy.getRank() == 2) {
        if (failed(validatePolyMemRef(op.getOperation(), in, infoOr->degree,
                                      "input", /*allowStridedRows=*/true))) {
          return failure();
        }
        inputOrder.emplace_back(true, polyInputs.size());
        polyInputs.push_back(in);
        polyInputPeriods.push_back(0);
      } else {
        if (!memTy.getLayout().isIdentity()) {
          return op.emitOpError("scalar input must have identity layout");
        }
        inputOrder.emplace_back(false, scalarInputs.size());
        scalarInputs.push_back(in);
      }
    }

    SmallVector<std::optional<int32_t>> outTailRotSteps;
    outTailRotSteps.reserve(op.getOuts().size());
    for (unsigned i = 0; i < op.getOuts().size(); ++i) {
      outTailRotSteps.push_back(op.getTailRotStepForOutput(i));
    }

    ModuleOp module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
    for (PmuLazyOp pmu : pmuOps) {
      getOrCreateDevicePmuFactorsGlobal(gpuMod, infoOr->modParams.params,
                                        pmu.getAuxLimbIndices());
    }

    llvm::SmallString<256> sig;
    {
      llvm::raw_svector_ostream os(sig);
      os << "deg=" << infoOr->degree << ";outs=" << op.getOuts().size()
         << ";barrett=" << needsBarrett << ";sq=" << needsPrimesSq
         << ";hints=" << useCacheHints_;
      if (!infoOr->isContiguous) {
        os << ";limbs(" << formatLimbIndicesSuffix(infoOr->limbIndices) << ')';
      }
      os << ";outstr(";
      for (Value out : op.getOuts()) {
        os << (hasUnitRowStride(out, infoOr->degree) ? '0' : '1');
      }
      os << ");in(";
      for (const auto& entry : inputOrder) {
        os << (entry.first ? 'p' : 's') << entry.second << ',';
      }
      os << ");instr(";
      for (size_t i = 0; i < polyInputs.size(); ++i) {
        int64_t expectedDeg = polyInputPeriods[i] > 0
                                  ? 2LL * polyInputPeriods[i]
                                  : infoOr->degree;
        os << (hasUnitRowStride(polyInputs[i], expectedDeg) ? '0' : '1');
      }
      os << ");ev(";
      for (Value in : polyInputs) {
        os << (isLoadEvkMemRef(in) ? '1' : '0');
      }
      os << ");rmp(";
      for (Value in : polyInputs) {
        os << (getRemapableLoadPlainOp(in) ? '1' : '0');
      }
      os << ");rms(";
      for (Value in : scalarInputs) {
        os << (getRemapableLoadPlainOp(in) ? '1' : '0');
      }
      os << ");per(";
      for (int32_t per : polyInputPeriods) os << per << ',';
      DenseMap<int32_t, unsigned> rotStepSlot;
      unsigned nextRotSlot = 0;
      os << ");rot(";
      for (const auto& stepOpt : outTailRotSteps) {
        if (stepOpt) {
          auto [it, inserted] = rotStepSlot.try_emplace(*stepOpt, nextRotSlot);
          if (inserted) ++nextRotSlot;
          os << it->second << ',';
        } else {
          os << "_,";
        }
      }
      os << ")";
      appendFusedBodySignature(os, op.getBody().front());
    }

    std::string kernelName;
    if (kernelCache_) {
      auto it = kernelCache_->find(sig);
      if (it != kernelCache_->end()) {
        kernelName = it->second;
      }
    }
    if (kernelName.empty()) {
      for (size_t idx = 0;; ++idx) {
        kernelName =
            llvm::formatv("cerium_gpu_fused_{0}_deg{1}", idx, infoOr->degree);
        if (!gpuMod.lookupSymbol(kernelName)) break;
      }
      if (kernelCache_) {
        (*kernelCache_)[sig] = kernelName;
      }
    }

    return lowerBarePtrElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName, needsBarrett,
        needsPrimesSq, useCacheHints_, op.getOuts(), polyInputs,
        polyInputPeriods, scalarInputs, outTailRotSteps,
        [&](ImplicitLocOpBuilder& ib, ArrayRef<Value> loadedPolys,
            ArrayRef<Value> loadedScalars, Value q, Value mu, Value qSq,
            Value primeIdx, SmallVectorImpl<Value>& outputs) {
          emitFusedScalarBodyOps(ib, op.getBody().front(), inputOrder,
                                 loadedPolys, loadedScalars, q, mu, qSq,
                                 primeIdx, infoOr->totalLimbs, outputs);
        });
  }

 private:
  bool useCacheHints_;
  std::shared_ptr<KernelCache> kernelCache_;
};

struct ConvertBatchedFusedKernelOp
    : public OpRewritePattern<BatchedFusedKernelOp> {
  using KernelCache = ConvertFusedKernelOp::KernelCache;

  ConvertBatchedFusedKernelOp(MLIRContext* ctx, bool useCacheHints,
                              std::shared_ptr<KernelCache> kernelCache)
      : OpRewritePattern<BatchedFusedKernelOp>(ctx),
        useCacheHints_(useCacheHints),
        kernelCache_(std::move(kernelCache)) {}

  LogicalResult matchAndRewrite(BatchedFusedKernelOp op,
                                PatternRewriter& rewriter) const override {
    if (!op.hasPureBufferSemantics()) {
      return op.emitOpError(
          "requires buffer operands; run --cerium-gpu-bufferize before "
          "--cerium-gpu-to-gpu");
    }
    auto modParams = getModuleParams(op.getOperation());
    if (!modParams) {
      return op.emitOpError("missing cerium_gpu.params on enclosing module");
    }

    bool needsBarrett = false;
    bool needsPrimesSq = false;
    SmallVector<PmuLazyOp> pmuOps;
    if (failed(scanFusedBodyCapabilities(op.getOperation(), op.getBody(),
                                         needsBarrett, needsPrimesSq,
                                         pmuOps))) {
      return failure();
    }

    size_t totalLimbs = modParams->params.getNumLimbs();
    int64_t degree = modParams->degree;
    if (totalLimbs == 0 || totalLimbs >= 1024 || degree <= 0 ||
        !llvm::isPowerOf2_64(static_cast<uint64_t>(degree))) {
      return op.emitOpError("invalid module cerium_gpu.params");
    }
    if (needsBarrett || needsPrimesSq) {
      for (size_t i = 0; i < totalLimbs; ++i) {
        if (!isValidBarrett28BitPrime(modParams->params.getPrimeAt(i))) {
          return op.emitOpError("prime must fit 58-bit Barrett domain");
        }
      }
    }

    size_t G = op.getNumGroups();
    size_t numOuts = static_cast<size_t>(op.getNumOutputsPerOp());
    size_t numIns = static_cast<size_t>(op.getNumInputsPerOp());
    if (G == 0 || G >= 1024 || numOuts == 0 ||
        op.getOuts().size() != G * numOuts ||
        op.getInputs().size() != G * numIns) {
      return op.emitOpError("batched_fused operand counts mismatch");
    }

    // Determine poly vs scalar slots from group 0 and validate all groups.
    SmallVector<size_t> polyInputOrigIdx;
    SmallVector<int32_t> polyInputPeriods;
    SmallVector<size_t> scalarInputOrigIdx;
    SmallVector<std::pair<bool, size_t>> inputOrder;
    inputOrder.reserve(numIns);
    for (size_t k = 0; k < numIns; ++k) {
      int32_t period = op.getInputPeriod(k);
      auto memTy = llvm::dyn_cast<MemRefType>(op.getInputs()[k].getType());
      if (!memTy) return op.emitOpError("expected memref input");
      if (period > 0 || memTy.getRank() == 2) {
        if (period > 0 &&
            (!llvm::isPowerOf2_32(period) || period > degree / 2)) {
          return op.emitOpError("invalid periodic input period");
        }
        inputOrder.emplace_back(true, polyInputOrigIdx.size());
        polyInputOrigIdx.push_back(k);
        polyInputPeriods.push_back(period);
      } else {
        inputOrder.emplace_back(false, scalarInputOrigIdx.size());
        scalarInputOrigIdx.push_back(k);
      }
    }

    size_t numPolyIns = polyInputOrigIdx.size();
    size_t numScalarIns = scalarInputOrigIdx.size();
    SmallVector<bool> outSlotStrided(numOuts, false);
    SmallVector<bool> polyInSlotStrided(numPolyIns, false);
    SmallVector<bool> polyInEvictLast(numPolyIns, false);
    SmallVector<SmallVector<bool>> polyInGroupRemapable(
        numPolyIns, SmallVector<bool>(G, false));
    SmallVector<bool> polyInAnyRemapable(numPolyIns, false);
    SmallVector<bool> polyInAllRemapable(numPolyIns, true);
    SmallVector<SmallVector<bool>> scalarInGroupRemapable(
        numScalarIns, SmallVector<bool>(G, false));
    SmallVector<bool> scalarInAnyRemapable(numScalarIns, false);
    SmallVector<bool> scalarInAllRemapable(numScalarIns, true);

    SmallVector<uint32_t> packedMeta;
    int64_t totalOutLimbs = 0;

    for (size_t g = 0; g < G; ++g) {
      auto limbAttr =
          llvm::dyn_cast<DenseI32ArrayAttr>(op.getLimbIndicesList()[g]);
      if (!limbAttr || limbAttr.empty() || limbAttr.size() >= 1024) {
        return op.emitOpError("invalid limb_indices_list entry");
      }
      int64_t gLimbs = static_cast<int64_t>(limbAttr.size());
      if (totalOutLimbs + gLimbs > 1024) {
        return op.emitOpError("batched_fused total limbs exceeds 1024");
      }
      for (size_t o = 0; o < numOuts; ++o) {
        Value out = op.getOuts()[g * numOuts + o];
        if (failed(validatePolyMemRef(op.getOperation(), out, degree, "out",
                                      /*allowStridedRows=*/true)) ||
            llvm::cast<MemRefType>(out.getType()).getDimSize(0) != gLimbs) {
          return op.emitOpError("batched_fused out shape mismatch");
        }
        outSlotStrided[o] = outSlotStrided[o] || !hasUnitRowStride(out, degree);
      }
      for (size_t pi = 0; pi < numPolyIns; ++pi) {
        size_t origK = polyInputOrigIdx[pi];
        Value in = op.getInputs()[g * numIns + origK];
        int32_t period = polyInputPeriods[pi];
        int64_t expectedDeg = period > 0 ? 2LL * period : degree;
        const char* label = period > 0 ? "periodic_pt" : "input";
        if (failed(validatePolyMemRef(op.getOperation(), in, expectedDeg, label,
                                      /*allowStridedRows=*/true)) ||
            llvm::cast<MemRefType>(in.getType()).getDimSize(0) != gLimbs) {
          return op.emitOpError("batched_fused poly input shape mismatch");
        }
        polyInSlotStrided[pi] =
            polyInSlotStrided[pi] || !hasUnitRowStride(in, expectedDeg);
        polyInEvictLast[pi] = polyInEvictLast[pi] || isLoadEvkMemRef(in);
        bool isRm = (getRemapableLoadPlainOp(in) != nullptr);
        polyInGroupRemapable[pi][g] = isRm;
        polyInAnyRemapable[pi] = polyInAnyRemapable[pi] || isRm;
        polyInAllRemapable[pi] = polyInAllRemapable[pi] && isRm;
      }
      for (size_t si = 0; si < numScalarIns; ++si) {
        size_t origK = scalarInputOrigIdx[si];
        Value in = op.getInputs()[g * numIns + origK];
        auto memTy = llvm::dyn_cast<MemRefType>(in.getType());
        if (!memTy || memTy.getMemorySpace() ||
            memTy.getElementTypeBitWidth() != 32 || memTy.getRank() != 1 ||
            !memTy.getLayout().isIdentity() || memTy.getDimSize(0) != gLimbs) {
          return op.emitOpError("batched_fused scalar input mismatch");
        }
        bool isRm = (getRemapableLoadPlainOp(in) != nullptr);
        scalarInGroupRemapable[si][g] = isRm;
        scalarInAnyRemapable[si] = scalarInAnyRemapable[si] || isRm;
        scalarInAllRemapable[si] = scalarInAllRemapable[si] && isRm;
      }
      for (int64_t l = 0; l < gLimbs; ++l) {
        int32_t pIdx = limbAttr[l];
        if (pIdx < 0 || static_cast<size_t>(pIdx) >= totalLimbs) {
          return op.emitOpError("limb index out of bounds");
        }
        packedMeta.push_back(packBatchMetaEntry(static_cast<uint32_t>(g),
                                                static_cast<uint32_t>(l),
                                                static_cast<uint32_t>(pIdx)));
      }
      totalOutLimbs += gLimbs;
    }

    SmallVector<std::optional<int32_t>> outTailRotSteps;
    SmallVector<int32_t> uniqueRotSteps;
    DenseMap<int32_t, size_t> rotStepToArgOffset;
    outTailRotSteps.reserve(numOuts);
    for (unsigned o = 0; o < numOuts; ++o) {
      std::optional<int32_t> stepOpt = op.getTailRotStepForOutput(o);
      outTailRotSteps.push_back(stepOpt);
      if (stepOpt && !rotStepToArgOffset.contains(*stepOpt)) {
        rotStepToArgOffset[*stepOpt] = uniqueRotSteps.size();
        uniqueRotSteps.push_back(*stepOpt);
      }
    }

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    ModuleOp module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
    getOrCreateDevicePrimesGlobal(gpuMod, modParams->params);
    if (needsBarrett)
      getOrCreateDeviceBarrettMuGlobal(gpuMod, modParams->params);
    if (needsPrimesSq)
      getOrCreateDevicePrimesSqGlobal(gpuMod, modParams->params);
    for (PmuLazyOp pmu : pmuOps) {
      getOrCreateDevicePmuFactorsGlobal(gpuMod, modParams->params,
                                        pmu.getAuxLimbIndices());
    }
    std::string metaSym = getOrCreateUniqueDeviceI32ArrayGlobal(
        gpuMod, "__cerium_batch_meta_", packedMeta);

    llvm::SmallString<256> sig;
    {
      llvm::raw_svector_ostream os(sig);
      os << "batched;G=" << G << ";meta="
         << (StringRef(metaSym).starts_with("__cerium_batch_meta_")
                 ? StringRef(metaSym).drop_front(20)
                 : StringRef(metaSym))
         << ";deg=" << degree << ";outs=" << numOuts
         << ";barrett=" << needsBarrett << ";sq=" << needsPrimesSq
         << ";hints=" << useCacheHints_ << ";outstr(";
      for (bool st : outSlotStrided) os << (st ? '1' : '0');
      os << ");in(";
      for (const auto& entry : inputOrder) {
        os << (entry.first ? 'p' : 's') << entry.second << ',';
      }
      os << ");instr(";
      for (bool st : polyInSlotStrided) os << (st ? '1' : '0');
      os << ");ev(";
      for (bool ev : polyInEvictLast) os << (ev ? '1' : '0');
      os << ");rmp(";
      for (size_t pi = 0; pi < numPolyIns; ++pi) {
        for (size_t g = 0; g < G; ++g) {
          os << (polyInGroupRemapable[pi][g] ? '1' : '0');
        }
      }
      os << ");rms(";
      for (size_t si = 0; si < numScalarIns; ++si) {
        for (size_t g = 0; g < G; ++g) {
          os << (scalarInGroupRemapable[si][g] ? '1' : '0');
        }
      }
      os << ");per(";
      for (int32_t per : polyInputPeriods) os << per << ',';
      DenseMap<int32_t, unsigned> rotStepSlot;
      unsigned nextRotSlot = 0;
      os << ");rot(";
      for (const auto& stepOpt : outTailRotSteps) {
        if (stepOpt) {
          auto [it, inserted] = rotStepSlot.try_emplace(*stepOpt, nextRotSlot);
          if (inserted) ++nextRotSlot;
          os << it->second << ',';
        } else {
          os << "_,";
        }
      }
      os << ")";
      appendFusedBodySignature(os, op.getBody().front());
    }

    std::string kernelName;
    if (kernelCache_) {
      auto it = kernelCache_->find(sig);
      if (it != kernelCache_->end()) kernelName = it->second;
    }
    if (kernelName.empty()) {
      for (size_t idx = 0;; ++idx) {
        kernelName =
            llvm::formatv("cerium_gpu_batched_fused_{0}_deg{1}", idx, degree);
        if (!gpuMod.lookupSymbol(kernelName)) break;
      }
      if (kernelCache_) (*kernelCache_)[sig] = kernelName;
    }

    auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
    Type i64Type = b.getI64Type();
    size_t numRotMaps = uniqueRotSteps.size();
    SmallVector<Type> paramTypes(
        G * (numOuts + numPolyIns + numScalarIns) + numRotMaps, ptrType);
    for (bool st : outSlotStrided) {
      if (st) paramTypes.append(G, i64Type);
    }
    for (bool st : polyInSlotStrided) {
      if (st) paramTypes.append(G, i64Type);
    }
    for (bool rm : polyInAnyRemapable) {
      if (rm) paramTypes.append(G, i64Type);
    }
    for (bool rm : scalarInAnyRemapable) {
      if (rm) paramTypes.append(G, i64Type);
    }

    int64_t blockDimX = std::min<int64_t>(degree, kMaxBlockDimX);
    if (degree % blockDimX != 0) {
      return op.emitOpError("degree not divisible by blockDimX");
    }
    int64_t gridDimX = degree / blockDimX;
    int64_t log2Degree = llvm::Log2_64(static_cast<uint64_t>(degree));

    gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
        gpuMod, kernelName, FunctionType::get(b.getContext(), paramTypes, {}),
        {static_cast<int32_t>(blockDimX), 1, 1},
        [&](OpBuilder& kb, Location loc, Block* entryBlock) {
          ImplicitLocOpBuilder ib(loc, kb);
          Type i32Type = ib.getI32Type();
          Type kI64Type = ib.getI64Type();
          Value bx = arith::IndexCastOp::create(
              ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
          Value byIdx = gpu::BlockIdOp::create(ib, gpu::Dimension::y);
          Value bdim = arith::IndexCastOp::create(
              ib, i32Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
          Value tx = arith::IndexCastOp::create(
              ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
          Value coeff = arith::AddIOp::create(
              ib, arith::MulIOp::create(ib, bx, bdim), tx);
          Value coeff64 = arith::ExtUIOp::create(ib, kI64Type, coeff);

          Value metaMemref =
              getDeviceI32ArrayGlobal(ib, metaSym, packedMeta.size());
          Value packed =
              memref::LoadOp::create(ib, metaMemref, ValueRange{byIdx});
          UnpackedBatchMeta meta = unpackBatchMetaEntry(ib, packed);

          Value localLimb64 =
              arith::ExtUIOp::create(ib, kI64Type, meta.localLimb32);
          Value limbOffset64 = arith::ShLIOp::create(
              ib, localLimb64,
              arith::ConstantIntOp::create(ib, log2Degree, 64));
          Value linearIdx = arith::AddIOp::create(ib, limbOffset64, coeff64);

          Value primesMemref = getDevicePrimesGlobal(ib, totalLimbs);
          Value q = memref::LoadOp::create(ib, primesMemref,
                                           ValueRange{meta.primeIdx});
          Value mu;
          if (needsBarrett) {
            Value muMemref = getDeviceBarrettMuGlobal(ib, totalLimbs);
            mu =
                memref::LoadOp::create(ib, muMemref, ValueRange{meta.primeIdx});
          }
          Value qSq;
          if (needsPrimesSq) {
            Value primesSqMemref = getDevicePrimesSqGlobal(ib, totalLimbs);
            qSq = memref::LoadOp::create(ib, primesSqMemref,
                                         ValueRange{meta.primeIdx});
          }

          size_t argBase = 0;
          SmallVector<Value> outBases(numOuts);
          for (size_t o = 0; o < numOuts; ++o) {
            SmallVector<Value> slice(
                entryBlock->getArguments().begin() + argBase,
                entryBlock->getArguments().begin() + argBase + G);
            outBases[o] = emitSelectByIndex(ib, meta.opIdx32, slice);
            argBase += G;
          }
          SmallVector<Value> polyInBases(numPolyIns);
          for (size_t pi = 0; pi < numPolyIns; ++pi) {
            SmallVector<Value> slice(
                entryBlock->getArguments().begin() + argBase,
                entryBlock->getArguments().begin() + argBase + G);
            polyInBases[pi] = emitSelectByIndex(ib, meta.opIdx32, slice);
            argBase += G;
          }
          SmallVector<Value> scalarInBases(numScalarIns);
          for (size_t si = 0; si < numScalarIns; ++si) {
            SmallVector<Value> slice(
                entryBlock->getArguments().begin() + argBase,
                entryBlock->getArguments().begin() + argBase + G);
            scalarInBases[si] = emitSelectByIndex(ib, meta.opIdx32, slice);
            argBase += G;
          }
          SmallVector<Value> rotDstCoeffs64;
          rotDstCoeffs64.reserve(numRotMaps);
          for (size_t r = 0; r < numRotMaps; ++r) {
            Value rotPtr = entryBlock->getArgument(argBase++);
            Value dstCoeff32 =
                emitLoadU32EvictLast(ib, rotPtr, coeff64, useCacheHints_);
            rotDstCoeffs64.push_back(
                arith::ExtUIOp::create(ib, kI64Type, dstCoeff32));
          }
          SmallVector<Value> outStrides(numOuts);
          for (size_t o = 0; o < numOuts; ++o) {
            if (outSlotStrided[o]) {
              SmallVector<Value> slice(
                  entryBlock->getArguments().begin() + argBase,
                  entryBlock->getArguments().begin() + argBase + G);
              outStrides[o] = emitSelectByIndex(ib, meta.opIdx32, slice);
              argBase += G;
            }
          }
          SmallVector<Value> polyInStrides(numPolyIns);
          for (size_t pi = 0; pi < numPolyIns; ++pi) {
            if (polyInSlotStrided[pi]) {
              SmallVector<Value> slice(
                  entryBlock->getArguments().begin() + argBase,
                  entryBlock->getArguments().begin() + argBase + G);
              polyInStrides[pi] = emitSelectByIndex(ib, meta.opIdx32, slice);
              argBase += G;
            }
          }
          for (size_t pi = 0; pi < numPolyIns; ++pi) {
            if (!polyInAnyRemapable[pi]) continue;
            SmallVector<Value> offSlice(
                entryBlock->getArguments().begin() + argBase,
                entryBlock->getArguments().begin() + argBase + G);
            Value off = emitSelectByIndex(ib, meta.opIdx32, offSlice);
            argBase += G;
            if (polyInAllRemapable[pi]) {
              polyInBases[pi] =
                  resolveDeviceRemapablePtr(ib, polyInBases[pi], off);
            } else {
              SmallVector<Value> flagVals;
              flagVals.reserve(G);
              for (size_t g = 0; g < G; ++g) {
                flagVals.push_back(arith::ConstantIntOp::create(
                    ib, polyInGroupRemapable[pi][g] ? 1 : 0, 32));
              }
              Value isRemap32 = emitSelectByIndex(ib, meta.opIdx32, flagVals);
              polyInBases[pi] =
                  resolveMaybeRemapablePtr(ib, polyInBases[pi], off, isRemap32);
            }
          }
          for (size_t si = 0; si < numScalarIns; ++si) {
            if (!scalarInAnyRemapable[si]) continue;
            SmallVector<Value> offSlice(
                entryBlock->getArguments().begin() + argBase,
                entryBlock->getArguments().begin() + argBase + G);
            Value off = emitSelectByIndex(ib, meta.opIdx32, offSlice);
            argBase += G;
            if (scalarInAllRemapable[si]) {
              scalarInBases[si] =
                  resolveDeviceRemapablePtr(ib, scalarInBases[si], off);
            } else {
              SmallVector<Value> flagVals;
              flagVals.reserve(G);
              for (size_t g = 0; g < G; ++g) {
                flagVals.push_back(arith::ConstantIntOp::create(
                    ib, scalarInGroupRemapable[si][g] ? 1 : 0, 32));
              }
              Value isRemap32 = emitSelectByIndex(ib, meta.opIdx32, flagVals);
              scalarInBases[si] = resolveMaybeRemapablePtr(
                  ib, scalarInBases[si], off, isRemap32);
            }
          }

          SmallVector<Value> loadedPolys;
          loadedPolys.reserve(numPolyIns);
          for (size_t pi = 0; pi < numPolyIns; ++pi) {
            int32_t period = polyInputPeriods[pi];
            Value elemIdx;
            if (period > 0) {
              int64_t log2Period = llvm::Log2_32(period);
              int64_t ptShift = log2Degree - 1 - log2Period;
              int64_t rowShift = 1 + log2Period;
              Value ptLimbOff =
                  polyInSlotStrided[pi]
                      ? Value(arith::MulIOp::create(ib, localLimb64,
                                                    polyInStrides[pi]))
                      : Value(arith::ShLIOp::create(
                            ib, localLimb64,
                            arith::ConstantIntOp::create(ib, rowShift, 64)));
              Value ptCoeff =
                  ptShift > 0
                      ? arith::ShRUIOp::create(
                            ib, coeff64,
                            arith::ConstantIntOp::create(ib, ptShift, 64))
                      : coeff64;
              elemIdx = arith::AddIOp::create(ib, ptLimbOff, ptCoeff);
            } else if (polyInSlotStrided[pi]) {
              Value rowOff =
                  arith::MulIOp::create(ib, localLimb64, polyInStrides[pi]);
              elemIdx = arith::AddIOp::create(ib, rowOff, coeff64);
            } else {
              elemIdx = linearIdx;
            }
            Value loaded =
                polyInEvictLast[pi]
                    ? emitLoadU32EvictLast(ib, polyInBases[pi], elemIdx,
                                           useCacheHints_)
                    : emitLoadU32(ib, polyInBases[pi], elemIdx, useCacheHints_);
            loadedPolys.push_back(loaded);
          }

          SmallVector<Value> loadedScalars;
          loadedScalars.reserve(numScalarIns);
          for (size_t si = 0; si < numScalarIns; ++si) {
            loadedScalars.push_back(
                emitLduU32(ib, scalarInBases[si], localLimb64));
          }

          SmallVector<Value> outVals;
          emitFusedScalarBodyOps(ib, op.getBody().front(), inputOrder,
                                 loadedPolys, loadedScalars, q, mu, qSq,
                                 meta.primeIdx, totalLimbs, outVals);
          for (size_t o = 0; o < numOuts; ++o) {
            Value dstLimbOff = outSlotStrided[o]
                                   ? Value(arith::MulIOp::create(
                                         ib, localLimb64, outStrides[o]))
                                   : limbOffset64;
            Value dstIdx;
            if (o < outTailRotSteps.size() && outTailRotSteps[o].has_value()) {
              Value dstCoeff64 = rotDstCoeffs64[rotStepToArgOffset.lookup(
                  *outTailRotSteps[o])];
              dstIdx = arith::AddIOp::create(ib, dstLimbOff, dstCoeff64);
            } else if (outSlotStrided[o]) {
              dstIdx = arith::AddIOp::create(ib, dstLimbOff, coeff64);
            } else {
              dstIdx = linearIdx;
            }
            emitStoreU32(ib, outBases[o], dstIdx, outVals[o], useCacheHints_);
          }
          gpu::ReturnOp::create(ib);
        });

    SmallVector<Value> launchArgs;
    launchArgs.reserve(paramTypes.size());
    for (size_t o = 0; o < numOuts; ++o) {
      for (size_t g = 0; g < G; ++g) {
        auto ptr = extractMemRefBarePtr(b, op.getOuts()[g * numOuts + o]);
        if (failed(ptr)) return failure();
        launchArgs.push_back(*ptr);
      }
    }
    for (size_t origK : polyInputOrigIdx) {
      for (size_t g = 0; g < G; ++g) {
        auto ptr =
            extractInputHostArg(b, module, op.getInputs()[g * numIns + origK]);
        if (failed(ptr)) return failure();
        launchArgs.push_back(*ptr);
      }
    }
    for (size_t origK : scalarInputOrigIdx) {
      for (size_t g = 0; g < G; ++g) {
        auto ptr =
            extractInputHostArg(b, module, op.getInputs()[g * numIns + origK]);
        if (failed(ptr)) return failure();
        launchArgs.push_back(*ptr);
      }
    }
    for (int32_t step : uniqueRotSteps) {
      launchArgs.push_back(loadHostRotMapPtr(b, module, step));
    }
    for (size_t o = 0; o < numOuts; ++o) {
      if (outSlotStrided[o]) {
        for (size_t g = 0; g < G; ++g) {
          launchArgs.push_back(
              extractMemRefRowStride(b, op.getOuts()[g * numOuts + o]));
        }
      }
    }
    for (size_t pi = 0; pi < numPolyIns; ++pi) {
      if (polyInSlotStrided[pi]) {
        size_t origK = polyInputOrigIdx[pi];
        for (size_t g = 0; g < G; ++g) {
          launchArgs.push_back(
              extractMemRefRowStride(b, op.getInputs()[g * numIns + origK]));
        }
      }
    }
    for (size_t pi = 0; pi < numPolyIns; ++pi) {
      if (!polyInAnyRemapable[pi]) continue;
      size_t origK = polyInputOrigIdx[pi];
      for (size_t g = 0; g < G; ++g) {
        if (LoadPlainOp lp =
                getRemapableLoadPlainOp(op.getInputs()[g * numIns + origK])) {
          launchArgs.push_back(
              loadHostRemapablePlainOffset(b, module, lp.getPlainId()));
        } else {
          launchArgs.push_back(arith::ConstantIntOp::create(b, 0, 64));
        }
      }
    }
    for (size_t si = 0; si < numScalarIns; ++si) {
      if (!scalarInAnyRemapable[si]) continue;
      size_t origK = scalarInputOrigIdx[si];
      for (size_t g = 0; g < G; ++g) {
        if (LoadPlainOp lp =
                getRemapableLoadPlainOp(op.getInputs()[g * numIns + origK])) {
          launchArgs.push_back(
              loadHostRemapablePlainOffset(b, module, lp.getPlainId()));
        } else {
          launchArgs.push_back(arith::ConstantIntOp::create(b, 0, 64));
        }
      }
    }

    Value c1 = arith::ConstantIndexOp::create(b, 1);
    gpu::LaunchFuncOp::create(
        b, op.getLoc(), kernelFunc,
        gpu::KernelDim3{arith::ConstantIndexOp::create(b, gridDimX),
                        arith::ConstantIndexOp::create(b, totalOutLimbs), c1},
        gpu::KernelDim3{arith::ConstantIndexOp::create(b, blockDimX), c1, c1},
        /*dynamicSharedMemorySize=*/Value(), launchArgs);

    rewriter.eraseOp(op);
    return success();
  }

 private:
  bool useCacheHints_;
  std::shared_ptr<KernelCache> kernelCache_;
};

struct ConvertInttOp : public OpRewritePattern<InttOp> {
  ConvertInttOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<InttOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(InttOp op,
                                PatternRewriter& rewriter) const override {
    return lowerInttOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertNttOp : public OpRewritePattern<NttOp> {
  ConvertNttOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<NttOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(NttOp op,
                                PatternRewriter& rewriter) const override {
    return lowerNttOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertSudOp : public OpRewritePattern<SudOp> {
  ConvertSudOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<SudOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(SudOp op,
                                PatternRewriter& rewriter) const override {
    return lowerSudOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBConvOp : public OpRewritePattern<BConvOp> {
  ConvertBConvOp(MLIRContext* ctx, bool useCacheHints, bool useBehzBConv)
      : OpRewritePattern<BConvOp>(ctx),
        useCacheHints_(useCacheHints),
        useBehzBConv_(useBehzBConv) {}
  LogicalResult matchAndRewrite(BConvOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBConvOp(op, rewriter, useCacheHints_, useBehzBConv_);
  }

 private:
  bool useCacheHints_;
  bool useBehzBConv_;
};

struct ConvertRsvOp : public OpRewritePattern<RsvOp> {
  ConvertRsvOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<RsvOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(RsvOp op,
                                PatternRewriter& rewriter) const override {
    return lowerRsvOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertModReduceOp : public OpRewritePattern<ModReduceOp> {
  ConvertModReduceOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<ModReduceOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(ModReduceOp op,
                                PatternRewriter& rewriter) const override {
    return lowerModReduceOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBatchedInttOp : public OpRewritePattern<BatchedInttOp> {
  ConvertBatchedInttOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<BatchedInttOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(BatchedInttOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedInttOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBatchedNttOp : public OpRewritePattern<BatchedNttOp> {
  ConvertBatchedNttOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<BatchedNttOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(BatchedNttOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedNttOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBatchedSudOp : public OpRewritePattern<BatchedSudOp> {
  ConvertBatchedSudOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<BatchedSudOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(BatchedSudOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedSudOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBatchedBConvOp : public OpRewritePattern<BatchedBConvOp> {
  ConvertBatchedBConvOp(MLIRContext* ctx, bool useCacheHints, bool useBehzBConv)
      : OpRewritePattern<BatchedBConvOp>(ctx),
        useCacheHints_(useCacheHints),
        useBehzBConv_(useBehzBConv) {}
  LogicalResult matchAndRewrite(BatchedBConvOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedBConvOp(op, rewriter, useCacheHints_, useBehzBConv_);
  }

 private:
  bool useCacheHints_;
  bool useBehzBConv_;
};

struct ConvertBatchedRsvOp : public OpRewritePattern<BatchedRsvOp> {
  ConvertBatchedRsvOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<BatchedRsvOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(BatchedRsvOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedRsvOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertBatchedModReduceOp : public OpRewritePattern<BatchedModReduceOp> {
  ConvertBatchedModReduceOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<BatchedModReduceOp>(ctx),
        useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(BatchedModReduceOp op,
                                PatternRewriter& rewriter) const override {
    return lowerBatchedModReduceOp(op, rewriter, useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertMadOp : public OpRewritePattern<MadOp> {
  ConvertMadOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<MadOp>(ctx), useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(MadOp op,
                                PatternRewriter& rewriter) const override {
    auto infoOr =
        validateLaunchSetup(op.getOperation(), op.getOut(), op.getLimbIndices(),
                            /*needsBarrett=*/true, /*allowStridedOut=*/true,
                            /*allowNonContiguousLimbs=*/true);
    if (failed(infoOr)) return failure();
    if (failed(validatePolyMemRef(op.getOperation(), op.getA(), infoOr->degree,
                                  "a", /*allowStridedRows=*/true)) ||
        failed(validatePolyMemRef(op.getOperation(), op.getB(), infoOr->degree,
                                  "b", /*allowStridedRows=*/true)) ||
        failed(validatePolyMemRef(op.getOperation(), op.getAcc(),
                                  infoOr->degree, "acc",
                                  /*allowStridedRows=*/true))) {
      return failure();
    }

    std::string kernelName =
        llvm::formatv("cerium_gpu_mad_deg{0}", infoOr->degree).str();
    return lowerBarePtrElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName, /*needsBarrett=*/true,
        /*needsPrimesSq=*/false, useCacheHints_, {op.getOut()},
        {op.getA(), op.getB(), op.getAcc()}, /*polyInputPeriods=*/{},
        /*scalarInputs=*/{}, /*outTailRotSteps=*/{},
        [](ImplicitLocOpBuilder& ib, ArrayRef<Value> polys, ArrayRef<Value>,
           Value q, Value mu, Value, Value, SmallVectorImpl<Value>& outputs) {
          Type i64Type = ib.getI64Type();
          Value a64 = arith::ExtUIOp::create(ib, i64Type, polys[0]);
          Value b64 = arith::ExtUIOp::create(ib, i64Type, polys[1]);
          Value acc64 = arith::ExtUIOp::create(ib, i64Type, polys[2]);
          Value prod = arith::MulIOp::create(ib, a64, b64);
          Value sum = arith::AddIOp::create(ib, prod, acc64);
          outputs.push_back(buildBarrettReduceU64U32(ib, sum, q, mu));
        });
  }

 private:
  bool useCacheHints_;
};

struct ConvertPmuOp : public OpRewritePattern<PmuOp> {
  ConvertPmuOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<PmuOp>(ctx), useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(PmuOp op,
                                PatternRewriter& rewriter) const override {
    auto infoOr =
        validateLaunchSetup(op.getOperation(), op.getOut(), op.getLimbIndices(),
                            /*needsBarrett=*/true, /*allowStridedOut=*/true,
                            /*allowNonContiguousLimbs=*/true);
    if (failed(infoOr)) return failure();
    if (failed(validatePolyMemRef(op.getOperation(), op.getAcc(),
                                  infoOr->degree, "acc",
                                  /*allowStridedRows=*/true)) ||
        failed(validatePolyMemRef(op.getOperation(), op.getPoly(),
                                  infoOr->degree, "poly",
                                  /*allowStridedRows=*/true))) {
      return failure();
    }

    ArrayRef<int32_t> auxLimbs = op.getAuxLimbIndices();
    if (auxLimbs.empty()) {
      return op.emitOpError("aux_limb_indices must be non-empty");
    }

    ModuleOp module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
    getOrCreateDevicePmuFactorsGlobal(gpuMod, infoOr->modParams.params,
                                      auxLimbs);

    std::string kernelName =
        llvm::formatv("cerium_gpu_pmu_deg{0}_aux{1}", infoOr->degree,
                      formatLimbIndicesSuffix(auxLimbs))
            .str();
    size_t totalLimbs = infoOr->totalLimbs;
    SmallVector<int32_t> auxLimbsVec(auxLimbs.begin(), auxLimbs.end());
    return lowerBarePtrElementwise(
        op.getOperation(), rewriter, *infoOr, kernelName, /*needsBarrett=*/true,
        /*needsPrimesSq=*/false, useCacheHints_, {op.getOut()},
        {op.getAcc(), op.getPoly()}, /*polyInputPeriods=*/{},
        /*scalarInputs=*/{}, /*outTailRotSteps=*/{},
        [totalLimbs, auxLimbsVec](ImplicitLocOpBuilder& ib,
                                  ArrayRef<Value> polys, ArrayRef<Value>,
                                  Value q, Value mu, Value, Value primeIdx,
                                  SmallVectorImpl<Value>& outputs) {
          Value pmuMemref =
              getDevicePmuFactorsGlobal(ib, totalLimbs, auxLimbsVec);
          Value pmuFactor =
              memref::LoadOp::create(ib, pmuMemref, ValueRange{primeIdx});
          Type i64Type = ib.getI64Type();
          Value acc64 = arith::ExtUIOp::create(ib, i64Type, polys[0]);
          Value poly64 = arith::ExtUIOp::create(ib, i64Type, polys[1]);
          Value factor64 = arith::ExtUIOp::create(ib, i64Type, pmuFactor);
          Value prod = arith::MulIOp::create(ib, poly64, factor64);
          Value sum = arith::AddIOp::create(ib, prod, acc64);
          outputs.push_back(buildBarrettReduceU64U32(ib, sum, q, mu));
        });
  }

 private:
  bool useCacheHints_;
};

FailureOr<int32_t> resolveEvkLimbOffset(
    Operation* op, std::optional<ArrayRef<int32_t>> evkLimbs,
    int32_t defaultOffset, int64_t expectedCount) {
  if (!evkLimbs) return defaultOffset;
  if (static_cast<int64_t>(evkLimbs->size()) != expectedCount) {
    return op->emitOpError("evk_limb_indices length mismatch"), failure();
  }
  if (evkLimbs->empty()) return defaultOffset;
  int32_t base = (*evkLimbs)[0];
  for (size_t i = 0; i < evkLimbs->size(); ++i) {
    if ((*evkLimbs)[i] != base + static_cast<int32_t>(i)) {
      return op->emitOpError(
                 "evk_limb_indices must form a contiguous range for bare-ptr "
                 "lowering"),
             failure();
    }
  }
  return base;
}

LogicalResult lowerEvkElementwiseOp(
    Operation* op, PatternRewriter& rewriter, Value out, Value src, Value acc,
    int32_t keyKind, std::optional<int32_t> keyLevel, int32_t keyStep,
    int32_t digitIdx, int32_t polyIdx,
    std::optional<ArrayRef<int32_t>> limbIndices,
    std::optional<ArrayRef<int32_t>> evkLimbIndices, bool useCacheHints) {
  bool isMad = static_cast<bool>(acc);
  SmallVector<Value, 2> polyIns = {src};
  if (isMad) polyIns.push_back(acc);

  auto infoOr = validateLaunchSetup(op, out, limbIndices,
                                    /*needsBarrett=*/true);
  if (failed(infoOr)) return failure();
  if (failed(validatePolyMemRef(op, src, infoOr->degree, "src")) ||
      (isMad && failed(validatePolyMemRef(op, acc, infoOr->degree, "acc")))) {
    return failure();
  }

  auto evkOffOr = resolveEvkLimbOffset(op, evkLimbIndices, infoOr->primeOffset,
                                       infoOr->outCount);
  if (failed(evkOffOr)) return failure();

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  ModuleOp module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, infoOr->modParams.params);
  getOrCreateDeviceBarrettMuGlobal(gpuMod, infoOr->modParams.params);

  std::string kernelName =
      llvm::formatv("cerium_gpu_evk_{0}{1}_deg{2}", isMad ? "mad" : "mul",
                    useCacheHints ? "_ch" : "", infoOr->degree)
          .str();
  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  Type i32Type = b.getI32Type();
  // Args: out, src, [acc], evk, primeOffset, evkOffset
  SmallVector<Type> paramTypes =
      isMad ? SmallVector<Type>{ptrType, ptrType, ptrType,
                                ptrType, i32Type, i32Type}
            : SmallVector<Type>{ptrType, ptrType, ptrType, i32Type, i32Type};
  auto kernelType = FunctionType::get(b.getContext(), paramTypes, {});
  SmallVector<int32_t> knownBlockSize = {
      static_cast<int32_t>(infoOr->blockDimX), 1, 1};

  size_t totalLimbs = infoOr->totalLimbs;
  int64_t degree = infoOr->degree;
  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value outPtr = entryBlock->getArgument(0);
        Value srcPtr = entryBlock->getArgument(1);
        Value accPtr = isMad ? entryBlock->getArgument(2) : Value();
        Value evkPtr = entryBlock->getArgument(isMad ? 3 : 2);
        Value primeOffsetArg = entryBlock->getArgument(isMad ? 4 : 3);
        Value evkOffsetArg = entryBlock->getArgument(isMad ? 5 : 4);

        ThreadIndices tidx = emitThreadIndices(ib, primeOffsetArg, degree);
        Value primesMemref = getDevicePrimesGlobal(ib, totalLimbs);
        Value muMemref = getDeviceBarrettMuGlobal(ib, totalLimbs);
        Value q =
            memref::LoadOp::create(ib, primesMemref, ValueRange{tidx.primeIdx});
        Value mu =
            memref::LoadOp::create(ib, muMemref, ValueRange{tidx.primeIdx});

        Type i64Type = ib.getI64Type();
        Value evkLimb = arith::AddIOp::create(ib, tidx.by, evkOffsetArg);
        Value evkLinearIdx = arith::AddIOp::create(
            ib,
            arith::MulIOp::create(ib,
                                  arith::ExtUIOp::create(ib, i64Type, evkLimb),
                                  arith::ConstantIntOp::create(ib, degree, 64)),
            arith::ExtUIOp::create(ib, i64Type, tidx.coeff));

        Value srcVal = emitLoadU32(ib, srcPtr, tidx.linearIdx, useCacheHints);
        Value evkVal =
            emitLoadU32EvictLast(ib, evkPtr, evkLinearIdx, useCacheHints);
        Value res;
        if (isMad) {
          Value accVal = emitLoadU32(ib, accPtr, tidx.linearIdx, useCacheHints);
          Value prod = arith::MulIOp::create(
              ib, arith::ExtUIOp::create(ib, i64Type, srcVal),
              arith::ExtUIOp::create(ib, i64Type, evkVal));
          Value sum = arith::AddIOp::create(
              ib, prod, arith::ExtUIOp::create(ib, i64Type, accVal));
          res = buildBarrettReduceU64U32(ib, sum, q, mu);
        } else {
          res = buildMulMod(ib, srcVal, evkVal, q, mu);
        }
        emitStoreU32(ib, outPtr, tidx.linearIdx, res, useCacheHints);
        gpu::ReturnOp::create(ib);
      });

  auto outPtr = extractMemRefBarePtr(b, out);
  auto srcPtr = extractMemRefBarePtr(b, src);
  if (failed(outPtr) || failed(srcPtr)) return failure();
  Value evkPtr =
      keyLevel.has_value()
          ? loadHostEvkPtrWithLevel(b, module, keyKind, *keyLevel, keyStep,
                                    digitIdx, polyIdx)
          : loadHostEvkPtr(b, module, keyKind, keyStep, digitIdx, polyIdx);
  Value pOff = arith::ConstantIntOp::create(b, infoOr->primeOffset, 32);
  Value eOff = arith::ConstantIntOp::create(b, *evkOffOr, 32);

  SmallVector<Value> args = {*outPtr, *srcPtr};
  if (isMad) {
    auto accPtr = extractMemRefBarePtr(b, acc);
    if (failed(accPtr)) return failure();
    args.push_back(*accPtr);
  }
  args.push_back(evkPtr);
  args.push_back(pOff);
  args.push_back(eOff);
  emitLaunchKernel(b, op->getLoc(), kernelFunc, *infoOr, args);
  rewriter.eraseOp(op);
  return success();
}

struct ConvertEvkMulOp : public OpRewritePattern<EvkMulOp> {
  ConvertEvkMulOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<EvkMulOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(EvkMulOp op,
                                PatternRewriter& rewriter) const override {
    std::optional<int32_t> keyLevel;
    if (auto attr = op.getKeyLevel()) {
      keyLevel = static_cast<int32_t>(*attr);
    }
    return lowerEvkElementwiseOp(
        op.getOperation(), rewriter, op.getOut(), op.getSrc(), /*acc=*/Value(),
        static_cast<int32_t>(op.getKeyKind()), keyLevel,
        static_cast<int32_t>(op.getKeyStep()),
        static_cast<int32_t>(op.getDigitIdx()),
        static_cast<int32_t>(op.getPolyIdx()), op.getLimbIndices(),
        op.getEvkLimbIndices(), useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertEvkMadOp : public OpRewritePattern<EvkMadOp> {
  ConvertEvkMadOp(MLIRContext* ctx, bool useCacheHints)
      : OpRewritePattern<EvkMadOp>(ctx), useCacheHints_(useCacheHints) {}
  LogicalResult matchAndRewrite(EvkMadOp op,
                                PatternRewriter& rewriter) const override {
    std::optional<int32_t> keyLevel;
    if (auto attr = op.getKeyLevel()) {
      keyLevel = static_cast<int32_t>(*attr);
    }
    return lowerEvkElementwiseOp(
        op.getOperation(), rewriter, op.getOut(), op.getSrc(), op.getAcc(),
        static_cast<int32_t>(op.getKeyKind()), keyLevel,
        static_cast<int32_t>(op.getKeyStep()),
        static_cast<int32_t>(op.getDigitIdx()),
        static_cast<int32_t>(op.getPolyIdx()), op.getLimbIndices(),
        op.getEvkLimbIndices(), useCacheHints_);
  }

 private:
  bool useCacheHints_;
};

struct ConvertRotateLimbsOp : public OpRewritePattern<RotateLimbsOp> {
  ConvertRotateLimbsOp(MLIRContext* ctx, bool ceriumCompatAbi,
                       bool useCacheHints)
      : OpRewritePattern<RotateLimbsOp>(ctx),
        ceriumCompatAbi_(ceriumCompatAbi),
        useCacheHints_(useCacheHints) {}

  LogicalResult matchAndRewrite(RotateLimbsOp op,
                                PatternRewriter& rewriter) const override {
    return lowerRotateLimbsOp(op, rewriter, ceriumCompatAbi_, useCacheHints_);
  }

 private:
  bool ceriumCompatAbi_;
  bool useCacheHints_;
};

// StaticMemoryPlannerAnalysis(arenaMode="allocate") runs after
// buildBufferDeallocationPipeline and inserts a `memref.alloc() : memref<Kxi8>`
// arena without a matching `memref.dealloc`. After lowering `memref.alloc` ->
// `gpu.alloc`, insert `gpu.dealloc` before every `func.return` for any
// `gpu.alloc` in the function that has no dealloc and does not escape.
void deallocateUnfreedGpuAllocs(func::FuncOp funcOp) {
  if (funcOp.isExternal() || funcOp.getBody().empty()) return;
  Block& entryBlock = funcOp.getBody().front();
  SmallVector<gpu::AllocOp> unfreed;

  for (Operation& op : entryBlock) {
    auto allocOp = llvm::dyn_cast<gpu::AllocOp>(&op);
    if (!allocOp || allocOp.getAsyncToken()) continue;

    // Transitive alias walk over casts, views, and selects.
    SmallVector<Value> worklist{allocOp.getMemref()};
    DenseSet<Value> visited;
    bool hasDeallocOrEscape = false;
    while (!worklist.empty() && !hasDeallocOrEscape) {
      Value v = worklist.pop_back_val();
      if (!visited.insert(v).second) continue;
      for (Operation* user : v.getUsers()) {
        if (llvm::isa<gpu::DeallocOp, memref::DeallocOp, func::ReturnOp>(
                user)) {
          hasDeallocOrEscape = true;
          break;
        }
        if (llvm::isa<ViewLikeOpInterface, CastOpInterface, arith::SelectOp,
                      UnrealizedConversionCastOp, CallOpInterface>(user)) {
          for (Value res : user->getResults()) {
            if (llvm::isa<BaseMemRefType>(res.getType())) {
              worklist.push_back(res);
            }
          }
        }
      }
    }
    if (!hasDeallocOrEscape) {
      unfreed.push_back(allocOp);
    }
  }

  if (unfreed.empty()) return;

  for (Block& block : funcOp.getBody()) {
    if (block.empty()) continue;
    if (auto retOp = llvm::dyn_cast<func::ReturnOp>(block.getTerminator())) {
      OpBuilder b(retOp);
      for (gpu::AllocOp allocOp : llvm::reverse(unfreed)) {
        gpu::DeallocOp::create(b, retOp.getLoc(), /*asyncToken=*/Type(),
                               /*asyncDependencies=*/ValueRange{},
                               allocOp.getMemref());
      }
    }
  }
}

template <typename LoadOpT>
bool cleanupDeadLoadOps(ModuleOp module, StringRef errMsg) {
  SmallVector<LoadOpT> ops;
  module.walk([&](LoadOpT op) { ops.push_back(op); });
  bool hasLive = false;
  for (LoadOpT op : ops) {
    for (Operation* user : llvm::make_early_inc_range(op->getUsers())) {
      if (auto castOp = llvm::dyn_cast<memref::CastOp>(user)) {
        if (castOp.use_empty()) {
          castOp.erase();
        }
      }
    }
    if (!op.use_empty()) {
      op.emitOpError(errMsg);
      hasLive = true;
    } else {
      op.erase();
    }
  }
  return hasLive;
}

void threadAsyncStreamIntoLaunchOps(ModuleOp module) {
  bool anyFuncHasLaunch = false;
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    if (funcOp.isExternal() || funcOp.getBody().empty()) continue;
    bool hasSyncLaunch = false;
    funcOp.walk([&](gpu::LaunchFuncOp launchOp) {
      if (!launchOp.getAsyncToken() &&
          launchOp.getAsyncDependencies().empty()) {
        hasSyncLaunch = true;
      }
    });
    if (!hasSyncLaunch) continue;

    if (!anyFuncHasLaunch) {
      getOrCreateHostActiveStreamGlobal(module);
      anyFuncHasLaunch = true;
    }

    MLIRContext* ctx = module.getContext();
    ImplicitLocOpBuilder b(funcOp.getLoc(), &funcOp.getBody().front(),
                           funcOp.getBody().front().begin());
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    Value addr = LLVM::AddressOfOp::create(b, ptrTy, kHostActiveStreamPtrName);
    Value streamPtr = LLVM::LoadOp::create(b, ptrTy, addr);
    auto tokTy = gpu::AsyncTokenType::get(ctx);
    Value entryTok =
        UnrealizedConversionCastOp::create(b, tokTy, streamPtr).getResult(0);

    auto getOrCreateStreamSyncFunc = [&]() -> LLVM::LLVMFuncOp {
      if (auto fn =
              module.lookupSymbol<LLVM::LLVMFuncOp>("mgpuStreamSynchronize")) {
        return fn;
      }
      OpBuilder mb(ctx);
      mb.setInsertionPointToEnd(module.getBody());
      auto fnTy =
          LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), {ptrTy});
      return LLVM::LLVMFuncOp::create(mb, funcOp.getLoc(),
                                      "mgpuStreamSynchronize", fnTy);
    };

    bool needsStreamSync = false;
    funcOp.walk([&](Block* block) {
      Value curTok = entryTok;
      for (Operation& op : llvm::make_early_inc_range(*block)) {
        if (auto launchOp = llvm::dyn_cast<gpu::LaunchFuncOp>(&op)) {
          if (launchOp.getAsyncToken() ||
              !launchOp.getAsyncDependencies().empty()) {
            continue;
          }
          OpBuilder lb(launchOp);
          std::optional<gpu::KernelDim3> clusterSize;
          if (launchOp.hasClusterSize()) {
            clusterSize = launchOp.getClusterSizeOperandValues();
          }
          auto newLaunch = gpu::LaunchFuncOp::create(
              lb, launchOp.getLoc(), launchOp.getKernelAttr(),
              launchOp.getGridSizeOperandValues(),
              launchOp.getBlockSizeOperandValues(),
              launchOp.getDynamicSharedMemorySize(),
              launchOp.getKernelOperands(), tokTy, ValueRange{curTok},
              /*asyncObject=*/Value(), clusterSize);
          if (launchOp.getCooperative()) {
            newLaunch.setCooperative(true);
          }
          curTok = newLaunch.getAsyncToken();
          needsStreamSync = true;
          launchOp.erase();
          continue;
        }
        // Synchronize the active non-blocking stream before synchronous
        // gpu.dealloc or synchronous gpu.memcpy sequences so host dealloc/copy
        // cannot race with earlier async kernel launches.
        if (needsStreamSync) {
          bool isSyncDealloc = false;
          if (auto deallocOp = llvm::dyn_cast<gpu::DeallocOp>(&op)) {
            isSyncDealloc = !deallocOp.getAsyncToken() &&
                            deallocOp.getAsyncDependencies().empty();
          }
          bool isSyncWaitStart = false;
          if (auto waitOp = llvm::dyn_cast<gpu::WaitOp>(&op)) {
            isSyncWaitStart = waitOp.getAsyncDependencies().empty();
          }
          if (isSyncDealloc || isSyncWaitStart ||
              llvm::isa<gpu::MemcpyOp>(&op)) {
            OpBuilder sb(&op);
            LLVM::CallOp::create(sb, op.getLoc(), getOrCreateStreamSyncFunc(),
                                 ValueRange{streamPtr});
            needsStreamSync = false;
          }
        }
      }
    });
  }
}

struct CeriumGPUToGPU : public impl::CeriumGPUToGPUBase<CeriumGPUToGPU> {
  using impl::CeriumGPUToGPUBase<CeriumGPUToGPU>::CeriumGPUToGPUBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    bool useCacheHints = emitPtxCacheHints;

    RewritePatternSet patterns(context);
    patterns.add<ConvertElementwisePolyOp<AddOp>>(
        context, "add", /*needsBarrett=*/false, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertElementwisePolyOp<SubOp>>(
        context, "sub", /*needsBarrett=*/false, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertElementwisePolyOp<NegOp>>(
        context, "neg", /*needsBarrett=*/false, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertElementwisePolyOp<MulOp>>(
        context, "mul", /*needsBarrett=*/true, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertElementwisePolyOp<MulPlainOp>>(
        context, "mul_plain", /*needsBarrett=*/true, ceriumCompatAbi,
        useCacheHints);
    patterns.add<ConvertMulScalarOp>(context, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertAddScalarOp>(context, "add_scalar", useCacheHints);
    patterns.add<ConvertSubScalarOp>(context, "sub_scalar", useCacheHints);
    auto fusedKernelCache =
        std::make_shared<ConvertFusedKernelOp::KernelCache>();
    patterns.add<ConvertMulPeriodicOp>(context, useCacheHints);
    patterns.add<ConvertFusedKernelOp>(context, useCacheHints,
                                       fusedKernelCache);
    patterns.add<ConvertBatchedFusedKernelOp>(context, useCacheHints,
                                              fusedKernelCache);
    patterns.add<ConvertBConvOp>(context, useCacheHints, behzBConv);
    patterns.add<ConvertBatchedBConvOp>(context, useCacheHints, behzBConv);
    patterns.add<ConvertInttOp, ConvertNttOp, ConvertSudOp, ConvertRsvOp,
                 ConvertModReduceOp, ConvertBatchedInttOp, ConvertBatchedNttOp,
                 ConvertBatchedSudOp, ConvertBatchedRsvOp,
                 ConvertBatchedModReduceOp, ConvertMadOp, ConvertPmuOp,
                 ConvertEvkMulOp, ConvertEvkMadOp>(context, useCacheHints);
    patterns.add<ConvertRotateLimbsOp>(context, ceriumCompatAbi, useCacheHints);
    patterns.add<ConvertMemRefAllocOp, ConvertMemRefDeallocOp>(context);
    patterns.add<ConvertMemRefCopyOp>(context, useCacheHints);

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect,
                           gpu::GPUDialect, LLVM::LLVMDialect,
                           memref::MemRefDialect>();
    target.addLegalOp<LoadPlainOp, LoadEvkOp>();
    target.addIllegalOp<
        AddOp, SubOp, NegOp, MulOp, MulPlainOp, MulScalarOp, AddScalarOp,
        SubScalarOp, MulPeriodicOp, FusedKernelOp, BatchedFusedKernelOp, InttOp,
        NttOp, SudOp, BConvOp, RsvOp, ModReduceOp, BatchedInttOp, BatchedNttOp,
        BatchedSudOp, BatchedBConvOp, BatchedRsvOp, BatchedModReduceOp, PmuOp,
        MadOp, EvkMulOp, EvkMadOp, RotateLimbsOp>();
    target.addDynamicallyLegalOp<memref::AllocOp, memref::DeallocOp,
                                 memref::CopyOp>([](Operation* op) {
      return op->getParentOfType<gpu::GPUModuleOp>() != nullptr;
    });

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    bool hasLiveLoadPlain = cleanupDeadLoadOps<LoadPlainOp>(
        module,
        "load_plain result has remaining non-kernel uses after "
        "cerium-gpu-to-gpu lowering");
    bool hasLiveLoadEvk = cleanupDeadLoadOps<LoadEvkOp>(
        module,
        "load_evk result has remaining non-kernel uses after "
        "cerium-gpu-to-gpu lowering");
    if (hasLiveLoadPlain || hasLiveLoadEvk) {
      signalPassFailure();
      return;
    }

    module.walk(
        [](func::FuncOp funcOp) { deallocateUnfreedGpuAllocs(funcOp); });

    buildOrUpdateHostRegisterEvkFunc(module);
    buildOrUpdateHostRegisterEvkWithLevelFunc(module);
    buildOrUpdateHostRegisterRotMapFunc(module);
    buildOrUpdateHostRegisterPlainFunc(module);
    buildOrUpdateHostRemapablePoolFuncs(module);

    if (asyncStream) {
      threadAsyncStreamIntoLaunchOps(module);
    }

    module->walk([](ModuleOp m) {
      m->removeAttr(CeriumGPUDialect::kCeriumGpuParamsAttr);
    });
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
