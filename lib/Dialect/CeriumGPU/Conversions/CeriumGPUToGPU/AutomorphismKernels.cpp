#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/AutomorphismKernels.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"      // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                 // from @llvm-project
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

constexpr int64_t kRotateMaxBlockDimX = 256;

bool validatePolyMemRef(Operation* op, Value v, int64_t degree,
                        StringRef role) {
  if (!isContiguousRowMajorPolyMemRef(v, degree)) {
    op->emitOpError("expected contiguous row-major i32 memref<K x ")
        << degree << "> for " << role << ", got " << v.getType();
    return false;
  }
  return true;
}

void emitRotateLaunch(ImplicitLocOpBuilder& b, Location loc,
                      gpu::GPUFuncOp kernelFunc, int64_t gridDimX,
                      int64_t gridDimY, int64_t blockDimX, ValueRange args) {
  Value gx = arith::ConstantIndexOp::create(b, gridDimX);
  Value gy = arith::ConstantIndexOp::create(b, gridDimY);
  Value one = arith::ConstantIndexOp::create(b, 1);
  Value bx = arith::ConstantIndexOp::create(b, blockDimX);
  gpu::LaunchFuncOp::create(b, loc, kernelFunc, gpu::KernelDim3{gx, gy, one},
                            gpu::KernelDim3{bx, one, one},
                            /*dynamicSharedMemorySize=*/Value(), args);
}

Value emitThreadCoeffIndex(ImplicitLocOpBuilder& ib) {
  Type i32Type = ib.getI32Type();
  Value bx = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::x));
  Value bdim = arith::IndexCastOp::create(
      ib, i32Type, gpu::BlockDimOp::create(ib, gpu::Dimension::x));
  Value tx = arith::IndexCastOp::create(
      ib, i32Type, gpu::ThreadIdOp::create(ib, gpu::Dimension::x));
  return arith::AddIOp::create(ib, arith::MulIOp::create(ib, bx, bdim), tx);
}

LogicalResult lowerBarePtrRotateLimbs(RotateLimbsOp op,
                                      PatternRewriter& rewriter,
                                      ModuleOp module,
                                      const ModuleParams& modParams,
                                      int64_t outCount, int64_t blockDimX,
                                      int64_t gridDimX, bool useCacheHints) {
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  int64_t degree = modParams.degree;
  int64_t log2Degree = llvm::Log2_64(degree);
  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  Type i32Type = b.getI32Type();
  Type i64Type = b.getI64Type();

  std::string kernelName = llvm::formatv("cerium_gpu_rotate_limbs{0}_deg{1}",
                                         useCacheHints ? "_ch" : "", degree)
                               .str();
  auto kernelType =
      FunctionType::get(b.getContext(), {ptrType, ptrType, ptrType}, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value outPtr = entryBlock->getArgument(0);
        Value srcPtr = entryBlock->getArgument(1);
        Value rotMapPtr = entryBlock->getArgument(2);

        Value coeff32 = emitThreadCoeffIndex(ib);
        Value by32 = arith::IndexCastOp::create(
            ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::y));
        Value limb64 = arith::ExtUIOp::create(ib, i64Type, by32);
        Value shift = arith::ConstantIntOp::create(ib, log2Degree, 64);
        Value limbOffset64 = arith::ShLIOp::create(ib, limb64, shift);

        Value coeff64 = arith::ExtUIOp::create(ib, i64Type, coeff32);
        Value inIdx64 = arith::AddIOp::create(ib, limbOffset64, coeff64);

        Value val = emitLoadU32(ib, srcPtr, inIdx64, useCacheHints);
        Value dstCoeff32 =
            emitLoadU32EvictLast(ib, rotMapPtr, coeff64, useCacheHints);
        Value dstCoeff64 = arith::ExtUIOp::create(ib, i64Type, dstCoeff32);
        Value outIdx64 = arith::AddIOp::create(ib, limbOffset64, dstCoeff64);
        emitStoreU32(ib, outPtr, outIdx64, val, useCacheHints);
        gpu::ReturnOp::create(ib);
      });

  int32_t rotStep = static_cast<int32_t>(op.getRotStep());
  auto outPtr = extractMemRefBarePtr(b, op.getOut());
  auto srcPtr = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outPtr) || failed(srcPtr)) return failure();
  Value rotMapPtr = loadHostRotMapPtr(b, module, rotStep);

  emitRotateLaunch(b, op.getLoc(), kernelFunc, gridDimX, outCount, blockDimX,
                   ValueRange{*outPtr, *srcPtr, rotMapPtr});
  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerCompatAbiRotateLimbs(RotateLimbsOp op,
                                        PatternRewriter& rewriter,
                                        ModuleOp module,
                                        const ModuleParams& modParams,
                                        int64_t outCount, int64_t blockDimX,
                                        int64_t gridDimX, bool useCacheHints) {
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  int64_t degree = modParams.degree;
  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  Type i32Type = b.getI32Type();
  Type i64Type = b.getI64Type();

  std::string kernelName =
      llvm::formatv("cerium_gpu_rotate_limbs_compat{0}_deg{1}",
                    useCacheHints ? "_ch" : "", degree)
          .str();
  SmallVector<Type, 10> compatParams(10, ptrType);
  auto kernelType = FunctionType::get(b.getContext(), compatParams, {});
  SmallVector<int32_t> knownBlockSize = {static_cast<int32_t>(blockDimX), 1, 1};

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value argsOutputs = entryBlock->getArgument(0);
        Value argsInputs = entryBlock->getArgument(1);
        Value rotateMapArg = entryBlock->getArgument(9);

        Value j32 = arith::IndexCastOp::create(
            ib, i32Type, gpu::BlockIdOp::create(ib, gpu::Dimension::y));
        Value j64 = arith::ExtUIOp::create(ib, i64Type, j32);
        Value zero64 = arith::ConstantIntOp::create(ib, 0, 64);

        Value rotMapPtr = emitLduPtr(ib, rotateMapArg, zero64);
        Value vIn = emitLduPtr(ib, argsInputs, j64);
        Value vOut = emitLduPtr(ib, argsOutputs, j64);

        Value i32Val = emitThreadCoeffIndex(ib);
        Value i64Val = arith::ExtUIOp::create(ib, i64Type, i32Val);

        Value val = emitLoadU32(ib, vIn, i64Val, useCacheHints);
        Value dstCoeff32 =
            emitLoadU32EvictLast(ib, rotMapPtr, i64Val, useCacheHints);
        Value dstCoeff64 = arith::ExtUIOp::create(ib, i64Type, dstCoeff32);
        emitStoreU32(ib, vOut, dstCoeff64, val, useCacheHints);
        gpu::ReturnOp::create(ib);
      });

  auto ptrMemref1D = MemRefType::get({outCount}, i64Type);
  auto rotMapMemref1D = MemRefType::get({1}, i64Type);

  Value hostOutTbl = memref::AllocaOp::create(b, ptrMemref1D);
  Value hostInTbl = memref::AllocaOp::create(b, ptrMemref1D);
  Value hostRotMapTbl = memref::AllocaOp::create(b, rotMapMemref1D);

  auto outBase = extractMemRefBarePtr(b, op.getOut());
  auto srcBase = extractMemRefBarePtr(b, op.getSrc());
  if (failed(outBase) || failed(srcBase)) return failure();
  for (int64_t l = 0; l < outCount; ++l) {
    Value idxL = arith::ConstantIndexOp::create(b, l);
    Value coeffOff = arith::ConstantIntOp::create(b, l * degree, 64);
    Value outL = LLVM::GEPOp::create(b, ptrType, i32Type, *outBase,
                                     ValueRange{coeffOff});
    Value inL = LLVM::GEPOp::create(b, ptrType, i32Type, *srcBase,
                                    ValueRange{coeffOff});
    memref::StoreOp::create(b, LLVM::PtrToIntOp::create(b, i64Type, outL),
                            hostOutTbl, ValueRange{idxL});
    memref::StoreOp::create(b, LLVM::PtrToIntOp::create(b, i64Type, inL),
                            hostInTbl, ValueRange{idxL});
  }

  int32_t rotStep = static_cast<int32_t>(op.getRotStep());
  Value rotMapPtr = loadHostRotMapPtr(b, module, rotStep);
  memref::StoreOp::create(b, LLVM::PtrToIntOp::create(b, i64Type, rotMapPtr),
                          hostRotMapTbl,
                          ValueRange{arith::ConstantIndexOp::create(b, 0)});

  Value devOutTbl = gpu::AllocOp::create(b, ptrMemref1D, Type(), ValueRange{},
                                         ValueRange{}, ValueRange{}, false)
                        .getMemref();
  Value devInTbl = gpu::AllocOp::create(b, ptrMemref1D, Type(), ValueRange{},
                                        ValueRange{}, ValueRange{}, false)
                       .getMemref();
  Value devRotMapTbl =
      gpu::AllocOp::create(b, rotMapMemref1D, Type(), ValueRange{},
                           ValueRange{}, ValueRange{}, false)
          .getMemref();
  emitSyncGpuMemcpy(b, devOutTbl, hostOutTbl);
  emitSyncGpuMemcpy(b, devInTbl, hostInTbl);
  emitSyncGpuMemcpy(b, devRotMapTbl, hostRotMapTbl);

  auto argsOutputsPtr = extractMemRefBarePtr(b, devOutTbl);
  auto argsInputsPtr = extractMemRefBarePtr(b, devInTbl);
  auto rotMapTblPtr = extractMemRefBarePtr(b, devRotMapTbl);
  if (failed(argsOutputsPtr) || failed(argsInputsPtr) || failed(rotMapTblPtr)) {
    return failure();
  }
  Value nullPtr = LLVM::ZeroOp::create(b, ptrType);

  emitRotateLaunch(
      b, op.getLoc(), kernelFunc, gridDimX, outCount, blockDimX,
      ValueRange{*argsOutputsPtr, *argsInputsPtr, nullPtr, nullPtr, nullPtr,
                 nullPtr, nullPtr, nullPtr, nullPtr, *rotMapTblPtr});

  gpu::DeallocOp::create(b, Type(), ValueRange{}, devRotMapTbl);
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devInTbl);
  gpu::DeallocOp::create(b, Type(), ValueRange{}, devOutTbl);
  rewriter.eraseOp(op);
  return success();
}

}  // namespace

LogicalResult lowerRotateLimbsOp(RotateLimbsOp op, PatternRewriter& rewriter,
                                 bool ceriumCompatAbi, bool useCacheHints) {
  auto dstOp = cast<DestinationStyleOpInterface>(op.getOperation());
  if (!dstOp.hasPureBufferSemantics()) {
    return op.emitOpError(
        "requires buffer operands; run --cerium-gpu-bufferize before "
        "--cerium-gpu-to-gpu");
  }

  std::optional<ModuleParams> modParams = getModuleParams(op.getOperation());
  if (!modParams) {
    return op.emitOpError("module missing cerium_gpu.params attribute");
  }

  int64_t degree = modParams->degree;
  if (!llvm::isPowerOf2_64(degree)) {
    return op.emitOpError("degree (") << degree << ") must be a power of 2";
  }

  if (!validatePolyMemRef(op.getOperation(), op.getOut(), degree, "out") ||
      !validatePolyMemRef(op.getOperation(), op.getSrc(), degree, "src")) {
    return failure();
  }

  auto outTy = llvm::cast<MemRefType>(op.getOut().getType());
  auto srcTy = llvm::cast<MemRefType>(op.getSrc().getType());
  int64_t outCount = outTy.getDimSize(0);
  if (outCount <= 0 || outCount != srcTy.getDimSize(0)) {
    return op.emitOpError("expected positive matching limb count, got src=")
           << srcTy.getDimSize(0) << ", out=" << outCount;
  }

  int64_t blockDimX = std::min<int64_t>(kRotateMaxBlockDimX, degree);
  if (degree % blockDimX != 0) {
    return op.emitOpError("degree (")
           << degree << ") must be divisible by block_dim_x (" << blockDimX
           << ")";
  }
  int64_t gridDimX = degree / blockDimX;

  ModuleOp module = op->getParentOfType<ModuleOp>();
  if (ceriumCompatAbi) {
    return lowerCompatAbiRotateLimbs(op, rewriter, module, *modParams, outCount,
                                     blockDimX, gridDimX, useCacheHints);
  }
  return lowerBarePtrRotateLimbs(op, rewriter, module, *modParams, outCount,
                                 blockDimX, gridDimX, useCacheHints);
}

}  // namespace mlir::heir::cerium_gpu
