#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/KernelBuilders.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.h"
#include "lib/Dialect/CheddarGPU/Utils/ConstantTables.h"
#include "lib/Utils/AttributeUtils.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/DLTI/DLTI.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialectDecl.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"              // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"               // from @llvm-project
#include "mlir/include/mlir/Interfaces/DataLayoutInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar_gpu {

std::optional<ModuleParams> getModuleParams(Operation* op) {
  auto params = getAttrFromEnclosingModule<ParamsAttr>(
      op, CheddarGPUDialect::kCheddarGpuParamsAttr);
  if (!params) return std::nullopt;
  uint32_t logN = params.getLogN();
  if (logN >= 63) return std::nullopt;
  return ModuleParams{params, params.getWord(), logN, 1LL << logN};
}

Value castToDynamicFirstDim(OpBuilder& b, Location loc, Value val) {
  auto type = dyn_cast<MemRefType>(val.getType());
  if (!type || type.getRank() == 0 || type.isDynamicDim(0)) {
    return val;
  }
  SmallVector<int64_t> shape(type.getShape());
  shape[0] = ShapedType::kDynamic;
  auto dynamicType = MemRefType::get(shape, type.getElementType(),
                                     type.getLayout(), type.getMemorySpace());
  return memref::CastOp::create(b, loc, dynamicType, val);
}

void attachNvptxDataLayout(gpu::GPUModuleOp gpuMod) {
  if (gpuMod->hasAttr(DLTIDialect::kDataLayoutAttrName)) return;
  MLIRContext* ctx = gpuMod.getContext();
  auto i64Type = IntegerType::get(ctx, 64);
  auto i128Type = IntegerType::get(ctx, 128);
  auto i64Vec2 = VectorType::get({2}, i64Type);
  SmallVector<DataLayoutEntryInterface> entries = {
      DataLayoutEntryAttr::get(
          StringAttr::get(ctx, DLTIDialect::kDataLayoutEndiannessKey),
          StringAttr::get(ctx, DLTIDialect::kDataLayoutEndiannessLittle)),
      DataLayoutEntryAttr::get(
          i64Type,
          DenseIntElementsAttr::get(i64Vec2, ArrayRef<int64_t>{64, 64})),
      DataLayoutEntryAttr::get(
          i128Type,
          DenseIntElementsAttr::get(i64Vec2, ArrayRef<int64_t>{128, 128})),
      DataLayoutEntryAttr::get(
          StringAttr::get(ctx, DLTIDialect::kDataLayoutLegalIntWidthsKey),
          DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>{16, 32, 64})),
      DataLayoutEntryAttr::get(IndexType::get(ctx),
                               IntegerAttr::get(i64Type, 64)),
  };
  gpuMod->setAttr(DLTIDialect::kDataLayoutAttrName,
                  DataLayoutSpecAttr::get(ctx, entries));
}

gpu::GPUModuleOp getOrCreateGpuModule(ModuleOp module, StringRef moduleName) {
  if (auto gpuMod = module.lookupSymbol<gpu::GPUModuleOp>(moduleName)) {
    attachNvptxDataLayout(gpuMod);
    return gpuMod;
  }
  OpBuilder b(&module.getBodyRegion().front(),
              module.getBodyRegion().front().begin());
  auto gpuMod = b.create<gpu::GPUModuleOp>(module.getLoc(), moduleName);
  module->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                  UnitAttr::get(module.getContext()));
  attachNvptxDataLayout(gpuMod);
  return gpuMod;
}

uint64_t computeQInv(uint64_t q, uint32_t word) {
  assert((word == 32 || word == 64) && "word must be 32 or 64");
  assert((q & 1) == 1 && "q must be an odd integer");
  // Hensel / Newton-Raphson lifting for q * inv == 1 (mod 2^64).
  // Starting from 1 bit of precision, 6 iterations cover all 64 bits.
  uint64_t inv = 1;
  for (int i = 0; i < 6; ++i) {
    inv *= 2 - q * inv;
  }
  if (word == 32) {
    return static_cast<uint64_t>(static_cast<uint32_t>(inv));
  }
  return inv;
}

namespace {

Value getDeviceGlobal(ImplicitLocOpBuilder& b, StringRef name, uint32_t word,
                      int64_t totalLimbs) {
  MemRefType memrefType;
  if (auto* parentOp = b.getInsertionBlock()->getParentOp()) {
    if (auto gpuMod = parentOp->getParentOfType<gpu::GPUModuleOp>()) {
      if (auto g = gpuMod.lookupSymbol<memref::GlobalOp>(name)) {
        memrefType = g.getType();
      }
    }
  }
  if (!memrefType) {
    Type intType = IntegerType::get(b.getContext(), word);
    memrefType = MemRefType::get({totalLimbs}, intType);
  }
  return memref::GetGlobalOp::create(b, memrefType, name);
}

Value buildMontReduceParts(ImplicitLocOpBuilder& b, Value lo, Value hi, Value q,
                           Value qInv) {
  Type intType = q.getType();
  Value m = arith::MulIOp::create(b, lo, qInv);
  auto mulMQ = arith::MulSIExtendedOp::create(b, m, q);
  Value t = mulMQ.getHigh();
  Value r = arith::SubIOp::create(b, hi, t);
  Value zero = arith::ConstantIntOp::create(b, intType, 0);
  Value isNeg = arith::CmpIOp::create(b, arith::CmpIPredicate::slt, r, zero);
  Value rPlusQ = arith::AddIOp::create(b, r, q);
  return arith::SelectOp::create(b, isNeg, rPlusQ, r);
}

}  // namespace

memref::GlobalOp getOrCreateDevicePrimesGlobal(gpu::GPUModuleOp gpuMod,
                                               const ParamsAttr& params,
                                               uint32_t word) {
  auto primesGlobal = gpuMod.lookupSymbol<memref::GlobalOp>("__cheddar_primes");
  if (primesGlobal) {
    return primesGlobal;
  }

  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->begin());
  Location loc = gpuMod.getLoc();
  Type intType = IntegerType::get(gpuMod.getContext(), word);
  size_t totalLimbs = params.getNumLimbs();

  DenseElementsAttr primesDense =
      getDevicePrimesConstant(gpuMod.getContext(), params, word);
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(totalLimbs)}, intType);

  return memref::GlobalOp::create(
      b, loc, "__cheddar_primes", b.getStringAttr("private"), memrefType,
      primesDense, /*constant=*/true, /*alignment=*/IntegerAttr());
}

Value getDevicePrimesGlobal(ImplicitLocOpBuilder& b, uint32_t word,
                            size_t totalLimbs) {
  return getDeviceGlobal(b, "__cheddar_primes", word,
                         static_cast<int64_t>(totalLimbs));
}

memref::GlobalOp getOrCreateDeviceQInvGlobal(gpu::GPUModuleOp gpuMod,
                                             const ParamsAttr& params,
                                             uint32_t word) {
  auto qInvGlobal = gpuMod.lookupSymbol<memref::GlobalOp>("__cheddar_q_inv");
  if (qInvGlobal) {
    return qInvGlobal;
  }

  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->begin());
  Location loc = gpuMod.getLoc();
  Type intType = IntegerType::get(gpuMod.getContext(), word);
  size_t totalLimbs = params.getNumLimbs();

  SmallVector<APInt> qInvVec;
  qInvVec.reserve(totalLimbs);
  for (size_t i = 0; i < totalLimbs; ++i) {
    uint64_t q = params.getPrimeAt(i);
    qInvVec.push_back(APInt(word, computeQInv(q, word)));
  }

  auto tensorType =
      RankedTensorType::get({static_cast<int64_t>(totalLimbs)}, intType);
  auto qInvDense = DenseElementsAttr::get(tensorType, qInvVec);
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(totalLimbs)}, intType);

  return memref::GlobalOp::create(
      b, loc, "__cheddar_q_inv", b.getStringAttr("private"), memrefType,
      qInvDense, /*constant=*/true, /*alignment=*/IntegerAttr());
}

Value getDeviceQInvGlobal(ImplicitLocOpBuilder& b, uint32_t word,
                          int64_t totalLimbs) {
  return getDeviceGlobal(b, "__cheddar_q_inv", word, totalLimbs);
}

Value buildMontMulRuntime(ImplicitLocOpBuilder& b, Value a, Value bVal, Value q,
                          Value qInv) {
  assert(a.getType() == bVal.getType() && a.getType() == q.getType() &&
         a.getType() == qInv.getType() &&
         "buildMontMulRuntime operands must have identical integer types");
  auto mulAB = arith::MulSIExtendedOp::create(b, a, bVal);
  return buildMontReduceParts(b, mulAB.getLow(), mulAB.getHigh(), q, qInv);
}

gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock)>
        bodyBuilder) {
  if (auto existing = gpuMod.lookupSymbol<gpu::GPUFuncOp>(kernelName)) {
    return existing;
  }
  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->end());
  Location loc = gpuMod.getLoc();
  auto kernelFunc = b.create<gpu::GPUFuncOp>(loc, kernelName, kernelType);
  kernelFunc.setKernel(true);

  Block* entryBlock = kernelFunc.getBody().empty()
                          ? kernelFunc.addEntryBlock()
                          : &kernelFunc.getBody().front();
  OpBuilder bodyB(entryBlock, entryBlock->begin());
  bodyBuilder(bodyB, loc, entryBlock);

  if (entryBlock->empty() ||
      !entryBlock->back().hasTrait<OpTrait::IsTerminator>()) {
    OpBuilder termB(entryBlock, entryBlock->end());
    termB.create<gpu::ReturnOp>(loc);
  }
  return kernelFunc;
}

void emit1DLaunch(ImplicitLocOpBuilder& b, gpu::GPUFuncOp kernelFunc,
                  int64_t totalThreads, ValueRange launchArgs,
                  int64_t blockDim) {
  assert(blockDim > 0 && totalThreads > 0 && totalThreads % blockDim == 0 &&
         "totalThreads and blockDim must be positive with totalThreads "
         "divisible by blockDim");
  int64_t gridDimX = totalThreads / blockDim;
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value gridX = arith::ConstantIndexOp::create(b, gridDimX);
  Value blockX = arith::ConstantIndexOp::create(b, blockDim);
  gpu::LaunchFuncOp::create(b, kernelFunc, gpu::KernelDim3{gridX, c1, c1},
                            gpu::KernelDim3{blockX, c1, c1},
                            /*dynamicSharedMemorySize=*/Value(), launchArgs);
}

Value buildBitReverse(ImplicitLocOpBuilder& b, Value val, uint32_t numBits) {
  assert(numBits > 0 && numBits <= 32 && "numBits must be in (0, 32]");
  assert(val.getType().isInteger(32) && "val must be i32");
  // Emit `llvm.intr.bitreverse` directly on `i32` so NVPTX selects a single
  // `brev.b32` via `NVPTXTargetLowering` (`ISD::BITREVERSE` legal for i32/i64
  // in llvm/lib/Target/NVPTX/NVPTXISelLowering.cpp) and `BREV_b32`
  // (NVPTXInstrInfo.td).
  //
  // Alternative considered: a target-independent 5-step SWAR bit-reversal in
  // `arith`, relying on `llvm::recognizeBSwapOrBitReverseIdiom`
  // (llvm/lib/Transforms/Utils/Local.cpp, called from
  // `InstCombinerImpl::visitOr` in InstCombineAndOrXor.cpp and
  // `CodeGenPrepare::makeBitReverse` in CodeGenPrepare.cpp) to fold it to
  // `llvm.bitreverse` -> `BREV_b32`. That does not work for the first
  // bit-reversal in `permute`: because `coord.coeff = tid & (degree - 1)` has
  // statically known-zero upper bits (e.g., 16 zero bits for degree 2^16),
  // `recognizeBSwapOrBitReverseIdiom` narrows the idiom to
  // `llvm.bitreverse.i16`, which NVPTX does not mark legal and expands back
  // into 16-bit shift/mask/or PTX instructions.
  Type i32Ty = b.getI32Type();
  Value v = LLVM::BitReverseOp::create(b, i32Ty, val);
  if (numBits < 32) {
    Value alignShift = arith::ConstantIntOp::create(
        b, i32Ty, static_cast<int64_t>(32 - numBits));
    v = arith::ShRUIOp::create(b, v, alignShift);
  }
  return v;
}

}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir
