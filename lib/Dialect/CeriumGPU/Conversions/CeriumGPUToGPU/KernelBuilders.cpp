#include "lib/Dialect/CeriumGPU/Conversions/CeriumGPUToGPU/KernelBuilders.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.h"
#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "lib/Dialect/CeriumGPU/Utils/ConstantTables.h"
#include "lib/Utils/AttributeUtils.h"
#include "llvm/include/llvm/ADT/APInt.h"                   // from @llvm-project
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/Hashing.h"                 // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"               // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/DLTI/DLTI.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMAttrs.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMTypes.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"              // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"                // from @llvm-project
#include "mlir/include/mlir/IR/TypeRange.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/Interfaces/DataLayoutInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir::heir::cerium_gpu {
namespace {

memref::GlobalOp getOrCreateI32GlobalTableFromValues(
    gpu::GPUModuleOp gpuMod, StringRef symbolName, ArrayRef<uint32_t> values) {
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(symbolName)) {
    return existing;
  }
  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->begin());
  MLIRContext* ctx = gpuMod.getContext();
  Type i32Type = IntegerType::get(ctx, 32);

  SmallVector<APInt> entries;
  entries.reserve(values.size());
  for (uint32_t v : values) {
    entries.push_back(APInt(32, v));
  }

  auto tensorType =
      RankedTensorType::get({static_cast<int64_t>(values.size())}, i32Type);
  auto denseAttr = DenseElementsAttr::get(tensorType, entries);
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(values.size())}, i32Type);

  return memref::GlobalOp::create(
      b, gpuMod.getLoc(), symbolName, b.getStringAttr("private"), memrefType,
      denseAttr, /*constant=*/true, /*alignment=*/IntegerAttr());
}

memref::GlobalOp getOrCreateI32GlobalTable(
    gpu::GPUModuleOp gpuMod, StringRef symbolName, ParamsAttr params,
    llvm::function_ref<uint32_t(uint32_t)> entryFn) {
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(symbolName)) {
    return existing;
  }
  SmallVector<uint32_t> values;
  values.reserve(params.getNumLimbs());
  for (size_t i = 0; i < params.getNumLimbs(); ++i) {
    values.push_back(entryFn(params.getPrimeAt(i)));
  }
  return getOrCreateI32GlobalTableFromValues(gpuMod, symbolName, values);
}

std::string getSudFactorsGlobalName(size_t dropIdx) {
  return llvm::formatv("__cerium_sud_factors_drop{0}", dropIdx).str();
}

Value getI32GlobalTable(ImplicitLocOpBuilder& b, StringRef symbolName,
                        size_t totalLimbs) {
  MemRefType memrefType;
  if (auto gpuMod = b.getInsertionBlock()
                        ->getParentOp()
                        ->getParentOfType<gpu::GPUModuleOp>()) {
    if (auto g = gpuMod.lookupSymbol<memref::GlobalOp>(symbolName)) {
      memrefType = g.getType();
    }
  }
  if (!memrefType) {
    memrefType =
        MemRefType::get({static_cast<int64_t>(totalLimbs)}, b.getI32Type());
  }
  return memref::GetGlobalOp::create(b, memrefType, symbolName);
}

Value gepElement(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                 Type elemType) {
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  return LLVM::GEPOp::create(b, ptrTy, elemType, basePtr, ValueRange{elemIdx},
                             LLVM::GEPNoWrapFlags::inbounds);
}

}  // namespace

std::optional<ModuleParams> getModuleParams(Operation* op) {
  auto params = getAttrFromEnclosingModule<ParamsAttr>(
      op, CeriumGPUDialect::kCeriumGpuParamsAttr);
  if (!params) return std::nullopt;
  uint32_t logN = params.getLogN();
  if (logN >= 63) return std::nullopt;
  return ModuleParams{params, logN, 1LL << logN};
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
  auto gpuMod = gpu::GPUModuleOp::create(b, module.getLoc(), moduleName);
  module->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                  UnitAttr::get(module.getContext()));
  attachNvptxDataLayout(gpuMod);
  return gpuMod;
}

memref::GlobalOp getOrCreateDevicePrimesGlobal(gpu::GPUModuleOp gpuMod,
                                               ParamsAttr params) {
  return getOrCreateI32GlobalTable(gpuMod, kDevicePrimesGlobalName, params,
                                   [](uint32_t q) { return q; });
}

Value getDevicePrimesGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs) {
  return getI32GlobalTable(b, kDevicePrimesGlobalName, totalLimbs);
}

memref::GlobalOp getOrCreateDevicePrimesSqGlobal(gpu::GPUModuleOp gpuMod,
                                                 ParamsAttr params) {
  if (auto existing =
          gpuMod.lookupSymbol<memref::GlobalOp>(kDevicePrimesSqGlobalName)) {
    return existing;
  }
  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->begin());
  MLIRContext* ctx = gpuMod.getContext();
  Type i64Type = IntegerType::get(ctx, 64);

  SmallVector<APInt> entries;
  entries.reserve(params.getNumLimbs());
  for (size_t i = 0; i < params.getNumLimbs(); ++i) {
    entries.push_back(APInt(64, computePrimeSquared(params.getPrimeAt(i))));
  }

  auto tensorType = RankedTensorType::get(
      {static_cast<int64_t>(params.getNumLimbs())}, i64Type);
  auto denseAttr = DenseElementsAttr::get(tensorType, entries);
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(params.getNumLimbs())}, i64Type);

  return memref::GlobalOp::create(
      b, gpuMod.getLoc(), kDevicePrimesSqGlobalName, b.getStringAttr("private"),
      memrefType, denseAttr, /*constant=*/true, /*alignment=*/IntegerAttr());
}

Value getDevicePrimesSqGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs) {
  MemRefType memrefType;
  if (auto gpuMod = b.getInsertionBlock()
                        ->getParentOp()
                        ->getParentOfType<gpu::GPUModuleOp>()) {
    if (auto g =
            gpuMod.lookupSymbol<memref::GlobalOp>(kDevicePrimesSqGlobalName)) {
      memrefType = g.getType();
    }
  }
  if (!memrefType) {
    memrefType =
        MemRefType::get({static_cast<int64_t>(totalLimbs)}, b.getI64Type());
  }
  return memref::GetGlobalOp::create(b, memrefType, kDevicePrimesSqGlobalName);
}

memref::GlobalOp getOrCreateDeviceBarrettMuGlobal(gpu::GPUModuleOp gpuMod,
                                                  ParamsAttr params) {
  return getOrCreateI32GlobalTable(
      gpuMod, kDeviceBarrettMuGlobalName, params,
      [](uint32_t q) { return computeBarrettMu(q); });
}

Value getDeviceBarrettMuGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs) {
  return getI32GlobalTable(b, kDeviceBarrettMuGlobalName, totalLimbs);
}

memref::GlobalOp getOrCreateDeviceSudFactorsGlobal(gpu::GPUModuleOp gpuMod,
                                                   ParamsAttr params,
                                                   size_t dropIdx) {
  std::string name = getSudFactorsGlobalName(dropIdx);
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(name)) {
    return existing;
  }
  SmallVector<uint32_t> primes;
  primes.reserve(params.getNumLimbs());
  for (size_t i = 0; i < params.getNumLimbs(); ++i) {
    primes.push_back(params.getPrimeAt(i));
  }
  std::vector<uint32_t> factors = computeSudFactors(primes, dropIdx);
  return getOrCreateI32GlobalTableFromValues(gpuMod, name, factors);
}

Value getDeviceSudFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                size_t dropIdx) {
  return getI32GlobalTable(b, getSudFactorsGlobalName(dropIdx), totalLimbs);
}

void getOrCreateHostTwiddleGlobals(ModuleOp module) {
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  auto zeroAttr = IntegerAttr::get(i64Type, 0);
  OpBuilder b(module.getBody(), module.getBody()->begin());

  if (!module.lookupSymbol(kHostNttTwiddlesPtrName)) {
    LLVM::GlobalOp::create(b, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, kHostNttTwiddlesPtrName,
                           zeroAttr);
  }
  if (!module.lookupSymbol(kHostInttTwiddlesPtrName)) {
    LLVM::GlobalOp::create(b, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, kHostInttTwiddlesPtrName,
                           zeroAttr);
  }
  if (!module.lookupSymbol(kHostSetNttTablesFuncName)) {
    OpBuilder fb(module.getBody(), module.getBody()->end());
    auto fnType = FunctionType::get(ctx, {i64Type, i64Type}, {});
    auto func = func::FuncOp::create(fb, module.getLoc(),
                                     kHostSetNttTablesFuncName, fnType);
    func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
    Block* entry = func.addEntryBlock();
    ImplicitLocOpBuilder ib(module.getLoc(), entry, entry->begin());
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    Value nttAddr =
        LLVM::AddressOfOp::create(ib, ptrTy, kHostNttTwiddlesPtrName);
    LLVM::StoreOp::create(ib, entry->getArgument(0), nttAddr);
    Value inttAddr =
        LLVM::AddressOfOp::create(ib, ptrTy, kHostInttTwiddlesPtrName);
    LLVM::StoreOp::create(ib, entry->getArgument(1), inttAddr);
    func::ReturnOp::create(ib);
  }
}

Value loadHostTwiddlePtr(ImplicitLocOpBuilder& b, ModuleOp module,
                         bool isInverse) {
  getOrCreateHostTwiddleGlobals(module);
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  StringRef symName =
      isInverse ? kHostInttTwiddlesPtrName : kHostNttTwiddlesPtrName;
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  Value raw = LLVM::LoadOp::create(b, b.getI64Type(), addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

std::string formatLimbIndicesSuffix(ArrayRef<int32_t> indices) {
  std::string out;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (i > 0) out.push_back('_');
    out += std::to_string(indices[i]);
  }
  return out;
}

namespace {

std::vector<uint32_t> collectAllPrimes(ParamsAttr params) {
  std::vector<uint32_t> primes;
  primes.reserve(params.getNumLimbs());
  for (size_t i = 0; i < params.getNumLimbs(); ++i) {
    primes.push_back(params.getPrimeAt(i));
  }
  return primes;
}

std::vector<uint32_t> collectIndexedPrimes(ParamsAttr params,
                                           ArrayRef<int32_t> indices) {
  std::vector<uint32_t> primes;
  primes.reserve(indices.size());
  for (int32_t idx : indices) {
    primes.push_back(params.getPrimeAt(static_cast<size_t>(idx)));
  }
  return primes;
}

std::string getMultiSudFactorsGlobalName(ArrayRef<int32_t> divideLimbs) {
  return "__cerium_sud_factors_div" + formatLimbIndicesSuffix(divideLimbs);
}

std::string getPmuFactorsGlobalName(ArrayRef<int32_t> auxLimbs) {
  return "__cerium_pmu_factors_aux" + formatLimbIndicesSuffix(auxLimbs);
}

std::string getBConvSrcTableName(StringRef kind, ArrayRef<int32_t> srcLimbs) {
  return llvm::formatv("__cerium_bconv_src_{0}_s{1}", kind,
                       formatLimbIndicesSuffix(srcLimbs))
      .str();
}

std::string getBConvTableName(StringRef kind, ArrayRef<int32_t> srcLimbs,
                              ArrayRef<int32_t> dstLimbs) {
  return llvm::formatv("__cerium_bconv_{0}_s{1}_d{2}", kind,
                       formatLimbIndicesSuffix(srcLimbs),
                       formatLimbIndicesSuffix(dstLimbs))
      .str();
}

std::string formatEncodedStep(int32_t step) {
  if (step < 0) {
    return llvm::formatv("sm{0}", -static_cast<int64_t>(step)).str();
  }
  return llvm::formatv("s{0}", step).str();
}

bool consumeEncodedStep(StringRef& name, int32_t& step) {
  bool neg = false;
  if (name.consume_front("sm")) {
    neg = true;
  } else if (!name.consume_front("s")) {
    return false;
  }
  uint32_t mag = 0;
  if (name.consumeInteger(10, mag)) return false;
  uint32_t maxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (mag > maxI32 || (neg && mag == 0)) return false;
  step = neg ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
  return true;
}

std::string getHostEvkGlobalName(int32_t keyKind, int32_t keyStep,
                                 int32_t digitIdx, int32_t polyIdx) {
  return llvm::formatv("{0}k{1}_{2}_d{3}_p{4}", kHostEvkPtrPrefix, keyKind,
                       formatEncodedStep(keyStep), digitIdx, polyIdx)
      .str();
}

bool parseHostEvkGlobalName(StringRef name, int32_t& keyKind, int32_t& keyStep,
                            int32_t& digitIdx, int32_t& polyIdx) {
  if (!name.consume_front(kHostEvkPtrPrefix)) return false;
  if (!name.consume_front("k") || name.consumeInteger(10, keyKind))
    return false;
  if (!name.consume_front("_") || !consumeEncodedStep(name, keyStep))
    return false;
  if (!name.consume_front("_d") || name.consumeInteger(10, digitIdx))
    return false;
  if (!name.consume_front("_p") || name.consumeInteger(10, polyIdx))
    return false;
  return name.empty();
}

std::string getHostRotMapGlobalName(int32_t rotStep) {
  return (kHostRotMapPtrPrefix + formatEncodedStep(rotStep)).str();
}

bool parseHostRotMapGlobalName(StringRef name, int32_t& rotStep) {
  if (!name.consume_front(kHostRotMapPtrPrefix)) return false;
  if (!consumeEncodedStep(name, rotStep)) return false;
  return name.empty();
}

std::string getHostEvkWithLevelGlobalName(int32_t keyKind, int32_t keyLevel,
                                          int32_t keyStep, int32_t digitIdx,
                                          int32_t polyIdx) {
  return llvm::formatv("{0}k{1}_l{2}_{3}_d{4}_p{5}", kHostEvkWithLevelPtrPrefix,
                       keyKind, keyLevel, formatEncodedStep(keyStep), digitIdx,
                       polyIdx)
      .str();
}

bool parseHostEvkWithLevelGlobalName(StringRef name, int32_t& keyKind,
                                     int32_t& keyLevel, int32_t& keyStep,
                                     int32_t& digitIdx, int32_t& polyIdx) {
  if (!name.consume_front(kHostEvkWithLevelPtrPrefix)) return false;
  if (!name.consume_front("k") || name.consumeInteger(10, keyKind))
    return false;
  if (!name.consume_front("_l") || name.consumeInteger(10, keyLevel))
    return false;
  if (!name.consume_front("_") || !consumeEncodedStep(name, keyStep))
    return false;
  if (!name.consume_front("_d") || name.consumeInteger(10, digitIdx))
    return false;
  if (!name.consume_front("_p") || name.consumeInteger(10, polyIdx))
    return false;
  return name.empty();
}

std::string getHostPlainGlobalName(int32_t plainId) {
  return llvm::formatv("{0}{1}", kHostPlainPtrPrefix, plainId).str();
}

bool parseHostPlainGlobalName(StringRef name, int32_t& plainId) {
  if (!name.consume_front(kHostPlainPtrPrefix)) return false;
  if (name.consumeInteger(10, plainId)) return false;
  return name.empty();
}

std::string getHostRemapableOffsetGlobalName(int32_t plainId) {
  return llvm::formatv("{0}{1}", kHostRemapableOffsetPrefix, plainId).str();
}

bool parseHostRemapableOffsetGlobalName(StringRef name, int32_t& plainId) {
  if (!name.consume_front(kHostRemapableOffsetPrefix)) return false;
  if (name.consumeInteger(10, plainId)) return false;
  return name.empty();
}

}  // namespace

memref::GlobalOp getOrCreateDeviceMultiSudFactorsGlobal(
    gpu::GPUModuleOp gpuMod, ParamsAttr params, ArrayRef<int32_t> divideLimbs) {
  std::string name = getMultiSudFactorsGlobalName(divideLimbs);
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(name)) {
    return existing;
  }
  std::vector<uint32_t> allPrimes = collectAllPrimes(params);
  std::vector<uint32_t> auxPrimes = collectIndexedPrimes(params, divideLimbs);
  std::vector<uint32_t> factors = computeMultiSudFactors(auxPrimes, allPrimes);
  return getOrCreateI32GlobalTableFromValues(gpuMod, name, factors);
}

Value getDeviceMultiSudFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                     ArrayRef<int32_t> divideLimbs) {
  return getI32GlobalTable(b, getMultiSudFactorsGlobalName(divideLimbs),
                           totalLimbs);
}

memref::GlobalOp getOrCreateDevicePmuFactorsGlobal(gpu::GPUModuleOp gpuMod,
                                                   ParamsAttr params,
                                                   ArrayRef<int32_t> auxLimbs) {
  std::string name = getPmuFactorsGlobalName(auxLimbs);
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(name)) {
    return existing;
  }
  std::vector<uint32_t> allPrimes = collectAllPrimes(params);
  std::vector<uint32_t> auxPrimes = collectIndexedPrimes(params, auxLimbs);
  std::vector<uint32_t> factors = computePmuFactors(auxPrimes, allPrimes);
  return getOrCreateI32GlobalTableFromValues(gpuMod, name, factors);
}

Value getDevicePmuFactorsGlobal(ImplicitLocOpBuilder& b, size_t totalLimbs,
                                ArrayRef<int32_t> auxLimbs) {
  return getI32GlobalTable(b, getPmuFactorsGlobalName(auxLimbs), totalLimbs);
}

void getOrCreateDeviceBConvTables(gpu::GPUModuleOp gpuMod, ParamsAttr params,
                                  ArrayRef<int32_t> srcLimbs,
                                  ArrayRef<int32_t> dstLimbs,
                                  bool useBehzBConv) {
  std::string factorsName = getBConvTableName("factors", srcLimbs, dstLimbs);
  std::string modsName = getBConvTableName("mods", srcLimbs, dstLimbs);
  std::string muName = getBConvTableName("mu", srcLimbs, dstLimbs);
  if (!gpuMod.lookupSymbol<memref::GlobalOp>(factorsName)) {
    std::vector<uint32_t> srcPrimes = collectIndexedPrimes(params, srcLimbs);
    std::vector<uint32_t> dstPrimes = collectIndexedPrimes(params, dstLimbs);
    std::vector<uint32_t> factors =
        useBehzBConv ? computeBehzBConvFactors(srcPrimes, dstPrimes)
                     : computeBConvFactors(srcPrimes, dstPrimes);
    std::vector<uint32_t> dstMu;
    dstMu.reserve(dstPrimes.size());
    for (uint32_t p : dstPrimes) {
      dstMu.push_back(computeBarrettMu(p));
    }
    getOrCreateI32GlobalTableFromValues(gpuMod, factorsName, factors);
    getOrCreateI32GlobalTableFromValues(gpuMod, modsName, dstPrimes);
    getOrCreateI32GlobalTableFromValues(gpuMod, muName, dstMu);
  }
  if (useBehzBConv && srcLimbs.size() > 1) {
    std::string srcInvName = getBConvSrcTableName("inv", srcLimbs);
    if (!gpuMod.lookupSymbol<memref::GlobalOp>(srcInvName)) {
      std::vector<uint32_t> srcPrimes = collectIndexedPrimes(params, srcLimbs);
      std::vector<uint32_t> srcInv = computeBehzBConvInvFactors(srcPrimes);
      std::vector<uint32_t> srcMu;
      srcMu.reserve(srcPrimes.size());
      for (uint32_t p : srcPrimes) {
        srcMu.push_back(computeBarrettMu(p));
      }
      getOrCreateI32GlobalTableFromValues(gpuMod, srcInvName, srcInv);
      getOrCreateI32GlobalTableFromValues(
          gpuMod, getBConvSrcTableName("mods", srcLimbs), srcPrimes);
      getOrCreateI32GlobalTableFromValues(
          gpuMod, getBConvSrcTableName("mu", srcLimbs), srcMu);
    }
  }
}

Value getDeviceBConvFactorsGlobal(ImplicitLocOpBuilder& b,
                                  ArrayRef<int32_t> srcLimbs,
                                  ArrayRef<int32_t> dstLimbs) {
  return getI32GlobalTable(b, getBConvTableName("factors", srcLimbs, dstLimbs),
                           srcLimbs.size() * dstLimbs.size());
}

Value getDeviceBConvModsGlobal(ImplicitLocOpBuilder& b,
                               ArrayRef<int32_t> srcLimbs,
                               ArrayRef<int32_t> dstLimbs) {
  return getI32GlobalTable(b, getBConvTableName("mods", srcLimbs, dstLimbs),
                           dstLimbs.size());
}

Value getDeviceBConvMuGlobal(ImplicitLocOpBuilder& b,
                             ArrayRef<int32_t> srcLimbs,
                             ArrayRef<int32_t> dstLimbs) {
  return getI32GlobalTable(b, getBConvTableName("mu", srcLimbs, dstLimbs),
                           dstLimbs.size());
}

Value getDeviceBConvSrcInvGlobal(ImplicitLocOpBuilder& b,
                                 ArrayRef<int32_t> srcLimbs) {
  return getI32GlobalTable(b, getBConvSrcTableName("inv", srcLimbs),
                           srcLimbs.size());
}

Value getDeviceBConvSrcModsGlobal(ImplicitLocOpBuilder& b,
                                  ArrayRef<int32_t> srcLimbs) {
  return getI32GlobalTable(b, getBConvSrcTableName("mods", srcLimbs),
                           srcLimbs.size());
}

Value getDeviceBConvSrcMuGlobal(ImplicitLocOpBuilder& b,
                                ArrayRef<int32_t> srcLimbs) {
  return getI32GlobalTable(b, getBConvSrcTableName("mu", srcLimbs),
                           srcLimbs.size());
}

Value loadHostEvkPtr(ImplicitLocOpBuilder& b, ModuleOp module, int32_t keyKind,
                     int32_t keyStep, int32_t digitIdx, int32_t polyIdx) {
  std::string symName =
      getHostEvkGlobalName(keyKind, keyStep, digitIdx, polyIdx);
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(symName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, symName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  Value raw = LLVM::LoadOp::create(b, i64Type, addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

void buildOrUpdateHostRegisterEvkFunc(ModuleOp module) {
  struct EvkEntry {
    StringRef symName;
    int32_t keyKind;
    int32_t keyStep;
    int32_t digitIdx;
    int32_t polyIdx;
  };
  SmallVector<EvkEntry> entries;
  for (LLVM::GlobalOp g : module.getOps<LLVM::GlobalOp>()) {
    int32_t k = 0, s = 0, d = 0, p = 0;
    if (parseHostEvkGlobalName(g.getSymName(), k, s, d, p)) {
      entries.push_back({g.getSymName(), k, s, d, p});
    }
  }
  if (entries.empty()) return;

  if (auto old = module.lookupSymbol<func::FuncOp>(kHostRegisterEvkFuncName)) {
    old.erase();
  }

  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);
  Type i64Type = IntegerType::get(ctx, 64);
  auto fnType =
      FunctionType::get(ctx, {i32Type, i32Type, i32Type, i32Type, i64Type}, {});
  OpBuilder fb(module.getBody(), module.getBody()->end());
  auto func = func::FuncOp::create(fb, module.getLoc(),
                                   kHostRegisterEvkFuncName, fnType);
  func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  Block* entry = func.addEntryBlock();
  Value argKind = entry->getArgument(0);
  Value argStep = entry->getArgument(1);
  Value argDigit = entry->getArgument(2);
  Value argPoly = entry->getArgument(3);
  Value argPtr = entry->getArgument(4);

  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Location loc = module.getLoc();
  Block* curCheck = entry;
  for (size_t idx = 0; idx < entries.size(); ++idx) {
    const EvkEntry& e = entries[idx];
    Block* storeBlock = func.addBlock();
    Block* nextBlock = func.addBlock();

    ImplicitLocOpBuilder ib(loc, curCheck, curCheck->end());
    Value eqK =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argKind,
                              arith::ConstantIntOp::create(ib, e.keyKind, 32));
    Value eqS =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argStep,
                              arith::ConstantIntOp::create(ib, e.keyStep, 32));
    Value eqD =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argDigit,
                              arith::ConstantIntOp::create(ib, e.digitIdx, 32));
    Value eqP =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argPoly,
                              arith::ConstantIntOp::create(ib, e.polyIdx, 32));
    Value match = arith::AndIOp::create(ib, arith::AndIOp::create(ib, eqK, eqS),
                                        arith::AndIOp::create(ib, eqD, eqP));
    LLVM::CondBrOp::create(ib, match, storeBlock, nextBlock);

    ib.setInsertionPointToStart(storeBlock);
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, e.symName);
    LLVM::StoreOp::create(ib, argPtr, addr);
    func::ReturnOp::create(ib);

    curCheck = nextBlock;
  }

  ImplicitLocOpBuilder eb(loc, curCheck, curCheck->end());
  func::ReturnOp::create(eb);
}

Value loadHostRotMapPtr(ImplicitLocOpBuilder& b, ModuleOp module,
                        int32_t rotStep) {
  std::string symName = getHostRotMapGlobalName(rotStep);
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(symName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, symName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  Value raw = LLVM::LoadOp::create(b, i64Type, addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

void buildOrUpdateHostRegisterRotMapFunc(ModuleOp module) {
  struct RotMapEntry {
    StringRef symName;
    int32_t rotStep;
  };
  SmallVector<RotMapEntry> entries;
  for (LLVM::GlobalOp g : module.getOps<LLVM::GlobalOp>()) {
    int32_t step = 0;
    if (parseHostRotMapGlobalName(g.getSymName(), step)) {
      entries.push_back({g.getSymName(), step});
    }
  }
  if (entries.empty()) return;

  if (auto old =
          module.lookupSymbol<func::FuncOp>(kHostRegisterRotMapFuncName)) {
    old.erase();
  }

  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);
  Type i64Type = IntegerType::get(ctx, 64);
  auto fnType = FunctionType::get(ctx, {i32Type, i64Type}, {});
  OpBuilder fb(module.getBody(), module.getBody()->end());
  auto func = func::FuncOp::create(fb, module.getLoc(),
                                   kHostRegisterRotMapFuncName, fnType);
  func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  Block* entry = func.addEntryBlock();
  Value argStep = entry->getArgument(0);
  Value argPtr = entry->getArgument(1);

  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Location loc = module.getLoc();
  Block* curCheck = entry;
  for (const RotMapEntry& e : entries) {
    Block* storeBlock = func.addBlock();
    Block* nextBlock = func.addBlock();

    ImplicitLocOpBuilder ib(loc, curCheck, curCheck->end());
    Value eqStep =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argStep,
                              arith::ConstantIntOp::create(ib, e.rotStep, 32));
    LLVM::CondBrOp::create(ib, eqStep, storeBlock, nextBlock);

    ib.setInsertionPointToStart(storeBlock);
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, e.symName);
    LLVM::StoreOp::create(ib, argPtr, addr);
    func::ReturnOp::create(ib);

    curCheck = nextBlock;
  }

  ImplicitLocOpBuilder eb(loc, curCheck, curCheck->end());
  func::ReturnOp::create(eb);
}

Value loadHostEvkPtrWithLevel(ImplicitLocOpBuilder& b, ModuleOp module,
                              int32_t keyKind, int32_t keyLevel,
                              int32_t keyStep, int32_t digitIdx,
                              int32_t polyIdx) {
  std::string symName = getHostEvkWithLevelGlobalName(
      keyKind, keyLevel, keyStep, digitIdx, polyIdx);
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(symName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, symName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  Value raw = LLVM::LoadOp::create(b, i64Type, addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

void buildOrUpdateHostRegisterEvkWithLevelFunc(ModuleOp module) {
  struct EvkEntry {
    StringRef symName;
    int32_t keyKind;
    int32_t keyLevel;
    int32_t keyStep;
    int32_t digitIdx;
    int32_t polyIdx;
  };
  SmallVector<EvkEntry> entries;
  for (LLVM::GlobalOp g : module.getOps<LLVM::GlobalOp>()) {
    int32_t k = 0, l = 0, s = 0, d = 0, p = 0;
    if (parseHostEvkWithLevelGlobalName(g.getSymName(), k, l, s, d, p)) {
      entries.push_back({g.getSymName(), k, l, s, d, p});
    }
  }
  if (entries.empty()) return;

  if (auto old = module.lookupSymbol<func::FuncOp>(
          kHostRegisterEvkWithLevelFuncName)) {
    old.erase();
  }

  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);
  Type i64Type = IntegerType::get(ctx, 64);
  auto fnType = FunctionType::get(
      ctx, {i32Type, i32Type, i32Type, i32Type, i32Type, i64Type}, {});
  OpBuilder fb(module.getBody(), module.getBody()->end());
  auto func = func::FuncOp::create(fb, module.getLoc(),
                                   kHostRegisterEvkWithLevelFuncName, fnType);
  func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  Block* entry = func.addEntryBlock();
  Value argKind = entry->getArgument(0);
  Value argLevel = entry->getArgument(1);
  Value argStep = entry->getArgument(2);
  Value argDigit = entry->getArgument(3);
  Value argPoly = entry->getArgument(4);
  Value argPtr = entry->getArgument(5);

  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Location loc = module.getLoc();
  Block* curCheck = entry;
  for (const EvkEntry& e : entries) {
    Block* storeBlock = func.addBlock();
    Block* nextBlock = func.addBlock();

    ImplicitLocOpBuilder ib(loc, curCheck, curCheck->end());
    Value eqK =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argKind,
                              arith::ConstantIntOp::create(ib, e.keyKind, 32));
    Value eqL =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argLevel,
                              arith::ConstantIntOp::create(ib, e.keyLevel, 32));
    Value eqS =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argStep,
                              arith::ConstantIntOp::create(ib, e.keyStep, 32));
    Value eqD =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argDigit,
                              arith::ConstantIntOp::create(ib, e.digitIdx, 32));
    Value eqP =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argPoly,
                              arith::ConstantIntOp::create(ib, e.polyIdx, 32));
    Value match1 =
        arith::AndIOp::create(ib, arith::AndIOp::create(ib, eqK, eqL), eqS);
    Value match2 = arith::AndIOp::create(ib, eqD, eqP);
    Value match = arith::AndIOp::create(ib, match1, match2);
    LLVM::CondBrOp::create(ib, match, storeBlock, nextBlock);

    ib.setInsertionPointToStart(storeBlock);
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, e.symName);
    LLVM::StoreOp::create(ib, argPtr, addr);
    func::ReturnOp::create(ib);

    curCheck = nextBlock;
  }

  ImplicitLocOpBuilder eb(loc, curCheck, curCheck->end());
  func::ReturnOp::create(eb);
}

Value loadHostPlainPtr(ImplicitLocOpBuilder& b, ModuleOp module,
                       int32_t plainId) {
  std::string symName = getHostPlainGlobalName(plainId);
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(symName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, symName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  Value raw = LLVM::LoadOp::create(b, i64Type, addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

void buildOrUpdateHostRegisterPlainFunc(ModuleOp module) {
  struct PlainEntry {
    StringRef symName;
    int32_t plainId;
  };
  SmallVector<PlainEntry> entries;
  for (LLVM::GlobalOp g : module.getOps<LLVM::GlobalOp>()) {
    int32_t id = 0;
    if (parseHostPlainGlobalName(g.getSymName(), id)) {
      entries.push_back({g.getSymName(), id});
    }
  }
  if (entries.empty()) return;

  if (auto old =
          module.lookupSymbol<func::FuncOp>(kHostRegisterPlainFuncName)) {
    old.erase();
  }

  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);
  Type i64Type = IntegerType::get(ctx, 64);
  auto fnType = FunctionType::get(ctx, {i32Type, i64Type}, {});
  OpBuilder fb(module.getBody(), module.getBody()->end());
  auto func = func::FuncOp::create(fb, module.getLoc(),
                                   kHostRegisterPlainFuncName, fnType);
  func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  Block* entry = func.addEntryBlock();
  Value argId = entry->getArgument(0);
  Value argPtr = entry->getArgument(1);

  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Location loc = module.getLoc();
  Block* curCheck = entry;
  for (const PlainEntry& e : entries) {
    Block* storeBlock = func.addBlock();
    Block* nextBlock = func.addBlock();

    ImplicitLocOpBuilder ib(loc, curCheck, curCheck->end());
    Value eqId =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argId,
                              arith::ConstantIntOp::create(ib, e.plainId, 32));
    LLVM::CondBrOp::create(ib, eqId, storeBlock, nextBlock);

    ib.setInsertionPointToStart(storeBlock);
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, e.symName);
    LLVM::StoreOp::create(ib, argPtr, addr);
    func::ReturnOp::create(ib);

    curCheck = nextBlock;
  }

  ImplicitLocOpBuilder eb(loc, curCheck, curCheck->end());
  func::ReturnOp::create(eb);
}

void getOrCreateHostActiveStreamGlobal(ModuleOp module) {
  MLIRContext* ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  if (!module.lookupSymbol(kHostActiveStreamPtrName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    auto g = LLVM::GlobalOp::create(
        gb, module.getLoc(), ptrTy, /*isConstant=*/false,
        LLVM::Linkage::Internal, kHostActiveStreamPtrName, Attribute());
    Block* initBlock = gb.createBlock(&g.getInitializerRegion());
    ImplicitLocOpBuilder ib(module.getLoc(), initBlock, initBlock->begin());
    Value nullPtr = LLVM::ZeroOp::create(ib, ptrTy);
    LLVM::ReturnOp::create(ib, nullPtr);
  }
  if (!module.lookupSymbol(kHostSetStreamFuncName)) {
    Type i64Type = IntegerType::get(ctx, 64);
    OpBuilder fb(module.getBody(), module.getBody()->end());
    auto fnType = FunctionType::get(ctx, {i64Type}, {});
    auto func = func::FuncOp::create(fb, module.getLoc(),
                                     kHostSetStreamFuncName, fnType);
    func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
    Block* entry = func.addEntryBlock();
    ImplicitLocOpBuilder ib(module.getLoc(), entry, entry->begin());
    Value ptr = LLVM::IntToPtrOp::create(ib, ptrTy, entry->getArgument(0));
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, kHostActiveStreamPtrName);
    LLVM::StoreOp::create(ib, ptr, addr);
    func::ReturnOp::create(ib);
  }
}

Value loadHostRemapablePoolSlotPtr(ImplicitLocOpBuilder& b, ModuleOp module) {
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(kHostRemapablePoolSlotName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, kHostRemapablePoolSlotName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, kHostRemapablePoolSlotName);
  Value raw = LLVM::LoadOp::create(b, i64Type, addr);
  return LLVM::IntToPtrOp::create(b, ptrTy, raw);
}

Value loadHostRemapablePlainOffset(ImplicitLocOpBuilder& b, ModuleOp module,
                                   int32_t plainId) {
  std::string symName = getHostRemapableOffsetGlobalName(plainId);
  MLIRContext* ctx = module.getContext();
  Type i64Type = IntegerType::get(ctx, 64);
  if (!module.lookupSymbol(symName)) {
    OpBuilder gb(module.getBody(), module.getBody()->begin());
    LLVM::GlobalOp::create(gb, module.getLoc(), i64Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, symName,
                           IntegerAttr::get(i64Type, 0));
  }
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value addr = LLVM::AddressOfOp::create(b, ptrTy, symName);
  return LLVM::LoadOp::create(b, i64Type, addr);
}

void buildOrUpdateHostRemapablePoolFuncs(ModuleOp module) {
  MLIRContext* ctx = module.getContext();
  Type i32Type = IntegerType::get(ctx, 32);
  Type i64Type = IntegerType::get(ctx, 64);
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Location loc = module.getLoc();

  if (module.lookupSymbol(kHostRemapablePoolSlotName)) {
    if (auto old = module.lookupSymbol<func::FuncOp>(
            kHostSetRemapablePoolSlotFuncName)) {
      old.erase();
    }
    OpBuilder fb(module.getBody(), module.getBody()->end());
    auto fnType = FunctionType::get(ctx, {i64Type}, {});
    auto func = func::FuncOp::create(fb, loc, kHostSetRemapablePoolSlotFuncName,
                                     fnType);
    func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
    Block* entry = func.addEntryBlock();
    ImplicitLocOpBuilder ib(loc, entry, entry->begin());
    Value addr =
        LLVM::AddressOfOp::create(ib, ptrTy, kHostRemapablePoolSlotName);
    LLVM::StoreOp::create(ib, entry->getArgument(0), addr);
    func::ReturnOp::create(ib);
  }

  struct OffsetEntry {
    StringRef symName;
    int32_t plainId;
  };
  SmallVector<OffsetEntry> entries;
  for (LLVM::GlobalOp g : module.getOps<LLVM::GlobalOp>()) {
    int32_t id = 0;
    if (parseHostRemapableOffsetGlobalName(g.getSymName(), id)) {
      entries.push_back({g.getSymName(), id});
    }
  }
  if (entries.empty()) return;

  if (auto old = module.lookupSymbol<func::FuncOp>(
          kHostRegisterRemapablePlainOffsetFuncName)) {
    old.erase();
  }

  auto fnType = FunctionType::get(ctx, {i32Type, i64Type}, {});
  OpBuilder fb(module.getBody(), module.getBody()->end());
  auto func = func::FuncOp::create(
      fb, loc, kHostRegisterRemapablePlainOffsetFuncName, fnType);
  func->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  Block* entry = func.addEntryBlock();
  Value argId = entry->getArgument(0);
  Value argOffset = entry->getArgument(1);

  Block* curCheck = entry;
  for (const OffsetEntry& e : entries) {
    Block* storeBlock = func.addBlock();
    Block* nextBlock = func.addBlock();

    ImplicitLocOpBuilder ib(loc, curCheck, curCheck->end());
    Value eqId =
        arith::CmpIOp::create(ib, arith::CmpIPredicate::eq, argId,
                              arith::ConstantIntOp::create(ib, e.plainId, 32));
    LLVM::CondBrOp::create(ib, eqId, storeBlock, nextBlock);

    ib.setInsertionPointToStart(storeBlock);
    Value addr = LLVM::AddressOfOp::create(ib, ptrTy, e.symName);
    LLVM::StoreOp::create(ib, argOffset, addr);
    func::ReturnOp::create(ib);

    curCheck = nextBlock;
  }

  ImplicitLocOpBuilder eb(loc, curCheck, curCheck->end());
  func::ReturnOp::create(eb);
}

gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    ArrayRef<int32_t> knownBlockSize,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock,
                            gpu::GPUFuncOp kernelFunc)>
        bodyBuilder) {
  if (auto existing = gpuMod.lookupSymbol<gpu::GPUFuncOp>(kernelName)) {
    return existing;
  }
  OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->end());
  Location loc = gpuMod.getLoc();
  auto kernelFunc = gpu::GPUFuncOp::create(b, loc, kernelName, kernelType);
  kernelFunc.setKernel(true);
  if (!knownBlockSize.empty()) {
    kernelFunc.setKnownBlockSizeAttr(b.getDenseI32ArrayAttr(knownBlockSize));
  }

  Block* entryBlock = kernelFunc.getBody().empty()
                          ? kernelFunc.addEntryBlock()
                          : &kernelFunc.getBody().front();
  OpBuilder bodyB(entryBlock, entryBlock->begin());
  bodyBuilder(bodyB, loc, entryBlock, kernelFunc);

  if (entryBlock->empty() ||
      !entryBlock->back().hasTrait<OpTrait::IsTerminator>()) {
    OpBuilder termB(entryBlock, entryBlock->end());
    gpu::ReturnOp::create(termB, loc);
  }
  return kernelFunc;
}

gpu::GPUFuncOp getOrCreateKernel(
    gpu::GPUModuleOp gpuMod, StringRef kernelName, FunctionType kernelType,
    ArrayRef<int32_t> knownBlockSize,
    llvm::function_ref<void(OpBuilder& b, Location loc, Block* entryBlock)>
        bodyBuilder) {
  return getOrCreateKernel(
      gpuMod, kernelName, kernelType, knownBlockSize,
      [&](OpBuilder& b, Location loc, Block* entryBlock, gpu::GPUFuncOp) {
        bodyBuilder(b, loc, entryBlock);
      });
}

static Value peelMemRefCasts(Value memrefVal) {
  while (auto castOp = memrefVal.getDefiningOp<memref::CastOp>()) {
    memrefVal = castOp.getSource();
  }
  return memrefVal;
}

bool isContiguousRowMajorPolyMemRef(Value memrefVal, int64_t expectedDegree,
                                    unsigned expectedBitWidth,
                                    bool allowStridedRows) {
  if (!memrefVal) return false;
  auto memrefTy =
      llvm::dyn_cast<MemRefType>(peelMemRefCasts(memrefVal).getType());
  if (!memrefTy || memrefTy.getRank() != 2 ||
      memrefTy.getElementTypeBitWidth() != expectedBitWidth ||
      memrefTy.getMemorySpace()) {
    return false;
  }
  if (expectedDegree >= 0 && memrefTy.getDimSize(1) != expectedDegree) {
    return false;
  }
  if (memrefTy.getLayout().isIdentity()) {
    return true;
  }
  if (auto strided = llvm::dyn_cast<StridedLayoutAttr>(memrefTy.getLayout())) {
    ArrayRef<int64_t> strides = strided.getStrides();
    if (strides.size() != 2) return false;
    if (ShapedType::isDynamic(strides[1]) || strides[1] != 1) return false;
    if (memrefTy.getDimSize(0) == 1) return true;
    int64_t degree = memrefTy.getDimSize(1);
    if (ShapedType::isDynamic(strides[0])) return allowStridedRows;
    return allowStridedRows ? strides[0] >= degree : strides[0] == degree;
  }
  return false;
}

void emitSyncGpuMemcpy(ImplicitLocOpBuilder& b, Value dst, Value src) {
  auto tokenTy = gpu::AsyncTokenType::get(b.getContext());
  Value tok0 = gpu::WaitOp::create(b, tokenTy, ValueRange{}).getAsyncToken();
  Value tok1 = gpu::MemcpyOp::create(b, tokenTy, ValueRange{tok0}, dst, src)
                   .getAsyncToken();
  gpu::WaitOp::create(b, Type(), ValueRange{tok1});
}

bool hasUnitRowStride(Value memrefVal, int64_t expectedDegree) {
  auto memrefTy =
      llvm::dyn_cast<MemRefType>(peelMemRefCasts(memrefVal).getType());
  if (!memrefTy) return false;
  if (memrefTy.getLayout().isIdentity()) return true;
  if (auto strided = llvm::dyn_cast<StridedLayoutAttr>(memrefTy.getLayout())) {
    ArrayRef<int64_t> strides = strided.getStrides();
    if (strides.size() != 2) return false;
    if (memrefTy.getDimSize(0) == 1) return true;
    return !ShapedType::isDynamic(strides[0]) && strides[0] == expectedDegree;
  }
  return false;
}

Value extractMemRefRowStride(ImplicitLocOpBuilder& b, Value memrefVal) {
  Value peeled = peelMemRefCasts(memrefVal);
  if (auto evkOp = peeled.getDefiningOp<LoadEvkOp>()) {
    int64_t degree = llvm::cast<MemRefType>(peeled.getType()).getDimSize(1);
    int64_t rowStride = 1;
    if (auto limbs = evkOp.getEvkLimbIndices(); limbs && limbs->size() >= 2) {
      rowStride = static_cast<int64_t>((*limbs)[1] - (*limbs)[0]);
    }
    return arith::ConstantIntOp::create(b, rowStride * degree, 64);
  }
  auto memrefTy = llvm::cast<MemRefType>(peeled.getType());
  if (memrefTy.getLayout().isIdentity()) {
    return arith::ConstantIntOp::create(b, memrefTy.getDimSize(1), 64);
  }
  if (auto strided = llvm::dyn_cast<StridedLayoutAttr>(memrefTy.getLayout())) {
    ArrayRef<int64_t> strides = strided.getStrides();
    if (strides.size() == 2 && !ShapedType::isDynamic(strides[0])) {
      return arith::ConstantIntOp::create(b, strides[0], 64);
    }
  }
  auto meta = memref::ExtractStridedMetadataOp::create(b, memrefVal);
  return arith::IndexCastOp::create(b, b.getI64Type(), meta.getStrides()[0]);
}

FailureOr<Value> extractMemRefBarePtr(ImplicitLocOpBuilder& b,
                                      Value memrefVal) {
  Value peeled = memrefVal;
  while (auto castOp = peeled.getDefiningOp<memref::CastOp>()) {
    peeled = castOp.getSource();
  }
  if (auto lpOp = peeled.getDefiningOp<LoadPlainOp>()) {
    if (auto pool = lpOp.getPool(); pool && *pool == "remapable") {
      return lpOp.emitOpError(
                 "pool = \"remapable\" is not supported by this operation"),
             failure();
    }
    ModuleOp module =
        b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
    return loadHostPlainPtr(b, module, static_cast<int32_t>(lpOp.getPlainId()));
  }
  if (auto evkOp = peeled.getDefiningOp<LoadEvkOp>()) {
    ModuleOp module =
        b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
    Value basePtr =
        evkOp.getKeyLevel()
            ? loadHostEvkPtrWithLevel(b, module, evkOp.getKeyKind(),
                                      *evkOp.getKeyLevel(), evkOp.getKeyStep(),
                                      evkOp.getDigitIdx(), evkOp.getPolyIdx())
            : loadHostEvkPtr(b, module, evkOp.getKeyKind(), evkOp.getKeyStep(),
                             evkOp.getDigitIdx(), evkOp.getPolyIdx());
    if (auto limbs = evkOp.getEvkLimbIndices(); limbs && !limbs->empty()) {
      int64_t degree = llvm::cast<MemRefType>(peeled.getType()).getDimSize(1);
      int64_t elemOffset = static_cast<int64_t>((*limbs)[0]) * degree;
      if (elemOffset != 0) {
        auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
        return LLVM::GEPOp::create(
                   b, ptrTy, b.getI32Type(), basePtr,
                   ValueRange{arith::ConstantIntOp::create(b, elemOffset, 64)},
                   LLVM::GEPNoWrapFlags::inbounds)
            .getResult();
      }
    }
    return basePtr;
  }

  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  Value ptrIdx = memref::ExtractAlignedPointerAsIndexOp::create(b, memrefVal);
  Value ptrI64 = arith::IndexCastOp::create(b, b.getI64Type(), ptrIdx);
  Value basePtr = LLVM::IntToPtrOp::create(b, ptrTy, ptrI64);
  auto memrefTy = llvm::dyn_cast<MemRefType>(memrefVal.getType());
  if (!memrefTy || memrefTy.getLayout().isIdentity()) {
    return basePtr;
  }
  auto meta = memref::ExtractStridedMetadataOp::create(b, memrefVal);
  Value offsetI64 =
      arith::IndexCastOp::create(b, b.getI64Type(), meta.getOffset());
  return LLVM::GEPOp::create(b, ptrTy, memrefTy.getElementType(), basePtr,
                             ValueRange{offsetI64},
                             LLVM::GEPNoWrapFlags::inbounds)
      .getResult();
}

Value emitLoadU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  if (!useCacheHints) {
    return LLVM::LoadOp::create(b, i32Type, addr);
  }
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{i32Type}, ValueRange{addr},
      "ld.cs.global.nc.L2::256B.u32 $0, [$1];", "=r,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  return asmOp.getResult(0);
}

Value emitLoadU32EvictLast(ImplicitLocOpBuilder& b, Value basePtr,
                           Value elemIdx, bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  if (!useCacheHints) {
    return LLVM::LoadOp::create(b, i32Type, addr);
  }
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{i32Type}, ValueRange{addr},
      "ld.global.nc.L1::evict_last.u32 $0, [$1];", "=r,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  return asmOp.getResult(0);
}

Value emitLoadU64EvictLast(ImplicitLocOpBuilder& b, Value basePtr,
                           Value elemIdx, bool useCacheHints) {
  Type i64Type = b.getI64Type();
  Value addr = gepElement(b, basePtr, elemIdx, i64Type);
  if (!useCacheHints) {
    return LLVM::LoadOp::create(b, i64Type, addr);
  }
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{i64Type}, ValueRange{addr},
      "ld.global.nc.L1::evict_last.L2::256B.u64 $0, [$1];", "=l,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  return asmOp.getResult(0);
}

void emitStoreU64(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  Value val, bool useCacheHints) {
  Type i64Type = b.getI64Type();
  Value addr = gepElement(b, basePtr, elemIdx, i64Type);
  if (!useCacheHints) {
    LLVM::StoreOp::create(b, val, addr);
    return;
  }
  LLVM::InlineAsmOp::create(
      b, TypeRange{}, ValueRange{addr, val}, "st.global.u64 [$0], $1;", "l,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
}

memref::GlobalOp getOrCreateDeviceModDstMapGlobal(gpu::GPUModuleOp gpuMod,
                                                  ArrayRef<int32_t> dstLimbs) {
  return getOrCreateDeviceLimbMapGlobal(gpuMod, "__cerium_mod_dst_", dstLimbs);
}

Value getDeviceModDstMapGlobal(ImplicitLocOpBuilder& b,
                               ArrayRef<int32_t> dstLimbs) {
  return getDeviceLimbMapGlobal(b, "__cerium_mod_dst_", dstLimbs);
}

memref::GlobalOp getOrCreateDeviceLimbMapGlobal(gpu::GPUModuleOp gpuMod,
                                                StringRef prefix,
                                                ArrayRef<int32_t> limbs) {
  std::string name = prefix.str() + formatLimbIndicesSuffix(limbs);
  if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(name)) {
    return existing;
  }
  SmallVector<uint32_t> values;
  values.reserve(limbs.size());
  for (int32_t idx : limbs) values.push_back(static_cast<uint32_t>(idx));
  return getOrCreateI32GlobalTableFromValues(gpuMod, name, values);
}

Value getDeviceLimbMapGlobal(ImplicitLocOpBuilder& b, StringRef prefix,
                             ArrayRef<int32_t> limbs) {
  std::string name = prefix.str() + formatLimbIndicesSuffix(limbs);
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(limbs.size())}, b.getI32Type());
  return memref::GetGlobalOp::create(b, memrefType, name);
}

SmallVector<Value, 4> emitLoadU32x4(ImplicitLocOpBuilder& b, Value basePtr,
                                    Value elemIdx, bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  if (!useCacheHints) {
    auto vecTy = VectorType::get({4}, i32Type);
    Value vec = LLVM::LoadOp::create(b, vecTy, addr, /*alignment=*/16);
    SmallVector<Value, 4> out;
    for (int i = 0; i < 4; ++i) {
      out.push_back(LLVM::ExtractElementOp::create(
          b, vec, arith::ConstantIntOp::create(b, i, 32)));
    }
    return out;
  }
  auto structTy = LLVM::LLVMStructType::getLiteral(
      b.getContext(), {i32Type, i32Type, i32Type, i32Type});
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{structTy}, ValueRange{addr},
      "ld.cs.global.nc.L2::256B.v4.u32 {$0, $1, $2, $3}, [$4];",
      "=r,=r,=r,=r,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  Value st = asmOp.getResult(0);
  SmallVector<Value, 4> out;
  for (int i = 0; i < 4; ++i) {
    out.push_back(LLVM::ExtractValueOp::create(b, st, i));
  }
  return out;
}

std::pair<Value, Value> emitLoadTwiddlePair(ImplicitLocOpBuilder& b,
                                            Value twiddleBasePtr, Value twIdx,
                                            bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value c1 = arith::ConstantIntOp::create(b, 1, 64);
  Value i32Offset = arith::ShLIOp::create(b, twIdx, c1);
  Value addr = gepElement(b, twiddleBasePtr, i32Offset, i32Type);
  if (!useCacheHints) {
    auto vecTy = VectorType::get({2}, i32Type);
    Value vec = LLVM::LoadOp::create(b, vecTy, addr, /*alignment=*/8);
    Value w = LLVM::ExtractElementOp::create(
        b, vec, arith::ConstantIntOp::create(b, 0, 32));
    Value wShoup = LLVM::ExtractElementOp::create(
        b, vec, arith::ConstantIntOp::create(b, 1, 32));
    return {w, wShoup};
  }
  auto structTy =
      LLVM::LLVMStructType::getLiteral(b.getContext(), {i32Type, i32Type});
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{structTy}, ValueRange{addr},
      "ld.global.nc.L1::evict_last.L2::256B.v2.u32 {$0, $1}, [$2];", "=r,=r,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  Value st = asmOp.getResult(0);
  return {LLVM::ExtractValueOp::create(b, st, 0),
          LLVM::ExtractValueOp::create(b, st, 1)};
}

void emitStoreU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                  Value val, bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  if (!useCacheHints) {
    LLVM::StoreOp::create(b, val, addr);
    return;
  }
  LLVM::InlineAsmOp::create(
      b, TypeRange{}, ValueRange{addr, val}, "st.global.u32 [$0], $1;", "l,r",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
}

void emitStoreU32x4(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx,
                    ValueRange vals, bool useCacheHints) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  if (!useCacheHints) {
    auto vecTy = VectorType::get({4}, i32Type);
    Value vec = LLVM::UndefOp::create(b, vecTy);
    for (int i = 0; i < 4; ++i) {
      vec = LLVM::InsertElementOp::create(
          b, vec, vals[i], arith::ConstantIntOp::create(b, i, 32));
    }
    LLVM::StoreOp::create(b, vec, addr, /*alignment=*/16);
    return;
  }
  LLVM::InlineAsmOp::create(
      b, TypeRange{}, ValueRange{addr, vals[0], vals[1], vals[2], vals[3]},
      "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
}

Value emitLduU32(ImplicitLocOpBuilder& b, Value basePtr, Value elemIdx) {
  Type i32Type = b.getI32Type();
  Value addr = gepElement(b, basePtr, elemIdx, i32Type);
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{i32Type}, ValueRange{addr}, "ld.global.u32 $0, [$1];",
      "=r,l", /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  return asmOp.getResult(0);
}

Value emitLduPtr(ImplicitLocOpBuilder& b, Value ptrTable, Value elemIdx) {
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  Value addr = gepElement(b, ptrTable, elemIdx, ptrTy);
  auto asmOp = LLVM::InlineAsmOp::create(
      b, TypeRange{ptrTy}, ValueRange{addr}, "ld.global.u64 $0, [$1];", "=l,l",
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, /*convergent=*/false,
      /*asm_dialect=*/LLVM::AsmDialectAttr(), /*operand_attrs=*/ArrayAttr());
  return asmOp.getResult(0);
}

namespace {

Value buildUnsignedAddMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs,
                          Value modVal) {
  Value sum = arith::AddIOp::create(b, lhs, rhs);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, sum, modVal);
  Value sumSub = arith::SubIOp::create(b, sum, modVal);
  return arith::SelectOp::create(b, isGe, sumSub, sum);
}

Value buildUnsignedSubMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs,
                          Value modVal) {
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, lhs, rhs);
  Value diff = arith::SubIOp::create(b, lhs, rhs);
  Value revDiff = arith::SubIOp::create(b, rhs, lhs);
  Value wrapped = arith::SubIOp::create(b, modVal, revDiff);
  return arith::SelectOp::create(b, isGe, diff, wrapped);
}

Value buildUnsignedNegMod(ImplicitLocOpBuilder& b, Value src, Value modVal) {
  Value zero =
      arith::ConstantIntOp::create(b, 0, src.getType().getIntOrFloatBitWidth());
  Value isZero = arith::CmpIOp::create(b, arith::CmpIPredicate::eq, src, zero);
  Value neg = arith::SubIOp::create(b, modVal, src);
  return arith::SelectOp::create(b, isZero, zero, neg);
}

}  // namespace

Value buildAddMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q) {
  return buildUnsignedAddMod(b, lhs, rhs, q);
}

Value buildSubMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q) {
  return buildUnsignedSubMod(b, lhs, rhs, q);
}

Value buildNegMod(ImplicitLocOpBuilder& b, Value src, Value q) {
  return buildUnsignedNegMod(b, src, q);
}

Value buildBarrettReduceU64U32(ImplicitLocOpBuilder& b, Value x, Value q,
                               Value mu) {
  Type i32Type = b.getI32Type();
  Value c32 = arith::ConstantIntOp::create(b, 32, 64);
  Value lo = arith::TruncIOp::create(b, i32Type, x);
  Value hi =
      arith::TruncIOp::create(b, i32Type, arith::ShRUIOp::create(b, x, c32));

  auto q0Mul = arith::MulUIExtendedOp::create(b, lo, mu);
  Value q0 = q0Mul.getHigh();

  auto q1Mul = arith::MulUIExtendedOp::create(b, hi, mu);
  Value q1Lo = q1Mul.getLow();
  Value q1Hi = q1Mul.getHigh();

  Value folded = arith::AddIOp::create(b, q0, q1Lo);
  Value carry = arith::CmpIOp::create(b, arith::CmpIPredicate::ult, folded, q0);
  Value carry32 = arith::ExtUIOp::create(b, i32Type, carry);
  Value q1HiAdj = arith::AddIOp::create(b, q1Hi, carry32);

  Value cShift = arith::ConstantIntOp::create(b, 64 - kBarrettK, 32);
  Value quotient = LLVM::FshlOp::create(b, q1HiAdj, folded, cShift);

  Value qProd = arith::MulIOp::create(b, quotient, q);
  Value reduced = arith::SubIOp::create(b, lo, qProd);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, reduced, q);
  Value reducedSub = arith::SubIOp::create(b, reduced, q);
  return arith::SelectOp::create(b, isGe, reducedSub, reduced);
}

Value buildMulMod(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value q,
                  Value mu) {
  Type i64Type = b.getI64Type();
  Value lhs64 = arith::ExtUIOp::create(b, i64Type, lhs);
  Value rhs64 = arith::ExtUIOp::create(b, i64Type, rhs);
  Value prod = arith::MulIOp::create(b, lhs64, rhs64);
  return buildBarrettReduceU64U32(b, prod, q, mu);
}

Value buildBarrettReduceU128U64(ImplicitLocOpBuilder& b, Value xLo, Value xHi,
                                uint64_t modulus, uint64_t barrettRatio,
                                uint32_t barrettK) {
  Type i64Type = b.getI64Type();
  Value muVal = arith::ConstantIntOp::create(b, barrettRatio, 64);
  Value modVal = arith::ConstantIntOp::create(b, modulus, 64);

  Value loHi = arith::MulUIExtendedOp::create(b, xLo, muVal).getHigh();
  auto hiMul = arith::MulUIExtendedOp::create(b, xHi, muVal);
  Value hiLo = hiMul.getLow();
  Value hiHi = hiMul.getHigh();

  Value midSum = arith::AddIOp::create(b, loHi, hiLo);
  Value carry =
      arith::CmpIOp::create(b, arith::CmpIPredicate::ult, midSum, loHi);
  Value carry64 = arith::ExtUIOp::create(b, i64Type, carry);
  Value hiHiAdj = arith::AddIOp::create(b, hiHi, carry64);

  Value quot;
  if (barrettK == 64) {
    quot = midSum;
  } else {
    Value cShift = arith::ConstantIntOp::create(b, 128 - barrettK, 64);
    quot = LLVM::FshlOp::create(b, hiHiAdj, midSum, cShift);
  }

  Value qProd = arith::MulIOp::create(b, quot, modVal);
  Value r = arith::SubIOp::create(b, xLo, qProd);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, r, modVal);
  Value rSub = arith::SubIOp::create(b, r, modVal);
  return arith::SelectOp::create(b, isGe, rSub, r);
}

Value buildAddLazy64(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value qSq) {
  return buildUnsignedAddMod(b, lhs, rhs, qSq);
}

Value buildSubLazy64(ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value qSq) {
  return buildUnsignedSubMod(b, lhs, rhs, qSq);
}

Value buildNegLazy64(ImplicitLocOpBuilder& b, Value src, Value qSq) {
  return buildUnsignedNegMod(b, src, qSq);
}

Value buildMadLazy64(ImplicitLocOpBuilder& b, Value a, Value bv, Value acc,
                     Value qSq) {
  Type i64Type = b.getI64Type();
  Value a64 = arith::ExtUIOp::create(b, i64Type, a);
  Value b64 = arith::ExtUIOp::create(b, i64Type, bv);
  Value prod = arith::MulIOp::create(b, a64, b64);
  return buildAddLazy64(b, prod, acc, qSq);
}

Value buildBarrettReduceU128U64(ImplicitLocOpBuilder& b, Value xLo, Value xHi,
                                Value modVal, Value muVal, Value barrettKVal) {
  Type i64Type = b.getI64Type();

  Value loHi = arith::MulUIExtendedOp::create(b, xLo, muVal).getHigh();
  auto hiMul = arith::MulUIExtendedOp::create(b, xHi, muVal);
  Value hiLo = hiMul.getLow();
  Value hiHi = hiMul.getHigh();

  Value midSum = arith::AddIOp::create(b, loHi, hiLo);
  Value carry =
      arith::CmpIOp::create(b, arith::CmpIPredicate::ult, midSum, loHi);
  Value carry64 = arith::ExtUIOp::create(b, i64Type, carry);
  Value hiHiAdj = arith::AddIOp::create(b, hiHi, carry64);

  Value c64 = arith::ConstantIntOp::create(b, 64, 64);
  Value c128 = arith::ConstantIntOp::create(b, 128, 64);
  Value isK64 =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, barrettKVal, c64);
  Value shift = arith::SubIOp::create(b, c128, barrettKVal);
  Value shifted = LLVM::FshlOp::create(b, hiHiAdj, midSum, shift);
  Value quot = arith::SelectOp::create(b, isK64, midSum, shifted);

  Value qProd = arith::MulIOp::create(b, quot, modVal);
  Value r = arith::SubIOp::create(b, xLo, qProd);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, r, modVal);
  Value rSub = arith::SubIOp::create(b, r, modVal);
  return arith::SelectOp::create(b, isGe, rSub, r);
}

static Value emitSelectByIndexRange(ImplicitLocOpBuilder& b, Value idx32,
                                    ArrayRef<Value> values, int32_t baseIdx) {
  if (values.size() == 1) return values[0];
  size_t mid = values.size() / 2;
  Value cMid = arith::ConstantIntOp::create(b, baseIdx + mid, 32);
  Value isLeft =
      arith::CmpIOp::create(b, arith::CmpIPredicate::slt, idx32, cMid);
  Value left =
      emitSelectByIndexRange(b, idx32, values.take_front(mid), baseIdx);
  Value right = emitSelectByIndexRange(b, idx32, values.drop_front(mid),
                                       baseIdx + static_cast<int32_t>(mid));
  return LLVM::SelectOp::create(b, isLeft, left, right);
}

Value emitSelectByIndex(ImplicitLocOpBuilder& b, Value idx32,
                        ArrayRef<Value> values) {
  assert(!values.empty() && "emitSelectByIndex requires at least 1 value");
  return emitSelectByIndexRange(b, idx32, values, /*baseIdx=*/0);
}

UnpackedBatchMeta unpackBatchMetaEntry(ImplicitLocOpBuilder& b,
                                       Value packed32) {
  Value c3ff = arith::ConstantIntOp::create(b, 0x3ff, 32);
  Value c10 = arith::ConstantIntOp::create(b, 10, 32);
  Value c20 = arith::ConstantIntOp::create(b, 20, 32);
  Value c30 = arith::ConstantIntOp::create(b, 30, 32);
  Value c1 = arith::ConstantIntOp::create(b, 1, 32);

  Value prime32 = arith::AndIOp::create(b, packed32, c3ff);
  Value primeIdx = arith::IndexCastOp::create(b, b.getIndexType(), prime32);
  Value localLimb32 =
      arith::AndIOp::create(b, arith::ShRUIOp::create(b, packed32, c10), c3ff);
  Value opIdx32 =
      arith::AndIOp::create(b, arith::ShRUIOp::create(b, packed32, c20), c3ff);
  Value flag32 =
      arith::AndIOp::create(b, arith::ShRUIOp::create(b, packed32, c30), c1);
  return {opIdx32, localLimb32, primeIdx, flag32};
}

template <typename IntT>
static std::string getOrCreateUniqueDeviceIntArrayGlobal(
    gpu::GPUModuleOp gpuMod, StringRef prefix, ArrayRef<IntT> values) {
  constexpr unsigned kBits = sizeof(IntT) * 8;
  size_t hashVal = static_cast<size_t>(
      llvm::hash_combine(values.size(), llvm::hash_combine_range(values)));
  std::string baseName = llvm::formatv("{0}{1:x}", prefix, hashVal).str();

  MLIRContext* ctx = gpuMod.getContext();
  Type elemType = IntegerType::get(ctx, kBits);
  auto tensorType =
      RankedTensorType::get({static_cast<int64_t>(values.size())}, elemType);
  SmallVector<APInt> entries;
  entries.reserve(values.size());
  for (IntT v : values) {
    entries.push_back(APInt(kBits, static_cast<uint64_t>(v)));
  }
  auto denseAttr = DenseElementsAttr::get(tensorType, entries);

  for (size_t suffix = 0;; ++suffix) {
    std::string candidate =
        suffix == 0 ? baseName
                    : llvm::formatv("{0}_{1}", baseName, suffix).str();
    if (auto existing = gpuMod.lookupSymbol<memref::GlobalOp>(candidate)) {
      if (existing.getInitialValue() == denseAttr) {
        return candidate;
      }
      continue;
    }
    OpBuilder b(gpuMod.getBody(), gpuMod.getBody()->begin());
    auto memrefType =
        MemRefType::get({static_cast<int64_t>(values.size())}, elemType);
    memref::GlobalOp::create(b, gpuMod.getLoc(), candidate,
                             b.getStringAttr("private"), memrefType, denseAttr,
                             /*constant=*/true, /*alignment=*/IntegerAttr());
    return candidate;
  }
}

std::string getOrCreateUniqueDeviceI32ArrayGlobal(gpu::GPUModuleOp gpuMod,
                                                  StringRef prefix,
                                                  ArrayRef<uint32_t> values) {
  return getOrCreateUniqueDeviceIntArrayGlobal<uint32_t>(gpuMod, prefix,
                                                         values);
}

Value getDeviceI32ArrayGlobal(ImplicitLocOpBuilder& b, StringRef symName,
                              size_t count) {
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(count)}, b.getI32Type());
  return memref::GetGlobalOp::create(b, memrefType, symName);
}

std::string getOrCreateUniqueDeviceI64ArrayGlobal(gpu::GPUModuleOp gpuMod,
                                                  StringRef prefix,
                                                  ArrayRef<uint64_t> values) {
  return getOrCreateUniqueDeviceIntArrayGlobal<uint64_t>(gpuMod, prefix,
                                                         values);
}

Value getDeviceI64ArrayGlobal(ImplicitLocOpBuilder& b, StringRef symName,
                              size_t count) {
  auto memrefType =
      MemRefType::get({static_cast<int64_t>(count)}, b.getI64Type());
  return memref::GetGlobalOp::create(b, memrefType, symName);
}

}  // namespace mlir::heir::cerium_gpu
