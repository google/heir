#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/CheddarGPUToGPU.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"   // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialectDecl.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/LLVMIR/LLVMDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRefDialect.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar_gpu {

#define GEN_PASS_DEF_CHEDDARGPUTOGPU
#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/CheddarGPUToGPU.h.inc"

namespace {

constexpr int64_t kBlockDim = 256;

// The memoized kernels take identity-layout memrefs in the default memory
// space, so a buffer with any other layout (e.g. the result of a
// memref.subview) or memory space would not match their signatures.
static LogicalResult validateKernelBufferType(Operation* op, MemRefType type) {
  if (isa<AffineMapAttr>(type.getLayout()) && type.getLayout().isIdentity() &&
      !type.getMemorySpace()) {
    return success();
  }
  return op->emitOpError()
         << "requires operands with an identity layout in the default "
            "memory space, but got "
         << type;
}

struct ElementwiseLaunchInfo {
  // Number of limbs in the output polynomial buffer (main + aux).
  int64_t outCount;
  // Polynomial degree N (power of 2) from module params.
  int64_t degree;
  // Prime/element bitwidth (32 or 64) from module params.
  uint32_t word;
  // Total number of primes (ter + main + aux) in @__cheddar_primes.
  size_t totalLimbs;
  // Number of non-auxiliary (Q) limbs in the output buffer.
  int64_t numQ;
  // Starting index of auxiliary primes in @__cheddar_primes (ter + main).
  int64_t auxStart;
  // Total GPU threads launched for the 1-D grid (outCount * degree).
  int64_t totalThreads;
  // Integer element type of the polynomial buffers (i32 or i64).
  Type elemType;
};

struct LimbCoordAndPrime {
  // Limb index in [0, outCount) within the local operand memrefs.
  Value localLimbIndex;
  // Coefficient index in [0, degree) as i32.
  Value coeff;
  // Coefficient index in [0, degree) within the polynomial limb.
  Value coeffIndex;
  // Modulus q loaded from @__cheddar_primes for this thread's limb.
  Value q;
  Value qInv;
  Value localLimb;
  Value isAux;
};

static FailureOr<int64_t> validateLaunchGeometry(Operation* op,
                                                 int64_t limbCount,
                                                 int64_t degree) {
  if (limbCount <= 0 || degree <= 0) {
    return op->emitOpError(
        llvm::formatv("limb count ({0}) and degree ({1}) must be positive",
                      limbCount, degree));
  }
  // Overflow guard: thread indexing and limb offset arithmetic within the
  // kernel are computed using 32-bit signed integers. Check bounds before
  // multiplying limbCount * degree to avoid signed int64_t overflow.
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (limbCount > kMaxI32 || degree > kMaxI32) {
    return op->emitOpError(
        "elements or total threads exceed 32-bit signed integer range");
  }
  if (!llvm::isPowerOf2_64(static_cast<uint64_t>(degree))) {
    return op->emitOpError(
        llvm::formatv("operand degree ({0}) must be a power of 2", degree));
  }
  int64_t totalThreads = limbCount * degree;
  if (totalThreads > kMaxI32) {
    return op->emitOpError(
        "elements or total threads exceed 32-bit signed integer range");
  }

  // Launch geometry: One thread processes one (limb, coeff) element.
  // Using 1-D block dimension kBlockDim=256, enforce divisibility by kBlockDim.
  if (totalThreads % kBlockDim != 0) {
    return op->emitOpError(
        llvm::formatv("total threads ({0}) must be positive and divisible by "
                      "block dimension ({1})",
                      totalThreads, kBlockDim));
  }
  return totalThreads;
}

// Rejects any buffer shared between `outBuffers` (writing
// `[outStart, outStart + outCount)`) and `srcBuffers` (reading
// `[srcStart, srcStart + srcCount)`) when the two limb ranges overlap.
static LogicalResult validateNoOverlappingBufferAlias(
    Operation* op, ArrayRef<Value> outBuffers, int64_t outStart,
    int64_t outCount, ValueRange srcBuffers, int64_t srcStart, int64_t srcCount,
    StringRef errorMsg) {
  assert(outStart >= 0 && srcStart >= 0 && "limb offsets must be non-negative");
  bool disjoint = (outStart >= srcStart) ? (outStart - srcStart >= srcCount)
                                         : (srcStart - outStart >= outCount);
  if (outCount <= 0 || srcCount <= 0 || disjoint) {
    return success();
  }
  for (Value srcBuf : srcBuffers) {
    if (llvm::is_contained(outBuffers, srcBuf)) {
      return op->emitOpError(errorMsg);
    }
  }
  return success();
}

struct ValidatedPolyBuffer {
  // Module-level FHE parameters extracted from cheddar_gpu.params.
  ModuleParams modParams;
  // Validated 2D identity-layout default-memory-space operand MemRefType.
  MemRefType memrefType;
};

static FailureOr<ValidatedPolyBuffer> validatePolyBufferWithParams(
    Operation* op, Type bufType) {
  if (auto dstOp = dyn_cast<DestinationStyleOpInterface>(op)) {
    if (!dstOp.hasPureBufferSemantics()) {
      return op->emitOpError(
          "requires buffer operands; run --one-shot-bufferize before "
          "--cheddar-gpu-to-gpu");
    }
  }

  auto memrefType = dyn_cast<MemRefType>(bufType);
  if (!memrefType) {
    return op->emitOpError("requires memref operands");
  }

  auto modParams = getModuleParams(op);
  if (!modParams) {
    return op->emitOpError("missing cheddar_gpu.params on module");
  }

  int64_t degree = modParams->degree;
  uint32_t word = modParams->word;
  if (memrefType.getRank() != 2 || memrefType.getDimSize(1) != degree) {
    return op->emitOpError(llvm::formatv(
        "operand degree ({0}) does not match module params degree ({1})",
        memrefType.getRank() == 2 ? memrefType.getDimSize(1) : -1, degree));
  }
  if (memrefType.getElementTypeBitWidth() != word) {
    return op->emitOpError(llvm::formatv(
        "operand bitwidth ({0}) does not match module params word ({1})",
        memrefType.getElementTypeBitWidth(), word));
  }
  // The ops' AllTypesMatch constraints give every polynomial buffer this same
  // type, so checking the first output covers all of them.
  if (failed(validateKernelBufferType(op, memrefType))) return failure();

  return ValidatedPolyBuffer{*modParams, memrefType};
}

static FailureOr<ElementwiseLaunchInfo> extractElementwiseInfo(
    Operation* op, Type outBufType, std::optional<int64_t> numAuxAttr) {
  FailureOr<ValidatedPolyBuffer> validated =
      validatePolyBufferWithParams(op, outBufType);
  if (failed(validated)) return failure();

  const ModuleParams& modParams = validated->modParams;
  MemRefType outType = validated->memrefType;
  int64_t outCount = outType.getDimSize(0);
  int64_t degree = modParams.degree;
  uint32_t word = modParams.word;
  size_t totalLimbs = modParams.params.getNumLimbs();

  int64_t numAux = numAuxAttr.value_or(0);
  int64_t alpha = static_cast<int64_t>(modParams.params.getAux().size());
  int64_t numQ = outCount - numAux;
  int64_t auxStart = static_cast<int64_t>(totalLimbs) - alpha;
  if (numAux > alpha) {
    return op->emitOpError(llvm::formatv(
        "num_aux ({0}) exceeds module params aux limb count ({1})", numAux,
        alpha));
  }
  if (numQ > auxStart) {
    return op->emitOpError(llvm::formatv(
        "main limb count ({0}) exceeds module params ter + main limb count "
        "({1})",
        numQ, auxStart));
  }

  FailureOr<int64_t> totalThreads =
      validateLaunchGeometry(op, outCount, degree);
  if (failed(totalThreads)) return failure();

  return ElementwiseLaunchInfo{
      outCount, degree,   word,          totalLimbs,
      numQ,     auxStart, *totalThreads, outType.getElementType()};
}

struct ThreadLimbAndCoeff {
  // Limb index in [0, limbCount) as i32.
  Value localLimb;
  // Coefficient index in [0, degree) as i32.
  Value coeff;
  // Coefficient index in [0, degree) as index.
  Value coeffIndex;
  // Limb index in [0, limbCount) as index.
  Value localLimbIndex;
};

static ThreadLimbAndCoeff emitThreadLimbAndCoeff(ImplicitLocOpBuilder& ib,
                                                 int64_t degree) {
  Type i32Type = ib.getI32Type();
  Type indexType = ib.getIndexType();

  // Compute the thread ID from the block and thread index:
  // tid = blockIdx.x * blockDim.x + threadIdx.x
  Value bxIndex = gpu::BlockIdOp::create(ib, gpu::Dimension::x);
  Value txIndex = gpu::ThreadIdOp::create(ib, gpu::Dimension::x);
  Value bdimIndex = gpu::BlockDimOp::create(ib, gpu::Dimension::x);
  Value bx = arith::IndexCastOp::create(ib, i32Type, bxIndex);
  Value tx = arith::IndexCastOp::create(ib, i32Type, txIndex);
  Value bdim = arith::IndexCastOp::create(ib, i32Type, bdimIndex);
  Value bxDim = arith::MulIOp::create(ib, bx, bdim);
  Value tid = arith::AddIOp::create(ib, bxDim, tx);

  // Compute the "local" limb index and coefficient index:
  // localLimb = tid >> log2(degree) (degree is a power of 2)
  // coeff = tid & (degree - 1)
  assert(llvm::isPowerOf2_64(degree) && "degree must be power of 2");
  int64_t log2Degree = llvm::Log2_64(degree);
  Value cLog2Degree = arith::ConstantIntOp::create(ib, log2Degree, 32);
  Value cDegreeM1 = arith::ConstantIntOp::create(ib, degree - 1, 32);
  Value localLimb = arith::ShRUIOp::create(ib, tid, cLog2Degree);
  Value coeff = arith::AndIOp::create(ib, tid, cDegreeM1);

  Value coeffIndex = arith::IndexCastOp::create(ib, indexType, coeff);
  Value localLimbIndex = arith::IndexCastOp::create(ib, indexType, localLimb);
  return {localLimb, coeff, coeffIndex, localLimbIndex};
}

// Emits GPU thread indexing to map the current 1-D thread ID to its
// (localLimbIndex, coeffIndex) pair and loads the corresponding prime modulus
// `q` from `@__cheddar_primes`, offsetting main limbs by `primeOffsetArg` and
// auxiliary limbs (>= `numQArg`) into `auxStartArg`.
static LimbCoordAndPrime emitThreadLimbAndPrime(
    ImplicitLocOpBuilder& ib, int64_t degree, uint32_t word, size_t totalLimbs,
    Value primeOffsetArg, Value numQArg, Value auxStartArg,
    bool needsQInv = false) {
  ThreadLimbAndCoeff coord = emitThreadLimbAndCoeff(ib, degree);
  Type indexType = ib.getIndexType();

  // Map local limb index to absolute index in @__cheddar_primes:
  // limbs < numQ use primeOffset + localLimb;
  // aux limbs (>= numQ) use auxStart + (localLimb - numQ).
  Value isAux = arith::CmpIOp::create(ib, arith::CmpIPredicate::sge,
                                      coord.localLimb, numQArg);
  Value qLimbAbsIndex =
      arith::AddIOp::create(ib, coord.localLimb, primeOffsetArg);
  Value auxOffset = arith::SubIOp::create(ib, coord.localLimb, numQArg);
  Value auxLimbAbsIndex = arith::AddIOp::create(ib, auxOffset, auxStartArg);
  Value limbAbsIndex =
      arith::SelectOp::create(ib, isAux, auxLimbAbsIndex, qLimbAbsIndex);

  Value primeIndex = arith::IndexCastOp::create(ib, indexType, limbAbsIndex);
  Value primesMemref = getDevicePrimesGlobal(ib, word, totalLimbs);
  Value q = memref::LoadOp::create(ib, primesMemref, ValueRange{primeIndex});
  Value qInv;
  if (needsQInv) {
    Value qInvMemref =
        getDeviceQInvGlobal(ib, word, static_cast<int64_t>(totalLimbs));
    qInv = memref::LoadOp::create(ib, qInvMemref, ValueRange{primeIndex});
  }
  return {coord.localLimbIndex, coord.coeff, coord.coeffIndex, q, qInv,
          coord.localLimb,      isAux};
}

// Montgomery multiplication computes q^(-1) mod 2^word for every modulus in
// `params`, which only exists when every modulus is odd.
static LogicalResult validateOddModuli(Operation* op,
                                       const ParamsAttr& params) {
  size_t totalLimbs = params.getNumLimbs();
  for (size_t i = 0; i < totalLimbs; ++i) {
    uint64_t q = params.getPrimeAt(i);
    if ((q & 1ULL) == 0) {
      return op->emitOpError(llvm::formatv(
          "modulus ({0}) at limb {1} must be odd for Montgomery multiplication",
          q, i));
    }
  }
  return success();
}

// Generic elementwise lowering helper for ops with `outBuffers.size()` output
// buffers and `inBuffers.size()` input buffers (all sharing shape memref<LxN>).
static LogicalResult rewriteElementwiseOp(
    Operation* op, PatternRewriter& rewriter, StringRef opName,
    ArrayRef<Value> outBuffers, ArrayRef<Value> inBuffers,
    std::optional<int64_t> numAuxAttr,
    llvm::function_ref<SmallVector<Value>(
        ImplicitLocOpBuilder& b, ArrayRef<Value> inVals, Value q, Value qInv)>
        computeFn,
    bool needsQInv = false) {
  FailureOr<ElementwiseLaunchInfo> infoOr =
      extractElementwiseInfo(op, outBuffers.front().getType(), numAuxAttr);
  if (failed(infoOr)) return failure();
  const ElementwiseLaunchInfo& info = *infoOr;

  auto module = op->getParentOfType<ModuleOp>();
  auto params = module->getAttrOfType<ParamsAttr>(
      CheddarGPUDialect::kCheddarGpuParamsAttr);
  if (needsQInv && failed(validateOddModuli(op, params))) return failure();

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  // The kernel reads its moduli (and qInv if needed) from device globals.
  // Create them on demand in the module that owns this op's params, so that
  // modules without cheddar_gpu ops or Montgomery ops are left untouched.
  getOrCreateDevicePrimesGlobal(gpuMod, params, info.word);
  if (needsQInv) {
    getOrCreateDeviceQInvGlobal(gpuMod, params, info.word);
  }

  // Memoize the kernel function. Buffer arguments use a dynamically-sized first
  // axis so the same kernel can process ciphertexts with any limb count.
  // Trailing scalar arguments are (primeOffset, numQ, auxStart).
  std::string kernelName = llvm::formatv("cheddar_gpu_{0}_w{1}_deg{2}", opName,
                                         info.word, info.degree);

  auto dynMemrefType =
      MemRefType::get({ShapedType::kDynamic, info.degree}, info.elemType);
  Type i32Type = b.getI32Type();
  size_t numOut = outBuffers.size();
  size_t numIn = inBuffers.size();

  SmallVector<Type> argTypes(numOut + numIn, dynMemrefType);
  argTypes.append({i32Type, i32Type, i32Type});
  auto kernelType = FunctionType::get(b.getContext(), argTypes, {});

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        size_t argIdx = 0;
        SmallVector<Value> outArgs;
        outArgs.reserve(numOut);
        for (size_t i = 0; i < numOut; ++i) {
          outArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        SmallVector<Value> inArgs;
        inArgs.reserve(numIn);
        for (size_t i = 0; i < numIn; ++i) {
          inArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        Value primeOffsetArg = entryBlock->getArgument(argIdx++);
        Value numQArg = entryBlock->getArgument(argIdx++);
        Value auxStartArg = entryBlock->getArgument(argIdx++);

        LimbCoordAndPrime coord = emitThreadLimbAndPrime(
            ib, info.degree, info.word, info.totalLimbs, primeOffsetArg,
            numQArg, auxStartArg, needsQInv);

        SmallVector<Value> inVals;
        inVals.reserve(numIn);
        for (Value inArg : inArgs) {
          inVals.push_back(memref::LoadOp::create(
              ib, inArg, ValueRange{coord.localLimbIndex, coord.coeffIndex}));
        }

        SmallVector<Value> results = computeFn(ib, inVals, coord.q, coord.qInv);
        assert(results.size() == numOut && "output count mismatch");
        for (size_t i = 0; i < numOut; ++i) {
          memref::StoreOp::create(
              ib, results[i], outArgs[i],
              ValueRange{coord.localLimbIndex, coord.coeffIndex});
        }
        gpu::ReturnOp::create(ib);
      });

  SmallVector<Value> launchArgs;
  launchArgs.reserve(numOut + numIn + 3);
  for (Value outBuf : outBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), outBuf));
  }
  for (Value inBuf : inBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), inBuf));
  }
  launchArgs.push_back(arith::ConstantIntOp::create(b, 0, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, info.numQ, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, info.auxStart, 32));

  emit1DLaunch(b, kernelFunc, info.totalThreads, launchArgs, kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

static Value emitModAdd(ImplicitLocOpBuilder& b, Value lhs, Value rhs,
                        Value q) {
  Value sum = arith::AddIOp::create(b, lhs, rhs);
  Value isGe = arith::CmpIOp::create(b, arith::CmpIPredicate::uge, sum, q);
  Value sumSubQ = arith::SubIOp::create(b, sum, q);
  return arith::SelectOp::create(b, isGe, sumSubQ, sum);
}

static Value emitModSub(ImplicitLocOpBuilder& b, Value lhs, Value rhs,
                        Value q) {
  Value diff = arith::SubIOp::create(b, lhs, rhs);
  Value isLt = arith::CmpIOp::create(b, arith::CmpIPredicate::ult, lhs, rhs);
  Value diffAddQ = arith::AddIOp::create(b, diff, q);
  return arith::SelectOp::create(b, isLt, diffAddQ, diff);
}

static Value emitModNeg(ImplicitLocOpBuilder& b, Value in, Value q) {
  Value zero = arith::ConstantIntOp::create(b, in.getType(), 0);
  Value isGtZero =
      arith::CmpIOp::create(b, arith::CmpIPredicate::ugt, in, zero);
  Value qSubIn = arith::SubIOp::create(b, q, in);
  return arith::SelectOp::create(b, isGtZero, qSubIn, zero);
}

// AddOp: out = lhs + rhs mod q
struct ConvertAddOp : public OpRewritePattern<AddOp> {
  using OpRewritePattern<AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteElementwiseOp(
        op, rewriter, "add", {op.getOut()}, {op.getLhs(), op.getRhs()},
        op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModAdd(b, ins[0], ins[1], q)};
        });
  }
};

// SubOp: out = lhs - rhs mod q
struct ConvertSubOp : public OpRewritePattern<SubOp> {
  using OpRewritePattern<SubOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteElementwiseOp(
        op, rewriter, "sub", {op.getOut()}, {op.getLhs(), op.getRhs()},
        op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModSub(b, ins[0], ins[1], q)};
        });
  }
};

// NegOp: out = -in mod q
struct ConvertNegOp : public OpRewritePattern<NegOp> {
  using OpRewritePattern<NegOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(NegOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange() || op.getInLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "neg", {op.getOut()}, {op.getIn()}, op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModNeg(b, ins[0], q)};
        });
  }
};

// Add2Op: out_bx, out_ax = lhs + rhs mod q
struct ConvertAdd2Op : public OpRewritePattern<Add2Op> {
  using OpRewritePattern<Add2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Add2Op op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange() || op.getLhsLimbRange() || op.getRhsLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "add_2", {op.getOutBx(), op.getOutAx()},
        {op.getLhsBx(), op.getLhsAx(), op.getRhsBx(), op.getRhsAx()},
        op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModAdd(b, ins[0], ins[2], q),
                  emitModAdd(b, ins[1], ins[3], q)};
        });
  }
};

// Sub2Op: out_bx, out_ax = lhs - rhs mod q
struct ConvertSub2Op : public OpRewritePattern<Sub2Op> {
  using OpRewritePattern<Sub2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Sub2Op op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange() || op.getLhsLimbRange() || op.getRhsLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "sub_2", {op.getOutBx(), op.getOutAx()},
        {op.getLhsBx(), op.getLhsAx(), op.getRhsBx(), op.getRhsAx()},
        op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModSub(b, ins[0], ins[2], q),
                  emitModSub(b, ins[1], ins[3], q)};
        });
  }
};

// Neg2Op: out_bx, out_ax = -in mod q
struct ConvertNeg2Op : public OpRewritePattern<Neg2Op> {
  using OpRewritePattern<Neg2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Neg2Op op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange() || op.getInLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "neg_2", {op.getOutBx(), op.getOutAx()},
        {op.getInBx(), op.getInAx()}, op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value /*qInv*/) -> SmallVector<Value> {
          return {emitModNeg(b, ins[0], q), emitModNeg(b, ins[1], q)};
        });
  }
};

// MulOp: out = lhs * rhs mod q (Montgomery)
struct ConvertMulOp : public OpRewritePattern<MulOp> {
  using OpRewritePattern<MulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteElementwiseOp(
        op, rewriter, "mul", {op.getOut()}, {op.getLhs(), op.getRhs()},
        op.getNumAux(),
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value qInv) -> SmallVector<Value> {
          return {buildMontMulRuntime(b, ins[0], ins[1], q, qInv)};
        },
        /*needsQInv=*/true);
  }
};

// Generic per-limb constant elementwise lowering helper.
template <typename OpTy>
static LogicalResult rewriteConstElementwiseOp(
    OpTy op, PatternRewriter& rewriter,
    llvm::function_ref<Value(ImplicitLocOpBuilder& b, Value inVal, Value cstVal,
                             Value q, Value qInv)>
        computeFn,
    bool needsQInv = false) {
  if (op.getOutLimbRange() || op.getInLimbRange()) {
    return op.emitOpError(
        "limb ranges are not supported in --cheddar-gpu-to-gpu");
  }
  std::optional<int64_t> numAuxAttr;
  int64_t primeOffset = 0;
  if constexpr (std::is_same_v<OpTy, MulConstOp>) {
    numAuxAttr = op.getNumAux();
    primeOffset = op.getPrimeOffset().value_or(0);
  }
  FailureOr<ElementwiseLaunchInfo> infoOr =
      extractElementwiseInfo(op, op.getOut().getType(), numAuxAttr);
  if (failed(infoOr)) return failure();
  const ElementwiseLaunchInfo& info = *infoOr;
  if (primeOffset < 0 || primeOffset > info.auxStart ||
      info.numQ > info.auxStart - primeOffset) {
    return op.emitOpError(llvm::formatv(
        "prime_offset ({0}) + main limb count ({1}) out of range [0, {2}]",
        primeOffset, info.numQ, info.auxStart));
  }
  // The per-limb constant buffer has its own type, so check it separately.
  auto cstType = cast<MemRefType>(op.getCst().getType());
  if (failed(validateKernelBufferType(op, cstType))) return failure();

  auto module = op->template getParentOfType<ModuleOp>();
  auto params = module->template getAttrOfType<ParamsAttr>(
      CheddarGPUDialect::kCheddarGpuParamsAttr);
  if (needsQInv && failed(validateOddModuli(op, params))) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  // The kernel reads its moduli from @__cheddar_primes. Create the table on
  // demand, in the module that owns this op's params, so that modules without
  // any cheddar_gpu ops are left untouched.
  getOrCreateDevicePrimesGlobal(gpuMod, params, info.word);
  if (needsQInv) {
    getOrCreateDeviceQInvGlobal(gpuMod, params, info.word);
  }

  std::string kernelName =
      llvm::formatv("cheddar_gpu_{0}_w{1}_deg{2}", op->getName().stripDialect(),
                    info.word, info.degree);

  auto dynMemrefType =
      MemRefType::get({ShapedType::kDynamic, info.degree}, info.elemType);
  auto dynCstMemrefType =
      MemRefType::get({ShapedType::kDynamic}, info.elemType);
  Type i32Type = b.getI32Type();
  auto kernelType =
      FunctionType::get(b.getContext(),
                        {dynMemrefType, dynMemrefType, dynCstMemrefType,
                         i32Type, i32Type, i32Type},
                        {});

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        Value outArg = entryBlock->getArgument(0);
        Value inArg = entryBlock->getArgument(1);
        Value cstArg = entryBlock->getArgument(2);
        Value primeOffsetArg = entryBlock->getArgument(3);
        Value numQArg = entryBlock->getArgument(4);
        Value auxStartArg = entryBlock->getArgument(5);

        LimbCoordAndPrime coord = emitThreadLimbAndPrime(
            ib, info.degree, info.word, info.totalLimbs, primeOffsetArg,
            numQArg, auxStartArg, needsQInv);

        Value inVal = memref::LoadOp::create(
            ib, inArg, ValueRange{coord.localLimbIndex, coord.coeffIndex});
        Value cstVal = memref::LoadOp::create(ib, cstArg,
                                              ValueRange{coord.localLimbIndex});

        Value res = computeFn(ib, inVal, cstVal, coord.q, coord.qInv);
        memref::StoreOp::create(
            ib, res, outArg,
            ValueRange{coord.localLimbIndex, coord.coeffIndex});
        gpu::ReturnOp::create(ib);
      });

  Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
  Value inDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIn());
  Value cstDyn = castToDynamicFirstDim(b, op.getLoc(), op.getCst());
  Value primeOffsetVal =
      arith::ConstantIntOp::create(b, primeOffset, /*width=*/32);
  Value numQVal = arith::ConstantIntOp::create(b, info.numQ, 32);
  Value auxStartVal = arith::ConstantIntOp::create(b, info.auxStart, 32);

  emit1DLaunch(
      b, kernelFunc, info.totalThreads,
      ValueRange{outDyn, inDyn, cstDyn, primeOffsetVal, numQVal, auxStartVal},
      kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

// AddConstOp: out = in + cst mod q
struct ConvertAddConstOp : public OpRewritePattern<AddConstOp> {
  using OpRewritePattern<AddConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<AddConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q,
           Value /*qInv*/) { return emitModAdd(b, inVal, cstVal, q); });
  }
};

// SubConstOp: out = in - cst mod q
struct ConvertSubConstOp : public OpRewritePattern<SubConstOp> {
  using OpRewritePattern<SubConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<SubConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q,
           Value /*qInv*/) { return emitModSub(b, inVal, cstVal, q); });
  }
};

// SubOppositeConstOp: out = cst - in mod q
struct ConvertSubOppositeConstOp : public OpRewritePattern<SubOppositeConstOp> {
  using OpRewritePattern<SubOppositeConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubOppositeConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<SubOppositeConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q,
           Value /*qInv*/) { return emitModSub(b, cstVal, inVal, q); });
  }
};

// MulConstOp: out = in * cst mod q (Montgomery)
struct ConvertMulConstOp : public OpRewritePattern<MulConstOp> {
  using OpRewritePattern<MulConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<MulConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q,
           Value qInv) {
          return buildMontMulRuntime(b, inVal, cstVal, q, qInv);
        },
        /*needsQInv=*/true);
  }
};

// MulImaginaryUnitOp:
//   out[outStart + l, i] = in[inStart + l, i] *
//       (i < N/2 ? i_unit[outStart + l] : -i_unit[outStart + l]) mod q
struct ConvertMulImaginaryUnitOp : public OpRewritePattern<MulImaginaryUnitOp> {
  using OpRewritePattern<MulImaginaryUnitOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulImaginaryUnitOp op,
                                PatternRewriter& rewriter) const override {
    FailureOr<ValidatedPolyBuffer> validated =
        validatePolyBufferWithParams(op, op.getOut().getType());
    if (failed(validated)) return failure();

    auto iunitType = cast<MemRefType>(op.getIUnit().getType());
    if (failed(validateKernelBufferType(op, iunitType))) return failure();

    const ModuleParams& modParams = validated->modParams;
    MemRefType outType = validated->memrefType;
    int64_t degree = modParams.degree;
    uint32_t word = modParams.word;
    size_t totalLimbs = modParams.params.getNumLimbs();

    int64_t outStart = 0;
    int64_t outCount = outType.getDimSize(0);
    if (auto range = op.getOutLimbRange()) {
      outStart = (*range)[0];
      outCount = (*range)[1];
    }
    int64_t inStart = 0;
    int64_t inCount = outType.getDimSize(0);
    if (auto range = op.getInLimbRange()) {
      inStart = (*range)[0];
      inCount = (*range)[1];
    }
    if (inCount != outCount) {
      return op.emitOpError("mul_imag_unit limb count mismatch");
    }

    // Reject overlapping shifted in-place multiplication, which would race
    // across GPU blocks. Unshifted `out == in` (`outStart == inStart`) and
    // disjoint slices are safe because each thread writes its own `(limb,
    // coeff)` slot.
    if (outStart != inStart &&
        failed(validateNoOverlappingBufferAlias(
            op, {op.getOut()}, outStart, outCount, {op.getIn()}, inStart,
            inCount,
            "overlapping shifted in-place mul_imag_unit is not supported"))) {
      return failure();
    }

    int64_t alpha = static_cast<int64_t>(modParams.params.getAux().size());
    int64_t auxStart = static_cast<int64_t>(totalLimbs) - alpha;
    if (outCount > auxStart) {
      return op.emitOpError(llvm::formatv(
          "main limb count ({0}) exceeds module params ter + main limb count "
          "({1})",
          outCount, auxStart));
    }
    if (outStart < 0 || outStart > auxStart - outCount) {
      return op.emitOpError(llvm::formatv(
          "out_limb_range [{0}, {1}] exceeds module params ter + main limb "
          "count ({2})",
          outStart, outCount, auxStart));
    }

    FailureOr<int64_t> totalThreads =
        validateLaunchGeometry(op, outCount, degree);
    if (failed(totalThreads)) return failure();
    if (failed(validateOddModuli(op, modParams.params))) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
    getOrCreateDevicePrimesGlobal(gpuMod, modParams.params, word);
    getOrCreateDeviceQInvGlobal(gpuMod, modParams.params, word);

    std::string kernelName =
        llvm::formatv("cheddar_gpu_mul_iunit_w{0}_deg{1}", word, degree);

    Type elemType = outType.getElementType();
    auto dynMemrefType =
        MemRefType::get({ShapedType::kDynamic, degree}, elemType);
    auto dynCstMemrefType = MemRefType::get({ShapedType::kDynamic}, elemType);
    Type indexType = b.getIndexType();
    auto kernelType = FunctionType::get(
        b.getContext(),
        {dynMemrefType, dynMemrefType, dynCstMemrefType, indexType, indexType},
        {});

    gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
        gpuMod, kernelName, kernelType,
        [&](OpBuilder& kb, Location loc, Block* entryBlock) {
          ImplicitLocOpBuilder ib(loc, kb);
          Value outArg = entryBlock->getArgument(0);
          Value inArg = entryBlock->getArgument(1);
          Value iunitArg = entryBlock->getArgument(2);
          Value outStartArg = entryBlock->getArgument(3);
          Value inStartArg = entryBlock->getArgument(4);

          ThreadLimbAndCoeff coord = emitThreadLimbAndCoeff(ib, degree);
          Value outLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, outStartArg);
          Value inLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, inStartArg);

          Value primesMemref = getDevicePrimesGlobal(ib, word, totalLimbs);
          Value qInvMemref =
              getDeviceQInvGlobal(ib, word, static_cast<int64_t>(totalLimbs));
          Value q =
              memref::LoadOp::create(ib, primesMemref, ValueRange{outLimb});
          Value qInv =
              memref::LoadOp::create(ib, qInvMemref, ValueRange{outLimb});

          Value inVal = memref::LoadOp::create(
              ib, inArg, ValueRange{inLimb, coord.coeffIndex});
          Value psiVal =
              memref::LoadOp::create(ib, iunitArg, ValueRange{outLimb});

          Value cHalfDegree = arith::ConstantIndexOp::create(ib, degree / 2);
          Value isSecondHalf = arith::CmpIOp::create(
              ib, arith::CmpIPredicate::uge, coord.coeffIndex, cHalfDegree);
          Value negPsi = emitModNeg(ib, psiVal, q);
          Value factor =
              arith::SelectOp::create(ib, isSecondHalf, negPsi, psiVal);
          Value res = buildMontMulRuntime(ib, inVal, factor, q, qInv);

          memref::StoreOp::create(ib, res, outArg,
                                  ValueRange{outLimb, coord.coeffIndex});
          gpu::ReturnOp::create(ib);
        });

    Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
    Value inDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIn());
    Value iunitDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIUnit());
    Value outStartVal = arith::ConstantIndexOp::create(b, outStart);
    Value inStartVal = arith::ConstantIndexOp::create(b, inStart);

    emit1DLaunch(b, kernelFunc, *totalThreads,
                 ValueRange{outDyn, inDyn, iunitDyn, outStartVal, inStartVal},
                 kBlockDim);

    rewriter.eraseOp(op);
    return success();
  }
};

// CopyOp: out[outStart + l, i] = in[inStart + l, i]
struct ConvertCopyOp : public OpRewritePattern<CopyOp> {
  using OpRewritePattern<CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CopyOp op,
                                PatternRewriter& rewriter) const override {
    auto inType = cast<MemRefType>(op.getIn().getType());
    auto outType = cast<MemRefType>(op.getOut().getType());
    int64_t degree = inType.getDimSize(1);
    unsigned word = inType.getElementTypeBitWidth();

    int64_t inStart = 0;
    int64_t inCount = inType.getDimSize(0);
    if (auto range = op.getInLimbRange()) {
      inStart = (*range)[0];
      inCount = (*range)[1];
    }
    int64_t outStart = 0;
    int64_t outCount = outType.getDimSize(0);
    if (auto range = op.getOutLimbRange()) {
      outStart = (*range)[0];
      outCount = (*range)[1];
    }

    if (inCount != outCount) {
      return op.emitOpError("copy limb count mismatch");
    }
    if (inCount == 0) {
      rewriter.eraseOp(op);
      return success();
    }

    if (failed(validateKernelBufferType(op, inType)) ||
        failed(validateKernelBufferType(op, outType))) {
      return failure();
    }

    FailureOr<int64_t> totalThreads =
        validateLaunchGeometry(op, inCount, degree);
    if (failed(totalThreads)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

    std::string kernelName =
        llvm::formatv("cheddar_gpu_copy_w{0}_deg{1}", word, degree);

    Type elemType = inType.getElementType();
    auto dynMemrefType =
        MemRefType::get({ShapedType::kDynamic, degree}, elemType);
    Type indexType = b.getIndexType();
    auto kernelType = FunctionType::get(
        b.getContext(), {dynMemrefType, dynMemrefType, indexType, indexType},
        {});

    gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
        gpuMod, kernelName, kernelType,
        [&](OpBuilder& kb, Location loc, Block* entryBlock) {
          ImplicitLocOpBuilder ib(loc, kb);
          Value outArg = entryBlock->getArgument(0);
          Value inArg = entryBlock->getArgument(1);
          Value outStartArg = entryBlock->getArgument(2);
          Value inStartArg = entryBlock->getArgument(3);

          ThreadLimbAndCoeff coord = emitThreadLimbAndCoeff(ib, degree);
          Value inLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, inStartArg);
          Value outLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, outStartArg);

          Value val = memref::LoadOp::create(
              ib, inArg, ValueRange{inLimb, coord.coeffIndex});
          memref::StoreOp::create(ib, val, outArg,
                                  ValueRange{outLimb, coord.coeffIndex});
          gpu::ReturnOp::create(ib);
        });

    Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
    Value inDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIn());
    Value outStartVal = arith::ConstantIndexOp::create(b, outStart);
    Value inStartVal = arith::ConstantIndexOp::create(b, inStart);

    emit1DLaunch(b, kernelFunc, *totalThreads,
                 ValueRange{outDyn, inDyn, outStartVal, inStartVal}, kBlockDim);

    rewriter.eraseOp(op);
    return success();
  }
};

// ZeroPadOp: zero-fill limb range [start, end)
struct ConvertZeroPadOp : public OpRewritePattern<ZeroPadOp> {
  using OpRewritePattern<ZeroPadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ZeroPadOp op,
                                PatternRewriter& rewriter) const override {
    auto outType = cast<MemRefType>(op.getOut().getType());
    int64_t degree = outType.getDimSize(1);
    unsigned word = outType.getElementTypeBitWidth();

    ArrayRef<int64_t> range = op.getLimbRange();
    int64_t start = range[0];
    int64_t end = range[1];
    int64_t count = end - start;
    if (count <= 0) {
      rewriter.eraseOp(op);
      return success();
    }

    if (failed(validateKernelBufferType(op, outType))) return failure();

    FailureOr<int64_t> totalThreads = validateLaunchGeometry(op, count, degree);
    if (failed(totalThreads)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

    std::string kernelName =
        llvm::formatv("cheddar_gpu_zero_pad_w{0}_deg{1}", word, degree);

    Type elemType = outType.getElementType();
    auto dynMemrefType =
        MemRefType::get({ShapedType::kDynamic, degree}, elemType);
    Type indexType = b.getIndexType();
    auto kernelType =
        FunctionType::get(b.getContext(), {dynMemrefType, indexType}, {});

    gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
        gpuMod, kernelName, kernelType,
        [&](OpBuilder& kb, Location loc, Block* entryBlock) {
          ImplicitLocOpBuilder ib(loc, kb);
          Value outArg = entryBlock->getArgument(0);
          Value startLimbArg = entryBlock->getArgument(1);

          ThreadLimbAndCoeff coord = emitThreadLimbAndCoeff(ib, degree);
          Value outLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, startLimbArg);
          Value zero = arith::ConstantIntOp::create(ib, elemType, 0);
          memref::StoreOp::create(ib, zero, outArg,
                                  ValueRange{outLimb, coord.coeffIndex});
          gpu::ReturnOp::create(ib);
        });

    Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
    Value startVal = arith::ConstantIndexOp::create(b, start);

    emit1DLaunch(b, kernelFunc, *totalThreads, ValueRange{outDyn, startVal},
                 kBlockDim);

    rewriter.eraseOp(op);
    return success();
  }
};

// ModUpToMaxOp: Broadcast limb 0 and reduce modulo each target prime
struct ConvertModUpToMaxOp : public OpRewritePattern<ModUpToMaxOp> {
  using OpRewritePattern<ModUpToMaxOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ModUpToMaxOp op,
                                PatternRewriter& rewriter) const override {
    FailureOr<ValidatedPolyBuffer> validated =
        validatePolyBufferWithParams(op, op.getOut().getType());
    if (failed(validated)) return failure();

    auto inType = cast<MemRefType>(op.getIn().getType());
    if (failed(validateKernelBufferType(op, inType))) return failure();

    const ModuleParams& modParams = validated->modParams;
    MemRefType outType = validated->memrefType;
    int64_t degree = modParams.degree;
    uint32_t word = modParams.word;
    size_t totalLimbs = modParams.params.getNumLimbs();

    int64_t outStart = 0;
    int64_t outCount = outType.getDimSize(0);
    if (auto range = op.getOutLimbRange()) {
      outStart = (*range)[0];
      outCount = (*range)[1];
    }

    // Reject in-place `out == in` overlapping limb 0 when writing multiple
    // limbs: limb 0 would be overwritten while threads for other limbs read it.
    if (outCount > 1 &&
        failed(validateNoOverlappingBufferAlias(
            op, {op.getOut()}, outStart, outCount, {op.getIn()}, /*srcStart=*/0,
            /*srcCount=*/1,
            "in-place mod_up_to_max overlapping limb 0 is not supported"))) {
      return failure();
    }

    int64_t numAux = op.getNumAux().value_or(0);
    int64_t alpha = static_cast<int64_t>(modParams.params.getAux().size());
    int64_t auxStart = static_cast<int64_t>(totalLimbs) - alpha;
    if (numAux > alpha) {
      return op.emitOpError(llvm::formatv(
          "num_aux ({0}) exceeds module params aux limb count ({1})", numAux,
          alpha));
    }
    int64_t numQ = outCount - numAux;
    if (numQ > auxStart) {
      return op.emitOpError(llvm::formatv(
          "main limb count ({0}) exceeds module params ter + main limb count "
          "({1})",
          numQ, auxStart));
    }
    int64_t primeOffset = op.getPrimeOffset().value_or(outStart);
    if (primeOffset < 0 || primeOffset > auxStart - numQ) {
      return op.emitOpError(llvm::formatv(
          "prime_offset ({0}) + main limb count ({1}) out of range [0, {2}]",
          primeOffset, numQ, auxStart));
    }

    FailureOr<int64_t> totalThreads =
        validateLaunchGeometry(op, outCount, degree);
    if (failed(totalThreads)) return failure();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto module = op->getParentOfType<ModuleOp>();
    gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
    getOrCreateDevicePrimesGlobal(gpuMod, modParams.params, word);

    std::string kernelName =
        llvm::formatv("cheddar_gpu_mod_up_to_max_w{0}_deg{1}", word, degree);

    Type elemType = outType.getElementType();
    auto dynMemrefType =
        MemRefType::get({ShapedType::kDynamic, degree}, elemType);
    Type indexType = b.getIndexType();
    Type i32Type = b.getI32Type();
    auto kernelType = FunctionType::get(
        b.getContext(),
        {dynMemrefType, dynMemrefType, indexType, i32Type, i32Type, i32Type},
        {});

    gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
        gpuMod, kernelName, kernelType,
        [&](OpBuilder& kb, Location loc, Block* entryBlock) {
          ImplicitLocOpBuilder ib(loc, kb);
          Value outArg = entryBlock->getArgument(0);
          Value inArg = entryBlock->getArgument(1);
          Value outStartArg = entryBlock->getArgument(2);
          Value primeOffsetArg = entryBlock->getArgument(3);
          Value numQArg = entryBlock->getArgument(4);
          Value auxStartArg = entryBlock->getArgument(5);

          LimbCoordAndPrime coord = emitThreadLimbAndPrime(
              ib, degree, word, totalLimbs, primeOffsetArg, numQArg,
              auxStartArg, /*needsQInv=*/false);

          Value outLimb =
              arith::AddIOp::create(ib, coord.localLimbIndex, outStartArg);

          Value c0 = arith::ConstantIndexOp::create(ib, 0);
          Value inVal = memref::LoadOp::create(
              ib, inArg, ValueRange{c0, coord.coeffIndex});
          Value res = arith::RemUIOp::create(ib, inVal, coord.q);
          memref::StoreOp::create(ib, res, outArg,
                                  ValueRange{outLimb, coord.coeffIndex});
          gpu::ReturnOp::create(ib);
        });

    Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
    Value inDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIn());
    Value outStartVal = arith::ConstantIndexOp::create(b, outStart);
    Value primeOffsetVal = arith::ConstantIntOp::create(b, primeOffset, 32);
    Value numQVal = arith::ConstantIntOp::create(b, numQ, 32);
    Value auxStartVal = arith::ConstantIntOp::create(b, auxStart, 32);

    emit1DLaunch(b, kernelFunc, *totalThreads,
                 ValueRange{outDyn, inDyn, outStartVal, primeOffsetVal, numQVal,
                            auxStartVal},
                 kBlockDim);

    rewriter.eraseOp(op);
    return success();
  }
};

static LogicalResult validateDistinctOutputBuffers(Operation* op,
                                                   ArrayRef<Value> outBuffers) {
  for (size_t i = 0; i < outBuffers.size(); ++i) {
    for (size_t j = i + 1; j < outBuffers.size(); ++j) {
      if (outBuffers[i] == outBuffers[j]) {
        return op->emitOpError("output buffers must be distinct");
      }
    }
  }
  return success();
}

static LogicalResult validateGaloisFactor(Operation* op, int64_t galois,
                                          int64_t degree) {
  if (galois <= 0 || galois >= 2 * degree || (galois & 1) == 0) {
    return op->emitOpError(
        llvm::formatv("galois factor ({0}) must be an odd integer in [1, {1})",
                      galois, 2 * degree));
  }
  return success();
}

struct GaloisRevPlus1 {
  // `(brev_{bits}(coeff) + 1)` as i32 (always odd, in [1, 2N)).
  Value xRevPlus1;
  // Constant `1 : i32`, reused by `emitGaloisSrcIndex`.
  Value one32;
};

// Computes `(brev_{bits}(coeffI32) + 1)` as i32 alongside constant `1 : i32`
// for reuse across `emitGaloisSrcIndex` calls.
static GaloisRevPlus1 emitGaloisRevPlus1(ImplicitLocOpBuilder& ib,
                                         Value coeffI32, uint32_t bits) {
  assert(coeffI32.getType().isInteger(32) && "coeffI32 must be i32");
  Type i32Type = ib.getI32Type();
  Value xRev = buildBitReverse(ib, coeffI32, bits);
  Value one32 = arith::ConstantIntOp::create(ib, i32Type, 1);
  Value xRevPlus1 = arith::AddIOp::create(ib, xRev, one32);
  return {xRevPlus1, one32};
}

// Computes `src = brev_{bits}((xRevPlus1 * galoisArg - 1) mod 2^bits)` as
// index. Because both `xRevPlus1` and `galoisArg` are odd, their product minus
// 1 is even, so its bit-reversal has bit `(bits - 1) == 0` and `xSrc32` lies in
// `[0, degree)`.
//
// Keeps `(xRev + 1) * g - 1` in wrapping i32 (avoiding i64 widening and
// multi-instruction 64-bit multiplies on GPU): `xRevPlus1`, `galoisArg`, and
// `one32` are all i32, and `arith.muli`/`arith.subi` use default wrapping
// two's-complement semantics (no `nsw`/`nuw`, lowering to `mad.lo.s32` in PTX).
// Even when `(xRev + 1) * g` exceeds 2^32 (up to ~2^34 for degree 2^16),
// `validateLaunchGeometry` ensures `degree <= INT32_MAX` is a power of 2, so
// `bits = logN + 1 <= 31` and `2N = 2^bits` divides `2^32`. Wrapping mod 2^32
// therefore preserves the exact low `bits` bits (mod 2N), and the trailing
// `buildBitReverse(..., bits)` shifts out all higher bits via
// `shrui (32 - bits)` without needing an explicit `& (2N - 1)` mask.
static Value emitGaloisSrcIndex(ImplicitLocOpBuilder& ib, GaloisRevPlus1 base,
                                Value galoisArg, uint32_t bits) {
  assert(galoisArg.getType().isInteger(32) && "galoisArg must be i32");
  Value prod32 = arith::MulIOp::create(ib, base.xRevPlus1, galoisArg);
  Value prodMinus1 = arith::SubIOp::create(ib, prod32, base.one32);
  Value xSrc32 = buildBitReverse(ib, prodMinus1, bits);
  return arith::IndexCastOp::create(ib, ib.getIndexType(), xSrc32);
}

// Generic Galois automorphism lowering helper for permute and permute_2.
static LogicalResult rewritePermuteOp(
    Operation* op, PatternRewriter& rewriter, ArrayRef<Value> outBuffers,
    ArrayRef<Value> inBuffers, std::optional<int64_t> galoisAttr, bool conj,
    std::optional<ArrayRef<int64_t>> outLimbRange,
    std::optional<ArrayRef<int64_t>> inLimbRange) {
  assert(outBuffers.size() == inBuffers.size() && !outBuffers.empty());

  FailureOr<ValidatedPolyBuffer> validated =
      validatePolyBufferWithParams(op, outBuffers.front().getType());
  if (failed(validated)) return failure();

  const ModuleParams& modParams = validated->modParams;
  MemRefType outType = validated->memrefType;
  int64_t degree = modParams.degree;
  uint32_t word = modParams.word;

  int64_t outStart = 0;
  int64_t outCount = outType.getDimSize(0);
  if (outLimbRange) {
    outStart = (*outLimbRange)[0];
    outCount = (*outLimbRange)[1];
  }
  int64_t inStart = 0;
  int64_t inCount = outType.getDimSize(0);
  if (inLimbRange) {
    inStart = (*inLimbRange)[0];
    inCount = (*inLimbRange)[1];
  }
  if (inCount != outCount) {
    return op->emitOpError("permute limb count mismatch");
  }

  // Reject overlapping in-place permutation and duplicate output buffers,
  // which would race across GPU threads.
  if (failed(validateNoOverlappingBufferAlias(
          op, outBuffers, outStart, outCount, inBuffers, inStart, inCount,
          "in-place permutation is not supported")) ||
      failed(validateDistinctOutputBuffers(op, outBuffers))) {
    return failure();
  }

  FailureOr<int64_t> totalThreads =
      validateLaunchGeometry(op, outCount, degree);
  if (failed(totalThreads)) return failure();

  int64_t galois = 0;
  if (conj) {
    galois = 2 * degree - 1;
  } else {
    assert(galoisAttr.has_value() &&
           "ExactlyOneOf<galois, conj> verified on op");
    galois = *galoisAttr;
    if (failed(validateGaloisFactor(op, galois, degree))) return failure();
  }

  uint32_t bits = modParams.logN + 1;

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  auto module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  std::string kernelName =
      llvm::formatv("cheddar_gpu_{0}_w{1}_deg{2}", op->getName().stripDialect(),
                    word, degree);

  Type elemType = outType.getElementType();
  auto dynMemrefType =
      MemRefType::get({ShapedType::kDynamic, degree}, elemType);
  Type i32Type = b.getI32Type();
  Type indexType = b.getIndexType();
  size_t numPolys = outBuffers.size();

  SmallVector<Type> argTypes(2 * numPolys, dynMemrefType);
  // `galois` is validated in [1, 2 * degree) <= 2^31 - 1, so passing it as i32
  // keeps the entire Galois index calculation in 32-bit integer arithmetic.
  argTypes.append({i32Type, indexType, indexType});
  auto kernelType = FunctionType::get(b.getContext(), argTypes, {});

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        size_t argIdx = 0;
        SmallVector<Value> outArgs;
        outArgs.reserve(numPolys);
        for (size_t i = 0; i < numPolys; ++i) {
          outArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        SmallVector<Value> inArgs;
        inArgs.reserve(numPolys);
        for (size_t i = 0; i < numPolys; ++i) {
          inArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        Value galoisArg = entryBlock->getArgument(argIdx++);
        Value outStartArg = entryBlock->getArgument(argIdx++);
        Value inStartArg = entryBlock->getArgument(argIdx++);

        ThreadLimbAndCoeff coord = emitThreadLimbAndCoeff(ib, degree);

        GaloisRevPlus1 galoisBase = emitGaloisRevPlus1(ib, coord.coeff, bits);
        Value xSrcIdx = emitGaloisSrcIndex(ib, galoisBase, galoisArg, bits);

        Value inLimb =
            arith::AddIOp::create(ib, coord.localLimbIndex, inStartArg);
        Value outLimb =
            arith::AddIOp::create(ib, coord.localLimbIndex, outStartArg);

        for (size_t i = 0; i < numPolys; ++i) {
          Value val = memref::LoadOp::create(ib, inArgs[i],
                                             ValueRange{inLimb, xSrcIdx});
          memref::StoreOp::create(ib, val, outArgs[i],
                                  ValueRange{outLimb, coord.coeffIndex});
        }
        gpu::ReturnOp::create(ib);
      });

  SmallVector<Value> launchArgs;
  launchArgs.reserve(2 * numPolys + 3);
  for (Value outBuf : outBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), outBuf));
  }
  for (Value inBuf : inBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), inBuf));
  }
  launchArgs.push_back(arith::ConstantIntOp::create(b, i32Type, galois));
  launchArgs.push_back(arith::ConstantIndexOp::create(b, outStart));
  launchArgs.push_back(arith::ConstantIndexOp::create(b, inStart));

  emit1DLaunch(b, kernelFunc, *totalThreads, launchArgs, kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

// PermuteOp: Galois automorphism permutation in eval form
struct ConvertPermuteOp : public OpRewritePattern<PermuteOp> {
  using OpRewritePattern<PermuteOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PermuteOp op,
                                PatternRewriter& rewriter) const override {
    return rewritePermuteOp(op, rewriter, {op.getOut()}, {op.getIn()},
                            op.getGalois(), op.getConj(), op.getOutLimbRange(),
                            op.getInLimbRange());
  }
};

// Permute2Op: Galois automorphism permutation for two polynomials
struct ConvertPermute2Op : public OpRewritePattern<Permute2Op> {
  using OpRewritePattern<Permute2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Permute2Op op,
                                PatternRewriter& rewriter) const override {
    return rewritePermuteOp(op, rewriter, {op.getOutBx(), op.getOutAx()},
                            {op.getInBx(), op.getInAx()}, op.getGalois(),
                            op.getConj(), op.getOutLimbRange(),
                            op.getInLimbRange());
  }
};

// Generic Galois automorphism accumulation lowering helper for permute_accum
// and permute_accum_2.
static LogicalResult rewritePermuteAccumOp(
    Operation* op, PatternRewriter& rewriter, StringRef opName,
    ArrayRef<Value> outBuffers, ArrayRef<Value> accBuffers,
    ArrayRef<ValueRange> srcPolys, ArrayRef<int64_t> galoisFactors,
    std::optional<ArrayRef<int64_t>> outLimbRange,
    std::optional<int64_t> primeOffsetAttr, std::optional<int64_t> numAuxAttr) {
  size_t numPolys = outBuffers.size();
  size_t numSrcs = galoisFactors.size();
  assert(numPolys > 0 && srcPolys.size() == numPolys);
  assert(accBuffers.empty() || accBuffers.size() == numPolys);
  assert(numSrcs > 0);
  assert(llvm::all_of(srcPolys,
                      [&](ValueRange s) { return s.size() == numSrcs; }));
  bool hasAcc = !accBuffers.empty();

  FailureOr<ValidatedPolyBuffer> validated =
      validatePolyBufferWithParams(op, outBuffers.front().getType());
  if (failed(validated)) return failure();

  const ModuleParams& modParams = validated->modParams;
  MemRefType outType = validated->memrefType;
  int64_t degree = modParams.degree;
  uint32_t word = modParams.word;
  size_t totalLimbs = modParams.params.getNumLimbs();

  int64_t outStart = 0;
  int64_t outCount = outType.getDimSize(0);
  if (outLimbRange) {
    outStart = (*outLimbRange)[0];
    outCount = (*outLimbRange)[1];
  }

  // Reject in-place permutation and duplicate output buffers, which would race
  // across GPU threads. Because `out`, `acc`, and `srcs` all share the same
  // buffer shape and active `[outStart, outStart + outCount)` limb slice,
  // `acc == out` is always safe in-place (each thread reads and writes the same
  // `(limb, coeff)` slot), while any `srcs[k] == out` races across permuted
  // coefficient indices.
  for (ValueRange srcs : srcPolys) {
    if (failed(validateNoOverlappingBufferAlias(
            op, outBuffers, outStart, outCount, srcs, outStart, outCount,
            "in-place permutation is not supported"))) {
      return failure();
    }
  }
  if (failed(validateDistinctOutputBuffers(op, outBuffers))) return failure();

  int64_t numAux = numAuxAttr.value_or(0);
  int64_t alpha = static_cast<int64_t>(modParams.params.getAux().size());
  int64_t auxStart = static_cast<int64_t>(totalLimbs) - alpha;
  if (numAux > alpha) {
    return op->emitOpError(llvm::formatv(
        "num_aux ({0}) exceeds module params aux limb count ({1})", numAux,
        alpha));
  }
  if (numAux > outCount) {
    return op->emitOpError(llvm::formatv(
        "num_aux ({0}) exceeds active limb count ({1})", numAux, outCount));
  }
  int64_t numQ = outCount - numAux;
  if (numQ > auxStart) {
    return op->emitOpError(llvm::formatv(
        "main limb count ({0}) exceeds module params ter + main limb count "
        "({1})",
        numQ, auxStart));
  }
  int64_t primeOffset = primeOffsetAttr.value_or(outStart);
  if (primeOffset < 0 || primeOffset > auxStart - numQ) {
    return op->emitOpError(llvm::formatv(
        "prime_offset ({0}) + main limb count ({1}) out of range [0, {2}]",
        primeOffset, numQ, auxStart));
  }

  FailureOr<int64_t> totalThreads =
      validateLaunchGeometry(op, outCount, degree);
  if (failed(totalThreads)) return failure();

  for (int64_t gf : galoisFactors) {
    if (failed(validateGaloisFactor(op, gf, degree))) return failure();
  }

  uint32_t bits = modParams.logN + 1;

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  auto module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, modParams.params, word);

  std::string kernelName =
      llvm::formatv("cheddar_gpu_{0}_w{1}_deg{2}_k{3}{4}", opName, word, degree,
                    numSrcs, hasAcc ? "_acc" : "");

  Type elemType = outType.getElementType();
  auto dynMemrefType =
      MemRefType::get({ShapedType::kDynamic, degree}, elemType);
  Type i32Type = b.getI32Type();

  size_t numBufferArgs = numPolys * ((hasAcc ? 2 : 1) + numSrcs);
  SmallVector<Type> argTypes(numBufferArgs, dynMemrefType);
  // Each galois factor is validated in [1, 2 * degree) <= 2^31 - 1, so passing
  // them as i32 keeps the entire Galois index calculation in 32-bit arithmetic.
  argTypes.append(numSrcs, i32Type);
  argTypes.append({i32Type, i32Type, i32Type, i32Type});
  auto kernelType = FunctionType::get(b.getContext(), argTypes, {});

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        size_t argIdx = 0;
        SmallVector<Value> outArgs;
        outArgs.reserve(numPolys);
        for (size_t p = 0; p < numPolys; ++p) {
          outArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        SmallVector<Value> accArgs;
        if (hasAcc) {
          accArgs.reserve(numPolys);
          for (size_t p = 0; p < numPolys; ++p) {
            accArgs.push_back(entryBlock->getArgument(argIdx++));
          }
        }
        SmallVector<Value> srcArgs;
        srcArgs.reserve(numSrcs * numPolys);
        for (size_t k = 0; k < numSrcs; ++k) {
          for (size_t p = 0; p < numPolys; ++p) {
            srcArgs.push_back(entryBlock->getArgument(argIdx++));
          }
        }
        SmallVector<Value> galoisArgs;
        galoisArgs.reserve(numSrcs);
        for (size_t k = 0; k < numSrcs; ++k) {
          galoisArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        Value outStartArg = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg = entryBlock->getArgument(argIdx++);
        Value numQArg = entryBlock->getArgument(argIdx++);
        Value auxStartArg = entryBlock->getArgument(argIdx++);

        LimbCoordAndPrime coord = emitThreadLimbAndPrime(
            ib, degree, word, totalLimbs, primeOffsetArg, numQArg, auxStartArg,
            /*needsQInv=*/false);

        Type indexType = ib.getIndexType();
        Value outStartIdx =
            arith::IndexCastOp::create(ib, indexType, outStartArg);
        Value limb =
            arith::AddIOp::create(ib, coord.localLimbIndex, outStartIdx);
        GaloisRevPlus1 galoisBase = emitGaloisRevPlus1(ib, coord.coeff, bits);

        SmallVector<Value> accVals(numPolys);
        if (hasAcc) {
          for (size_t p = 0; p < numPolys; ++p) {
            accVals[p] = memref::LoadOp::create(
                ib, accArgs[p], ValueRange{limb, coord.coeffIndex});
          }
        }

        for (size_t k = 0; k < numSrcs; ++k) {
          Value xSrcIdx =
              emitGaloisSrcIndex(ib, galoisBase, galoisArgs[k], bits);
          for (size_t p = 0; p < numPolys; ++p) {
            Value srcVal = memref::LoadOp::create(ib, srcArgs[k * numPolys + p],
                                                  ValueRange{limb, xSrcIdx});
            accVals[p] = accVals[p]
                             ? emitModAdd(ib, accVals[p], srcVal, coord.q)
                             : srcVal;
          }
        }

        for (size_t p = 0; p < numPolys; ++p) {
          memref::StoreOp::create(ib, accVals[p], outArgs[p],
                                  ValueRange{limb, coord.coeffIndex});
        }
        gpu::ReturnOp::create(ib);
      });

  SmallVector<Value> launchArgs;
  launchArgs.reserve(numBufferArgs + numSrcs + 4);
  for (Value outBuf : outBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), outBuf));
  }
  for (Value accBuf : accBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), accBuf));
  }
  for (size_t k = 0; k < numSrcs; ++k) {
    for (size_t p = 0; p < numPolys; ++p) {
      launchArgs.push_back(
          castToDynamicFirstDim(b, op->getLoc(), srcPolys[p][k]));
    }
  }
  for (int64_t gf : galoisFactors) {
    launchArgs.push_back(arith::ConstantIntOp::create(b, i32Type, gf));
  }
  launchArgs.push_back(arith::ConstantIntOp::create(b, outStart, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, primeOffset, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, numQ, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, auxStart, 32));

  emit1DLaunch(b, kernelFunc, *totalThreads, launchArgs, kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

// PermuteAccumOp: out = (acc +) sum_k permute(srcs[k], galois_factors[k])
struct ConvertPermuteAccumOp : public OpRewritePattern<PermuteAccumOp> {
  using OpRewritePattern<PermuteAccumOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PermuteAccumOp op,
                                PatternRewriter& rewriter) const override {
    SmallVector<Value> accBuffers;
    if (Value acc = op.getAcc()) {
      accBuffers.push_back(acc);
    }
    return rewritePermuteAccumOp(op, rewriter, "permute_accum", {op.getOut()},
                                 accBuffers, {op.getSrcs()},
                                 op.getGaloisFactors(), op.getOutLimbRange(),
                                 op.getPrimeOffset(), op.getNumAux());
  }
};

// PermuteAccum2Op: {out_bx, out_ax} = ({acc_bx, acc_ax} +) sum_k permute
struct ConvertPermuteAccum2Op : public OpRewritePattern<PermuteAccum2Op> {
  using OpRewritePattern<PermuteAccum2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(PermuteAccum2Op op,
                                PatternRewriter& rewriter) const override {
    SmallVector<Value> accBuffers;
    if (op.getAccBx()) {
      accBuffers = {op.getAccBx(), op.getAccAx()};
    }
    return rewritePermuteAccumOp(
        op, rewriter, "permute_accum_2", {op.getOutBx(), op.getOutAx()},
        accBuffers, {op.getSrcsBx(), op.getSrcsAx()}, op.getGaloisFactors(),
        op.getOutLimbRange(), op.getPrimeOffset(), op.getNumAux());
  }
};

// TensorOp: out_bx = b1*b2, out_ax = b1*a2 + a1*b2, out_rx = a1*a2
// Uses Karatsuba multiplication matching Cheddar's `kernel::Tensor`
// (cheddar/src/core/ElementWise.cu):
//   s1 = (b1 - q) + a1  in [-q, q - 2]  (fits in signed iW since q < 2^(W-1))
//   s2 = (b2 - q) + a2  in [-q, q - 2]
//   s1 * s2 in [-q*(q - 2), q^2] subset [-q * 2^(W-1), q * 2^(W-1) - 1]
//   out_ax = MontMul(s1, s2) - out_bx - out_rx (mod q)
struct ConvertTensorOp : public OpRewritePattern<TensorOp> {
  using OpRewritePattern<TensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TensorOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "tensor", {op.getOutBx(), op.getOutAx(), op.getOutRx()},
        {op.getSrc1Bx(), op.getSrc1Ax(), op.getSrc2Bx(), op.getSrc2Ax()},
        /*numAuxAttr=*/std::nullopt,
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value qInv) -> SmallVector<Value> {
          Value b1SubQ = arith::SubIOp::create(b, ins[0], q);
          Value s1 = arith::AddIOp::create(b, b1SubQ, ins[1]);
          Value b2SubQ = arith::SubIOp::create(b, ins[2], q);
          Value s2 = arith::AddIOp::create(b, b2SubQ, ins[3]);
          Value cross = buildMontMulRuntime(b, s1, s2, q, qInv);
          Value outBx = buildMontMulRuntime(b, ins[0], ins[2], q, qInv);
          Value outRx = buildMontMulRuntime(b, ins[1], ins[3], q, qInv);
          Value outAx = emitModSub(b, cross, outBx, q);
          outAx = emitModSub(b, outAx, outRx, q);
          return {outBx, outAx, outRx};
        },
        /*needsQInv=*/true);
  }
};

// TensorSquareOp: out_bx = b*b, out_ax = 2*b*a, out_rx = a*a
struct ConvertTensorSquareOp : public OpRewritePattern<TensorSquareOp> {
  using OpRewritePattern<TensorSquareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TensorSquareOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(
        op, rewriter, "tensor_square",
        {op.getOutBx(), op.getOutAx(), op.getOutRx()},
        {op.getSrcBx(), op.getSrcAx()},
        /*numAuxAttr=*/std::nullopt,
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins, Value q,
           Value qInv) -> SmallVector<Value> {
          Value outBx = buildMontMulRuntime(b, ins[0], ins[0], q, qInv);
          Value ba = buildMontMulRuntime(b, ins[0], ins[1], q, qInv);
          Value outAx = emitModAdd(b, ba, ba, q);
          Value outRx = buildMontMulRuntime(b, ins[1], ins[1], q, qInv);
          return {outBx, outAx, outRx};
        },
        /*needsQInv=*/true);
  }
};

struct SrcLimbOffsets {
  // Limb offset added to `localLimb` for Q limbs (`localLimb < numQ`).
  int64_t qOffset;
  // Limb offset added to `localLimb` for aux limbs (`localLimb >= numQ`).
  int64_t auxOffset;
};

// Computes per-source `(qOffset, auxOffset)` mapping `localLimb` in
// `[0, outCount)` into a source buffer of `srcLimbs` limbs. Buffers matching
// the active `outCount` are indexed directly at `localLimb`; larger
// (full-level) buffers skip `primeOffset` leading Q limbs and jump
// `srcNumQ - numQ` dropped main limbs to reach the trailing `numAux` auxiliary
// limbs.
static FailureOr<SrcLimbOffsets> computeSrcLimbOffsets(
    Operation* op, int64_t srcLimbs, int64_t outCount, int64_t numQ,
    int64_t numAux, int64_t primeOffset, StringRef srcKind) {
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (srcLimbs > kMaxI32) {
    return op->emitOpError(
        "elements or total threads exceed 32-bit signed integer range");
  }
  if (srcLimbs <= outCount) {
    return SrcLimbOffsets{0, 0};
  }
  int64_t srcNumQ = srcLimbs - numAux;
  if (primeOffset > srcNumQ - numQ) {
    return op->emitOpError(llvm::formatv(
        "prime_offset ({0}) + main limb count ({1}) exceeds {2} source main "
        "limb count ({3})",
        primeOffset, numQ, srcKind, srcNumQ));
  }
  return SrcLimbOffsets{primeOffset, srcNumQ - numQ};
}

// Emits `index_cast(localLimb + (isAux ? auxOffsetArg : qOffsetArg))`.
static Value emitSrcLimbIndex(ImplicitLocOpBuilder& ib,
                              const LimbCoordAndPrime& coord, Value qOffsetArg,
                              Value auxOffsetArg) {
  Value offset =
      arith::SelectOp::create(ib, coord.isAux, auxOffsetArg, qOffsetArg);
  Value limb = arith::AddIOp::create(ib, coord.localLimb, offset);
  return arith::IndexCastOp::create(ib, ib.getIndexType(), limb);
}

// Generic Montgomery multiply-accumulate lowering helper for cp_accum,
// cp_accum_add, cp_accum_2, and cp_accum_add_2.
static LogicalResult rewriteCPAccumOp(
    Operation* op, PatternRewriter& rewriter, StringRef opName,
    ArrayRef<Value> outBuffers, ArrayRef<Value> accBuffers,
    ArrayRef<ValueRange> ctSrcPolys, ValueRange commonSrcs,
    std::optional<ArrayRef<int64_t>> outLimbRange,
    std::optional<int64_t> primeOffsetAttr, std::optional<int64_t> numAuxAttr) {
  size_t numPolys = outBuffers.size();
  size_t numSrcs = commonSrcs.size();
  assert(numPolys > 0 && ctSrcPolys.size() == numPolys);
  assert(accBuffers.empty() || accBuffers.size() == numPolys);
  assert(numSrcs > 0);
  assert(llvm::all_of(ctSrcPolys,
                      [&](ValueRange s) { return s.size() == numSrcs; }));
  bool hasAcc = !accBuffers.empty();

  FailureOr<ValidatedPolyBuffer> validated =
      validatePolyBufferWithParams(op, outBuffers.front().getType());
  if (failed(validated)) return failure();
  if (failed(validateDistinctOutputBuffers(op, outBuffers))) return failure();

  const ModuleParams& modParams = validated->modParams;
  MemRefType outType = validated->memrefType;
  int64_t outTotalLimbs = outType.getDimSize(0);
  int64_t degree = modParams.degree;
  uint32_t word = modParams.word;
  size_t totalLimbs = modParams.params.getNumLimbs();

  SmallVector<bool> commonIs1D;
  commonIs1D.reserve(numSrcs);
  for (size_t k = 0; k < numSrcs; ++k) {
    auto ct0Type = dyn_cast<MemRefType>(ctSrcPolys[0][k].getType());
    if (!ct0Type || failed(validateKernelBufferType(op, ct0Type))) {
      return failure();
    }
    for (size_t p = 1; p < numPolys; ++p) {
      auto ctpType = dyn_cast<MemRefType>(ctSrcPolys[p][k].getType());
      if (!ctpType || failed(validateKernelBufferType(op, ctpType))) {
        return failure();
      }
      if (ctpType.getDimSize(0) != ct0Type.getDimSize(0)) {
        return op->emitOpError(llvm::formatv(
            "ct source polynomial limb counts mismatch at index {0} ({1} vs "
            "{2})",
            k, ct0Type.getDimSize(0), ctpType.getDimSize(0)));
      }
    }
    auto commonType = dyn_cast<MemRefType>(commonSrcs[k].getType());
    if (!commonType || failed(validateKernelBufferType(op, commonType))) {
      return failure();
    }
    if (commonType.getElementTypeBitWidth() != word) {
      return op->emitOpError(llvm::formatv(
          "operand bitwidth ({0}) does not match module params word ({1})",
          commonType.getElementTypeBitWidth(), word));
    }
    commonIs1D.push_back(commonType.getRank() == 1);
  }

  int64_t outStart = 0;
  int64_t outCount = outTotalLimbs;
  if (outLimbRange) {
    outStart = (*outLimbRange)[0];
    outCount = (*outLimbRange)[1];
  }

  int64_t numAux = numAuxAttr.value_or(0);
  int64_t alpha = static_cast<int64_t>(modParams.params.getAux().size());
  int64_t auxStart = static_cast<int64_t>(totalLimbs) - alpha;
  if (numAux > alpha) {
    return op->emitOpError(llvm::formatv(
        "num_aux ({0}) exceeds module params aux limb count ({1})", numAux,
        alpha));
  }
  if (numAux > outCount) {
    return op->emitOpError(llvm::formatv(
        "num_aux ({0}) exceeds active limb count ({1})", numAux, outCount));
  }
  int64_t numQ = outCount - numAux;
  if (numQ > auxStart) {
    return op->emitOpError(llvm::formatv(
        "main limb count ({0}) exceeds module params ter + main limb count "
        "({1})",
        numQ, auxStart));
  }
  int64_t primeOffset = primeOffsetAttr.value_or(outStart);
  if (primeOffset < 0 || primeOffset > auxStart - numQ) {
    return op->emitOpError(llvm::formatv(
        "prime_offset ({0}) + main limb count ({1}) out of range [0, {2}]",
        primeOffset, numQ, auxStart));
  }

  FailureOr<int64_t> totalThreads =
      validateLaunchGeometry(op, outCount, degree);
  if (failed(totalThreads)) return failure();

  SmallVector<SrcLimbOffsets> ctOffsets;
  SmallVector<SrcLimbOffsets> commonOffsets;
  ctOffsets.reserve(numSrcs);
  commonOffsets.reserve(numSrcs);
  auto checkShiftedInPlaceAlias = [&](Value srcBuf,
                                      SrcLimbOffsets offs) -> LogicalResult {
    StringRef kErr =
        "overlapping shifted in-place accumulation is not supported";
    if (offs.qOffset != outStart && failed(validateNoOverlappingBufferAlias(
                                        op, outBuffers, outStart, outCount,
                                        srcBuf, offs.qOffset, numQ, kErr))) {
      return failure();
    }
    if (offs.auxOffset != outStart &&
        failed(validateNoOverlappingBufferAlias(
            op, outBuffers, outStart, outCount, srcBuf, numQ + offs.auxOffset,
            numAux, kErr))) {
      return failure();
    }
    return success();
  };
  for (size_t k = 0; k < numSrcs; ++k) {
    int64_t ctLimbs =
        cast<MemRefType>(ctSrcPolys[0][k].getType()).getDimSize(0);
    FailureOr<SrcLimbOffsets> ctOffs = computeSrcLimbOffsets(
        op, ctLimbs, outCount, numQ, numAux, primeOffset, "ct");
    if (failed(ctOffs)) return failure();
    ctOffsets.push_back(*ctOffs);

    int64_t commonLimbs =
        cast<MemRefType>(commonSrcs[k].getType()).getDimSize(0);
    FailureOr<SrcLimbOffsets> commonOffs = computeSrcLimbOffsets(
        op, commonLimbs, outCount, numQ, numAux, primeOffset, "common");
    if (failed(commonOffs)) return failure();
    commonOffsets.push_back(*commonOffs);

    for (size_t p = 0; p < numPolys; ++p) {
      if (failed(checkShiftedInPlaceAlias(ctSrcPolys[p][k], *ctOffs))) {
        return failure();
      }
    }
    if (!commonIs1D[k] &&
        failed(checkShiftedInPlaceAlias(commonSrcs[k], *commonOffs))) {
      return failure();
    }
  }

  if (failed(validateOddModuli(op, modParams.params))) return failure();

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  auto module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  getOrCreateDevicePrimesGlobal(gpuMod, modParams.params, word);
  getOrCreateDeviceQInvGlobal(gpuMod, modParams.params, word);

  std::string kernelName = llvm::formatv("cheddar_gpu_{0}_w{1}_deg{2}_k{3}",
                                         opName, word, degree, numSrcs);
  for (bool is1D : commonIs1D) {
    kernelName += is1D ? "_r1" : "_r2";
  }

  Type elemType = outType.getElementType();
  auto dynMemrefType =
      MemRefType::get({ShapedType::kDynamic, degree}, elemType);
  auto dynCstMemrefType = MemRefType::get({ShapedType::kDynamic}, elemType);
  Type i32Type = b.getI32Type();

  SmallVector<Type> argTypes;
  argTypes.append(numPolys, dynMemrefType);
  if (hasAcc) {
    argTypes.append(numPolys, dynMemrefType);
  }
  for (size_t k = 0; k < numSrcs; ++k) {
    argTypes.append(numPolys, dynMemrefType);
    argTypes.push_back(commonIs1D[k] ? dynCstMemrefType : dynMemrefType);
  }
  argTypes.append(4, i32Type);
  argTypes.append(4 * numSrcs, i32Type);
  auto kernelType = FunctionType::get(b.getContext(), argTypes, {});

  gpu::GPUFuncOp kernelFunc = getOrCreateKernel(
      gpuMod, kernelName, kernelType,
      [&](OpBuilder& kb, Location loc, Block* entryBlock) {
        ImplicitLocOpBuilder ib(loc, kb);
        size_t argIdx = 0;
        SmallVector<Value> outArgs;
        outArgs.reserve(numPolys);
        for (size_t p = 0; p < numPolys; ++p) {
          outArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        SmallVector<Value> accArgs;
        if (hasAcc) {
          accArgs.reserve(numPolys);
          for (size_t p = 0; p < numPolys; ++p) {
            accArgs.push_back(entryBlock->getArgument(argIdx++));
          }
        }
        SmallVector<Value> ctArgs;
        ctArgs.reserve(numSrcs * numPolys);
        SmallVector<Value> commonArgs;
        commonArgs.reserve(numSrcs);
        for (size_t k = 0; k < numSrcs; ++k) {
          for (size_t p = 0; p < numPolys; ++p) {
            ctArgs.push_back(entryBlock->getArgument(argIdx++));
          }
          commonArgs.push_back(entryBlock->getArgument(argIdx++));
        }
        Value outStartArg = entryBlock->getArgument(argIdx++);
        Value primeOffsetArg = entryBlock->getArgument(argIdx++);
        Value numQArg = entryBlock->getArgument(argIdx++);
        Value auxStartArg = entryBlock->getArgument(argIdx++);
        SmallVector<Value> ctOffsetArgs;
        SmallVector<Value> ctAuxOffsetArgs;
        SmallVector<Value> commonOffsetArgs;
        SmallVector<Value> commonAuxOffsetArgs;
        ctOffsetArgs.reserve(numSrcs);
        ctAuxOffsetArgs.reserve(numSrcs);
        commonOffsetArgs.reserve(numSrcs);
        commonAuxOffsetArgs.reserve(numSrcs);
        for (size_t k = 0; k < numSrcs; ++k) {
          ctOffsetArgs.push_back(entryBlock->getArgument(argIdx++));
          ctAuxOffsetArgs.push_back(entryBlock->getArgument(argIdx++));
          commonOffsetArgs.push_back(entryBlock->getArgument(argIdx++));
          commonAuxOffsetArgs.push_back(entryBlock->getArgument(argIdx++));
        }

        LimbCoordAndPrime coord = emitThreadLimbAndPrime(
            ib, degree, word, totalLimbs, primeOffsetArg, numQArg, auxStartArg,
            /*needsQInv=*/true);

        Type indexType = ib.getIndexType();
        Value outStartIdx =
            arith::IndexCastOp::create(ib, indexType, outStartArg);
        Value outLimb =
            arith::AddIOp::create(ib, coord.localLimbIndex, outStartIdx);

        SmallVector<Value> accVals(numPolys);
        if (hasAcc) {
          for (size_t p = 0; p < numPolys; ++p) {
            accVals[p] = memref::LoadOp::create(
                ib, accArgs[p], ValueRange{outLimb, coord.coeffIndex});
          }
        }

        for (size_t k = 0; k < numSrcs; ++k) {
          Value ctLimb =
              emitSrcLimbIndex(ib, coord, ctOffsetArgs[k], ctAuxOffsetArgs[k]);
          Value commonLimb = emitSrcLimbIndex(ib, coord, commonOffsetArgs[k],
                                              commonAuxOffsetArgs[k]);
          Value commonVal;
          if (commonIs1D[k]) {
            commonVal = memref::LoadOp::create(ib, commonArgs[k],
                                               ValueRange{commonLimb});
          } else {
            commonVal = memref::LoadOp::create(
                ib, commonArgs[k], ValueRange{commonLimb, coord.coeffIndex});
          }

          for (size_t p = 0; p < numPolys; ++p) {
            Value ctVal =
                memref::LoadOp::create(ib, ctArgs[k * numPolys + p],
                                       ValueRange{ctLimb, coord.coeffIndex});
            Value prod =
                buildMontMulRuntime(ib, ctVal, commonVal, coord.q, coord.qInv);
            accVals[p] =
                accVals[p] ? emitModAdd(ib, accVals[p], prod, coord.q) : prod;
          }
        }

        for (size_t p = 0; p < numPolys; ++p) {
          memref::StoreOp::create(ib, accVals[p], outArgs[p],
                                  ValueRange{outLimb, coord.coeffIndex});
        }
        gpu::ReturnOp::create(ib);
      });

  SmallVector<Value> launchArgs;
  launchArgs.reserve(argTypes.size());
  for (Value outBuf : outBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), outBuf));
  }
  for (Value accBuf : accBuffers) {
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), accBuf));
  }
  for (size_t k = 0; k < numSrcs; ++k) {
    for (size_t p = 0; p < numPolys; ++p) {
      launchArgs.push_back(
          castToDynamicFirstDim(b, op->getLoc(), ctSrcPolys[p][k]));
    }
    launchArgs.push_back(castToDynamicFirstDim(b, op->getLoc(), commonSrcs[k]));
  }
  launchArgs.push_back(arith::ConstantIntOp::create(b, outStart, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, primeOffset, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, numQ, 32));
  launchArgs.push_back(arith::ConstantIntOp::create(b, auxStart, 32));
  for (size_t k = 0; k < numSrcs; ++k) {
    launchArgs.push_back(
        arith::ConstantIntOp::create(b, ctOffsets[k].qOffset, 32));
    launchArgs.push_back(
        arith::ConstantIntOp::create(b, ctOffsets[k].auxOffset, 32));
    launchArgs.push_back(
        arith::ConstantIntOp::create(b, commonOffsets[k].qOffset, 32));
    launchArgs.push_back(
        arith::ConstantIntOp::create(b, commonOffsets[k].auxOffset, 32));
  }

  emit1DLaunch(b, kernelFunc, *totalThreads, launchArgs, kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

// CPAccumOp: out = sum_k MontMul(ct_srcs[k], common_srcs[k])
struct ConvertCPAccumOp : public OpRewritePattern<CPAccumOp> {
  using OpRewritePattern<CPAccumOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CPAccumOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteCPAccumOp(op, rewriter, "cp_accum", {op.getOut()},
                            /*accBuffers=*/{}, {op.getCtSrcs()},
                            op.getCommonSrcs(), op.getOutLimbRange(),
                            op.getPrimeOffset(), op.getNumAux());
  }
};

// CPAccumAddOp: out = acc + sum_k MontMul(ct_srcs[k], common_srcs[k])
struct ConvertCPAccumAddOp : public OpRewritePattern<CPAccumAddOp> {
  using OpRewritePattern<CPAccumAddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CPAccumAddOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteCPAccumOp(op, rewriter, "cp_accum_add", {op.getOut()},
                            {op.getAcc()}, {op.getCtSrcs()}, op.getCommonSrcs(),
                            op.getOutLimbRange(), op.getPrimeOffset(),
                            op.getNumAux());
  }
};

// CPAccum2Op: {out_bx, out_ax} = sum_k MontMul({ct_bx[k], ct_ax[k]},
// common_srcs[k])
struct ConvertCPAccum2Op : public OpRewritePattern<CPAccum2Op> {
  using OpRewritePattern<CPAccum2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(CPAccum2Op op,
                                PatternRewriter& rewriter) const override {
    return rewriteCPAccumOp(
        op, rewriter, "cp_accum_2", {op.getOutBx(), op.getOutAx()},
        /*accBuffers=*/{}, {op.getCtBxSrcs(), op.getCtAxSrcs()},
        op.getCommonSrcs(), op.getOutLimbRange(), op.getPrimeOffset(),
        op.getNumAux());
  }
};

// CPAccumAdd2Op: {out_bx, out_ax} = {acc_bx, acc_ax} + sum_k
// MontMul({ct_bx[k], ct_ax[k]}, common_srcs[k])
struct ConvertCPAccumAdd2Op : public OpRewritePattern<CPAccumAdd2Op> {
  using OpRewritePattern<CPAccumAdd2Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(CPAccumAdd2Op op,
                                PatternRewriter& rewriter) const override {
    return rewriteCPAccumOp(
        op, rewriter, "cp_accum_add_2", {op.getOutBx(), op.getOutAx()},
        {op.getAccBx(), op.getAccAx()}, {op.getCtBxSrcs(), op.getCtAxSrcs()},
        op.getCommonSrcs(), op.getOutLimbRange(), op.getPrimeOffset(),
        op.getNumAux());
  }
};

struct CheddarGPUToGPU : public impl::CheddarGPUToGPUBase<CheddarGPUToGPU> {
  using impl::CheddarGPUToGPUBase<CheddarGPUToGPU>::CheddarGPUToGPUBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    RewritePatternSet patterns(context);
    patterns
        .add<ConvertAddOp, ConvertSubOp, ConvertNegOp, ConvertAdd2Op,
             ConvertSub2Op, ConvertNeg2Op, ConvertMulOp, ConvertAddConstOp,
             ConvertSubConstOp, ConvertSubOppositeConstOp, ConvertMulConstOp,
             ConvertMulImaginaryUnitOp, ConvertCPAccumOp, ConvertCPAccumAddOp,
             ConvertCPAccum2Op, ConvertCPAccumAdd2Op, ConvertCopyOp,
             ConvertZeroPadOp, ConvertModUpToMaxOp, ConvertPermuteOp,
             ConvertPermute2Op, ConvertPermuteAccumOp, ConvertPermuteAccum2Op,
             ConvertTensorOp, ConvertTensorSquareOp>(context);

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect, gpu::GPUDialect,
                           LLVM::LLVMDialect, memref::MemRefDialect>();
    target.addIllegalOp<AddOp, SubOp, NegOp, Add2Op, Sub2Op, Neg2Op, MulOp,
                        AddConstOp, SubConstOp, SubOppositeConstOp, MulConstOp,
                        MulImaginaryUnitOp, CPAccumOp, CPAccumAddOp, CPAccum2Op,
                        CPAccumAdd2Op, CopyOp, ZeroPadOp, ModUpToMaxOp,
                        PermuteOp, Permute2Op, PermuteAccumOp, PermuteAccum2Op,
                        TensorOp, TensorSquareOp>();

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    // Modules nested in this one can carry params of their own.
    module->walk([](ModuleOp m) {
      m->removeAttr(CheddarGPUDialect::kCheddarGpuParamsAttr);
    });
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createCheddarGPUToGPUPass() {
  return std::make_unique<CheddarGPUToGPU>();
}

}  // namespace cheddar_gpu
}  // namespace heir
}  // namespace mlir
