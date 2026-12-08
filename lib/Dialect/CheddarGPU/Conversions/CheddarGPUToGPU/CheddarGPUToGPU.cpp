#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/CheddarGPUToGPU.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "lib/Dialect/CheddarGPU/Conversions/CheddarGPUToGPU/KernelBuilders.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUAttributes.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUDialect.h"
#include "lib/Dialect/CheddarGPU/IR/CheddarGPUOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"   // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/GPU/IR/GPUDialectDecl.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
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
  // Coefficient index in [0, degree) within the polynomial limb.
  Value coeffIndex;
  // Modulus q loaded from @__cheddar_primes for this thread's limb.
  Value q;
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

static FailureOr<ElementwiseLaunchInfo> extractElementwiseInfo(
    Operation* op, Type outBufType, std::optional<int64_t> numAuxAttr) {
  if (auto dstOp = dyn_cast<DestinationStyleOpInterface>(op)) {
    if (!dstOp.hasPureBufferSemantics()) {
      return op->emitOpError(
          "requires buffer operands; run --one-shot-bufferize before "
          "--cheddar-gpu-to-gpu");
    }
  }

  auto outType = dyn_cast<MemRefType>(outBufType);
  if (!outType) {
    return op->emitOpError("requires memref operands");
  }

  auto modParams = getModuleParams(op);
  if (!modParams) {
    return op->emitOpError("missing cheddar_gpu.params on module");
  }

  int64_t outCount = outType.getDimSize(0);
  int64_t degree = modParams->degree;
  uint32_t word = modParams->word;
  size_t totalLimbs = modParams->params.getNumLimbs();

  if (outType.getRank() != 2 || outType.getDimSize(1) != degree) {
    return op->emitOpError(llvm::formatv(
        "operand degree ({0}) does not match module params degree ({1})",
        outType.getRank() == 2 ? outType.getDimSize(1) : -1, degree));
  }
  if (outType.getElementTypeBitWidth() != word) {
    return op->emitOpError(llvm::formatv(
        "operand bitwidth ({0}) does not match module params word ({1})",
        outType.getElementTypeBitWidth(), word));
  }
  // The ops' AllTypesMatch constraints give every polynomial buffer this same
  // type, so checking the first output covers all of them.
  if (failed(validateKernelBufferType(op, outType))) return failure();

  int64_t numAux = numAuxAttr.value_or(0);
  int64_t alpha = static_cast<int64_t>(modParams->params.getAux().size());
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
  Value localLimb;
  Value coeffIndex;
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
  return {localLimb, coeffIndex, localLimbIndex};
}

// Emits GPU thread indexing to map the current 1-D thread ID to its
// (localLimbIndex, coeffIndex) pair and loads the corresponding prime modulus
// `q` from `@__cheddar_primes`, offsetting main limbs by `primeOffsetArg` and
// auxiliary limbs (>= `numQArg`) into `auxStartArg`.
static LimbCoordAndPrime emitThreadLimbAndPrime(
    ImplicitLocOpBuilder& ib, int64_t degree, uint32_t word, size_t totalLimbs,
    Value primeOffsetArg, Value numQArg, Value auxStartArg) {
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
  return {coord.localLimbIndex, coord.coeffIndex, q};
}

// Generic elementwise lowering helper for ops with `outBuffers.size()` output
// buffers and `inBuffers.size()` input buffers (all sharing shape memref<LxN>).
static LogicalResult rewriteElementwiseOp(
    Operation* op, PatternRewriter& rewriter, StringRef opName,
    ArrayRef<Value> outBuffers, ArrayRef<Value> inBuffers,
    std::optional<int64_t> numAuxAttr,
    llvm::function_ref<SmallVector<Value>(ImplicitLocOpBuilder& b,
                                          ArrayRef<Value> inVals, Value q)>
        computeFn) {
  FailureOr<ElementwiseLaunchInfo> infoOr =
      extractElementwiseInfo(op, outBuffers.front().getType(), numAuxAttr);
  if (failed(infoOr)) return failure();
  const ElementwiseLaunchInfo& info = *infoOr;

  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  auto module = op->getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);
  // The kernel reads its moduli from @__cheddar_primes. Create the table on
  // demand, in the module that owns this op's params, so that modules without
  // any cheddar_gpu ops are left untouched.
  getOrCreateDevicePrimesGlobal(gpuMod,
                                module->getAttrOfType<ParamsAttr>(
                                    CheddarGPUDialect::kCheddarGpuParamsAttr),
                                info.word);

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

        LimbCoordAndPrime coord =
            emitThreadLimbAndPrime(ib, info.degree, info.word, info.totalLimbs,
                                   primeOffsetArg, numQArg, auxStartArg);

        SmallVector<Value> inVals;
        inVals.reserve(numIn);
        for (Value inArg : inArgs) {
          inVals.push_back(memref::LoadOp::create(
              ib, inArg, ValueRange{coord.localLimbIndex, coord.coeffIndex}));
        }

        SmallVector<Value> results = computeFn(ib, inVals, coord.q);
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

// 1. AddOp: out = lhs + rhs mod q
struct ConvertAddOp : public OpRewritePattern<AddOp> {
  using OpRewritePattern<AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteElementwiseOp(op, rewriter, "add", {op.getOut()},
                                {op.getLhs(), op.getRhs()}, op.getNumAux(),
                                [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
                                   Value q) -> SmallVector<Value> {
                                  return {emitModAdd(b, ins[0], ins[1], q)};
                                });
  }
};

// 2. SubOp: out = lhs - rhs mod q
struct ConvertSubOp : public OpRewritePattern<SubOp> {
  using OpRewritePattern<SubOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteElementwiseOp(op, rewriter, "sub", {op.getOut()},
                                {op.getLhs(), op.getRhs()}, op.getNumAux(),
                                [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
                                   Value q) -> SmallVector<Value> {
                                  return {emitModSub(b, ins[0], ins[1], q)};
                                });
  }
};

// 3. NegOp: out = -in mod q
struct ConvertNegOp : public OpRewritePattern<NegOp> {
  using OpRewritePattern<NegOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(NegOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getOutLimbRange() || op.getInLimbRange()) {
      return op.emitOpError(
          "limb ranges are not supported in --cheddar-gpu-to-gpu");
    }
    return rewriteElementwiseOp(op, rewriter, "neg", {op.getOut()},
                                {op.getIn()}, op.getNumAux(),
                                [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
                                   Value q) -> SmallVector<Value> {
                                  return {emitModNeg(b, ins[0], q)};
                                });
  }
};

// 4. Add2Op: out_bx, out_ax = lhs + rhs mod q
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
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
           Value q) -> SmallVector<Value> {
          return {emitModAdd(b, ins[0], ins[2], q),
                  emitModAdd(b, ins[1], ins[3], q)};
        });
  }
};

// 5. Sub2Op: out_bx, out_ax = lhs - rhs mod q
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
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
           Value q) -> SmallVector<Value> {
          return {emitModSub(b, ins[0], ins[2], q),
                  emitModSub(b, ins[1], ins[3], q)};
        });
  }
};

// 6. Neg2Op: out_bx, out_ax = -in mod q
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
        [](ImplicitLocOpBuilder& b, ArrayRef<Value> ins,
           Value q) -> SmallVector<Value> {
          return {emitModNeg(b, ins[0], q), emitModNeg(b, ins[1], q)};
        });
  }
};

// Generic per-limb constant elementwise lowering helper.
template <typename OpTy>
static LogicalResult rewriteConstElementwiseOp(
    OpTy op, PatternRewriter& rewriter,
    llvm::function_ref<Value(ImplicitLocOpBuilder& b, Value inVal, Value cstVal,
                             Value q)>
        computeFn) {
  if (op.getOutLimbRange() || op.getInLimbRange()) {
    return op.emitOpError(
        "limb ranges are not supported in --cheddar-gpu-to-gpu");
  }
  FailureOr<ElementwiseLaunchInfo> infoOr = extractElementwiseInfo(
      op, op.getOut().getType(), /*numAuxAttr=*/std::nullopt);
  if (failed(infoOr)) return failure();
  const ElementwiseLaunchInfo& info = *infoOr;
  // The per-limb constant buffer has its own type, so check it separately.
  auto cstType = cast<MemRefType>(op.getCst().getType());
  if (failed(validateKernelBufferType(op, cstType))) return failure();

  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  auto module = op->template getParentOfType<ModuleOp>();
  gpu::GPUModuleOp gpuMod = getOrCreateGpuModule(module);

  // The kernel reads its moduli from @__cheddar_primes. Create the table on
  // demand, in the module that owns this op's params, so that modules without
  // any cheddar_gpu ops are left untouched.
  getOrCreateDevicePrimesGlobal(gpuMod,
                                module->template getAttrOfType<ParamsAttr>(
                                    CheddarGPUDialect::kCheddarGpuParamsAttr),
                                info.word);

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

        LimbCoordAndPrime coord =
            emitThreadLimbAndPrime(ib, info.degree, info.word, info.totalLimbs,
                                   primeOffsetArg, numQArg, auxStartArg);

        Value inVal = memref::LoadOp::create(
            ib, inArg, ValueRange{coord.localLimbIndex, coord.coeffIndex});
        Value cstVal = memref::LoadOp::create(ib, cstArg,
                                              ValueRange{coord.localLimbIndex});

        Value res = computeFn(ib, inVal, cstVal, coord.q);
        memref::StoreOp::create(
            ib, res, outArg,
            ValueRange{coord.localLimbIndex, coord.coeffIndex});
        gpu::ReturnOp::create(ib);
      });

  Value outDyn = castToDynamicFirstDim(b, op.getLoc(), op.getOut());
  Value inDyn = castToDynamicFirstDim(b, op.getLoc(), op.getIn());
  Value cstDyn = castToDynamicFirstDim(b, op.getLoc(), op.getCst());
  Value primeOffsetVal =
      arith::ConstantIntOp::create(b, /*value=*/0, /*width=*/32);
  Value numQVal = arith::ConstantIntOp::create(b, info.numQ, 32);
  Value auxStartVal = arith::ConstantIntOp::create(b, info.auxStart, 32);

  emit1DLaunch(
      b, kernelFunc, info.totalThreads,
      ValueRange{outDyn, inDyn, cstDyn, primeOffsetVal, numQVal, auxStartVal},
      kBlockDim);

  rewriter.eraseOp(op);
  return success();
}

// 7. AddConstOp: out = in + cst mod q
struct ConvertAddConstOp : public OpRewritePattern<AddConstOp> {
  using OpRewritePattern<AddConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<AddConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q) {
          return emitModAdd(b, inVal, cstVal, q);
        });
  }
};

// 8. SubConstOp: out = in - cst mod q
struct ConvertSubConstOp : public OpRewritePattern<SubConstOp> {
  using OpRewritePattern<SubConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<SubConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q) {
          return emitModSub(b, inVal, cstVal, q);
        });
  }
};

// 9. SubOppositeConstOp: out = cst - in mod q
struct ConvertSubOppositeConstOp : public OpRewritePattern<SubOppositeConstOp> {
  using OpRewritePattern<SubOppositeConstOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubOppositeConstOp op,
                                PatternRewriter& rewriter) const override {
    return rewriteConstElementwiseOp<SubOppositeConstOp>(
        op, rewriter,
        [](ImplicitLocOpBuilder& b, Value inVal, Value cstVal, Value q) {
          return emitModSub(b, cstVal, inVal, q);
        });
  }
};

// 10. CopyOp: out[outStart + l, i] = in[inStart + l, i]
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

// 11. ZeroPadOp: zero-fill limb range [start, end)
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

struct CheddarGPUToGPU : public impl::CheddarGPUToGPUBase<CheddarGPUToGPU> {
  using impl::CheddarGPUToGPUBase<CheddarGPUToGPU>::CheddarGPUToGPUBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    RewritePatternSet patterns(context);
    patterns
        .add<ConvertAddOp, ConvertSubOp, ConvertNegOp, ConvertAdd2Op,
             ConvertSub2Op, ConvertNeg2Op, ConvertAddConstOp, ConvertSubConstOp,
             ConvertSubOppositeConstOp, ConvertCopyOp, ConvertZeroPadOp>(
            context);

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect, gpu::GPUDialect,
                           memref::MemRefDialect>();
    target.addIllegalOp<AddOp, SubOp, NegOp, Add2Op, Sub2Op, Neg2Op, AddConstOp,
                        SubConstOp, SubOppositeConstOp, CopyOp, ZeroPadOp>();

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
