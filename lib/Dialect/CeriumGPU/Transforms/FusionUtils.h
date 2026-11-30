#ifndef THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_FUSIONUTILS_H_
#define THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_FUSIONUTILS_H_

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "lib/Dialect/CeriumGPU/IR/CeriumGPUOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"            // from @llvm-project

namespace mlir::heir::cerium_gpu {

/// Execution-grid and RNS-limb compatibility metadata shared across ops that
/// can fuse into a single `cerium_gpu.fused_kernel`.
struct KernelMetadata {
  int64_t numLimbs = 0;
  int64_t degree = 0;
  DenseI32ArrayAttr limbIndices;
  IntegerAttr partitionId;
  IntegerAttr partitionSize;

  bool isCompatibleWith(const KernelMetadata& other) const;
};

/// Returns true iff `attr` is empty/null or equals `[0, 1, ..., numLimbs - 1]`.
bool isIdentityLimbIndices(DenseI32ArrayAttr attr, int64_t numLimbs);

/// Returns true if `op` is a tensor-mode CeriumGPU op that can participate in
/// elementwise horizontal/vertical kernel fusion (`add`, `sub`, `neg`, `mul`,
/// `mul_plain`, `mul_scalar`, `mul_periodic`, `mad`, `rotate_limbs`,
/// `fused_kernel`).
bool isFusibleElementwiseOp(Operation* op);

/// Extracts compatibility metadata if `op` is fusible in tensor mode.
std::optional<KernelMetadata> extractKernelMetadata(Operation* op);

/// Computes the weighted scalar cost contributed to a fused kernel body
/// (add/sub/neg = 1, mul/mad/pmu/scalar = 2, autom/rot = 3, barrett = 4).
unsigned computeWeightedCost(Operation* op);

/// Alias for `computeWeightedCost` preserved for compatibility.
unsigned countScalarOps(Operation* op);

/// Computes peak simultaneous live 32-bit register equivalents in `body`
/// (treating >32-bit values such as `i64` as 2 slots and `arith.constant` as
/// 0). If `yieldValues` is empty and `body` ends with `cerium_gpu.yield`, its
/// operands are used.
unsigned computePeakLiveValues(Block& body, ValueRange yieldValues = {});

/// Returns `numUniqueInputs + numOutputs` if `producer` and `consumer` were
/// vertically merged keeping `keepProdOutputs`.
unsigned countMergedOperands(Operation* producer, Operation* consumer,
                             ArrayRef<unsigned> keepProdOutputs);

/// Populates `inputs` with all read inputs of `op` (excluding DPS `outs`).
void collectDpsInputs(Operation* op, SmallVectorImpl<Value>& inputs);

/// Populates `inputs` with `(Value, period)` pairs for each read input of `op`.
void collectDpsInputsWithPeriods(
    Operation* op, SmallVectorImpl<std::pair<Value, int32_t>>& inputs);

/// Populates `outs` with DPS init tensor operands of `op`.
void collectDpsInits(Operation* op, SmallVectorImpl<Value>& outs);

/// Hoists zero-operand `tensor.empty` inits in the same block ahead of
/// `op` so moving/fusing ops preserves SSA dominance.
void hoistSafeEmptyInits(ValueRange outs, Operation* op);

/// Populates missing `key_level` attributes on EVK-consuming ops when `root`
/// uses leveled EVKs (any `bootstrap` / `bsgs_mul_acc` / existing `key_level`,
/// or any `(key_kind, key_step)` appearing at multiple tensor limb counts).
void assignMissingKeyLevelsIfMultiLevel(Operation* root);

/// Sub-partition of a keyswitch digit partition after splitting across the
/// `L - rescaleLevels` ModDown+Rescale boundary.
struct KeySwitchSubPart {
  size_t origPartIdx = 0;
  int64_t offsetInOrigPart = 0;
  bool inDrop = false;
  SmallVector<int32_t> localIndices;
  SmallVector<int32_t> globalLimbs;
  RankedTensorType type;
  DenseI32ArrayAttr localAttr;
  DenseI32ArrayAttr globalAttr;
};

/// Splits `digits` into `Par'` (`localIdx < outLimbs`) and `Drop`
/// (`localIdx >= outLimbs`) sub-partitions preserving row order within each
/// digit partition. When `rescaleLevels == 0`, returns one sub-partition per
/// entry in `digits`.
SmallVector<KeySwitchSubPart> buildKeySwitchSubParts(
    ArrayRef<std::vector<int32_t>> digits, ArrayRef<int32_t> mainLimbs,
    int64_t degree, Type elemTy, int32_t rescaleLevels, Builder& builder);

/// Extracts a tensor slice containing `localIndices` rows from `mainTensor`
/// (using one zero-copy strided slice when `localIndices` has uniform stride).
Value extractPartitionFromMain(OpBuilder& builder, Location loc,
                               Value mainTensor, int64_t degree,
                               ArrayRef<int32_t> localIndices);

/// Inserts `sliceVal` into `mainTensor` at row indices `localIndices` (using
/// one strided `tensor.insert_slice` when `localIndices` has uniform stride).
Value insertPartitionIntoMain(OpBuilder& builder, Location loc, Value sliceVal,
                              Value mainTensor, int64_t degree,
                              ArrayRef<int32_t> localIndices);

/// Folds optional `foldPoly[0..1]` via `cerium_gpu.pmu` across `subParts`,
/// assembles `Par'` and `Ext' = Drop ++ aux` when `rescaleLevels > 0`, and
/// emits ONE combined ModDown (+Rescale): `intt -> bconv -> sud`.
void emitKeySwitchModDownAndRescale(
    OpBuilder& builder, Location loc, RankedTensorType srcTy,
    ArrayRef<int32_t> mainLimbs, ArrayRef<int32_t> auxLimbs,
    ArrayRef<KeySwitchSubPart> subParts, ArrayRef<Value> accSub0,
    ArrayRef<Value> accSub1, Value accAux0, Value accAux1, Value foldPoly0,
    Value foldPoly1, Value out0, Value out1, int32_t rescaleLevels,
    IntegerAttr partId, IntegerAttr partSize, SmallVectorImpl<Value>& results);

/// Accumulates scalar body ops, deduplicated inputs/periods, and tail-rotation
/// output metadata to emit a `cerium_gpu.fused_kernel`.
class FusedKernelBuilder {
 public:
  FusedKernelBuilder();

  /// Registers `(tensorVal, period)` if not already present and returns its
  /// `i32` region block argument.
  Value addOrGetInput(Value tensorVal, int32_t period);

  /// Pre-registers all read inputs of `op`, splicing `producer`'s inputs in
  /// place of any operand matching a result of `producer` (if non-null).
  void preRegisterInputs(Operation* op, Operation* producer = nullptr);

  /// Appends an elementary fusible op (`AddOp`..`RotateLimbsOp`) into the
  /// fused kernel body, optionally substituting producer results via
  /// `inlineMap`. If `appendOutput` is false, the scalar result is computed and
  /// returned without adding an external output slot.
  Value addElementaryOp(Operation* op, ImplicitLocOpBuilder& b,
                        const DenseMap<Value, Value>* inlineMap = nullptr,
                        bool appendOutput = true);

  /// Inlines an existing `FusedKernelOp`, keeping only outputs listed in
  /// `keepOutputIndices` as kernel outputs while populating `allScalarResults`
  /// (when non-null) with all yielded scalar values in original result order.
  void appendFusedKernel(FusedKernelOp fk, ImplicitLocOpBuilder& b,
                         ArrayRef<unsigned> keepOutputIndices,
                         const DenseMap<Value, Value>* inlineMap = nullptr,
                         SmallVectorImpl<Value>* allScalarResults = nullptr);

  /// Materializes the `cerium_gpu.fused_kernel` at `b`'s current insertion
  /// point after hoisting any safe `tensor.empty` DPS inits.
  FusedKernelOp build(ImplicitLocOpBuilder& b, Location loc,
                      const KernelMetadata& meta);

  Block* getBody() { return body_; }
  ArrayRef<Value> getYieldValues() const { return yieldValues_; }
  size_t getNumUniqueInputs() const { return inputs_.size(); }
  size_t getNumOutputs() const { return outs_.size(); }

 private:
  Value resolveScalar(Value v, int32_t period,
                      const DenseMap<Value, Value>* inlineMap);

  Region bodyRegion_;
  Block* body_ = nullptr;
  SmallVector<Value> inputs_;
  SmallVector<int32_t> inputPeriods_;
  SmallVector<Value> outs_;
  SmallVector<bool> hasTailRot_;
  SmallVector<int32_t> tailRotSteps_;
  SmallVector<Value> yieldValues_;
  DenseMap<std::pair<Value, int32_t>, Value> inputToBlockArg_;
};

}  // namespace mlir::heir::cerium_gpu

#endif  // THIRD_PARTY_HEIR_LIB_DIALECT_CERIUMGPU_TRANSFORMS_FUSIONUTILS_H_
