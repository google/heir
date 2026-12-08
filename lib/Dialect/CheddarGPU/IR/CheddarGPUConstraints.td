#ifndef LIB_DIALECT_CHEDDARGPU_IR_CHEDDARGPU_CONSTRAINTS_TD_
#define LIB_DIALECT_CHEDDARGPU_IR_CHEDDARGPU_CONSTRAINTS_TD_

include "lib/Dialect/CheddarGPU/IR/CheddarGPUEnums.td"
include "lib/Dialect/CommonConstraints.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/Constraints.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Buffer Type Constraints
//===----------------------------------------------------------------------===//

// 2D statically shaped polynomial buffer of i32 or i64 elements.
def CheddarGPU_PolyBuffer : StaticMemRefOfRank<[I32, I64], 2,
    "statically shaped 2D memref<L x N x iW> polynomial buffer (W = 32 or 64)">;

// 2D statically shaped polynomial tensor of i32 or i64 elements.
def CheddarGPU_PolyTensor : StaticTensorOfRank<[I32, I64], 2,
    "statically shaped 2D tensor<L x N x iW> polynomial (W = 32 or 64)">;

// 2D statically shaped polynomial buffer or tensor of i32 or i64 elements.
def CheddarGPU_PolyLike : AnyTypeOf<
    [CheddarGPU_PolyBuffer, CheddarGPU_PolyTensor],
    "statically shaped 2D polynomial memref or tensor", "::mlir::ShapedType">;

// 1D statically shaped per-limb constant vector of i32 or i64 elements.
def CheddarGPU_LimbVector : StaticMemRefOfRank<[I32, I64], 1,
    "statically shaped 1D memref<L x iW> per-limb constant vector (W = 32 or 64)">;

// 2D or 1D statically shaped polynomial buffer or per-limb constant vector.
def CheddarGPU_PolyOrLimbBuffer : AnyTypeOf<
    [CheddarGPU_PolyBuffer, CheddarGPU_LimbVector],
    "statically shaped polynomial buffer or per-limb constant vector", "::mlir::MemRefType">;

// 2D statically shaped basis-conversion table of i32 or i64 elements.
def CheddarGPU_BConvTable : StaticMemRefOfRank<[I32, I64], 2,
    "statically shaped 2D memref<D x S x iW> basis-conversion table (W = 32 or 64)">;

// 1D statically shaped byte slab of i8 bytes.
def CheddarGPU_ByteSlab : StaticMemRefOfRank<[AnyI8], 1,
    "statically shaped 1D memref of i8 bytes">;

// 2D statically shaped polynomial buffer with i64 element type.
def CheddarGPU_PolyBuffer64 : StaticMemRefOfRank<[I64], 2,
    "statically shaped 2D memref<L x N x i64> polynomial buffer">;

//===----------------------------------------------------------------------===//
// Cheddar-Specific Dimension, Span, and Variadic PredOpTraits
//===----------------------------------------------------------------------===//

class CheddarGPU_Each2DTypeIs<string v, string ref> : PredOpTrait<
    "every 2D '" # v # "' has the type of '" # ref # "'",
    CPred<"::llvm::all_of($" # v # ".getTypes(), [&](::mlir::Type t) { return "
          "::llvm::cast<::mlir::ShapedType>(t).getRank() != 2 || t == $" # ref # ".getType(); })">>;

class CheddarGPU_EachSameRingAs<string v, string ref> : PredOpTrait<
    "every '" # v # "' has the degree and word type of '" # ref # "'",
    CPred<"::llvm::all_of($" # v # ".getTypes(), [&](::mlir::Type t) { auto s = "
          "::llvm::cast<::mlir::ShapedType>(t); auto r = ::llvm::cast<::mlir::ShapedType>($"
          # ref # ".getType()); return s.getDimSize(1) == r.getDimSize(1) && "
          "s.getElementType() == r.getElementType(); })">>;

class CheddarGPU_OptionalSameRingAs<string opt, string ref> : PredOpTrait<
    "'" # opt # "' (if present) has the degree and word type of '" # ref # "'",
    CPred<"!" # Getter<opt>.call # " || (" # Dim<opt, 1>.result # " == "
          # Dim<ref, 1>.result # " && ::llvm::cast<::mlir::ShapedType>($" # opt
          # ".getType()).getElementType() == ::llvm::cast<::mlir::ShapedType>($" # ref # ".getType()).getElementType())">>;

class CheddarGPU_SpanEndWithinDim0<string span, string buf, bit optional = 1> : PredOpTrait<
    "end of '" # span # "' is within dim 0 of '" # buf # "'",
    CPred<!if(optional,
        "!" # Getter<span>.call # " || (*" # Getter<span>.call # ")[1] <= " # Dim<buf, 0>.result,
        Getter<span>.call # "[1] <= " # Dim<buf, 0>.result)>>;

class CheddarGPU_SpanLen<string attrName> {
  string result = "(" # Getter<attrName>.call # " ? ((*"
                  # Getter<attrName>.call # ")[1] - (*"
                  # Getter<attrName>.call # ")[0]) : 0)";
}

class CheddarGPU_SpanEndWithin<string attrName, string boundExpr, string descr>
    : PredOpTrait<descr,
        CPred<"!" # Getter<attrName>.call # " || (*"
              # Getter<attrName>.call # ")[1] <= (" # boundExpr # ")">>;

// Active limb count of the destination: out_limb_range[1] if set, else dim 0.
class CheddarGPU_OutCount<string out> {
  string result = "(getOutLimbRange() ? (*getOutLimbRange())[1] : "
                  # Dim<out, 0>.result # ")";
}

// Active limb count of the source: in_limb_range[1] if set, else dim 0.
class CheddarGPU_InCount<string src> {
  string result = "(getInLimbRange() ? (*getInLimbRange())[1] : "
                  # Dim<src, 0>.result # ")";
}

class CheddarGPU_EachCoversOutCount<string v, string out, int onlyRank = 0> : PredOpTrait<
    "every " # !if(onlyRank, onlyRank # "D ", "") # "'" # v
        # "' has at least as many limbs as the active range of '" # out # "'",
    CPred<"::llvm::all_of($" # v # ".getTypes(), [&](::mlir::Type t) { auto m = "
          "::llvm::cast<::mlir::MemRefType>(t); return "
          # !if(onlyRank, "m.getRank() != " # onlyRank # " || ", "")
          # "m.getDimSize(0) >= " # CheddarGPU_OutCount<out>.result # "; })">>;

class CheddarGPU_LimbCountEqualsNumQPlusNumAux<string outBx> : PredOpTrait<
    "dim 0 of '" # outBx # "' is num_q + num_aux",
    CPred<"::llvm::cast<::mlir::MemRefType>((*$" # outBx # ".begin()).getType()).getDimSize(0) >= static_cast<int64_t>($num_q) && "
          "::llvm::cast<::mlir::MemRefType>((*$" # outBx # ".begin()).getType()).getDimSize(0) - static_cast<int64_t>($num_q) == static_cast<int64_t>($num_aux)">>;

class CheddarGPU_LevelOrSentinel<string sentinelCond, string sentinelDescr> : PredOpTrait<
    "level is non-negative, or -1 when " # sentinelDescr,
    CPred<"static_cast<int64_t>($level) >= 0 || (static_cast<int64_t>($level) == -1 && ("
          # sentinelCond # "))">>;

class CheddarGPU_SkipCopySrcCoversSpan<string src, string span, string offsetAttr>
    : PredOpTrait<
        "'" # src # "' has enough limbs from '" # offsetAttr # "' for '" # span # "'",
        CPred<"!" # Getter<span>.call # " || !" # Getter<src>.call
              # " || " # CheddarGPU_SpanLen<span>.result # " <= "
              # Dim<src, 0>.result # " - static_cast<int64_t>("
              # Getter<offsetAttr>.call # ")">>;

// Active limb count for INTT: out_limb_range[1] if set, else in_limb_range[1]
// if set, else dim 0 of `out`.
class CheddarGPU_INTTLimbCount<string out> {
  string result = "(getOutLimbRange() ? (*getOutLimbRange())[1] : "
                  # "(getInLimbRange() ? (*getInLimbRange())[1] : "
                  # Dim<out, 0>.result # "))";
}

class CheddarGPU_InSplitWithinLimbCount<string out> : PredOpTrait<
    "'in_split' split_count is in [0, active limb count]",
    CPred<"!getInSplit() || (*getInSplit())[0] <= " # CheddarGPU_INTTLimbCount<out>.result>>;

// Limbs of `inBuf` from the start of in_limb_range (or 0) to the end of the
// buffer.
class CheddarGPU_INTTInLimbsAvailable<string inBuf> {
  string result = "(" # Dim<inBuf, 0>.result
                  # " - (getInLimbRange() ? (*getInLimbRange())[0] : 0))";
}

// Checks that offset + limb count + extent fits in dim 0 of `inBuf`, where the
// extent only counts when split_count is below the limb count. Written with
// subtractions so that large attribute values cannot overflow int64_t and wrap
// past the bound.
class CheddarGPU_InSplitFitsInput<string inBuf, string out> : PredOpTrait<
    "'" # inBuf # "' has enough limbs for 'in_split' extent",
    CPred<"!getInSplit() || ("
          # CheddarGPU_INTTInLimbsAvailable<inBuf>.result # " >= "
          # CheddarGPU_INTTLimbCount<out>.result
          # " && ((*getInSplit())[0] >= " # CheddarGPU_INTTLimbCount<out>.result
          # " || (*getInSplit())[1] <= "
          # CheddarGPU_INTTInLimbsAvailable<inBuf>.result # " - "
          # CheddarGPU_INTTLimbCount<out>.result # "))">>;

//===----------------------------------------------------------------------===//
// Form Constraints
//===----------------------------------------------------------------------===//

class CheddarGPU_FormsMatch<list<string> a>
    : AllMatchSameOperatorTrait<a, "$_self", "form">;

//===----------------------------------------------------------------------===//
// Cheddar-Specific Attribute Constraints
//===----------------------------------------------------------------------===//

def CheddarGPU_StartEnd : AttrConstraint<CPred<
    "::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef()[0] >= 0 && "
    "::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef()[1] >= "
    "::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef()[0]">,
    "of the form [start >= 0, end >= start]">;

def CheddarGPU_SpanAttr
    : ConfinedAttr<DenseI64ArrayAttr, [DenseArrayCount<2>, CheddarGPU_StartEnd]>;

def CheddarGPU_PairAttr
    : ConfinedAttr<DenseI64ArrayAttr, [DenseArrayCount<2>]>;

def CheddarGPU_OffsetCount : AttrConstraint<CPred<
    "::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef()[0] >= 0 && "
    "::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef()[1] > 0">,
    "of the form [offset >= 0, count > 0]">;

def CheddarGPU_LimbRangeAttr
    : ConfinedAttr<DenseI64ArrayAttr, [DenseArrayCount<2>, CheddarGPU_OffsetCount]>;

def CheddarGPU_InSplitAttr : ConfinedAttr<DenseI64ArrayAttr,
    [DenseArrayCount<2>, DenseArrayNonNegative<DenseI64ArrayAttr>]>;

def CheddarGPU_PtWordOffsetsAttr : ConfinedAttr<DenseI64ArrayAttr, [
    AttrConstraint<
      CPred<"::llvm::all_of(::llvm::cast<::mlir::DenseI64ArrayAttr>($_self).asArrayRef(), [](int64_t v) { return v >= -1; })">,
      "where all elements are >= -1">
  ]>;

def CheddarGPU_NumSlotsAttr : ConfinedAttr<I64Attr,
    [IntPowerOf2, IntMinValue<256>, IntMaxValue<32768>]>;

class CheddarGPU_NumSlotsFitDegree<string poly> : PredOpTrait<
    "num_slots <= degree / 2",
    CPred<"static_cast<int64_t>($num_slots) <= " # Dim<poly, 1>.result # " / 2">>;

//===----------------------------------------------------------------------===//
// Native Traits
//===----------------------------------------------------------------------===//

def CheddarGPU_NumAuxWithinOut : NativeOpTrait<"NumAuxWithinOut"> {
  let cppNamespace = "::mlir::heir::cheddar_gpu";
}

// Verifies that each listed `[offset, count]` limb range fits within dim 0 of
// each listed operand (and within the module's prime chain), and that limb
// ranges are not applied to tensor operands.
//
// `checks` is a C++ braced-init-list of `{attrName, range, {operands...}}`
// entries, evaluated inside the concrete op class (so ODS accessors work).
class CheddarGPU_LimbRanges<code checks>
    : NativeOpTrait<"LimbRangesWithin", /*traits=*/[],
        /*extraOpDeclaration=*/[{
          ::llvm::SmallVector<::mlir::heir::cheddar_gpu::LimbRangeCheck>
          getLimbRangeChecks();
        }],
        /*extraOpDefinition=*/!strconcat(
          "::llvm::SmallVector<::mlir::heir::cheddar_gpu::LimbRangeCheck> ",
          "$cppClass::getLimbRangeChecks() { return ",
          checks,
          "; }")> {
  let cppNamespace = "::mlir::heir::cheddar_gpu";
}

def CheddarGPU_InOutCountsMatch : NativeOpTrait<"InOutCountsMatch"> {
  let cppNamespace = "::mlir::heir::cheddar_gpu";
}

def CheddarGPU_NTTPrimeCounts : NativeOpTrait<"NTTPrimeCounts"> {
  let cppNamespace = "::mlir::heir::cheddar_gpu";
}

def CheddarGPU_PadRangeWithinDest : NativeOpTrait<"PadRangeWithinDest"> {
  let cppNamespace = "::mlir::heir::cheddar_gpu";
}

#endif  // LIB_DIALECT_CHEDDARGPU_IR_CHEDDARGPU_CONSTRAINTS_TD_
