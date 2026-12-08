#ifndef LIB_DIALECT_COMMONCONSTRAINTS_TD_
#define LIB_DIALECT_COMMONCONSTRAINTS_TD_

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/Constraints.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Shaped Type Constraints
//===----------------------------------------------------------------------===//

// Statically shaped MemRef of a given rank.
class StaticMemRefOfRank<list<Type> elems, int rank,
                         string descr = "", list<Pred> extra = []>
    : ConfinedType<
        MemRefRankOf<elems, [rank]>,
        !listconcat([HasStaticShapePred], extra),
        !if(!empty(descr),
            "statically shaped " # MemRefRankOf<elems, [rank]>.summary,
            descr),
        "::mlir::MemRefType">;

// Statically shaped RankedTensor of a given rank.
class StaticTensorOfRank<list<Type> elems, int rank,
                         string descr = "", list<Pred> extra = []>
    : ConfinedType<
        TensorRankOf<elems, [rank]>,
        !listconcat([HasStaticShapePred], extra),
        !if(!empty(descr),
            "statically shaped " # TensorRankOf<elems, [rank]>.summary,
            descr),
        "::mlir::RankedTensorType">;

//===----------------------------------------------------------------------===//
// Dimension Helpers and PredOpTraits
//===----------------------------------------------------------------------===//

class Dim<string v, int d>
    : StrFunc<"::llvm::cast<::mlir::ShapedType>($" # v # ".getType()).getDimSize(" # d # ")">;

class SameDim<list<string> names, int d, string what>
    : AllMatchSameOperatorTrait<names,
        "::llvm::cast<::mlir::ShapedType>($_self.getType()).getDimSize(" # d # ")", what>;

class DimRel<string lhs, int ld, string cmp, string rhs, int rd, string descr>
    : PredOpTrait<descr, CPred<Dim<lhs, ld>.result # " " # cmp # " "
                               # Dim<rhs, rd>.result>>;

class DimEquals<string v, int d, string expr, string descr>
    : PredOpTrait<descr, CPred<Dim<v, d>.result # " == (" # expr # ")">>;

class DimAtLeast<string v, int d, int n> : PredOpTrait<
    "dim " # d # " of '" # v # "' is >= " # n,
    CPred<Dim<v, d>.result # " >= " # n>>;

class DimInRange<string v, int d, int lo, int hi> : PredOpTrait<
    "dim " # d # " of '" # v # "' is in [" # lo # ", " # hi # "]",
    CPred<Dim<v, d>.result # " >= " # lo # " && " # Dim<v, d>.result # " <= " # hi>>;

//===----------------------------------------------------------------------===//
// Variadic and Optional Operand / Attribute Constraints
//===----------------------------------------------------------------------===//

class Getter<string n> {
  string call = "get" # snakeCaseToCamelCase<n>.ret # "()";
}

class SameCount<list<string> n>
    : AllMatchSameOperatorTrait<n, "$_self.size()", "count">;

class NonEmpty<string v>
    : PredOpTrait<"'" # v # "' is non-empty", CPred<"!$" # v # ".empty()">>;

class CountInRange<string v, int lo, int hi> : PredOpTrait<
    "'" # v # "' has " # lo # " to " # hi # " entries",
    CPred<"static_cast<int64_t>($" # v # ".size()) >= " # lo
          # " && static_cast<int64_t>($" # v # ".size()) <= " # hi>>;

class EachTypeIs<string v, string ref> : PredOpTrait<
    "every '" # v # "' has the type of '" # ref # "'",
    CPred<"::llvm::all_of($" # v # ".getTypes(), [&](::mlir::Type t) { return t == $"
          # ref # ".getType(); })">>;

class EachDimAtLeast<string v, int d, string ref, int rd> : PredOpTrait<
    "every '" # v # "' has dim " # d # " >= dim " # rd # " of '" # ref # "'",
    CPred<"::llvm::all_of($" # v # ".getTypes(), [&](::mlir::Type t) { return "
          "::llvm::cast<::mlir::ShapedType>(t).getDimSize(" # d # ") >= "
          # Dim<ref, rd>.result # "; })">>;

class BothOrNeither<string a, string b> : PredOpTrait<
    "'" # a # "' and '" # b # "' are both present or both absent",
    CPred<"static_cast<bool>(" # Getter<a>.call # ") == static_cast<bool>("
          # Getter<b>.call # ")">>;

class ExactlyOneOf<string a, string b> : PredOpTrait<
    "exactly one of '" # a # "' and '" # b # "' is set",
    CPred<"static_cast<bool>(" # Getter<a>.call # ") != static_cast<bool>("
          # Getter<b>.call # ")">>;

class Requires<string a, string bCond, string descr>
    : PredOpTrait<descr, CPred<"!" # Getter<a>.call # " || (" # bCond # ")">>;

class OptionalElemTypeMatches<string opt, string ref> : PredOpTrait<
    "'" # opt # "' (if present) has same element type as '" # ref # "'",
    CPred<"!" # Getter<opt>.call # " || ("
          # "::llvm::cast<::mlir::ShapedType>($" # opt # ".getType()).getElementType() == "
          # "::llvm::cast<::mlir::ShapedType>($" # ref # ".getType()).getElementType())">>;

class OptionalArrayMatchesDim<string attrName, string v, int d>
    : PredOpTrait<
        "'" # attrName # "' (if present) length matches dim " # d # " of '" # v # "'",
        CPred<"!" # Getter<attrName>.call # " || static_cast<int64_t>("
              # Getter<attrName>.call # "->size()) == "
              # Dim<v, d>.result>>;

class OptionalDimEquals<string opt, int d, string expr, string descr>
    : PredOpTrait<descr,
        CPred<"!" # Getter<opt>.call # " || "
              # Dim<opt, d>.result # " == (" # expr # ")">>;

//===----------------------------------------------------------------------===//
// Attribute Constraints
//===----------------------------------------------------------------------===//

def NonNegI64Attr : ConfinedAttr<I64Attr, [IntNonNegative]>;
def PosI64Attr : ConfinedAttr<I64Attr, [IntPositive]>;

class IntMultipleOf<int n> : AttrConstraint<
    CPred<"::llvm::cast<::mlir::IntegerAttr>($_self).getInt() % " # n # " == 0">,
    "whose value is a multiple of " # n>;

//===----------------------------------------------------------------------===//
// GPU-Backend-Specific Constraints
//
// GPU FHE dialects represent RNS polynomials as 2D statically shaped values
// `[L x N]` where dim 0 is the RNS limb count and dim 1 is the polynomial
// degree, and per-limb constants as 1D values `[L]`.
//===----------------------------------------------------------------------===//

class SameDegree<list<string> n>
    : SameDim<n, 1, "polynomial degree (dim 1)">;

class PerLimbOf<string vec, string poly>
    : DimRel<vec, 0, "==", poly, 0,
             "'" # vec # "' has one entry per limb of '" # poly # "'">;

//===----------------------------------------------------------------------===//
// AttrDef Parameter PredAttrTrait Helpers
//===----------------------------------------------------------------------===//

class AttrParamPositive<string p> : PredAttrTrait<
    "'" # p # "' is positive",
    CPred<"static_cast<int64_t>($" # p # ") > 0">>;

class AttrParamInRange<string p, int lo, int hi> : PredAttrTrait<
    "'" # p # "' is in [" # lo # ", " # hi # "]",
    CPred<"static_cast<int64_t>($" # p # ") >= " # lo
          # " && static_cast<int64_t>($" # p # ") <= " # hi>>;

class AttrParamRel<string lhs, string cmp, string rhs> : PredAttrTrait<
    "'" # lhs # "' is " # cmp # " '" # rhs # "'",
    CPred<"$" # lhs # " " # cmp # " $" # rhs>>;

class AttrParamOneOf<string p, list<int> values> : PredAttrTrait<
    "'" # p # "' is one of {"
    # !interleave(!foreach(val, values, val), ", ") # "}",
    CPred<"::llvm::is_contained(::std::initializer_list<int64_t>{"
          # !interleave(!foreach(val, values, val), ", ")
          # "}, static_cast<int64_t>($" # p # "))">>;

class OptionalAttrParamOneOf<string p, list<int> values> : PredAttrTrait<
    "'" # p # "' (if present) is one of {"
    # !interleave(!foreach(val, values, val), ", ") # "}",
    CPred<"!$" # p # ".has_value() || ::llvm::is_contained("
          # "::std::initializer_list<int64_t>{"
          # !interleave(!foreach(val, values, val), ", ")
          # "}, static_cast<int64_t>(*$" # p # "))">>;

class AttrParamNonEmptyStr<string p> : PredAttrTrait<
    "'" # p # "' is non-empty",
    CPred<"$" # p # " && !$" # p # ".getValue().empty()">>;

class AttrParamNonEmptyArray<string p> : PredAttrTrait<
    "'" # p # "' is non-empty",
    CPred<"$" # p # " && !$" # p # ".empty()">>;

class AttrParamArrayCountInRange<string p, int lo, int hi> : PredAttrTrait<
    "'" # p # "' has " # lo # " to " # hi # " entries",
    CPred<"$" # p # " && static_cast<int64_t>($" # p # ".size()) >= " # lo
          # " && static_cast<int64_t>($" # p # ".size()) <= " # hi>>;

class OptionalAttrParamArrayCount<string p, int n> : PredAttrTrait<
    "'" # p # "' (if present) has exactly " # n # " elements",
    CPred<"!$" # p # " || static_cast<int64_t>($" # p # ".size()) == " # n>>;

class AttrParamArrayAll<string p, string elemPred, string descr> : PredAttrTrait<
    descr,
    CPred<"$" # p # " && ::llvm::all_of($" # p
          # ".asArrayRef(), [&](auto _elem) { return "
          # !subst("$_self", "_elem", elemPred) # "; })">>;

class OptionalAttrParamRequiredWhen<string p, string cond> : PredAttrTrait<
    "'" # p # "' is required when '" # cond # "' is true",
    CPred<"!$" # cond # " || $" # p # ".has_value()">>;

#endif  // LIB_DIALECT_COMMONCONSTRAINTS_TD_
