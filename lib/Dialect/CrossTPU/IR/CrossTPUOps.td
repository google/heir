#ifndef LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_TD_
#define LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_TD_

include "lib/Dialect/CrossTPU/IR/CrossTPUDialect.td"
include "lib/Dialect/CrossTPU/IR/CrossTPUTypes.td"

include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class CrossTPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<CrossTPU_Dialect, mnemonic, !listconcat([Pure], traits)>;

class CrossTPU_BinaryOp<string mnemonic, list<Trait> traits = []>
    : CrossTPU_Op<mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let arguments = (ins CrossTPU_Rank4Tensor:$lhs, CrossTPU_Rank4Tensor:$rhs);
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

class CrossTPU_UnaryOp<string mnemonic, list<Trait> traits = []>
    : CrossTPU_Op<mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let arguments = (ins CrossTPU_Rank4Tensor:$input);
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def CrossTPU_AddOp : CrossTPU_BinaryOp<"add", [Commutative]> {
  let summary = "Elementwise modular addition `(lhs + rhs) mod q`.";
}

def CrossTPU_SubOp : CrossTPU_BinaryOp<"sub"> {
  let summary = "Elementwise modular subtraction `(lhs - rhs) mod q`.";
}

def CrossTPU_NegOp : CrossTPU_UnaryOp<"neg"> {
  let summary = "Elementwise modular negation `(-input) mod q`.";
}

def CrossTPU_MulOp : CrossTPU_BinaryOp<"mul", [Commutative]> {
  let summary = "Elementwise modular multiplication `(lhs * rhs) mod q`.";
}

def CrossTPU_NTTOp : CrossTPU_UnaryOp<"ntt"> {
  let summary = "Forward negacyclic NTT along dim N.";
}

def CrossTPU_INTTOp : CrossTPU_UnaryOp<"intt"> {
  let summary = "Inverse negacyclic NTT along dim N.";
}

def CrossTPU_BConvOp : CrossTPU_Op<"bconv"> {
  let summary = "Fast RNS basis conversion between subsets of `Q ++ P`.";
  let arguments = (ins
    CrossTPU_Rank4Tensor:$input,
    DenseI64ArrayAttr:$src_indices,
    DenseI64ArrayAttr:$dst_indices
  );
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def CrossTPU_ModUpOp : CrossTPU_Op<"mod_up"> {
  let summary = "Extend RNS basis from Q_l to Q_l P, stacking `num_digits` along dim 1 (`size`).";
  let arguments = (ins
    CrossTPU_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$num_aux,
    DefaultValuedAttr<ConfinedAttr<I64Attr, [IntPositive]>, "1">:$num_digits
  );
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def CrossTPU_ModDownOp : CrossTPU_Op<"mod_down"> {
  let summary = "Divide out auxiliary modulus P, returning from Q_l P to Q_l.";
  let arguments = (ins
    CrossTPU_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$num_aux
  );
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def CrossTPU_AutomorphOp : CrossTPU_Op<"automorph", [SameOperandsAndResultType]> {
  let summary = "Apply Galois automorphism `X -> X^galois_element` along dim N.";
  let arguments = (ins
    CrossTPU_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$galois_element
  );
  let results = (outs CrossTPU_Rank4Tensor:$result);
  let assemblyFormat = "$input prop-dict attr-dict `:` type($result)";
}

#endif  // LIB_DIALECT_CROSSTPU_IR_CROSSTPUOPS_TD_
