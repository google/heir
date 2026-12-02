#ifndef LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_TD_
#define LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_TD_

include "lib/Dialect/RNSTensor/IR/RNSTensorDialect.td"
include "lib/Dialect/RNSTensor/IR/RNSTensorTypes.td"

include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class RNSTensor_Op<string mnemonic, list<Trait> traits = []>
    : Op<RNSTensor_Dialect, mnemonic, !listconcat([Pure], traits)>;

class RNSTensor_BinaryOp<string mnemonic, list<Trait> traits = []>
    : RNSTensor_Op<mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let arguments = (ins RNSTensor_Rank4Tensor:$lhs, RNSTensor_Rank4Tensor:$rhs);
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

class RNSTensor_UnaryOp<string mnemonic, list<Trait> traits = []>
    : RNSTensor_Op<mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let arguments = (ins RNSTensor_Rank4Tensor:$input);
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def RNSTensor_AddOp : RNSTensor_BinaryOp<"add", [Commutative]> {
  let summary = "Elementwise modular addition `(lhs + rhs) mod q`.";
}

def RNSTensor_SubOp : RNSTensor_BinaryOp<"sub"> {
  let summary = "Elementwise modular subtraction `(lhs - rhs) mod q`.";
}

def RNSTensor_NegOp : RNSTensor_UnaryOp<"neg"> {
  let summary = "Elementwise modular negation `(-input) mod q`.";
}

def RNSTensor_MulOp : RNSTensor_BinaryOp<"mul", [Commutative]> {
  let summary = "Elementwise modular multiplication `(lhs * rhs) mod q`.";
}

def RNSTensor_NTTOp : RNSTensor_UnaryOp<"ntt"> {
  let summary = "Forward negacyclic NTT along dim N.";
}

def RNSTensor_INTTOp : RNSTensor_UnaryOp<"intt"> {
  let summary = "Inverse negacyclic NTT along dim N.";
}

def RNSTensor_BConvOp : RNSTensor_Op<"bconv"> {
  let summary = "Fast RNS basis conversion between subsets of `Q ++ P`.";
  let arguments = (ins
    RNSTensor_Rank4Tensor:$input,
    DenseI64ArrayAttr:$src_indices,
    DenseI64ArrayAttr:$dst_indices
  );
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def RNSTensor_ModUpOp : RNSTensor_Op<"mod_up"> {
  let summary = "Extend RNS basis from Q_l to Q_l P, stacking `num_digits` along dim 1 (`size`).";
  let arguments = (ins
    RNSTensor_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$num_aux,
    DefaultValuedAttr<ConfinedAttr<I64Attr, [IntPositive]>, "1">:$num_digits
  );
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def RNSTensor_ModDownOp : RNSTensor_Op<"mod_down"> {
  let summary = "Divide out auxiliary modulus P, returning from Q_l P to Q_l.";
  let arguments = (ins
    RNSTensor_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$num_aux
  );
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat =
      "$input prop-dict attr-dict `:` type($input) `->` type($result)";
}

def RNSTensor_AutomorphOp : RNSTensor_Op<"automorph", [SameOperandsAndResultType]> {
  let summary = "Apply Galois automorphism `X -> X^galois_element` along dim N.";
  let arguments = (ins
    RNSTensor_Rank4Tensor:$input,
    ConfinedAttr<I64Attr, [IntPositive]>:$galois_element
  );
  let results = (outs RNSTensor_Rank4Tensor:$result);
  let assemblyFormat = "$input prop-dict attr-dict `:` type($result)";
}

#endif  // LIB_DIALECT_RNSTENSOR_IR_RNSTENSOROPS_TD_
