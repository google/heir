#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_OPS_TD_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_OPS_TD_

include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.td"
include "lib/Dialect/CeriumGPU/IR/CeriumGPUAttributes.td"
include "lib/Dialect/CeriumGPU/IR/CeriumGPUConstraints.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Base Operation Classes
//===----------------------------------------------------------------------===//

class CeriumGPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<CeriumGPU_Dialect, mnemonic, traits> {
  let hasVerifier = 0;
  let assemblyFormat = [{
    operands prop-dict attr-dict `:` functional-type(operands, results)
  }];
}

class CeriumGPU_BinaryDpsElementwiseOp<
    string mnemonic, string summaryStr, string descStr>
    : CeriumGPU_Op<mnemonic, [
        AllTypesMatch<["lhs", "rhs", "out"]>,
        CeriumGPU_DualDpsOp,
        DestinationStyleOpInterface,
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
    ]> {
  let summary = summaryStr;
  let description = descStr;

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "left-hand side operand">:$lhs,
    Arg<CeriumGPU_PolyLike, "right-hand side operand">:$rhs,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$lhs,
                   "::mlir::Value":$rhs,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, lhs, rhs, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $lhs `,` $rhs `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

//===----------------------------------------------------------------------===//
// Element-wise Polynomial Operations
//===----------------------------------------------------------------------===//

def CeriumGPU_AddOp : CeriumGPU_BinaryDpsElementwiseOp<
    "add",
    "Pointwise modular addition of two RNS polynomials",
    [{
      Computes `out[l][i] = (lhs[l][i] + rhs[l][i]) mod q_l` limb-wise, where
      `q_l` is the prime corresponding to limb `l` (or `limb_indices[l]` when
      `limb_indices` is specified).

      Supports dual tensor/memref destination-passing style:
      - Tensor mode: returns 1 result tied to `out`.
      - Memref mode: writes to `out` in place with 0 results.
    }]>;

def CeriumGPU_SubOp : CeriumGPU_BinaryDpsElementwiseOp<
    "sub",
    "Pointwise modular subtraction of two RNS polynomials",
    [{
      Computes `out[l][i] = (lhs[l][i] - rhs[l][i]) mod q_l` limb-wise using
      unsigned modular subtraction matching Cerium's `fhe_arith.cuh`.
    }]>;

def CeriumGPU_MulOp : CeriumGPU_BinaryDpsElementwiseOp<
    "mul",
    "Pointwise modular multiplication of two RNS polynomials",
    [{
      Computes `out[l][i] = (lhs[l][i] * rhs[l][i]) mod q_l` limb-wise using
      Cerium's 58-bit Barrett reduction.
    }]>;

def CeriumGPU_NegOp : CeriumGPU_Op<"neg", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular negation of an RNS polynomial";
  let description = [{
    Computes `out[l][i] = (-src[l][i]) mod q_l` limb-wise (yielding `0` when
    `src[l][i] == 0`, else `q_l - src[l][i]`).
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_MulPlainOp : CeriumGPU_Op<"mul_plain", [
    AllTypesMatch<["ct", "pt", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiplication of a ciphertext limb poly by a plaintext poly";
  let description = [{
    Computes `out[l][i] = (ct[l][i] * pt[l][i]) mod q_l` limb-wise using
    Cerium's 58-bit Barrett reduction.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "ciphertext polynomial operand">:$ct,
    Arg<CeriumGPU_PolyLike, "plaintext polynomial operand">:$pt,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$ct,
                   "::mlir::Value":$pt,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, ct, pt, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $ct `,` $pt `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_MulPeriodicOp : CeriumGPU_Op<"mul_periodic", [
    AllTypesMatch<["ct", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiplication of a ciphertext limb poly by a periodic plaintext";
  let description = [{
    Computes `out[l][i] = (ct[l][i] * pt[l][i >> shift]) mod q_l` limb-wise,
    where `pt` stores `2 * period` elements per limb and
    `shift = (log2(N) - 1) - log2(period)` matching Cerium's `cuda_kernel.cc`.
    Elementwise in-place (`isElementwiseInPlace() == true`).
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "ciphertext polynomial operand">:$ct,
    Arg<CeriumGPU_PeriodicPlainLike, "periodic plaintext polynomial operand">:$pt,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    I32Attr:$period,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$ct,
                   "::mlir::Value":$pt,
                   "::mlir::Value":$out,
                   "int32_t":$period,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, ct, pt, out,
            $_builder.getI32IntegerAttr(period), limb_indices, partition_id,
            partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $ct `,` $pt `outs` `(` $out `)` prop-dict attr-dict `:` type($out) `,` type($pt) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_MulScalarOp : CeriumGPU_Op<"mul_scalar", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiplication of an RNS polynomial by per-limb scalars";
  let description = [{
    Computes `out[l][i] = (src[l][i] * scalar[l]) mod q_l` limb-wise using
    Cerium's 58-bit Barrett reduction.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_LimbScalarLike, "per-limb scalar array operand">:$scalar,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$scalar,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, scalar, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `,` $scalar `outs` `(` $out `)` prop-dict attr-dict `:` type($out) `,` type($scalar) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_AddScalarOp : CeriumGPU_Op<"add_scalar", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Per-limb scalar modular addition (out[l][i] = (src[l][i] + scalar[l]) mod q_l)";
  let description = [{
    Adds an NTT-form polynomial `src` by an RNS per-limb scalar `scalar[l]`
    modulo `q_l`. Elementwise in-place (`src` and `out` may alias).
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_LimbScalarLike, "per-limb scalar operand (L x i32)">:$scalar,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$scalar,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, scalar, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `,` $scalar `outs` `(` $out `)` prop-dict attr-dict `:` type($out) `,` type($scalar) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_SubScalarOp : CeriumGPU_Op<"sub_scalar", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Per-limb scalar modular subtraction (out[l][i] = (src[l][i] - scalar[l]) mod q_l)";
  let description = [{
    Subtracts an RNS per-limb scalar `scalar[l]` from an NTT-form polynomial
    `src` modulo `q_l`. Elementwise in-place (`src` and `out` may alias).
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_LimbScalarLike, "per-limb scalar operand (L x i32)">:$scalar,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$scalar,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, scalar, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `,` $scalar `outs` `(` $out `)` prop-dict attr-dict `:` type($out) `,` type($scalar) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_RescaleOp : CeriumGPU_Op<"rescale", [
    Pure,
    AllTypesMatch<["out", "result"]>
]> {
  let summary = "Tensor-only CKKS RNS rescaling macro op (drops trailing limb)";
  let description = [{
    Drops the trailing RNS limb `L - 1` of an `L x N` evaluation-form
    polynomial and computes `out[l] = (src[l] - NTT_l(INTT(src[L-1]))) * q_{L-1}^{-1} mod q_l`
    for `l in [0, L - 2]`. Expanded into `intt` + `sud` by
    `--cerium-gpu-expand-modswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "source polynomial tensor">:$src,
    Arg<CeriumGPU_PolyTensor, "destination tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs CeriumGPU_PolyTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      build($_builder, $_state, out.getType(), src, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `->` type($result)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_DoubleRescaleOp : CeriumGPU_Op<"double_rescale", [
    Pure,
    AllTypesMatch<["out", "result"]>
]> {
  let summary = "Tensor-only CKKS two-limb RNS rescaling macro op (drops trailing 2 limbs)";
  let description = [{
    Drops the trailing 2 RNS limbs `[L - 2, L - 1]` of an `L x N` evaluation-form
    polynomial using 2-limb CRT `rsv` + `mod_reduce` + multi-limb `sud`,
    matching Cerium's `DoubleRescale`. Expanded by `--cerium-gpu-expand-modswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "source polynomial tensor">:$src,
    Arg<CeriumGPU_PolyTensor, "destination tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs CeriumGPU_PolyTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      build($_builder, $_state, out.getType(), src, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `->` type($result)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_BootstrapModRaiseOp : CeriumGPU_Op<"bootstrap_mod_raise", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only CKKS bootstrapping modulus raise macro op (L_in -> L_out limbs)";
  let description = [{
    Raises a low-level ciphertext `(c0, c1)` (`2 x N`, typically in ephemeral
    secret key `s_eph`) to `target_limbs` (`L_out x N`) using Cerium's
    `BootstrapModRaise` sequence (`intt -> rsv -> mod_reduce -> ntt` on `c0`,
    plus keyswitch under `p * s_eph -> s` and single-limb rescale by `p` on
    `c1`). Expanded by `--cerium-gpu-expand-modswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    I32Attr:$target_limbs,
    DefaultValuedAttr<BoolAttr, "true">:$use_ephemeral_key,
    OptionalAttr<DenseI32ArrayAttr>:$src_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$c0,
                   "::mlir::Value":$c1,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   "int32_t":$target_limbs,
                   CArg<"bool", "true">:$use_ephemeral_key,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$src_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      build($_builder, $_state, out0.getType(), out1.getType(), c0, c1, out0,
            out1, $_builder.getI32IntegerAttr(target_limbs),
            $_builder.getBoolAttr(use_ephemeral_key), src_limb_indices,
            partition_id, partition_size, key_level);
    }]>
  ];

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

class CeriumGPU_NttBaseOp<string mnemonic, string summaryStr, string descStr>
    : CeriumGPU_Op<mnemonic, [
        CeriumGPU_DualDpsOp,
        DestinationStyleOpInterface,
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
    ]> {
  let summary = summaryStr;
  let description = descStr;

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `,` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_InttOp : CeriumGPU_NttBaseOp<
    "intt",
    "Inverse Number Theoretic Transform (NTT -> coefficient form)",
    [{
      Applies Cerium's 2-stage Gentleman-Sande INTT (`intt0` + `intt1`) with
      implicit `N^{-1}` scaling across the active limbs. Non-in-place barrier op.
    }]>;

def CeriumGPU_NttOp : CeriumGPU_NttBaseOp<
    "ntt",
    "Forward Number Theoretic Transform (coefficient -> NTT form)",
    [{
      Applies Cerium's 2-stage Cooley-Tukey NTT (`ntt0` + `ntt1`) across the
      active limbs. Non-in-place barrier op.
    }]>;

class CeriumGPU_BatchedNttBaseOp<string mnemonic, string summaryStr, string descStr>
    : CeriumGPU_Op<mnemonic, [
        AttrSizedOperandSegments,
        CeriumGPU_DualDpsOp,
        DestinationStyleOpInterface,
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
    ]> {
  let summary = summaryStr;
  let description = descStr;

  let arguments = (ins
    Variadic<CeriumGPU_PolyLike>:$srcs,
    Variadic<CeriumGPU_PolyLike>:$outs,
    ArrayAttr:$limb_indices_list,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$srcs,
                   "::mlir::ValueRange":$outs,
                   "::mlir::ArrayAttr":$limb_indices_list,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, srcs, outs, limb_indices_list,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $srcs `:` type($srcs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_BatchedInttOp : CeriumGPU_BatchedNttBaseOp<
    "batched_intt",
    "Horizontally batched 2-stage INTT across independent polynomials",
    [{
      Batches multiple independent `cerium_gpu.intt` operations onto a single
      `gridDim.y`-indexed launch of `intt0` + `intt1`. Non-in-place barrier op.
    }]>;

def CeriumGPU_BatchedNttOp : CeriumGPU_BatchedNttBaseOp<
    "batched_ntt",
    "Horizontally batched 2-stage NTT across independent polynomials",
    [{
      Batches multiple independent `cerium_gpu.ntt` operations onto a single
      `gridDim.y`-indexed launch of `ntt0` + `ntt1`. Non-in-place barrier op.
    }]>;

def CeriumGPU_BatchedSudOp : CeriumGPU_Op<"batched_sud", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Horizontally batched Scale-Up-and-Divide across independent polynomials";
  let description = [{
    Batches multiple independent `cerium_gpu.sud` operations onto a single
    `gridDim.y`-indexed launch of `sud0` + `sud1`. Supports both 1-limb
    broadcast (`dropped_is_broadcast[i] == true`) and matching-limb
    (`dropped_is_broadcast[i] == false`) dropped inputs. Non-in-place barrier op.
  }];

  let arguments = (ins
    Variadic<CeriumGPU_PolyLike>:$bases,
    Variadic<CeriumGPU_PolyLike>:$dropped_intts,
    Variadic<CeriumGPU_PolyLike>:$outs,
    ArrayAttr:$limb_indices_list,
    ArrayAttr:$divide_limb_indices_list,
    DenseBoolArrayAttr:$dropped_is_broadcast,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$bases,
                   "::mlir::ValueRange":$dropped_intts,
                   "::mlir::ValueRange":$outs,
                   "::mlir::ArrayAttr":$limb_indices_list,
                   "::mlir::ArrayAttr":$divide_limb_indices_list,
                   "::mlir::DenseBoolArrayAttr":$dropped_is_broadcast,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, bases, dropped_intts, outs,
            limb_indices_list, divide_limb_indices_list, dropped_is_broadcast,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $bases `:` type($bases) `)` `,`
    `(` $dropped_intts `:` type($dropped_intts) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_SudOp : CeriumGPU_Op<"sud", [
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Scale-Up-and-Divide (NTT + subtract + multiply by q_drop^{-1})";
  let description = [{
    Fused second stage of CKKS rescaling: transforms the 1-limb coeff-form
    `dropped_intt` into eval form modulo each target prime `q_l`, subtracts it
    from `base[l]`, and multiplies by `q_{dropped}^{-1} mod q_l`. Non-in-place
    barrier op.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "base limbs in eval form">:$base,
    Arg<CeriumGPU_PolyLike, "dropped limb or bconv limbs in coeff form">:$dropped_intt,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<I32Attr>:$dropped_limb_index,
    OptionalAttr<DenseI32ArrayAttr>:$divide_limb_indices,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$base,
                   "::mlir::Value":$dropped_intt,
                   "::mlir::Value":$out,
                   "int32_t":$dropped_limb_index,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, base, dropped_intt, out,
            $_builder.getI32IntegerAttr(dropped_limb_index),
            /*divide_limb_indices=*/{}, limb_indices, partition_id,
            partition_size);
    }]>,
    OpBuilder<(ins "::mlir::Value":$base,
                   "::mlir::Value":$dropped_intt,
                   "::mlir::Value":$out,
                   "::mlir::DenseI32ArrayAttr":$divide_limb_indices,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, base, dropped_intt, out,
            /*dropped_limb_index=*/{}, divide_limb_indices, limb_indices,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $base `,` $dropped_intt `outs` `(` $out `)` prop-dict attr-dict `:` type($base) `,` type($dropped_intt) `,` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

//===----------------------------------------------------------------------===//
// Key-Switching, Relinearization & Base Conversion Operations (M4)
//===----------------------------------------------------------------------===//

def CeriumGPU_KeySwitchOp : CeriumGPU_Op<"keyswitch", [
    Pure,
    AllTypesMatch<["src", "out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only hybrid key-switching macro op";
  let description = [{
    Applies Cerium's hybrid key-switching pipeline (digit decomposition ->
    ModUp -> EVK inner product -> ModDown) to `src`, producing two eval-form
    polynomials `(result0, result1)` under `key_kind` and `key_step`. Expanded by
    `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "source polynomial tensor">:$src,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    I32Attr:$key_kind,
    DefaultValuedAttr<I32Attr, "0">:$key_step,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    DefaultValuedAttr<BoolAttr, "false">:$single_limb_digits,
    OptionalAttr<I32Attr>:$key_level,
    DefaultValuedAttr<BoolAttr, "false">:$aggregation_digits
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   "int32_t":$key_kind,
                   CArg<"int32_t", "0">:$key_step,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"bool", "false">:$single_limb_digits,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level,
                   CArg<"bool", "false">:$aggregation_digits), [{
      build($_builder, $_state, out0.getType(), out1.getType(), src, out0, out1,
            $_builder.getI32IntegerAttr(key_kind),
            $_builder.getI32IntegerAttr(key_step), limb_indices, partition_id,
            partition_size, $_builder.getBoolAttr(single_limb_digits),
            key_level, $_builder.getBoolAttr(aggregation_digits));
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($src) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_RelinearizeOp : CeriumGPU_Op<"relinearize", [
    Pure,
    AllTypesMatch<["d0", "d1", "d2"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only CKKS 3-poly -> 2-poly relinearization macro op";
  let description = [{
    Relinearizes a 3-polynomial ciphertext `(d0, d1, d2)` into `(c0, c1)` via
    `keyswitch(d2)` + add, optionally chaining `rescale_levels` trailing
    rescalings. Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial d0">:$d0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial d1">:$d1,
    Arg<CeriumGPU_PolyTensor, "quadratic polynomial d2">:$d2,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$d0,
                   "::mlir::Value":$d1,
                   "::mlir::Value":$d2,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"int32_t", "0">:$rescale_levels,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      build($_builder, $_state, out0.getType(), out1.getType(), d0, d1, d2,
            out0, out1, limb_indices, partition_id, partition_size,
            $_builder.getI32IntegerAttr(rescale_levels), key_level);
    }]>
  ];

  let assemblyFormat = [{
    $d0 `,` $d1 `,` $d2 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($d0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_BConvOp : CeriumGPU_Op<"bconv", [
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "RNS base conversion across disjoint prime bases (_kernel_bco)";
  let description = [{
    Converts an `K x N` coeff-form polynomial modulo `src_limb_indices` to an
    `M x N` coeff-form polynomial modulo `dst_limb_indices` using Cerium's
    `_kernel_bco` unreduced-first Barrett accumulation. Non-in-place barrier op.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source coeff-form polynomial">:$src,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    DenseI32ArrayAttr:$src_limb_indices,
    DenseI32ArrayAttr:$dst_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   "::mlir::DenseI32ArrayAttr":$src_limb_indices,
                   "::mlir::DenseI32ArrayAttr":$dst_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out, src_limb_indices,
            dst_limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `,` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_BatchedBConvOp : CeriumGPU_Op<"batched_bconv", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Horizontally batched RNS base conversion across matching (K, M) ops";
  let description = [{
    Batches multiple independent `cerium_gpu.bconv` operations sharing the same
    `(K, M)` input/output limb counts onto a single `gridDim.y = G` launch of
    `_kernel_bco`. Non-in-place barrier op.
  }];

  let arguments = (ins
    Variadic<CeriumGPU_PolyLike>:$srcs,
    Variadic<CeriumGPU_PolyLike>:$outs,
    ArrayAttr:$src_limb_indices_list,
    ArrayAttr:$dst_limb_indices_list,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$srcs,
                   "::mlir::ValueRange":$outs,
                   "::mlir::ArrayAttr":$src_limb_indices_list,
                   "::mlir::ArrayAttr":$dst_limb_indices_list,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, srcs, outs, src_limb_indices_list,
            dst_limb_indices_list, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $srcs `:` type($srcs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_RsvOp : CeriumGPU_Op<"rsv", [
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Two-limb CRT reconstruction into wide i64 buffer (_kernel_rsv / rsv_write_2)";
  let description = [{
    Reconstructs a 2-limb coeff-form polynomial modulo `(q_{i0}, q_{i1})` into
    `[0, q_{i0} * q_{i1})` stored in `1 x N x i64` using 128-bit Barrett
    reduction matching Cerium's `rsv_write_2`. Non-in-place barrier op.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "2-limb coeff-form source polynomial">:$src,
    Arg<CeriumGPU_WidePolyLike, "1-limb i64 destination buffer or tensor init">:$out,
    DenseI32ArrayAttr:$src_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_WidePolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   "::mlir::DenseI32ArrayAttr":$src_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out, src_limb_indices,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `,` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_ModReduceOp : CeriumGPU_Op<"mod_reduce", [
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Wide i64 to M-limb i32 modular reduction (Mod / mod_read_2)";
  let description = [{
    Reduces a 1 x N x i64 CRT-resolved polynomial modulo each prime in
    `dst_limb_indices` using Cerium's 58-bit unsigned Barrett reduction,
    writing an `M x N x i32` polynomial. Non-in-place barrier op.
  }];

  let arguments = (ins
    Arg<CeriumGPU_WidePolyLike, "1-limb i64 CRT source polynomial">:$src,
    Arg<CeriumGPU_PolyLike, "M-limb i32 destination buffer or tensor init">:$out,
    DenseI32ArrayAttr:$src_limb_indices,
    DenseI32ArrayAttr:$dst_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   "::mlir::DenseI32ArrayAttr":$src_limb_indices,
                   "::mlir::DenseI32ArrayAttr":$dst_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out, src_limb_indices,
            dst_limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($src) `,` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_BatchedRsvOp : CeriumGPU_Op<"batched_rsv", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Horizontally batched 2-limb CRT reconstruction into wide i64 buffers";
  let description = [{
    Batches multiple independent `cerium_gpu.rsv` operations onto a single
    `gridDim.y = G` launch. Non-in-place barrier op.
  }];

  let arguments = (ins
    Variadic<CeriumGPU_PolyLike>:$srcs,
    Variadic<CeriumGPU_WidePolyLike>:$outs,
    ArrayAttr:$src_limb_indices_list,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_WidePolyTensor>:$results);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$srcs,
                   "::mlir::ValueRange":$outs,
                   "::mlir::ArrayAttr":$src_limb_indices_list,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, srcs, outs, src_limb_indices_list,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $srcs `:` type($srcs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_BatchedModReduceOp : CeriumGPU_Op<"batched_mod_reduce", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Horizontally batched wide i64 to i32 modular reduction";
  let description = [{
    Batches multiple independent `cerium_gpu.mod_reduce` operations onto a
    single `gridDim.y`-indexed launch. Non-in-place barrier op.
  }];

  let arguments = (ins
    Variadic<CeriumGPU_WidePolyLike>:$srcs,
    Variadic<CeriumGPU_PolyLike>:$outs,
    ArrayAttr:$src_limb_indices_list,
    ArrayAttr:$dst_limb_indices_list,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$srcs,
                   "::mlir::ValueRange":$outs,
                   "::mlir::ArrayAttr":$src_limb_indices_list,
                   "::mlir::ArrayAttr":$dst_limb_indices_list,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, srcs, outs, src_limb_indices_list,
            dst_limb_indices_list, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $srcs `:` type($srcs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_PmuOp : CeriumGPU_Op<"pmu", [
    AllTypesMatch<["acc", "poly", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Fused multiply by auxiliary modulus product and add (acc + poly * P mod q)";
  let description = [{
    Computes `out[l][i] = (acc[l][i] + poly[l][i] * (P mod q_l)) mod q_l`,
    where `P = prod_{a in aux_limb_indices} p_a`. Elementwise in-place.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "accumulator polynomial">:$acc,
    Arg<CeriumGPU_PolyLike, "polynomial scaled by P">:$poly,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    DenseI32ArrayAttr:$aux_limb_indices,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$acc,
                   "::mlir::Value":$poly,
                   "::mlir::Value":$out,
                   "::mlir::DenseI32ArrayAttr":$aux_limb_indices,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, acc, poly, out, aux_limb_indices,
            limb_indices, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $acc `,` $poly `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_MadOp : CeriumGPU_Op<"mad", [
    AllTypesMatch<["a", "b", "acc", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiply-add ((a * b + acc) mod q)";
  let description = [{
    Computes `out[l][i] = (a[l][i] * b[l][i] + acc[l][i]) mod q_l` using
    Cerium's 58-bit Barrett reduction. Elementwise in-place.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "first multiplicand">:$a,
    Arg<CeriumGPU_PolyLike, "second multiplicand">:$b,
    Arg<CeriumGPU_PolyLike, "accumulator operand">:$acc,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$a,
                   "::mlir::Value":$b,
                   "::mlir::Value":$acc,
                   "::mlir::Value":$out,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, a, b, acc, out, limb_indices,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $a `,` $b `,` $acc `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_EvkMulOp : CeriumGPU_Op<"evk_mul", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiply by a registered device EVK digit polynomial";
  let description = [{
    Computes `out[l][i] = (src[l][i] * evk[key_kind, key_step, digit_idx, poly_idx][evk_l][i]) mod q_l`
    using read-only device memory registered via `@__cerium_register_evk`.
    Elementwise in-place.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial">:$src,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    I32Attr:$key_kind,
    DefaultValuedAttr<I32Attr, "0">:$key_step,
    I32Attr:$digit_idx,
    I32Attr:$poly_idx,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<DenseI32ArrayAttr>:$evk_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   "int32_t":$key_kind,
                   "int32_t":$key_step,
                   "int32_t":$digit_idx,
                   "int32_t":$poly_idx,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$evk_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out,
            $_builder.getI32IntegerAttr(key_kind),
            $_builder.getI32IntegerAttr(key_step),
            $_builder.getI32IntegerAttr(digit_idx),
            $_builder.getI32IntegerAttr(poly_idx), limb_indices,
            evk_limb_indices, partition_id, partition_size, key_level);
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_EvkMadOp : CeriumGPU_Op<"evk_mad", [
    AllTypesMatch<["src", "acc", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Pointwise modular multiply-add with a registered device EVK digit polynomial";
  let description = [{
    Computes `out[l][i] = (src[l][i] * evk[key_kind, key_step, digit_idx, poly_idx][evk_l][i] + acc[l][i]) mod q_l`
    using read-only device memory registered via `@__cerium_register_evk`.
    Elementwise in-place.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial">:$src,
    Arg<CeriumGPU_PolyLike, "accumulator polynomial">:$acc,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    I32Attr:$key_kind,
    DefaultValuedAttr<I32Attr, "0">:$key_step,
    I32Attr:$digit_idx,
    I32Attr:$poly_idx,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<DenseI32ArrayAttr>:$evk_limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$acc,
                   "::mlir::Value":$out,
                   "int32_t":$key_kind,
                   "int32_t":$key_step,
                   "int32_t":$digit_idx,
                   "int32_t":$poly_idx,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$evk_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, acc, out,
            $_builder.getI32IntegerAttr(key_kind),
            $_builder.getI32IntegerAttr(key_step),
            $_builder.getI32IntegerAttr(digit_idx),
            $_builder.getI32IntegerAttr(poly_idx), limb_indices,
            evk_limb_indices, partition_id, partition_size, key_level);
    }]>
  ];

  let assemblyFormat = [{
    $src `,` $acc `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return true; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

//===----------------------------------------------------------------------===//
// Galois Automorphism / Slot Rotation Operations (M5)
//===----------------------------------------------------------------------===//

def CeriumGPU_RotateOp : CeriumGPU_Op<"rotate", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only CKKS slot rotation / conjugation macro op";
  let description = [{
    Applies Galois automorphism `rot_step` (`> 0` left-rotate, `< 0`
    right-rotate, `0` conjugation) followed by key-switching on `(c0, c1)`,
    optionally chaining `rescale_levels` trailing rescalings.
    Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    I32Attr:$rot_step,
    OptionalAttr<I32Attr>:$key_level,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$c0,
                   "::mlir::Value":$c1,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   "int32_t":$rot_step,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level,
                   CArg<"int32_t", "0">:$rescale_levels), [{
      build($_builder, $_state, out0.getType(), out1.getType(), c0, c1, out0,
            out1, limb_indices, partition_id, partition_size,
            $_builder.getI32IntegerAttr(rot_step), key_level,
            $_builder.getI32IntegerAttr(rescale_levels));
    }]>
  ];

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_ConjugateOp : CeriumGPU_Op<"conjugate", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only CKKS slot conjugation macro op";
  let description = [{
    Applies the Galois conjugation automorphism (`rot_step = 0`, element `2N - 1`)
    followed by key-switching with the conjugation evaluation key (`key_kind = 2`),
    optionally accumulating `(c0, c1)` (`accumulate_input = true`) and chaining
    `rescale_levels` trailing rescalings. Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels,
    DefaultValuedAttr<BoolAttr, "false">:$accumulate_input
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$c0,
                   "::mlir::Value":$c1,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level,
                   CArg<"int32_t", "0">:$rescale_levels,
                   CArg<"bool", "false">:$accumulate_input), [{
      build($_builder, $_state, out0.getType(), out1.getType(), c0, c1, out0,
            out1, limb_indices, partition_id, partition_size, key_level,
            $_builder.getI32IntegerAttr(rescale_levels),
            $_builder.getBoolAttr(accumulate_input));
    }]>
  ];

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_ToEphemeralOp : CeriumGPU_Op<"to_ephemeral", [
    Pure,
    AllTypesMatch<["c0", "c1", "out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only CKKS secret-key switch to sparse ephemeral key";
  let description = [{
    Switches ciphertext `(c0, c1)` from the standard secret key `s` to the
    sparse ephemeral secret key `s_eph` via single-limb-digit keyswitching
    with `EvalKeyType::Ephemeral` (`key_kind = 4`).
    Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$c0,
                   "::mlir::Value":$c1,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      build($_builder, $_state, out0.getType(), out1.getType(), c0, c1, out0,
            out1, limb_indices, partition_id, partition_size, key_level);
    }]>
  ];

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_RotateLimbsOp : CeriumGPU_Op<"rotate_limbs", [
    AllTypesMatch<["src", "out"]>,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Galois automorphism scatter permutation over NTT limbs (ROT_WRITE)";
  let description = [{
    Applies Cerium's inverse Galois permutation `out[l][rot_map[i]] = src[l][i]`
    across all active NTT-form RNS limbs. Non-in-place scatter barrier op.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyLike, "source polynomial operand">:$src,
    Arg<CeriumGPU_PolyLike, "destination buffer or tensor init">:$out,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    I32Attr:$rot_step
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$src,
                   "::mlir::Value":$out,
                   "int32_t":$rot_step,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type, 1> resultTypes;
      if (::llvm::isa<::mlir::RankedTensorType>(out.getType())) {
        resultTypes.push_back(out.getType());
      }
      build($_builder, $_state, resultTypes, src, out, limb_indices,
            partition_id, partition_size,
            $_builder.getI32IntegerAttr(rot_step));
    }]>
  ];

  let assemblyFormat = [{
    $src `outs` `(` $out `)` prop-dict attr-dict `:` type($out) (`->` type($result)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

//===----------------------------------------------------------------------===//
// Zero-Copy Plaintext Lookup & Bootstrapping / BSGS Macro Operations (M8b)
//===----------------------------------------------------------------------===//

def CeriumGPU_LoadPlainOp : CeriumGPU_Op<"load_plain", [Pure]> {
  let summary = "Zero-copy device lookup of a host-registered plaintext or scalar";
  let description = [{
    Returns a read-only full polynomial (`tensor/memref<L x N x i32>`), periodic
    plaintext segment (`tensor/memref<L x (2*P) x i32>`), or per-limb scalar
    (`tensor/memref<L x i32>`) backed by device memory registered on the host via
    `@__cerium_register_plain(plain_id, ptr)`, or via the double-indirect
    remapable weight pool (`@__cerium_set_remapable_pool_slot` +
    `@__cerium_register_remapable_plain_offset`) when `pool = "remapable"`.
  }];

  let arguments = (ins
    I32Attr:$plain_id,
    OptionalAttr<StrAttr>:$plain_name,
    OptionalAttr<StrAttr>:$pool
  );

  let results = (outs
    AnyTypeOf<[
      CeriumGPU_PolyLike,
      CeriumGPU_PeriodicPlainLike,
      CeriumGPU_LimbScalarLike
    ]>:$result
  );

  let builders = [
    OpBuilder<(ins "::mlir::Type":$resultType,
                   "::mlir::IntegerAttr":$plain_id,
                   "::mlir::StringAttr":$plain_name), [{
      build($_builder, $_state, resultType, plain_id, plain_name,
            ::mlir::StringAttr());
    }]>
  ];

  let assemblyFormat = "prop-dict attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def CeriumGPU_LoadEvkOp : CeriumGPU_Op<"load_evk", [Pure]> {
  let summary = "Zero-copy device lookup of a host-registered EVK digit polynomial slice";
  let description = [{
    Returns a read-only 2D RNS polynomial (`tensor/memref<L x N x i32>`) backed
    by device memory registered on the host via `@__cerium_register_evk` (or
    `@__cerium_register_evk_with_level` when `key_level` is specified).

    When `evk_limb_indices` is provided, it must form a positive-stride
    arithmetic progression `[base, base + stride, ...]` of length `L` within
    the registered EVK polynomial.
  }];

  let arguments = (ins
    I32Attr:$key_kind,
    DefaultValuedAttr<I32Attr, "0">:$key_step,
    I32Attr:$digit_idx,
    I32Attr:$poly_idx,
    OptionalAttr<DenseI32ArrayAttr>:$evk_limb_indices,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs CeriumGPU_PolyLike:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Type":$resultType,
                   "int32_t":$key_kind,
                   "int32_t":$key_step,
                   "int32_t":$digit_idx,
                   "int32_t":$poly_idx,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$evk_limb_indices,
                   CArg<"::mlir::IntegerAttr", "{}">:$key_level), [{
      build($_builder, $_state, resultType,
            $_builder.getI32IntegerAttr(key_kind),
            $_builder.getI32IntegerAttr(key_step),
            $_builder.getI32IntegerAttr(digit_idx),
            $_builder.getI32IntegerAttr(poly_idx),
            evk_limb_indices, key_level);
    }]>
  ];

  let assemblyFormat = "prop-dict attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def CeriumGPU_BootstrapOp : CeriumGPU_Op<"bootstrap", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only full CKKS bootstrapping macro op";
  let description = [{
    Refreshes ciphertext `(c0, c1)` from `in_limbs` to `out_limbs` following
    the Cerium bootstrapping schedule configured by `bootstrap_params`
    (`ToEphemeral` -> `BootstrapModRaise` -> `CoeffsToSlots` -> `EvalMod` ->
    `SlotsToCoeffs`). Expanded by `--cerium-gpu-expand-bootstrap`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    CeriumGPU_BootstrapParamsAttr:$bootstrap_params,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$c0,
                   "::mlir::Value":$c1,
                   "::mlir::Value":$out0,
                   "::mlir::Value":$out1,
                   "::mlir::heir::cerium_gpu::BootstrapParamsAttr":$bootstrap_params,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      build($_builder, $_state, out0.getType(), out1.getType(), c0, c1, out0,
            out1, bootstrap_params, partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_HoistedRotateOp : CeriumGPU_Op<"hoisted_rotate", [
    Pure,
    AllTypesMatch<["c0", "c1"]>
]> {
  let summary = "Tensor-only hoisted multi-step rotation macro op";
  let description = [{
    Computes multiple Galois rotations `rot_steps` of a single ciphertext
    `(c0, c1)` while hoisting the shared `intt` + digit `bconv` + `ntt`
    input broadcast once across all rotation steps (Cerium's
    `HoistInpBroadcast` with `RotationInv` `key_kind = 6`, `key_step = -step`).
    Produces `2 * rot_steps.size()` polynomial results `(r0_0, r1_0, ...)`.
    Expanded by `--cerium-gpu-expand-bootstrap`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    DenseI32ArrayAttr:$rot_steps,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$key_level,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);

  let assemblyFormat = [{
    $c0 `,` $c1 prop-dict attr-dict `:` type($c0) `->` type($results)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_BsgsMulAccOp : CeriumGPU_Op<"bsgs_mul_acc", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only BSGS linear transform multiply-accumulate macro op";
  let description = [{
    Evaluates a baby-step giant-step linear transform on ciphertext `(c0, c1)`
    using hoisted baby-step rotations, host-registered full or periodic
    plaintexts `<stage_prefix><baby + giant>`, giant-step rotations with shared
    ModDown accumulation, and `rescale_levels` trailing rescalings.
    Expanded by `--cerium-gpu-expand-bootstrap`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    StrAttr:$stage_prefix,
    DenseI32ArrayAttr:$baby_steps,
    DenseI32ArrayAttr:$giant_steps,
    DefaultValuedAttr<I32Attr, "0">:$period,
    DefaultValuedAttr<I32Attr, "1">:$rescale_levels,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let assemblyFormat = [{
    $c0 `,` $c1 `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_RotMulAccOp : CeriumGPU_Op<"rot_mul_acc", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only Rotate-Multiply-Accumulate macro op with merged ModDown";
  let description = [{
    Computes `sum_j mul_plain(rotate((c0, c1), rot_steps[j]), pts[j])` with a
    single merged ModDown (+ optional `rescale_levels` trailing rescaling),
    Cerium §4.2 `rotate_multiply_accumulate_internal_vec`. Supports an unrotated
    term (`rot_steps[j] == 0`), full/periodic/scalar plaintexts, and folds base
    polynomials pre-ModDown via `cerium_gpu.pmu`.
    Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Variadic<AnyTypeOf<[CeriumGPU_PeriodicPlainTensor,
                        CeriumGPU_LimbScalarTensor]>>:$pts,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    DenseI32ArrayAttr:$rot_steps,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let assemblyFormat = [{
    $c0 `,` $c1 `,` `[` $pts `]` `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `,` `[` type($pts) `]` `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_MulRotAccOp : CeriumGPU_Op<"mul_rot_acc", [
    Pure,
    AllTypesMatch<["c0", "c1"]>,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only Multiply-Rotate-Accumulate macro op with merged ModDown";
  let description = [{
    Computes `sum_j rotate(mul_plain((c0, c1), pts[j]), rot_steps[j])` with a
    single merged ModDown (+ optional `rescale_levels` trailing rescaling),
    Cerium §4.2 `multiply_rotate_accumulate_internal_vec`. Supports an unrotated
    term (`rot_steps[j] == 0`), full/periodic/scalar plaintexts, and folds base
    polynomials pre-ModDown via `cerium_gpu.pmu`.
    Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Arg<CeriumGPU_PolyTensor, "constant polynomial c0">:$c0,
    Arg<CeriumGPU_PolyTensor, "linear polynomial c1">:$c1,
    Variadic<AnyTypeOf<[CeriumGPU_PeriodicPlainTensor,
                        CeriumGPU_LimbScalarTensor]>>:$pts,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    DenseI32ArrayAttr:$rot_steps,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let assemblyFormat = [{
    $c0 `,` $c1 `,` `[` $pts `]` `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` type($c0) `,` `[` type($pts) `]` `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

def CeriumGPU_RotAccOp : CeriumGPU_Op<"rot_acc", [
    Pure,
    AttrSizedOperandSegments,
    AllTypesMatch<["out0", "out1", "result0", "result1"]>
]> {
  let summary = "Tensor-only Rotate-Accumulate macro op with merged ModDown";
  let description = [{
    Computes `sum_j rotate((c0s[j], c1s[j]), rot_steps[j])` with a single
    merged ModDown (+ optional `rescale_levels` trailing rescaling), Cerium
    §4.2 `rotate_accumulate_internal`. Supports unrotated terms (`rot_steps[j] == 0`)
    and folds base polynomials pre-ModDown via `cerium_gpu.pmu`.
    Expanded by `--cerium-gpu-expand-keyswitch`.
  }];

  let arguments = (ins
    Variadic<CeriumGPU_PolyTensor>:$c0s,
    Variadic<CeriumGPU_PolyTensor>:$c1s,
    Arg<CeriumGPU_PolyTensor, "first destination tensor init">:$out0,
    Arg<CeriumGPU_PolyTensor, "second destination tensor init">:$out1,
    DenseI32ArrayAttr:$rot_steps,
    DefaultValuedAttr<I32Attr, "0">:$rescale_levels,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size,
    OptionalAttr<I32Attr>:$key_level
  );

  let results = (outs
    CeriumGPU_PolyTensor:$result0,
    CeriumGPU_PolyTensor:$result1
  );

  let assemblyFormat = [{
    `(` $c0s `)` `,` `(` $c1s `)` `outs` `(` $out0 `,` $out1 `)` prop-dict attr-dict `:` `[` type($c0s) `]` `,` `[` type($c1s) `]` `->` type($result0) `,` type($result1)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Fused Kernel Region & Scalar Body Operations
//===----------------------------------------------------------------------===//

def CeriumGPU_FusedKernelOp : CeriumGPU_Op<"fused_kernel", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    IsolatedFromAbove,
    SingleBlock
]> {
  let summary = "Fused per-coefficient RNS kernel region in destination-passing style";
  let description = [{
    Models a fused elementwise (or tail-rotated) RNS kernel operating over a
    single block whose `i32` block arguments correspond 1-to-1 with `inputs`
    and whose `cerium_gpu.yield` operands correspond 1-to-1 with `outs`.

    When `tail_rot_steps` is absent or empty, bufferization treats the op as
    elementwise in-place (`isElementwiseInPlace() == true`). When
    `tail_rot_steps` is non-empty, outputs cannot alias inputs in place.
  }];

  let arguments = (ins
    Variadic<AnyTypeOf<[CeriumGPU_PolyLike, CeriumGPU_LimbScalarLike, CeriumGPU_PeriodicPlainLike]>>:$inputs,
    Variadic<CeriumGPU_PolyLike>:$outs,
    OptionalAttr<DenseI32ArrayAttr>:$limb_indices,
    OptionalAttr<DenseI32ArrayAttr>:$input_periods,
    OptionalAttr<DenseBoolArrayAttr>:$has_tail_rot,
    OptionalAttr<DenseI32ArrayAttr>:$tail_rot_steps,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);
  let regions = (region SizedRegion<1>:$body);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$inputs,
                   "::mlir::ValueRange":$outs,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$limb_indices,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$tail_rot_steps,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, inputs, outs,
            limb_indices, /*input_periods=*/{}, /*has_tail_rot=*/{},
            tail_rot_steps, partition_id, partition_size);
    }]>,
    OpBuilder<(ins "::mlir::ValueRange":$inputs,
                   "::mlir::ValueRange":$outs,
                   "::mlir::DenseI32ArrayAttr":$limb_indices,
                   "::mlir::DenseI32ArrayAttr":$input_periods,
                   "::mlir::DenseBoolArrayAttr":$has_tail_rot,
                   "::mlir::DenseI32ArrayAttr":$tail_rot_steps,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, inputs, outs,
            limb_indices, input_periods, has_tail_rot, tail_rot_steps,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $inputs `:` type($inputs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict-with-keyword
    $body
    (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    bool hasAnyTailRot();
    ::std::optional<int32_t> getTailRotStepForOutput(unsigned idx);
    int32_t getInputPeriod(unsigned idx);
    bool isElementwiseInPlace() { return !hasAnyTailRot(); }
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

def CeriumGPU_BatchedFusedKernelOp : CeriumGPU_Op<"batched_fused", [
    AttrSizedOperandSegments,
    CeriumGPU_DualDpsOp,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    IsolatedFromAbove,
    SingleBlock
]> {
  let summary = "Cross-limb horizontally batched fused kernel region in destination-passing style";
  let description = [{
    Batches `G` independent `cerium_gpu.fused_kernel` invocations that share an
    identical scalar body, arity (`num_inputs_per_op`, `num_outputs_per_op`),
    `input_periods`, and tail rotation metadata across potentially distinct
    `limb_indices` (and limb counts `L_g`) onto a single `gridDim.y`-indexed
    launch. `inputs` holds `G * num_inputs_per_op` flattened operands and `outs`
    holds `G * num_outputs_per_op` flattened destination operands.
    Non-in-place (`isElementwiseInPlace() == false`).
  }];

  let arguments = (ins
    Variadic<AnyTypeOf<[CeriumGPU_PolyLike, CeriumGPU_LimbScalarLike, CeriumGPU_PeriodicPlainLike]>>:$inputs,
    Variadic<CeriumGPU_PolyLike>:$outs,
    I32Attr:$num_inputs_per_op,
    I32Attr:$num_outputs_per_op,
    ArrayAttr:$limb_indices_list,
    OptionalAttr<DenseI32ArrayAttr>:$input_periods,
    OptionalAttr<DenseBoolArrayAttr>:$has_tail_rot,
    OptionalAttr<DenseI32ArrayAttr>:$tail_rot_steps,
    OptionalAttr<I32Attr>:$partition_id,
    OptionalAttr<I32Attr>:$partition_size
  );

  let results = (outs Variadic<CeriumGPU_PolyTensor>:$results);
  let regions = (region SizedRegion<1>:$body);

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$inputs,
                   "::mlir::ValueRange":$outs,
                   "int32_t":$num_inputs_per_op,
                   "int32_t":$num_outputs_per_op,
                   "::mlir::ArrayAttr":$limb_indices_list,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$input_periods,
                   CArg<"::mlir::DenseBoolArrayAttr", "{}">:$has_tail_rot,
                   CArg<"::mlir::DenseI32ArrayAttr", "{}">:$tail_rot_steps,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_id,
                   CArg<"::mlir::IntegerAttr", "{}">:$partition_size), [{
      ::llvm::SmallVector<::mlir::Type> resultTypes;
      if (!outs.empty() &&
          ::llvm::isa<::mlir::RankedTensorType>(outs.front().getType())) {
        for (::mlir::Value out : outs) {
          resultTypes.push_back(out.getType());
        }
      }
      build($_builder, $_state, resultTypes, inputs, outs,
            $_builder.getI32IntegerAttr(num_inputs_per_op),
            $_builder.getI32IntegerAttr(num_outputs_per_op),
            limb_indices_list, input_periods, has_tail_rot, tail_rot_steps,
            partition_id, partition_size);
    }]>
  ];

  let assemblyFormat = [{
    `ins` `(` $inputs `:` type($inputs) `)`
    `outs` `(` $outs `:` type($outs) `)`
    prop-dict attr-dict-with-keyword
    $body
    (`->` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getOutsMutable();
    }
    static constexpr bool readsDpsInit() { return false; }
    static constexpr bool isElementwiseInPlace() { return false; }
    size_t getNumGroups() { return getLimbIndicesList().size(); }
    bool hasAnyTailRot();
    ::std::optional<int32_t> getTailRotStepForOutput(unsigned idx);
    int32_t getInputPeriod(unsigned idx);
  }];

  let extraClassDefinition = [{
    void $cppClass::getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects) {
      ::mlir::heir::cerium_gpu::getDpsMemoryEffects(
          getOperation(), readsDpsInit(), effects);
    }
  }];
}

class CeriumGPU_FusedScalarOp<string mnemonic, list<Trait> traits = []>
    : CeriumGPU_Op<mnemonic, !listconcat(traits, [Pure, ParentOneOf<["FusedKernelOp", "BatchedFusedKernelOp"]>])>;

def CeriumGPU_AddModOp : CeriumGPU_FusedScalarOp<"add_mod", [Commutative]> {
  let summary = "Scalar modular addition inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def CeriumGPU_SubModOp : CeriumGPU_FusedScalarOp<"sub_mod"> {
  let summary = "Scalar modular subtraction inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def CeriumGPU_NegModOp : CeriumGPU_FusedScalarOp<"neg_mod"> {
  let summary = "Scalar modular negation inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$src);
  let results = (outs I32:$result);
  let assemblyFormat = "$src attr-dict `:` type($result)";
}

def CeriumGPU_MulLazyOp : CeriumGPU_FusedScalarOp<"mul_lazy", [Commutative]> {
  let summary = "Unreduced 32x32->64 unsigned multiply inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I64:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
}

def CeriumGPU_AddLazyOp : CeriumGPU_FusedScalarOp<"add_lazy", [Commutative]> {
  let summary = "Scalar 64-bit lazy addition modulo q^2 inside a cerium_gpu.fused_kernel";
  let arguments = (ins I64:$lhs, I64:$rhs);
  let results = (outs I64:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def CeriumGPU_SubLazyOp : CeriumGPU_FusedScalarOp<"sub_lazy"> {
  let summary = "Scalar 64-bit lazy subtraction modulo q^2 inside a cerium_gpu.fused_kernel";
  let arguments = (ins I64:$lhs, I64:$rhs);
  let results = (outs I64:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def CeriumGPU_NegLazyOp : CeriumGPU_FusedScalarOp<"neg_lazy"> {
  let summary = "Scalar 64-bit lazy negation modulo q^2 inside a cerium_gpu.fused_kernel";
  let arguments = (ins I64:$src);
  let results = (outs I64:$result);
  let assemblyFormat = "$src attr-dict `:` type($result)";
}

def CeriumGPU_MadLazyOp : CeriumGPU_FusedScalarOp<"mad_lazy"> {
  let summary = "Scalar 64-bit lazy multiply-add (a * b + acc) mod q^2 inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$a, I32:$b, I64:$acc);
  let results = (outs I64:$result);
  let assemblyFormat = "$a `,` $b `,` $acc attr-dict `:` `(` type($a) `,` type($b) `,` type($acc) `)` `->` type($result)";
}

def CeriumGPU_PmuLazyOp : CeriumGPU_FusedScalarOp<"pmu_lazy"> {
  let summary = "Scalar 64-bit lazy multiply-add with P mod q (poly * (P mod q) + acc) mod q^2 inside a cerium_gpu.fused_kernel";
  let arguments = (ins I32:$poly, I64:$acc, DenseI32ArrayAttr:$aux_limb_indices);
  let results = (outs I64:$result);
  let assemblyFormat = "$poly `,` $acc prop-dict attr-dict `:` `(` type($poly) `,` type($acc) `)` `->` type($result)";
  let hasVerifier = 1;
}

def CeriumGPU_BarrettReduceOp : CeriumGPU_FusedScalarOp<"barrett_reduce"> {
  let summary = "58-bit Barrett reduction (i64 -> i32) inside a cerium_gpu.fused_kernel";
  let arguments = (ins I64:$src);
  let results = (outs I32:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def CeriumGPU_YieldOp : CeriumGPU_Op<"yield", [
    Pure,
    Terminator,
    ParentOneOf<["FusedKernelOp", "BatchedFusedKernelOp"]>
]> {
  let summary = "Yield scalar i32 results from a cerium_gpu.fused_kernel region";
  let arguments = (ins Variadic<I32>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_OPS_TD_
