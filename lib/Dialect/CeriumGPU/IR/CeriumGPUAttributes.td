#ifndef LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ATTRIBUTES_TD_
#define LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ATTRIBUTES_TD_

include "lib/Dialect/CeriumGPU/IR/CeriumGPUDialect.td"
include "lib/Dialect/CeriumGPU/IR/CeriumGPUEnums.td"
include "lib/Dialect/CommonConstraints.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"

class CeriumGPU_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<CeriumGPU_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

//===----------------------------------------------------------------------===//
// Enum Attributes
//===----------------------------------------------------------------------===//

def CeriumGPU_EvalKeyKindAttr
    : EnumAttr<CeriumGPU_Dialect, CeriumGPU_EvalKeyKindEnum, "eval_key_kind">;

def CeriumGPU_PlainPoolKindAttr
    : EnumAttr<CeriumGPU_Dialect, CeriumGPU_PlainPoolKindEnum, "plain_pool_kind">;

//===----------------------------------------------------------------------===//
// Scheme & Bootstrapping Parameters Attributes
//===----------------------------------------------------------------------===//

def CeriumGPU_ParamsAttr : CeriumGPU_Attr<"Params", "params", [
    AttrParamInRange<"log_n", 1, 30>,
    AttrParamArrayCountInRange<"primes", 1, 64>,
    AttrParamArrayAll<"primes", "$_self > 1 && $_self < (int64_t{1} << 28)",
                      "every entry of 'primes' is in (1, 2^28)">,
    PredAttrTrait<"'aux_start' is <= primes.size()",
                  CPred<"$aux_start <= $primes.size()">>,
    AttrParamNonEmptyStr<"digit_policy">,
  ]> {
  let summary = "Cerium GPU CKKS scheme parameters";
  let description = [{
    Module-level attribute encoding Cerium CKKS scheme parameters:
    - `log_n`: log2 of ring degree `N = 2^log_n` (`log_n >= 1`).
    - `primes`: 1 to 64 28-bit RNS primes in `(1, 2^28)`, main primes followed
      by auxiliary primes.
    - `aux_start`: starting index of auxiliary primes in `primes`
      (`aux_start <= primes.size()`).
    - `digit_policy`: digit decomposition / GPU policy string
      (e.g., `"cerium_28b_1gpu"`).
  }];

  let parameters = (ins
    AttrParameter<"uint32_t", "log2 of the polynomial degree N = 2^log_n">:$log_n,
    AttrParameter<"::mlir::DenseI64ArrayAttr", "28-bit RNS moduli (main followed by aux)">:$primes,
    AttrParameter<"uint32_t", "starting index of auxiliary primes in primes">:$aux_start,
    AttrParameter<"::mlir::StringAttr", "digit decomposition / GPU policy">:$digit_policy
  );

  let assemblyFormat = "`<` struct(params) `>`";

  let extraClassDeclaration = [{
    /// Total number of primes (main + aux).
    size_t getNumLimbs() const { return getPrimes().size(); }

    /// Number of main primes (`[0, aux_start)`).
    size_t getNumMain() const { return getAuxStart(); }

    /// Number of auxiliary primes (`[aux_start, numLimbs)`).
    size_t getNumAux() const { return getPrimes().size() - getAuxStart(); }

    /// Polynomial ring degree `N = 2^log_n`.
    uint64_t getDegree() const { return uint64_t{1} << getLogN(); }

    /// Returns the prime at `limbIdx` (`0` if out of range).
    uint32_t getPrimeAt(size_t limbIdx) const;
  }];
}

def CeriumGPU_BootstrapParamsAttr
    : CeriumGPU_Attr<"BootstrapParams", "bootstrap_params", [
        AttrParamNonEmptyStr<"preset">,
        AttrParamPositive<"in_limbs">,
        AttrParamPositive<"out_limbs">,
        AttrParamRel<"eval_limbs", ">=", "out_limbs">,
        AttrParamPositive<"num_c2s_stages">,
        AttrParamPositive<"num_s2c_stages">,
      ]> {
  let summary = "Cerium GPU bootstrapping preset and stage parameters";
  let description = [{
    Parameters identifying a Cerium bootstrapping circuit configuration:
    - `preset`: named bootstrap schedule preset (e.g., `"cerium_32k_33levels"`).
    - `in_limbs`: active input ciphertext limb count.
    - `out_limbs`: active output ciphertext limb count after bootstrapping.
    - `eval_limbs`: modulus-raised active limb count before C2S.
    - `num_c2s_stages`: number of CoeffsToSlots BSGS stages.
    - `num_s2c_stages`: number of SlotsToCoeffs BSGS stages.
  }];

  let parameters = (ins
    AttrParameter<"::mlir::StringAttr", "bootstrap schedule preset">:$preset,
    AttrParameter<"uint32_t", "input active limb count">:$in_limbs,
    AttrParameter<"uint32_t", "output active limb count">:$out_limbs,
    AttrParameter<"uint32_t", "mod-raised evaluation limb count">:$eval_limbs,
    AttrParameter<"uint32_t", "number of C2S BSGS stages">:$num_c2s_stages,
    AttrParameter<"uint32_t", "number of S2C BSGS stages">:$num_s2c_stages
  );

  let assemblyFormat = "`<` struct(params) `>`";
}

#endif  // LIB_DIALECT_CERIUMGPU_IR_CERIUMGPU_ATTRIBUTES_TD_
