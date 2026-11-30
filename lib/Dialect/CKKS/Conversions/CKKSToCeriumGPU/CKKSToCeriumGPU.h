#ifndef LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_CKKSTOCERIUMGPU_H_
#define LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_CKKSTOCERIUMGPU_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project

namespace mlir::heir::ckks {

#define GEN_PASS_DECL
#include "lib/Dialect/CKKS/Conversions/CKKSToCeriumGPU/CKKSToCeriumGPU.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/CKKS/Conversions/CKKSToCeriumGPU/CKKSToCeriumGPU.h.inc"

}  // namespace mlir::heir::ckks

#endif  // LIB_DIALECT_CKKS_CONVERSIONS_CKKSTOCERIUMGPU_CKKSTOCERIUMGPU_H_
