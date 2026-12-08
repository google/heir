#ifndef LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_H_
#define LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project  // IWYU pragma: keep

namespace mlir::heir::lwe {

#define GEN_PASS_DECL
#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/LWE/Conversions/LWEToCrossTPU/LWEToCrossTPU.h.inc"

}  // namespace mlir::heir::lwe

#endif  // LIB_DIALECT_LWE_CONVERSIONS_LWETOCROSSTPU_LWETOCROSSTPU_H_
