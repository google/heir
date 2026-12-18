#ifndef LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_H_
#define LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_H_

#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project  // IWYU pragma: keep

namespace mlir::heir::cross_tpu {

#define GEN_PASS_DECL
#include "lib/Dialect/CrossTPU/Conversions/CrossTPUToStableHLO/CrossTPUToStableHLO.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/CrossTPU/Conversions/CrossTPUToStableHLO/CrossTPUToStableHLO.h.inc"

}  // namespace mlir::heir::cross_tpu

#endif  // LIB_DIALECT_CROSSTPU_CONVERSIONS_CROSSTPUTOSTABLEHLO_CROSSTPUTOSTABLEHLO_H_
