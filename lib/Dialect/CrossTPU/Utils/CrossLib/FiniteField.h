#ifndef LIB_DIALECT_CROSSTPU_UTILS_CROSSLIB_FINITEFIELD_H_
#define LIB_DIALECT_CROSSTPU_UTILS_CROSSLIB_FINITEFIELD_H_

#include <cstdint>

#include "llvm/include/llvm/ADT/ArrayRef.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"      // from @llvm-project

namespace mlir::heir::cross_tpu {

// Emits Barrett modular reduction from a statically shaped `ui64` tensor `z`
// (whose last dimension equals `moduli.size()`) to a same-shape `ui32` tensor
// with elements in `[0, q_i)` for each modulus `q_i` in `moduli`.
//
// Ported from CROSS's `BarrettContext.modular_reduction`. Because `z * m` can
// require up to 97 bits (64-bit `z` times up to 33-bit `m`), the quotient
// multiplication is split into limbs so every intermediate stays within `ui64`.
//
// Preconditions (enforced by CrossTPU IR and callers):
// - `moduli` is non-empty and every `q_i` is in `(1, 2^32)`.
// - Every element `z[..., i]` satisfies `z < 2^(2 * ceil(log2(q_i)))`.
Value barrettReduce(ImplicitLocOpBuilder& b, Value z,
                    llvm::ArrayRef<int64_t> moduli);

}  // namespace mlir::heir::cross_tpu

#endif  // LIB_DIALECT_CROSSTPU_UTILS_CROSSLIB_FINITEFIELD_H_
