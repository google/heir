#ifndef LIB_UTILS_MATHUTILS_H_
#define LIB_UTILS_MATHUTILS_H_

#include <bit>
#include <cstdint>
#include <optional>

#include "llvm/include/llvm/ADT/APFloat.h"         // from @llvm-project
#include "llvm/include/llvm/ADT/APInt.h"           // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"        // from @llvm-project

namespace mlir {
namespace heir {

/// inverse error function
double erfinv(double a);

inline bool isPowerOfTwo(int64_t n) {
  return n > 0 && llvm::isPowerOf2_64(static_cast<uint64_t>(n));
}

// Levels consumed by Lattigo's polynomial evaluator for a Chebyshev polynomial
// of the given degree: one per level of the binary evaluation tree.
inline int lattigoChebyshevDepth(uint32_t degree) {
  return std::bit_width(static_cast<uint64_t>(degree));
}

// Convert an input APFloat to the given semantics
APFloat convertFloatToSemantics(APFloat value,
                                const llvm::fltSemantics& semantics);

// Find a primitive root modulo a prime q.
std::optional<APInt> findPrimitiveRoot(const APInt& q);

// Find a primitive 2nth root of unity modulo a prime q for a given degree n.
// This requires that 2n divides q - 1.
std::optional<APInt> findPrimitive2nthRoot(const APInt& q, uint64_t n);

// Computes an upper bound on max_{x in [-1, 1]} |sum_k c_k T_k(x)| for a
// Chebyshev polynomial with the given coefficients. Since |T_k(x)| <= 1 on
// [-1, 1], this returns sum_k |c_k|.
double chebyshevRangeBound(ArrayRef<double> coefficients);

// Computes the L-infinity operator norm ||M||_inf = max_j sum_k |D[row(k), j]|
// of a matrix M represented in Halevi-Shoup diagonal form as a row-major 2D
// array `diagonals` of shape [numDiags, numSlots] (so `diagonals.size()` must
// equal `numDiags * numSlots`).
//
// Each column j of `diagonals` holds the entries of row j of M across the
// active diagonals, so the max column L1 norm equals ||M||_inf and satisfies
// ||M * x||_inf <= ||M||_inf * ||x||_inf.
//
// Example (3x3):
//   M = [ 2  -3   0 ]    Row L1 norms of M:
//       [ 0   4  -1 ]      row 0: |2| + |-3| + |0| = 5
//       [ 5   0  -2 ]      row 1: |0| + |4| + |-1| = 5
//                          row 2: |5| + |0| + |-2| = 7  =>  ||M||_inf = 7.
//
//   Halevi-Shoup diagonals D[k][j] = M[j, (j + d_k) mod 3] for d_k in {0, 1}
//   (diagonal d = 2 is all zeros and omitted):
//     row 0 (d = 0): [ 2,  4, -2]
//     row 1 (d = 1): [-3, -1,  5]
//
//   Evaluating y = D[0] * rot(x, 0) + D[1] * rot(x, 1):
//     y[0] =  2*x[0] + (-3)*x[1]   (column 0 of D: |2| + |-3| = 5)
//     y[1] =  4*x[1] + (-1)*x[2]   (column 1 of D: |4| + |-1| = 5)
//     y[2] = -2*x[2] +    5*x[0]   (column 2 of D: |-2| + |5| = 7)
//
//   Column j of D contains the exact entries of row j of M, so taking the max
//   column L1 norm of D yields ||M||_inf = max(5, 5, 7) = 7 without needing
//   the shift values d_k.
//
// If `sourceRowIndices` is provided, diagonal k reads from row
// `(*sourceRowIndices)[k]` (allowing rows of `diagonals` to be skipped or
// reused); otherwise all `numDiags` rows of `diagonals` are summed once each.
double diagonalMatrixInfNorm(
    ArrayRef<double> diagonals, int64_t numDiags, int64_t numSlots,
    std::optional<ArrayRef<int64_t>> sourceRowIndices = std::nullopt);

}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_MATHUTILS_H_
