#include <cstdint>
#include <cstdlib>

#include "tests/llvm_runner/memref_types.h"

namespace {
StridedMemRefType<float, 2> make_memref(int64_t rows, int64_t cols) {
  auto* buf = static_cast<float*>(
      std::malloc(static_cast<size_t>(rows * cols) * sizeof(float)));
  int64_t sizes[2] = {rows, cols};
  int64_t strides[2] = {cols, 1};
  return StridedMemRefType<float, 2>(buf, buf, 0, sizes, strides);
}

float at(const StridedMemRefType<float, 2>* m, int64_t r, int64_t c) {
  return m->data[m->offset + r * m->strides[0] + c * m->strides[1]];
}
}  // namespace

extern "C" {
void _mlir_ciface_main__encrypt__arg0(StridedMemRefType<float, 2>* out,
                                      const StridedMemRefType<float, 2>* in) {
  *out = make_memref(1, 4);
  for (int64_t c = 0; c < 4; ++c) out->data[c] = at(in, 0, c) + 1.0f;
}

void _mlir_ciface_main(StridedMemRefType<float, 2>* out,
                       const StridedMemRefType<float, 2>* arg0) {
  *out = make_memref(1, 2);
  out->data[0] = at(arg0, 0, 0) + at(arg0, 0, 1);
  out->data[1] = 2.0f * at(arg0, 0, 2) + at(arg0, 0, 3);
}

void _mlir_ciface_main__decrypt__result0(
    StridedMemRefType<float, 2>* out, const StridedMemRefType<float, 2>* in) {
  *out = make_memref(1, 2);
  out->data[0] = at(in, 0, 0) - 2.0f;
  out->data[1] = at(in, 0, 1) - 3.0f;
}
}
