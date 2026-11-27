// RUN: heir-opt --cerium-gpu-workspace-arena --split-input-file --verify-diagnostics %s

// Recursive call graph is rejected cleanly with an error diagnostic.
// expected-error@+1 {{recursive call graph is not supported by cerium-gpu-workspace-arena}}
func.func @recursive_fn(%x: memref<2x16xi32>) {
  func.call @recursive_fn(%x) : (memref<2x16xi32>) -> ()
  return
}

// -----

func.func @non_default_memory_space() {
  // expected-error@+1 {{non-default memory space is not supported by cerium-gpu-workspace-arena}}
  %buf = memref.alloc() : memref<2x16xi32, 1>
  memref.dealloc %buf : memref<2x16xi32, 1>
  return
}
