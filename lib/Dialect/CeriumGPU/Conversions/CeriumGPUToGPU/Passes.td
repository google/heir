#ifndef LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_PASSES_TD_
#define LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_PASSES_TD_

include "mlir/Pass/PassBase.td"

def CeriumGPUToGPU : Pass<"cerium-gpu-to-gpu", "ModuleOp"> {
  let summary = "Lower `cerium_gpu` operations and memref device ops to `gpu`.";

  let description = [{
    Lowers `cerium_gpu` operations into memoized `gpu.func` kernels inside
    `gpu.module @cerium_kernels` with NVPTX64 `dlti.dl_spec` data layout and
    materialized `@__cerium_primes` constant table, and converts host
    `memref.alloc` / `memref.dealloc` / `memref.copy` into `gpu.alloc` /
    `gpu.dealloc` / `gpu.memcpy` (inserting missing arena `gpu.dealloc`s).
  }];

  let options = [
    Option<"ceriumCompatAbi", "cerium-compat-abi", "bool", "false",
           "Emit Cerium's uint32_t** pointer-table kernel ABI instead of contiguous bare-ptr ABI">,
    Option<"emitPtxCacheHints", "emit-ptx-cache-hints", "bool", "false",
           "Emit llvm.inline_asm PTX cache-streaming load/store hints matching Cerium fhe_mem.cuh">,
    Option<"behzBConv", "behz-bconv", "bool", "true",
           "Use BEHZ pre-scaling in BConv kernels to bound CRT overflow">,
    Option<"asyncStream", "async-stream", "bool", "true",
           "Thread a single !gpu.async.token loaded from @__cerium_active_stream through all gpu.launch_func ops">,
  ];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::DLTIDialect",
    "mlir::func::FuncDialect",
    "mlir::gpu::GPUDialect",
    "mlir::LLVM::LLVMDialect",
    "mlir::memref::MemRefDialect",
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
  ];
}

#endif  // LIB_DIALECT_CERIUMGPU_CONVERSIONS_CERIUMGPUTOGPU_PASSES_TD_
