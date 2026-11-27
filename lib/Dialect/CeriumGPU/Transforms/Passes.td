#ifndef LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def ExpandModSwitch : Pass<"cerium-gpu-expand-modswitch"> {
  let summary = "Expand `cerium_gpu.rescale` into `extract_slice` + `intt` + `sud`.";
  let description = [{
    Expands tensor-mode `cerium_gpu.rescale` macro ops (`L -> L - 1` limbs)
    into explicit Cerium modulus-switching primitives:
      1. `tensor.extract_slice` of trailing limb `L - 1` (`1 x N`)
      2. `cerium_gpu.intt` (`limb_indices = [L - 1]`)
      3. `tensor.extract_slice` of base limbs `0 .. L - 2` (`(L - 1) x N`)
      4. `cerium_gpu.sud` (`dropped_limb_index = L - 1`, `limb_indices = [0 .. L - 2]`)
  }];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ExpandKeySwitch : Pass<"cerium-gpu-expand-keyswitch"> {
  let summary = "Expand `cerium_gpu.relinearize` and `cerium_gpu.keyswitch` into ModUp + EVK + ModDown ops.";
  let description = [{
    Expands tensor-mode `cerium_gpu.relinearize` and `cerium_gpu.keyswitch`
    macro ops into explicit Cerium hybrid key-switching primitives (`intt`,
    `bconv`, `ntt`, `evk_mul`, `evk_mad`, `sud`, `add`, and optional `rescale`).
  }];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ExpandBootstrap : Pass<"cerium-gpu-expand-bootstrap"> {
  let summary = "Expand `cerium_gpu.bootstrap`, `bsgs_mul_acc`, and `hoisted_rotate` macro ops.";
  let description = [{
    Expands tensor-mode `cerium_gpu.bootstrap` (for `cerium_32k_33levels` into
    `to_ephemeral`, `bootstrap_mod_raise`, CoeffsToSlots BSGS, EvalMod
    Paterson-Stockmeyer Chebyshev + double-angle, and SlotsToCoeffs BSGS),
    `cerium_gpu.bsgs_mul_acc`, and `cerium_gpu.hoisted_rotate` into CeriumGPU
    keyswitch, modswitch, and elementwise primitives.
  }];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def HorizontalFuse : Pass<"cerium-gpu-horizontal-fuse"> {
  let summary = "Batch independent sibling CeriumGPU ops into multi-output fused kernels.";
  let description = [{
    Horizontally batches independent sibling elementwise ops (including
    `cerium_gpu.rotate_limbs` and `cerium_gpu.fused_kernel`) within each block
    that share compatible opcode, `limb_indices`, partition attributes, and
    output shape, up to `block-size` (default 1024, matching Cerium's
    `BLOCK_SIZE`).
  }];
  let options = [
    Option<"blockSize", "block-size", "unsigned", /*default=*/"1024",
           "Maximum number of operations in a horizontal fusion window">,
    Option<"maxInstructions", "max-instructions", "unsigned", /*default=*/"1000",
           "Maximum weighted scalar cost per fused_kernel">,
    Option<"maxLiveValues", "max-live-values", "unsigned", /*default=*/"40",
           "Maximum peak live 32-bit values inside a fused_kernel body">,
    Option<"maxOperands", "max-operands", "unsigned", /*default=*/"32",
           "Maximum unique inputs plus outputs for a single fused_kernel">,
    Option<"maxBatchOps", "max-batch-ops", "unsigned", /*default=*/"32",
           "Maximum number of operations combined into a single gridDim.y batched launch">,
    Option<"maxLiveBytes", "max-live-bytes", "uint64_t", /*default=*/"536870912",
           "Maximum horizontal working-set live tensor bytes (512 MB default)">,
    Option<"crossBlock", "cross-block", "bool", /*default=*/"true",
           "Enable cross-block gridDim.y batching of barrier ops and identical-body fused kernels">,
  ];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
  ];
}

def VerticalFuse : Pass<"cerium-gpu-vertical-fuse"> {
  let summary = "Merge producer-consumer CeriumGPU elementwise DAGs and tail ROT_WRITE.";
  let description = [{
    Vertically merges producer-consumer DAGs of fusible elementwise CeriumGPU
    ops with matching `limb_indices` and partition attributes into
    `cerium_gpu.fused_kernel` regions (up to `max-instructions`, default 1000).
    Also fuses trailing `cerium_gpu.rotate_limbs` (`ROT_WRITE`) onto outputs of
    a `fused_kernel` and stops further consumer fusion past rotated outputs.
  }];
  let options = [
    Option<"maxInstructions", "max-instructions", "unsigned", /*default=*/"1000",
           "Maximum weighted scalar cost per fused_kernel">,
    Option<"maxLiveValues", "max-live-values", "unsigned", /*default=*/"40",
           "Maximum peak live 32-bit values inside a fused_kernel body">,
    Option<"maxOperands", "max-operands", "unsigned", /*default=*/"32",
           "Maximum unique inputs plus outputs for a single fused_kernel">,
  ];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
  ];
}

def LazyBarrett : Pass<"cerium-gpu-lazy-barrett"> {
  let summary = "Defer Barrett reductions inside fused_kernel using 64-bit mod q^2 arithmetic.";
  let description = [{
    Runs a forward value-range lattice `{R32: [0, q), R64: [0, q^2)}` inside
    every `cerium_gpu.fused_kernel` region, eliminating redundant
    `cerium_gpu.barrett_reduce` ops between `mul_lazy`/`mad_lazy` and
    downstream `add_mod`/`sub_mod`/`neg_mod` by promoting them to 64-bit
    `add_lazy`/`sub_lazy`/`neg_lazy` (mod q^2), and inserting `barrett_reduce`
    strictly before `mul_lazy`/`mad_lazy` inputs or `cerium_gpu.yield`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
  ];
}

def FuseHighLevel : Pass<"cerium-gpu-fuse-high-level"> {
  let summary = "Fuse high-level CeriumGPU rotations and relinearize+rescale sequences.";
  let description = [{
    Performs high-level FHE fusion on tensor-semantic `cerium_gpu` ops before
    keyswitch/bootstrap expansion:
      1. Hoisted multi-rotation fusion (`HoistInpBroadcast`): merges `>= 2`
         `cerium_gpu.rotate` ops in the same block segment sharing the same
         input ciphertext `(c0, c1)` into a single `cerium_gpu.hoisted_rotate`,
         sharing the expensive `intt` + digit `bconv` + `ntt` input broadcast.
      2. `relinearize` + `rescale`/`double_rescale` fusion: absorbs matching
         single-use `cerium_gpu.rescale` or `cerium_gpu.double_rescale` ops on
         both outputs of `cerium_gpu.relinearize` into `rescale_levels`.
  }];
  let dependentDialects = [
    "mlir::heir::cerium_gpu::CeriumGPUDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def WorkspaceArena : Pass<"cerium-gpu-workspace-arena", "mlir::ModuleOp"> {
  let summary = "Plan cross-function GPU workspace arenas using StaticMemoryPlannerAnalysis(arenaMode=\"arg\").";
  let description = [{
    Traverses the module's `func.call` call graph bottom-up (rejecting cycles),
    runs MLIR's `StaticMemoryPlannerAnalysis(algorithm=best-fit, arena-mode=arg)`
    on each function to pack local scratchpad buffers, computes stack-frame
    offsets above caller-live buffers across every `func.call`, threads
    `%arena : memref<S_total x i8>` as argument 0, and emits
    `@__cerium_workspace_bytes_<fn>() -> i64` query functions for public entry
    points with non-zero workspace requirements.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::memref::MemRefDialect",
  ];
}

#endif  // LIB_DIALECT_CERIUMGPU_TRANSFORMS_PASSES_TD_
