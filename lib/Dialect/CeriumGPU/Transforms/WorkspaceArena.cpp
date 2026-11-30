#include "lib/Dialect/CeriumGPU/Transforms/WorkspaceArena.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>

#include "llvm/include/llvm/ADT/APInt.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"         // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"                // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"               // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                   // from @llvm-project
#include "mlir/include/mlir/Interfaces/CastInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/ViewLikeInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"      // from @llvm-project

namespace mlir::heir::cerium_gpu {

#define GEN_PASS_DEF_WORKSPACEARENA
#include "lib/Dialect/CeriumGPU/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kWorkspaceAlignmentBytes = 256;
constexpr StringLiteral kWorkspaceBytesAttr = "cerium_gpu.workspace_bytes";
constexpr StringLiteral kWorkspaceQueryPrefix = "__cerium_workspace_bytes_";

struct ArenaViewInfo {
  memref::ViewOp view;
  int64_t endByte;
};

struct CallFramePlan {
  func::CallOp call;
  int64_t frameOffset;
  int64_t calleeBytes;
};

bool isViewLiveAcrossCall(memref::ViewOp view, func::CallOp call,
                          Block* entryBlock,
                          const BufferViewFlowAnalysis& flow) {
  Operation* callAnchor = entryBlock->findAncestorOpInBlock(*call);
  if (!callAnchor) return true;

  bool hasUseBefore = false;
  bool hasUseAtOrAfter = false;
  for (Value alias : flow.resolve(view.getResult())) {
    for (Operation* user : alias.getUsers()) {
      if (user == call.getOperation()) return true;
      if (llvm::isa<ViewLikeOpInterface, CastOpInterface, arith::SelectOp>(
              user)) {
        continue;
      }
      Operation* userAnchor = entryBlock->findAncestorOpInBlock(*user);
      if (!userAnchor) return true;
      if (userAnchor->isBeforeInBlock(callAnchor)) {
        hasUseBefore = true;
      } else if (userAnchor == callAnchor) {
        // Conservatively treat loop/branch sibling accesses inside the same
        // enclosing control-flow op as live across the call.
        return true;
      } else {
        hasUseAtOrAfter = true;
      }
      if (hasUseBefore && hasUseAtOrAfter) return true;
    }
  }
  return false;
}

struct WorkspaceArenaPass
    : public impl::WorkspaceArenaBase<WorkspaceArenaPass> {
  using impl::WorkspaceArenaBase<WorkspaceArenaPass>::WorkspaceArenaBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext* ctx = &getContext();

    SmallVector<func::FuncOp> funcs;
    for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal() || fn.getBody().empty()) continue;
      if (fn.getName().starts_with("__cerium_")) continue;
      funcs.push_back(fn);
    }

    // Build call graph edges among defined functions in the module.
    DenseMap<Operation*, SmallVector<func::FuncOp>> calleesMap;
    for (func::FuncOp fn : funcs) {
      SmallVector<func::FuncOp>& callees = calleesMap[fn];
      DenseSet<Operation*> seen;
      fn.walk([&](func::CallOp call) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (callee && !callee.isExternal() && !callee.getBody().empty() &&
            seen.insert(callee).second) {
          callees.push_back(callee);
        }
      });
    }

    // Bottom-up topological sort with cycle detection.
    DenseMap<Operation*, int> dfsState;  // 0 = unvisited, 1 = active, 2 = done
    SmallVector<func::FuncOp> postOrder;
    std::function<LogicalResult(func::FuncOp)> visit =
        [&](func::FuncOp fn) -> LogicalResult {
      int& st = dfsState[fn];
      if (st == 2) return success();
      if (st == 1) {
        return fn.emitOpError(
            "recursive call graph is not supported by "
            "cerium-gpu-workspace-arena");
      }
      st = 1;
      for (func::FuncOp callee : calleesMap[fn]) {
        if (failed(visit(callee))) return failure();
      }
      st = 2;
      postOrder.push_back(fn);
      return success();
    };
    for (func::FuncOp fn : funcs) {
      if (failed(visit(fn))) return signalPassFailure();
    }

    DenseMap<Operation*, int64_t> workspaceBytesMap;
    Type i8Type = IntegerType::get(ctx, 8);
    auto dynArenaType = MemRefType::get({ShapedType::kDynamic}, i8Type);

    for (func::FuncOp fn : postOrder) {
      // Pre-validate entry-block allocations before
      // StaticMemoryPlannerAnalysis: reject non-default memory spaces cleanly
      // and enforce >= 16-byte alignment (stamped to 64) for GPU vector
      // loads/stores.
      for (Operation& op : fn.getBody().front()) {
        auto allocOp = llvm::dyn_cast<memref::AllocOp>(&op);
        if (!allocOp) continue;
        if (allocOp.getType().getMemorySpace() != nullptr) {
          allocOp.emitOpError(
              "non-default memory space is not supported by "
              "cerium-gpu-workspace-arena");
          return signalPassFailure();
        }
        std::optional<uint64_t> align = allocOp.getAlignment();
        if (!align || *align < 16) {
          allocOp.setAlignment(64);
        }
      }

      // Prepend a temporary dynamic-length i8 memref as arg 0 so MLIR's
      // StaticMemoryPlannerAnalysis(arenaMode="arg") can plan all local
      // scratchpad buffers directly as views into arg 0.
      if (failed(fn.insertArgument(0, dynArenaType, /*argAttrs=*/nullptr,
                                   fn.getLoc()))) {
        fn.emitOpError("failed to insert temporary workspace arena argument");
        return signalPassFailure();
      }

      OpPassManager localPm(func::FuncOp::getOperationName());
      bufferization::StaticMemoryPlannerAnalysisPassOptions plannerOpts;
      plannerOpts.algorithm = bufferization::MemoryPlannerAlgorithm::BestFit;
      plannerOpts.arenaMode = "arg";
      localPm.addPass(
          bufferization::createStaticMemoryPlannerAnalysisPass(plannerOpts));
      if (failed(runPipeline(localPm, fn))) {
        return signalPassFailure();
      }

      BlockArgument arenaArg = fn.getArgument(0);
      SmallVector<ArenaViewInfo> localViews;
      int64_t rawLocalBytes = 0;
      for (Operation* user : arenaArg.getUsers()) {
        auto viewOp = llvm::dyn_cast<memref::ViewOp>(user);
        if (!viewOp || viewOp.getSource() != arenaArg) {
          user->emitOpError("unexpected non-view use of workspace arena arg0");
          return signalPassFailure();
        }
        APInt offInt;
        if (!matchPattern(viewOp.getByteShift(), m_ConstantInt(&offInt))) {
          viewOp.emitOpError(
              "expected constant byte offset into workspace arena");
          return signalPassFailure();
        }
        int64_t off = offInt.getSExtValue();
        MemRefType resTy = viewOp.getType();
        int64_t sizeBytes =
            (resTy.getNumElements() * resTy.getElementTypeBitWidth() + 7) / 8;
        int64_t endByte = off + sizeBytes;
        rawLocalBytes = std::max(rawLocalBytes, endByte);
        localViews.push_back({viewOp, endByte});
      }

      int64_t sLocal =
          rawLocalBytes > 0
              ? llvm::alignTo(rawLocalBytes, kWorkspaceAlignmentBytes)
              : 0;

      Block* entryBlock = &fn.getBody().front();
      BufferViewFlowAnalysis viewFlow(fn);
      SmallVector<CallFramePlan> callFrames;
      int64_t maxCalleeEnd = 0;

      SmallVector<func::CallOp> calls;
      fn.walk([&](func::CallOp call) { calls.push_back(call); });
      for (func::CallOp call : calls) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee) continue;
        auto it = workspaceBytesMap.find(callee.getOperation());
        if (it == workspaceBytesMap.end() || it->second <= 0) continue;
        int64_t calleeBytes = it->second;

        int64_t liveHighWater = 0;
        for (const ArenaViewInfo& info : localViews) {
          if (isViewLiveAcrossCall(info.view, call, entryBlock, viewFlow)) {
            liveHighWater = std::max(liveHighWater, info.endByte);
          }
        }
        int64_t frameOff =
            liveHighWater > 0
                ? llvm::alignTo(liveHighWater, kWorkspaceAlignmentBytes)
                : 0;
        maxCalleeEnd = std::max(maxCalleeEnd, frameOff + calleeBytes);
        callFrames.push_back({call, frameOff, calleeBytes});
      }

      int64_t sTotal = std::max(sLocal, maxCalleeEnd);
      workspaceBytesMap[fn.getOperation()] = sTotal;

      if (sTotal == 0) {
        if (failed(fn.eraseArgument(0))) {
          fn.emitOpError("failed to erase unused workspace arena argument");
          return signalPassFailure();
        }
        continue;
      }

      auto staticArenaType = MemRefType::get({sTotal}, i8Type);
      arenaArg.setType(staticArenaType);
      SmallVector<Type> newArgTypes(fn.getFunctionType().getInputs());
      newArgTypes[0] = staticArenaType;
      fn.setFunctionType(FunctionType::get(ctx, newArgTypes,
                                           fn.getFunctionType().getResults()));

      for (CallFramePlan& plan : callFrames) {
        OpBuilder b(plan.call);
        Location loc = plan.call.getLoc();
        Value offIdx = arith::ConstantIndexOp::create(b, loc, plan.frameOffset);
        auto calleeArenaType = MemRefType::get({plan.calleeBytes}, i8Type);
        Value calleeArena = memref::ViewOp::create(
            b, loc, calleeArenaType, arenaArg, offIdx, ValueRange{});
        SmallVector<Value> newOperands;
        newOperands.reserve(plan.call.getNumOperands() + 1);
        newOperands.push_back(calleeArena);
        llvm::append_range(newOperands, plan.call.getOperands());
        plan.call->setOperands(newOperands);
      }

      OpBuilder attrBuilder(ctx);
      fn->setAttr(kWorkspaceBytesAttr, attrBuilder.getI64IntegerAttr(sTotal));

      if (fn.isPublic()) {
        std::string helperName = (kWorkspaceQueryPrefix + fn.getName()).str();
        if (!module.lookupSymbol(helperName)) {
          OpBuilder hb(ctx);
          hb.setInsertionPointAfter(fn);
          auto helperType = hb.getFunctionType({}, {hb.getI64Type()});
          auto helper =
              func::FuncOp::create(hb, fn.getLoc(), helperName, helperType);
          helper.setPublic();
          helper->setAttr("llvm.emit_c_interface", hb.getUnitAttr());
          Block* entry = helper.addEntryBlock();
          hb.setInsertionPointToStart(entry);
          Value bytesConst =
              arith::ConstantIntOp::create(hb, fn.getLoc(), sTotal, 64);
          func::ReturnOp::create(hb, fn.getLoc(), bytesConst);
        }
      }
    }
  }
};

}  // namespace

}  // namespace mlir::heir::cerium_gpu
