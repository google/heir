#include "gtest/gtest.h"  // from @googletest
#include "lib/Utils/Bufferization/DpsOpUtils.h"
#include "mlir/include/mlir/IR/Block.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"         // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"           // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace {

Operation* createDummyOp(OpBuilder& builder, ValueRange operands) {
  OperationState state(builder.getUnknownLoc(), "test.dummy");
  state.addOperands(operands);
  return builder.create(state);
}

TEST(DpsOpUtilsTest, VerifyNoMixedTensorMemRef) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  OpBuilder builder(&context);

  auto tensorTy = RankedTensorType::get({2, 8}, builder.getI32Type());
  auto memrefTy = MemRefType::get({2, 8}, builder.getI32Type());
  auto scalarTy = builder.getI32Type();

  Block block;
  Value t0 = block.addArgument(tensorTy, builder.getUnknownLoc());
  Value t1 = block.addArgument(tensorTy, builder.getUnknownLoc());
  Value m0 = block.addArgument(memrefTy, builder.getUnknownLoc());
  Value m1 = block.addArgument(memrefTy, builder.getUnknownLoc());
  Value s0 = block.addArgument(scalarTy, builder.getUnknownLoc());
  builder.setInsertionPointToStart(&block);

  EXPECT_TRUE(succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, t1}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, m1}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, s0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, s0}))));

  // Suppress diagnostic stderr output while verifying the failure path.
  ScopedDiagnosticHandler handler(&context,
                                  [](Diagnostic&) { return success(); });
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, m0}))));
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, s0, t0}))));
}

}  // namespace
}  // namespace heir
}  // namespace mlir
