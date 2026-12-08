#include "gtest/gtest.h"  // from @googletest
#include "lib/Utils/Bufferization/DpsBufferizableOpInterfaceImpl.h"
#include "lib/Utils/Bufferization/DpsOpUtils.h"
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/Bufferization.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectRegistry.h"    // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"        // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"          // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"   // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"              // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"         // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Parser/Parser.h"          // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/include/mlir/Support/TypeID.h"         // from @llvm-project

namespace mlir {
namespace heir {
namespace {

// Test DPS op inheriting all conservative DpsBufferizationOpInterface defaults:
// readsDpsInit() == true, isElementwiseInPlace() == false,
// shouldReconcileBufferLayouts() == false.
struct DefaultDpsOp
    : public Op<DefaultDpsOp, OpTrait::VariadicOperands,
                OpTrait::VariadicResults, OpTrait::ZeroRegions,
                OpTrait::ZeroSuccessors, DestinationStyleOpInterface::Trait,
                DpsBufferizationOpInterface::Trait,
                MemoryEffectOpInterface::Trait> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DefaultDpsOp)
  static StringRef getOperationName() { return "test_dps.default"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
  MutableOperandRange getDpsInitsMutable() {
    return MutableOperandRange(getOperation(),
                               getOperation()->getNumOperands() - 1, 1);
  }
  void getEffects(
      SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
          effects) {
    getDpsMemoryEffects(*this, effects);
  }
};

// Test DPS op overriding all three DpsBufferizationOpInterface methods and
// carrying a single region.
struct RegionReconcileDpsOp
    : public Op<RegionReconcileDpsOp, OpTrait::VariadicOperands,
                OpTrait::VariadicResults, OpTrait::OneRegion,
                OpTrait::ZeroSuccessors, DestinationStyleOpInterface::Trait,
                DpsBufferizationOpInterface::Trait,
                MemoryEffectOpInterface::Trait> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegionReconcileDpsOp)
  static StringRef getOperationName() { return "test_dps.region_reconcile"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
  MutableOperandRange getDpsInitsMutable() {
    return MutableOperandRange(getOperation(),
                               getOperation()->getNumOperands() - 1, 1);
  }
  static constexpr bool readsDpsInit() { return false; }
  static constexpr bool isElementwiseInPlace() { return true; }
  static constexpr bool shouldReconcileBufferLayouts() { return true; }
  void getEffects(
      SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
          effects) {
    getDpsMemoryEffects(*this, effects);
  }
};

struct BodyOp : public Op<BodyOp, OpTrait::ZeroOperands, OpTrait::ZeroResults,
                          OpTrait::ZeroRegions, OpTrait::ZeroSuccessors> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BodyOp)
  static StringRef getOperationName() { return "test_dps.body"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

struct YieldOp : public Op<YieldOp, OpTrait::ZeroOperands, OpTrait::ZeroResults,
                           OpTrait::ZeroRegions, OpTrait::ZeroSuccessors,
                           OpTrait::IsTerminator> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(YieldOp)
  static StringRef getOperationName() { return "test_dps.yield"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

struct TestDpsDialect : public Dialect {
  explicit TestDpsDialect(MLIRContext* ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<TestDpsDialect>()) {
    addOperations<DefaultDpsOp, RegionReconcileDpsOp, BodyOp, YieldOp>();
  }
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestDpsDialect)
  static StringRef getDialectNamespace() { return "test_dps"; }
};

void registerTestBufferizationDialects(DialectRegistry& registry) {
  registry.insert<TestDpsDialect, bufferization::BufferizationDialect,
                  func::FuncDialect, memref::MemRefDialect,
                  tensor::TensorDialect>();
  bufferization::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
  registry.addExtension(+[](MLIRContext* ctx, TestDpsDialect*) {
    attachAllDefaultDpsBufferizableOpModels<DefaultDpsOp, RegionReconcileDpsOp,
                                            BodyOp, YieldOp>(ctx);
  });
}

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
  auto unrankedTensorTy = UnrankedTensorType::get(builder.getI32Type());
  auto memrefTy = MemRefType::get({2, 8}, builder.getI32Type());
  auto unrankedMemRefTy =
      UnrankedMemRefType::get(builder.getI32Type(), /*memorySpace=*/0);
  auto scalarTy = builder.getI32Type();

  Block block;
  Value t0 = block.addArgument(tensorTy, builder.getUnknownLoc());
  Value t1 = block.addArgument(tensorTy, builder.getUnknownLoc());
  Value ut0 = block.addArgument(unrankedTensorTy, builder.getUnknownLoc());
  Value m0 = block.addArgument(memrefTy, builder.getUnknownLoc());
  Value m1 = block.addArgument(memrefTy, builder.getUnknownLoc());
  Value um0 = block.addArgument(unrankedMemRefTy, builder.getUnknownLoc());
  Value s0 = block.addArgument(scalarTy, builder.getUnknownLoc());
  builder.setInsertionPointToStart(&block);

  EXPECT_TRUE(succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, t1}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, ut0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, m1}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, um0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, s0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {ut0, s0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, s0}))));
  EXPECT_TRUE(
      succeeded(verifyNoMixedTensorMemRef(createDummyOp(builder, {um0, s0}))));

  // Suppress diagnostic stderr output while verifying the failure paths.
  ScopedDiagnosticHandler handler(&context,
                                  [](Diagnostic&) { return success(); });
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, m0}))));
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {m0, s0, t0}))));
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {ut0, m0}))));
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {t0, um0}))));
  EXPECT_TRUE(
      failed(verifyNoMixedTensorMemRef(createDummyOp(builder, {ut0, um0}))));
}

TEST(DpsOpUtilsTest, DpsBufferizationOpInterfaceDefaultsAndMemoryEffects) {
  DialectRegistry registry;
  registerTestBufferizationDialects(registry);
  MLIRContext ctx(registry);

  const char* ir = R"MLIR(
    func.func @effects(
        %t_in: tensor<4xi32>, %t_out: tensor<4xi32>,
        %m_in: memref<4xi32>, %m_out: memref<4xi32>,
        %um_in: memref<*xi32>, %um_out: memref<*xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
      %r0 = "test_dps.default"(%t_in, %t_out) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
      "test_dps.default"(%m_in, %m_out) : (memref<4xi32>, memref<4xi32>) -> ()
      "test_dps.default"(%um_in, %um_out) : (memref<*xi32>, memref<*xi32>) -> ()
      %r1 = "test_dps.region_reconcile"(%t_in, %t_out) ({
        "test_dps.yield"() : () -> ()
      }) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
      "test_dps.region_reconcile"(%m_in, %m_out) ({
        "test_dps.yield"() : () -> ()
      }) : (memref<4xi32>, memref<4xi32>) -> ()
      return %r0, %r1 : tensor<4xi32>, tensor<4xi32>
    }
  )MLIR";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &ctx);
  ASSERT_TRUE(module);

  SmallVector<DefaultDpsOp> defaultOps;
  SmallVector<RegionReconcileDpsOp> reconcileOps;
  module->walk([&](DefaultDpsOp op) { defaultOps.push_back(op); });
  module->walk([&](RegionReconcileDpsOp op) { reconcileOps.push_back(op); });
  ASSERT_EQ(defaultOps.size(), 3u);
  ASSERT_EQ(reconcileOps.size(), 2u);

  // Conservative defaults on DefaultDpsOp.
  auto defaultIface =
      cast<DpsBufferizationOpInterface>(defaultOps[0].getOperation());
  EXPECT_TRUE(defaultIface.readsDpsInit());
  EXPECT_FALSE(defaultIface.isElementwiseInPlace());
  EXPECT_FALSE(defaultIface.shouldReconcileBufferLayouts());

  // Overrides on RegionReconcileDpsOp.
  auto reconcileIface =
      cast<DpsBufferizationOpInterface>(reconcileOps[0].getOperation());
  EXPECT_FALSE(reconcileIface.readsDpsInit());
  EXPECT_TRUE(reconcileIface.isElementwiseInPlace());
  EXPECT_TRUE(reconcileIface.shouldReconcileBufferLayouts());

  // Tensor form carries no memory effects.
  SmallVector<MemoryEffects::EffectInstance> effects;
  cast<MemoryEffectOpInterface>(defaultOps[0].getOperation())
      .getEffects(effects);
  EXPECT_TRUE(effects.empty());
  cast<MemoryEffectOpInterface>(reconcileOps[0].getOperation())
      .getEffects(effects);
  EXPECT_TRUE(effects.empty());

  // Ranked memref form with readsDpsInit == true: input Read, init Read+Write.
  effects.clear();
  cast<MemoryEffectOpInterface>(defaultOps[1].getOperation())
      .getEffects(effects);
  ASSERT_EQ(effects.size(), 3u);
  EXPECT_TRUE(isa<MemoryEffects::Read>(effects[0].getEffect()));
  EXPECT_EQ(effects[0].getEffectValue<OpOperand*>()->getOperandNumber(), 0u);
  EXPECT_TRUE(isa<MemoryEffects::Read>(effects[1].getEffect()));
  EXPECT_EQ(effects[1].getEffectValue<OpOperand*>()->getOperandNumber(), 1u);
  EXPECT_TRUE(isa<MemoryEffects::Write>(effects[2].getEffect()));
  EXPECT_EQ(effects[2].getEffectValue<OpOperand*>()->getOperandNumber(), 1u);

  // Unranked memref form also produces Read / Read+Write effects.
  effects.clear();
  cast<MemoryEffectOpInterface>(defaultOps[2].getOperation())
      .getEffects(effects);
  ASSERT_EQ(effects.size(), 3u);
  EXPECT_TRUE(isa<MemoryEffects::Read>(effects[0].getEffect()));
  EXPECT_TRUE(isa<MemoryEffects::Read>(effects[1].getEffect()));
  EXPECT_TRUE(isa<MemoryEffects::Write>(effects[2].getEffect()));

  // Memref form with readsDpsInit == false: input Read, init Write only.
  effects.clear();
  cast<MemoryEffectOpInterface>(reconcileOps[1].getOperation())
      .getEffects(effects);
  ASSERT_EQ(effects.size(), 2u);
  EXPECT_TRUE(isa<MemoryEffects::Read>(effects[0].getEffect()));
  EXPECT_EQ(effects[0].getEffectValue<OpOperand*>()->getOperandNumber(), 0u);
  EXPECT_TRUE(isa<MemoryEffects::Write>(effects[1].getEffect()));
  EXPECT_EQ(effects[1].getEffectValue<OpOperand*>()->getOperandNumber(), 1u);
}

TEST(DpsOpUtilsTest, BufferizeDefaultIsOutOfPlace) {
  DialectRegistry registry;
  registerTestBufferizationDialects(registry);
  MLIRContext ctx(registry);

  // Passing the same tensor as both input and init on an op with conservative
  // default `isElementwiseInPlace() == false` must copy the destination so
  // input and init do not alias.
  const char* ir = R"MLIR(
    func.func @out_of_place(%buf: memref<4xi32>) -> memref<4xi32> {
      %t = bufferization.to_tensor %buf restrict writable : memref<4xi32> to tensor<4xi32>
      %res = "test_dps.default"(%t, %t) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
      %out = bufferization.to_buffer %res : tensor<4xi32> to memref<4xi32>
      return %out : memref<4xi32>
    }
  )MLIR";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &ctx);
  ASSERT_TRUE(module);

  bufferization::OneShotBufferizationOptions options;
  bufferization::BufferizationState state;
  ASSERT_TRUE(succeeded(
      bufferization::runOneShotBufferize(module.get(), options, state)));

  DefaultDpsOp bufferizedOp;
  int copyCount = 0;
  module->walk([&](Operation* op) {
    if (auto dps = dyn_cast<DefaultDpsOp>(op)) bufferizedOp = dps;
    if (isa<memref::CopyOp>(op)) ++copyCount;
  });
  ASSERT_TRUE(bufferizedOp);
  EXPECT_EQ(bufferizedOp->getNumResults(), 0u);
  EXPECT_GE(copyCount, 1);
  EXPECT_NE(bufferizedOp->getOperand(0), bufferizedOp->getOperand(1));
}

TEST(DpsOpUtilsTest, BufferizeMultiTypeLayoutReconciliationAndRegions) {
  DialectRegistry registry;
  registerTestBufferizationDialects(registry);
  MLIRContext ctx(registry);

  // Two distinct pre-bufferization TensorTypes (`tensor<4xi32>` and
  // `tensor<2x8xf32>`), each with an identity-layout buffer and a strided
  // buffer, plus a discardable attribute and a nested region.
  const char* ir = R"MLIR(
    func.func @reconcile(
        %a_id_buf: memref<4xi32>,
        %a_strided_buf: memref<4xi32, strided<[2], offset: ?>>,
        %b_id_buf: memref<2x8xf32>,
        %b_strided_buf: memref<2x8xf32, strided<[16, 1], offset: ?>>,
        %out_buf: memref<4xi32>) -> memref<4xi32> {
      %a_id = bufferization.to_tensor %a_id_buf restrict : memref<4xi32> to tensor<4xi32>
      %a_st = bufferization.to_tensor %a_strided_buf restrict : memref<4xi32, strided<[2], offset: ?>> to tensor<4xi32>
      %b_id = bufferization.to_tensor %b_id_buf restrict : memref<2x8xf32> to tensor<2x8xf32>
      %b_st = bufferization.to_tensor %b_strided_buf restrict : memref<2x8xf32, strided<[16, 1], offset: ?>> to tensor<2x8xf32>
      %out_t = bufferization.to_tensor %out_buf restrict writable : memref<4xi32> to tensor<4xi32>
      %res = "test_dps.region_reconcile"(%a_id, %a_st, %b_id, %b_st, %out_t) ({
        "test_dps.body"() : () -> ()
        "test_dps.yield"() : () -> ()
      }) {custom_tag = 42 : i64}
          : (tensor<4xi32>, tensor<4xi32>, tensor<2x8xf32>, tensor<2x8xf32>, tensor<4xi32>) -> tensor<4xi32>
      %res_buf = bufferization.to_buffer %res : tensor<4xi32> to memref<4xi32>
      return %res_buf : memref<4xi32>
    }
  )MLIR";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &ctx);
  ASSERT_TRUE(module);

  bufferization::OneShotBufferizationOptions options;
  bufferization::BufferizationState state;
  ASSERT_TRUE(succeeded(
      bufferization::runOneShotBufferize(module.get(), options, state)));

  RegionReconcileDpsOp bufferizedOp;
  func::ReturnOp returnOp;
  int copyCount = 0;
  module->walk([&](Operation* op) {
    if (auto dps = dyn_cast<RegionReconcileDpsOp>(op)) bufferizedOp = dps;
    if (auto ret = dyn_cast<func::ReturnOp>(op)) returnOp = ret;
    if (isa<memref::CopyOp>(op)) ++copyCount;
  });
  ASSERT_TRUE(bufferizedOp);
  ASSERT_TRUE(returnOp);
  EXPECT_EQ(bufferizedOp->getNumResults(), 0u);
  EXPECT_EQ(copyCount, 0);

  // Each same-TensorType group was reconciled to its own fully-dynamic layout.
  Type aGroupTy = bufferizedOp->getOperand(0).getType();
  Type bGroupTy = bufferizedOp->getOperand(2).getType();
  EXPECT_EQ(aGroupTy, bufferizedOp->getOperand(1).getType());
  EXPECT_EQ(aGroupTy, bufferizedOp->getOperand(4).getType());
  EXPECT_EQ(bGroupTy, bufferizedOp->getOperand(3).getType());
  EXPECT_NE(aGroupTy, bGroupTy);
  EXPECT_FALSE(cast<MemRefType>(aGroupTy).getLayout().isIdentity());
  EXPECT_FALSE(cast<MemRefType>(bGroupTy).getLayout().isIdentity());

  // Returned buffer retains the original uncast identity memref type.
  EXPECT_TRUE(cast<MemRefType>(returnOp.getOperand(0).getType())
                  .getLayout()
                  .isIdentity());

  // Discardable attribute and region contents are preserved.
  auto tagAttr = bufferizedOp->getAttrOfType<IntegerAttr>("custom_tag");
  ASSERT_TRUE(tagAttr);
  EXPECT_EQ(tagAttr.getInt(), 42);

  ASSERT_EQ(bufferizedOp->getNumRegions(), 1u);
  ASSERT_FALSE(bufferizedOp->getRegion(0).empty());
  Block& bodyBlock = bufferizedOp->getRegion(0).front();
  SmallVector<StringRef> innerOpNames;
  for (Operation& inner : bodyBlock) {
    innerOpNames.push_back(inner.getName().getStringRef());
  }
  ASSERT_EQ(innerOpNames.size(), 2u);
  EXPECT_EQ(innerOpNames[0], "test_dps.body");
  EXPECT_EQ(innerOpNames[1], "test_dps.yield");
}

TEST(DpsOpUtilsTest, BufferizeElementwiseInPlaceAliasesWithoutCopy) {
  DialectRegistry registry;
  registerTestBufferizationDialects(registry);
  MLIRContext ctx(registry);

  const char* ir = R"MLIR(
    func.func @in_place(%buf: memref<4xi32>) -> memref<4xi32> {
      %t = bufferization.to_tensor %buf restrict writable : memref<4xi32> to tensor<4xi32>
      %res = "test_dps.region_reconcile"(%t, %t) ({
        "test_dps.yield"() : () -> ()
      }) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
      %out = bufferization.to_buffer %res : tensor<4xi32> to memref<4xi32>
      return %out : memref<4xi32>
    }
  )MLIR";

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &ctx);
  ASSERT_TRUE(module);

  bufferization::OneShotBufferizationOptions options;
  bufferization::BufferizationState state;
  ASSERT_TRUE(succeeded(
      bufferization::runOneShotBufferize(module.get(), options, state)));

  RegionReconcileDpsOp bufferizedOp;
  int copyCount = 0;
  module->walk([&](Operation* op) {
    if (auto dps = dyn_cast<RegionReconcileDpsOp>(op)) bufferizedOp = dps;
    if (isa<memref::CopyOp>(op)) ++copyCount;
  });
  ASSERT_TRUE(bufferizedOp);
  EXPECT_EQ(copyCount, 0);
  EXPECT_EQ(bufferizedOp->getOperand(0), bufferizedOp->getOperand(1));
}

}  // namespace
}  // namespace heir
}  // namespace mlir
