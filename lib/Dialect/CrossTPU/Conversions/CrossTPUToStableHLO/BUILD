load("@heir//lib/Transforms:transforms.bzl", "add_heir_transforms")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "CrossTPUToStableHLO",
    srcs = ["CrossTPUToStableHLO.cpp"],
    hdrs = ["CrossTPUToStableHLO.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CrossTPU/IR:Dialect",
        "@heir//lib/Dialect/CrossTPU/Utils/CrossLib:FiniteField",
        "@heir//lib/Utils",
        "@heir//lib/Utils:ConversionUtils",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
        "@stablehlo//:stablehlo_ops",
    ],
)

add_heir_transforms(
    header_filename = "CrossTPUToStableHLO.h.inc",
    pass_name = "CrossTPUToStableHLO",
    td_file = "CrossTPUToStableHLO.td",
)

cc_test(
    name = "CrossTPUToStableHLOTest",
    srcs = ["CrossTPUToStableHLOTest.cpp"],
    deps = [
        ":CrossTPUToStableHLO",
        "@googletest//:gtest_main",
        "@heir//lib/Dialect/CKKS/IR:Dialect",
        "@heir//lib/Dialect/CrossTPU/IR:Dialect",
        "@heir//lib/Dialect/LWE/Conversions/LWEToCrossTPU",
        "@heir//lib/Dialect/LWE/IR:Dialect",
        "@heir//lib/Dialect/ModArith/IR:Dialect",
        "@heir//lib/Dialect/Polynomial/IR:Dialect",
        "@heir//lib/Dialect/RNS/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@stablehlo//:reference_api",
        "@stablehlo//:reference_configuration",
        "@stablehlo//:stablehlo_ops",
    ],
)
