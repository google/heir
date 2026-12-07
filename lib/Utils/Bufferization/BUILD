# Shared dual tensor/memref DPS and bufferization utilities

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "DpsOpUtils",
    srcs = ["DpsOpUtils.cpp"],
    hdrs = ["DpsOpUtils.h"],
    deps = [
        ":dps_op_interfaces_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "DpsOpUtilsTest",
    srcs = ["DpsOpUtilsTest.cpp"],
    deps = [
        ":DpsBufferizableOpInterfaceImpl",
        ":DpsOpUtils",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BufferizationDialect",
        "@llvm-project//mlir:BufferizationInterfaces",
        "@llvm-project//mlir:BufferizationTransforms",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TensorTransforms",
    ],
)

cc_library(
    name = "DpsBufferizableOpInterfaceImpl",
    srcs = ["DpsBufferizableOpInterfaceImpl.cpp"],
    hdrs = ["DpsBufferizableOpInterfaceImpl.h"],
    deps = [
        ":DpsOpUtils",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BufferizationDialect",
        "@llvm-project//mlir:BufferizationInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "dps_op_utils_td_files",
    srcs = ["DpsOpUtils.td"],
    # include from the heir-root to enable fully-qualified include-paths
    includes = ["../../.."],
    deps = [
        "@llvm-project//mlir:DestinationStyleOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "dps_op_interfaces_inc_gen",
    tbl_outs = {
        "DpsOpInterfaces.h.inc": ["-gen-op-interface-decls"],
        "DpsOpInterfaces.cpp.inc": ["-gen-op-interface-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "DpsOpUtils.td",
    deps = [
        ":dps_op_utils_td_files",
    ],
)
