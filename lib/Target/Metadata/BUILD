# Metadata Emitter

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "MetadataEmitter",
    srcs = ["MetadataEmitter.cpp"],
    hdrs = ["MetadataEmitter.h"],
    deps = [
        ":metadata_emitter",
        "@heir//lib/Dialect:ModuleAttributes",
        "@heir//lib/Dialect/Secret/IR:SecretAttributes",
        "@heir//lib/Dialect/Secret/IR:SecretPatterns",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TranslateLib",
    ],
)

# Metadata Emitter

cc_library(
    name = "metadata_emitter",
    hdrs = ["MetadataEmitter.h"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)
