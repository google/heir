load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "BufferizableOpInterfaceImpl",
    srcs = ["BufferizableOpInterfaceImpl.cpp"],
    hdrs = ["BufferizableOpInterfaceImpl.h"],
    deps = [
        "@heir//lib/Dialect/CheddarGPU/IR:Dialect",
        "@heir//lib/Dialect/CheddarGPU/IR:ops_inc_gen",
        "@heir//lib/Utils/Bufferization:DpsBufferizableOpInterfaceImpl",
        "@llvm-project//mlir:IR",
    ],
)
