load("@heir//lib/Dialect:dialect.bzl", "add_heir_dialect_library")
load("@llvm-project//mlir:tblgen.bzl", "td_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "Dialect",
    srcs = [
        "CrossTPUAttributes.cpp",
        "CrossTPUDialect.cpp",
        "CrossTPUOps.cpp",
    ],
    hdrs = [
        "CrossTPUAttributes.h",
        "CrossTPUDialect.h",
        "CrossTPUOps.h",
    ],
    deps = [
        ":attributes_inc_gen",
        ":dialect_inc_gen",
        ":ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "CrossTPUAttributes.td",
        "CrossTPUDialect.td",
        "CrossTPUOps.td",
        "CrossTPUTypes.td",
    ],
    includes = ["../../../.."],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

add_heir_dialect_library(
    name = "dialect_inc_gen",
    dialect = "CrossTPU",
    dialect_doc_name = "cross_tpu",
    kind = "dialect",
    td_file = "CrossTPUDialect.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "attributes_inc_gen",
    dialect = "CrossTPU",
    dialect_doc_name = "cross_tpu",
    kind = "attribute",
    td_file = "CrossTPUAttributes.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "ops_inc_gen",
    dialect = "CrossTPU",
    dialect_doc_name = "cross_tpu",
    kind = "op",
    td_file = "CrossTPUOps.td",
    deps = [
        ":td_files",
    ],
)
