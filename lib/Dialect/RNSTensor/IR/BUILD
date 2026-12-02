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
        "RNSTensorAttributes.cpp",
        "RNSTensorDialect.cpp",
        "RNSTensorOps.cpp",
    ],
    hdrs = [
        "RNSTensorAttributes.h",
        "RNSTensorDialect.h",
        "RNSTensorOps.h",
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
        "RNSTensorAttributes.td",
        "RNSTensorDialect.td",
        "RNSTensorOps.td",
        "RNSTensorTypes.td",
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
    dialect = "RNSTensor",
    dialect_doc_name = "rns_tensor",
    kind = "dialect",
    td_file = "RNSTensorDialect.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "attributes_inc_gen",
    dialect = "RNSTensor",
    dialect_doc_name = "rns_tensor",
    kind = "attribute",
    td_file = "RNSTensorAttributes.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "ops_inc_gen",
    dialect = "RNSTensor",
    dialect_doc_name = "rns_tensor",
    kind = "op",
    td_file = "RNSTensorOps.td",
    deps = [
        ":td_files",
    ],
)
