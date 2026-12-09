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
        "CeriumGPUDialect.cpp",
    ],
    hdrs = [
        "CeriumGPUDialect.h",
    ],
    deps = [
        ":dialect_inc_gen",
        "@llvm-project//mlir:IR",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "CeriumGPUDialect.td",
    ],
    includes = ["../../../.."],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
)

add_heir_dialect_library(
    name = "dialect_inc_gen",
    dialect = "CeriumGPU",
    dialect_doc_name = "cerium_gpu",
    kind = "dialect",
    td_file = "CeriumGPUDialect.td",
    deps = [
        ":td_files",
    ],
)
