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
        "CeriumGPUAttributes.cpp",
        "CeriumGPUDialect.cpp",
    ],
    hdrs = [
        "CeriumGPUAttributes.h",
        "CeriumGPUDialect.h",
        "CeriumGPUEnums.h",
    ],
    deps = [
        ":attributes_inc_gen",
        ":dialect_inc_gen",
        ":enums_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "CeriumGPUAttributes.td",
        "CeriumGPUDialect.td",
        "CeriumGPUEnums.td",
    ],
    includes = ["../../../.."],
    deps = [
        "@heir//lib/Dialect:common_constraints_td_files",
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

add_heir_dialect_library(
    name = "enums_inc_gen",
    dialect = "CeriumGPU",
    dialect_doc_name = "cerium_gpu",
    kind = "enum",
    td_file = "CeriumGPUEnums.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "attributes_inc_gen",
    dialect = "CeriumGPU",
    dialect_doc_name = "cerium_gpu",
    kind = "attribute",
    td_file = "CeriumGPUAttributes.td",
    deps = [
        ":td_files",
    ],
)
