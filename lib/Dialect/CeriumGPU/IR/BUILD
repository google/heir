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
        "CeriumGPUOps.cpp",
        "CeriumGPUTraits.cpp",
    ],
    hdrs = [
        "CeriumGPUAttributes.h",
        "CeriumGPUDialect.h",
        "CeriumGPUOps.h",
        "CeriumGPUTraits.h",
    ],
    deps = [
        ":attributes_inc_gen",
        ":dialect_inc_gen",
        ":ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "CeriumGPUAttributes.td",
        "CeriumGPUConstraints.td",
        "CeriumGPUDialect.td",
        "CeriumGPUOps.td",
    ],
    includes = ["../../../.."],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:DestinationStyleOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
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
    name = "attributes_inc_gen",
    dialect = "CeriumGPU",
    dialect_doc_name = "cerium_gpu",
    kind = "attribute",
    td_file = "CeriumGPUAttributes.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "ops_inc_gen",
    dialect = "CeriumGPU",
    dialect_doc_name = "cerium_gpu",
    kind = "op",
    td_file = "CeriumGPUOps.td",
    deps = [
        ":td_files",
    ],
)
