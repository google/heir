load("@heir//lib/Transforms:transforms.bzl", "add_heir_transforms")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "CeriumGPUToGPU",
    srcs = [
        "AutomorphismKernels.cpp",
        "BConvKernels.cpp",
        "CeriumGPUToGPU.cpp",
        "KernelBuilders.cpp",
        "NTTKernels.cpp",
        "RsvModKernels.cpp",
    ],
    hdrs = [
        "AutomorphismKernels.h",
        "BConvKernels.h",
        "CeriumGPUToGPU.h",
        "KernelBuilders.h",
        "NTTKernels.h",
        "RsvModKernels.h",
    ],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@heir//lib/Dialect/CeriumGPU/Utils:ConstantTables",
        "@heir//lib/Utils:AttributeUtils",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:CastInterfaces",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:ViewLikeInterface",
    ],
    alwayslink = 1,
)

add_heir_transforms(
    header_filename = "CeriumGPUToGPU.h.inc",
    pass_name = "CeriumGPUToGPU",
    td_file = "Passes.td",
)
