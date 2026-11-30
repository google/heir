load("@heir//lib/Transforms:transforms.bzl", "add_heir_transforms")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "Transforms",
    hdrs = ["Passes.h"],
    deps = [
        ":CeriumGPUBufferize",
        ":ExpandBootstrap",
        ":ExpandKeySwitch",
        ":ExpandModSwitch",
        ":FuseHighLevel",
        ":HorizontalFuse",
        ":LazyBarrett",
        ":VerticalFuse",
        ":WorkspaceArena",
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
    ],
)

cc_library(
    name = "FusionUtils",
    srcs = ["FusionUtils.cpp"],
    hdrs = ["FusionUtils.h"],
    deps = [
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:TensorDialect",
    ],
)

cc_library(
    name = "FuseHighLevel",
    srcs = ["FuseHighLevel.cpp"],
    hdrs = ["FuseHighLevel.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
    alwayslink = 1,
)

cc_library(
    name = "HorizontalFuse",
    srcs = ["HorizontalFuse.cpp"],
    hdrs = ["HorizontalFuse.h"],
    deps = [
        ":FusionUtils",
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:TensorDialect",
    ],
    alwayslink = 1,
)

cc_library(
    name = "VerticalFuse",
    srcs = ["VerticalFuse.cpp"],
    hdrs = ["VerticalFuse.h"],
    deps = [
        ":FusionUtils",
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:TensorDialect",
    ],
    alwayslink = 1,
)

cc_library(
    name = "LazyBarrett",
    srcs = ["LazyBarrett.cpp"],
    hdrs = ["LazyBarrett.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
    ],
    alwayslink = 1,
)

cc_library(
    name = "ExpandBootstrap",
    srcs = ["ExpandBootstrap.cpp"],
    hdrs = ["ExpandBootstrap.h"],
    deps = [
        ":FusionUtils",
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@heir//lib/Dialect/CeriumGPU/Utils:BootstrapSchedule",
        "@heir//lib/Dialect/CeriumGPU/Utils:KeySwitchDigits",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
    alwayslink = 1,
)

cc_library(
    name = "ExpandKeySwitch",
    srcs = ["ExpandKeySwitch.cpp"],
    hdrs = ["ExpandKeySwitch.h"],
    deps = [
        ":FusionUtils",
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@heir//lib/Dialect/CeriumGPU/Utils:KeySwitchDigits",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
    alwayslink = 1,
)

cc_library(
    name = "ExpandModSwitch",
    srcs = ["ExpandModSwitch.cpp"],
    hdrs = ["ExpandModSwitch.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
    alwayslink = 1,
)

cc_library(
    name = "CeriumGPUBufferize",
    srcs = ["CeriumGPUBufferize.cpp"],
    hdrs = ["CeriumGPUBufferize.h"],
    deps = [
        ":WorkspaceArena",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BufferizationDialect",
        "@llvm-project//mlir:BufferizationPipelines",
        "@llvm-project//mlir:BufferizationTransforms",
        "@llvm-project//mlir:CastInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemRefTransforms",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:ViewLikeInterface",
    ],
)

cc_library(
    name = "WorkspaceArena",
    srcs = ["WorkspaceArena.cpp"],
    hdrs = ["WorkspaceArena.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BufferizationTransforms",
        "@llvm-project//mlir:CastInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:ViewLikeInterface",
    ],
    alwayslink = 1,
)

cc_library(
    name = "BufferizableOpInterfaceImpl",
    srcs = ["BufferizableOpInterfaceImpl.cpp"],
    hdrs = ["BufferizableOpInterfaceImpl.h"],
    deps = [
        "@heir//lib/Dialect/CeriumGPU/IR:Dialect",
        "@heir//lib/Dialect/CeriumGPU/IR:ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BufferizationDialect",
        "@llvm-project//mlir:BufferizationInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

add_heir_transforms(
    header_filename = "Passes.h.inc",
    pass_name = "CeriumGPU",
    td_file = "Passes.td",
)
