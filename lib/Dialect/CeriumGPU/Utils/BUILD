load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "ConstantTables",
    srcs = ["ConstantTables.cpp"],
    hdrs = ["ConstantTables.h"],
    deps = [
        "@llvm-project//llvm:Support",
    ],
)

cc_library(
    name = "KeySwitchDigits",
    srcs = ["KeySwitchDigits.cpp"],
    hdrs = ["KeySwitchDigits.h"],
    deps = [
        "@llvm-project//llvm:Support",
    ],
)

cc_test(
    name = "KeySwitchDigitsTest",
    srcs = ["KeySwitchDigitsTest.cpp"],
    deps = [
        ":KeySwitchDigits",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "ConstantTablesTest",
    srcs = ["ConstantTablesTest.cpp"],
    deps = [
        ":ConstantTables",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
    ],
)

cc_library(
    name = "BootstrapSchedule",
    srcs = ["BootstrapSchedule.cpp"],
    hdrs = ["BootstrapSchedule.h"],
    deps = [
        "@llvm-project//llvm:Support",
    ],
)

cc_test(
    name = "BootstrapScheduleTest",
    srcs = ["BootstrapScheduleTest.cpp"],
    deps = [
        ":BootstrapSchedule",
        "@googletest//:gtest_main",
    ],
)
