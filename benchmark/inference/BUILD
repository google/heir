load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

exports_files(["requirements.txt"])

py_library(
    name = "registry",
    srcs = ["registry.py"],
    data = ["models.toml"],
)

py_library(
    name = "records",
    srcs = ["records.py"],
    deps = [":registry"],
)

py_library(
    name = "_common",
    srcs = ["_common.py"],
    deps = [":records"],
)

py_library(
    name = "store",
    srcs = ["store.py"],
    deps = [
        ":_common",
        ":records",
    ],
)

py_library(
    name = "fetch",
    srcs = ["fetch.py"],
    deps = [
        ":_common",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "baseline",
    srcs = ["baseline.py"],
    deps = [
        ":_common",
        ":fetch",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "export",
    srcs = ["export.py"],
    deps = [
        ":_common",
        ":fetch",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "compile",
    srcs = ["compile.py"],
    deps = [
        ":_common",
        ":export",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "diagnose",
    srcs = ["diagnose.py"],
    deps = [
        ":_common",
        ":compile",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "cpu_runner",
    srcs = ["cpu_runner.py"],
)

py_binary(
    name = "cpu_runner_bin",
    srcs = ["cpu_runner.py"],
    main = "cpu_runner.py",
)

py_library(
    name = "cpu_accuracy",
    srcs = ["cpu_accuracy.py"],
    data = [":cpu_runner_bin"],
    deps = [
        ":_common",
        ":compile",
        ":cpu_runner",
        ":export",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "site",
    srcs = ["site.py"],
    deps = [
        ":_common",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "cli",
    srcs = ["cli.py"],
    deps = [
        ":_common",
        ":baseline",
        ":compile",
        ":cpu_accuracy",
        ":diagnose",
        ":export",
        ":fetch",
        ":records",
        ":registry",
        ":site",
        ":store",
    ],
)

py_binary(
    name = "inference_ci",
    srcs = ["cli.py"],
    main = "cli.py",
    deps = [":cli"],
)

py_library(
    name = "test_helpers",
    testonly = True,
    srcs = ["test_helpers.py"],
    deps = [
        ":baseline",
        ":export",
        ":fetch",
        ":records",
        ":registry",
        ":store",
    ],
)

py_test(
    name = "registry_test",
    srcs = ["registry_test.py"],
    deps = [
        ":registry",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "records_test",
    srcs = ["records_test.py"],
    deps = [
        ":records",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "store_test",
    srcs = ["store_test.py"],
    deps = [
        ":records",
        ":store",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "fetch_test",
    srcs = ["fetch_test.py"],
    deps = [
        ":fetch",
        ":records",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "baseline_test",
    srcs = ["baseline_test.py"],
    deps = [
        ":baseline",
        ":records",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "export_test",
    srcs = ["export_test.py"],
    deps = [
        ":export",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "compile_test",
    srcs = ["compile_test.py"],
    deps = [
        ":compile",
        ":records",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "diagnose_test",
    srcs = ["diagnose_test.py"],
    deps = [
        ":compile",
        ":diagnose",
        ":records",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

cc_binary(
    name = "libtest_model.so",
    testonly = True,
    srcs = ["test_model.cc"],
    linkshared = True,
    deps = ["@heir//tests/llvm_runner:memrefCopy"],
)

py_test(
    name = "cpu_accuracy_test",
    srcs = ["cpu_accuracy_test.py"],
    data = [":libtest_model.so"],
    deps = [
        ":compile",
        ":cpu_accuracy",
        ":cpu_runner",
        ":export",
        ":records",
        ":registry",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "site_test",
    srcs = ["site_test.py"],
    deps = [
        ":records",
        ":registry",
        ":site",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_test(
    name = "cli_test",
    srcs = ["cli_test.py"],
    deps = [
        ":cli",
        ":records",
        ":registry",
        ":store",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)
