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
    # copybara: type_checking = False
)

py_library(
    name = "records",
    srcs = ["records.py"],
    deps = [":registry"],
)

py_library(
    name = "store",
    srcs = ["store.py"],
    deps = [":records"],
)

py_library(
    name = "fetch",
    srcs = ["fetch.py"],
    deps = [
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "export",
    srcs = ["export.py"],
    deps = [
        ":fetch",
        ":records",
        ":registry",
        ":store",
    ],
)

py_library(
    name = "test_helpers",
    testonly = True,
    srcs = ["test_helpers.py"],
    # copybara: type_checking = False
    deps = [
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
    # copybara: type_checking = False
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
