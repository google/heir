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
    type_checking = False,
)

py_library(
    name = "test_helpers",
    testonly = True,
    srcs = ["test_helpers.py"],
    type_checking = False,
    deps = [":registry"],
)

py_test(
    name = "registry_test",
    srcs = ["registry_test.py"],
    type_checking = False,
    deps = [
        ":registry",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
    ],
)
