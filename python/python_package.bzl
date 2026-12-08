"""Helpers for assembling an MLIR-style Python package from bazel targets.

The upstream MLIR bazel overlay only exposes the python sources of the MLIR
bindings as filegroups (rooted at `mlir/python/mlir/...` in the llvm-project
repo) and the C++ extensions as loose cc_binary/cc_library targets. It does not
assemble an importable package, so downstream projects must relocate all the
pieces into a single directory tree themselves.
"""

load("@llvm-project//mlir:tblgen.bzl", "gentbl_filegroup")

def heir_py_dialect(name, dialect, td_path, deps, package = "heir", enums = False):
    """Generates the python op (and optionally enum) bindings for a dialect.

    Produces `<package>/dialects/<dialect>.py`, which re-exports the generated
    `<package>/dialects/_<dialect>_ops_gen.py` (and `_<dialect>_enum_gen.py`).

    Args:
      name: name of the resulting filegroup.
      dialect: the dialect namespace, e.g. "secret".
      td_path: path to the top-level .td file relative to `lib/Dialect/`.
      deps: td_library targets needed to process td_path.
      package: the python package the bindings live in.
      enums: whether to generate enum attribute bindings. Only enable this for
        the dialect that *defines* the enums: mlir-tblgen emits every enum
        reachable from td_path, and registering an attribute builder twice
        (e.g. LWE's enums from both lwe and bgv) is an error at import time.
    """
    prefix = "%s/dialects/" % package
    tbl_outs = {
        prefix + "_%s_ops_gen.py" % dialect: [
            "-gen-python-op-bindings",
            "-bind-dialect=" + dialect,
        ],
    }
    lines = [
        "\"\"\"Python bindings for the %s dialect (generated).\"\"\"" % dialect,
        "",
        "from ._%s_ops_gen import *  # noqa: F403" % dialect,
        "from ._%s_ops_gen import _Dialect  # noqa: F401" % dialect,
    ]
    if enums:
        tbl_outs[prefix + "_%s_enum_gen.py" % dialect] = [
            "-gen-python-enum-bindings",
            "-bind-dialect=" + dialect,
        ]
        lines.append("from ._%s_enum_gen import *  # noqa: F403" % dialect)

    td_dir = td_path.rsplit("/", 1)[0]
    wrapper_td = name + "_wrapper.td"
    native.genrule(
        name = name + "_wrapper_td_gen",
        outs = [wrapper_td],
        cmd = 'echo \'include "lib/Dialect/%s"\' > $@' % td_path,
    )

    gentbl_filegroup(
        name = name + "_gen",
        includes = [
            "..",
            "../lib/Dialect/" + td_dir,
        ],
        tbl_outs = tbl_outs,
        tblgen = "@llvm-project//mlir:mlir-tblgen",
        td_file = ":" + wrapper_td,
        # Ensures python/ exists in the action sandbox so relative includes resolve.
        td_srcs = ["python_package.bzl"],
        deps = deps,
    )

    native.genrule(
        name = name + "_module",
        outs = [prefix + dialect + ".py"],
        cmd = "cat > $@ <<'EOF'\n" + "\n".join(lines) + "\nEOF",
    )

    native.filegroup(
        name = name,
        srcs = [name + "_gen", name + "_module"],
    )

def _package_relative_path(f):
    """Returns the path of `f` relative to the package that owns it."""
    path = f.short_path
    if path.startswith("../"):
        # External repo: ../<repo_name>/<package>/...
        path = path.split("/", 2)[2]
    pkg = f.owner.package
    if pkg and path.startswith(pkg + "/"):
        path = path[len(pkg) + 1:]
    return path

def _mlir_python_package_impl(ctx):
    prefix = ctx.attr.package_name
    outs = []

    def _emit(f, rel):
        out = ctx.actions.declare_file("%s/%s/%s" % (ctx.label.name, prefix, rel))
        args = ctx.actions.args()
        args.add(f)
        args.add(out)

        # Copy (rather than symlink) so that `$ORIGIN` rpaths on the shared
        # libraries resolve to siblings in this tree.
        ctx.actions.run_shell(
            inputs = [f],
            outputs = [out],
            command = "cp -f \"$1\" \"$2\"",
            arguments = [args],
            mnemonic = "MlirPyPackageCopy",
            progress_message = "Assembling %s" % out.short_path,
        )
        outs.append(out)

    # Upstream sources live under `mlir/...` relative to their package
    # (llvm-project//mlir/python); rebase them under `prefix/`.
    for f in ctx.files.upstream_srcs:
        rel = _package_relative_path(f)
        if not rel.startswith("mlir/"):
            fail("Unexpected upstream python file layout: %s" % f.short_path)
        _emit(f, rel[len("mlir/"):])

    # Sources already laid out relative to `prefix/` in their own package.
    for f in ctx.files.srcs:
        rel = _package_relative_path(f)
        if rel.startswith(prefix + "/"):
            rel = rel[len(prefix) + 1:]
        _emit(f, rel)

    # Native extensions and shared libraries go into `_mlir_libs/`.
    for f in ctx.files.native_libs:
        _emit(f, "_mlir_libs/" + f.basename)

    # Executables go into the package root, under the given names.
    for target, name in ctx.attr.binaries.items():
        _emit(target[DefaultInfo].files_to_run.executable, name)

    return [DefaultInfo(
        files = depset(outs),
        runfiles = ctx.runfiles(files = outs),
    )]

mlir_python_package = rule(
    implementation = _mlir_python_package_impl,
    doc = """Assembles a relocated MLIR python package `<name>/<package_name>/`.

    Use as the `data` of a py_library with `imports = ["<name>"]`.
    """,
    attrs = {
        "package_name": attr.string(mandatory = True),
        "upstream_srcs": attr.label_list(allow_files = True),
        "srcs": attr.label_list(allow_files = True),
        "native_libs": attr.label_list(allow_files = True),
        "binaries": attr.label_keyed_string_dict(
            doc = "Executables to put into the package root, with their names.",
            cfg = "target",
        ),
    },
)
