"""Standalone pure-stdlib ctypes runner for HEIR LLVM-compiled shared libraries."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import resource
import struct
import sys
import time
from typing import Any

_MEMREF_CACHE: dict[int, type[ctypes.Structure]] = {}
_HELPER_TAGS = (
    "__encrypt__",
    "__decrypt__",
    "__packed_plaintext__",
    "__setup",
    "__keygen",
)


def make_memref_type(rank: int) -> type[ctypes.Structure]:
  if rank < 0:
    raise ValueError(f"MemRef rank must be >= 0, got {rank}")
  if rank not in _MEMREF_CACHE:
    fields: list[tuple[str, Any]] = [
        ("basePtr", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
    ]
    if rank > 0:
      fields.extend([
          ("sizes", ctypes.c_int64 * rank),
          ("strides", ctypes.c_int64 * rank),
      ])
    _MEMREF_CACHE[rank] = type(
        f"StridedMemRef_f32_r{rank}", (ctypes.Structure,), {"_fields_": fields}
    )
  return _MEMREF_CACHE[rank]


def _extract_shape(spec: Any) -> tuple[int, ...]:
  cur = spec.get("type", spec) if isinstance(spec, dict) else spec
  if isinstance(cur, dict):
    for key in ("memref", "tensor"):
      if key in cur and isinstance(cur[key], dict):
        cur = cur[key]
        break
  if not isinstance(cur, dict) or not isinstance(cur.get("shape"), list):
    raise ValueError(f"Unsupported manifest type spec: {spec!r}")
  ety = cur.get("element_type", cur.get("dtype"))
  if isinstance(ety, str) and ety not in ("f32", "float32", "float"):
    raise ValueError(f"Unsupported element type {ety!r}; expected float32")
  if isinstance(ety, dict):
    flt = ety.get("float")
    if (
        isinstance(flt, dict)
        and flt.get("width") not in (None, 32)
        or ("float" not in ety and "f32" not in ety)
    ):
      raise ValueError(f"Unsupported element type {ety!r}; expected float32")
  dims: list[int] = []
  for d in cur["shape"]:
    if isinstance(d, bool) or not isinstance(d, int) or d < 0:
      raise ValueError(
          f"Invalid static dimension {d!r} in shape {cur['shape']}"
      )
    dims.append(d)
  return tuple(dims)


def _parse_manifest(
    manifest_path: pathlib.Path, function: str | None = None
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
  data = json.loads(manifest_path.read_text(encoding="utf-8"))
  if not isinstance(data, dict) or not isinstance(data.get("functions"), list):
    raise ValueError("Manifest must be an object with a 'functions' list")
  parsed: list[dict[str, Any]] = []
  for fn in data["functions"]:
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
      raise ValueError(f"Invalid function entry in manifest: {fn!r}")
    raw_args = fn["params"] if "params" in fn else fn.get("args", [])
    if any(isinstance(a, dict) and "index" in a for a in raw_args):
      raw_args = sorted(raw_args, key=lambda a: a["index"])
    if "results" in fn:
      raw_res = fn["results"]
    elif "return_types" in fn:
      raw_res = fn["return_types"]
    elif fn.get("return_type") is not None:
      raw_res = [fn["return_type"]]
    else:
      raw_res = []
    iface = fn.get("interface") or {}
    roles = iface.get("roles") or []
    parsed.append({
        "name": fn["name"],
        "ciface_name": fn.get("ciface_name") or f"_mlir_ciface_{fn['name']}",
        "args": [_extract_shape(a) for a in raw_args],
        "results": [_extract_shape(r) for r in raw_res],
        "is_entry": ("entry" in roles) or (iface.get("role") == "entry"),
    })
  if not parsed:
    raise ValueError("Manifest contains no functions")
  by_name = {f["name"]: f for f in parsed}
  if function is not None:
    entry = next(
        (f for f in parsed if function in (f["name"], f["ciface_name"])), None
    )
    if entry is None:
      raise ValueError(f"Function {function!r} not found in manifest")
  else:
    entry = (
        next((f for f in parsed if f["is_entry"]), None)
        or by_name.get("main")
        or next(
            (
                f
                for f in parsed
                if not any(tag in f["name"] for tag in _HELPER_TAGS)
            ),
            parsed[0],
        )
    )
  if not entry["results"]:
    raise ValueError(f"Function {entry['name']!r} has no return memref")
  return entry, by_name


def _make_input_memref(
    bin_path: pathlib.Path, shape: tuple[int, ...]
) -> tuple[ctypes.Structure, Any]:
  n = math.prod(shape)
  raw = bin_path.read_bytes()
  if len(raw) != n * 4:
    raise ValueError(
        f"{bin_path}: expected {n * 4} bytes for shape {shape}, got {len(raw)}"
    )
  buf = (ctypes.c_float * n).from_buffer_copy(raw)
  addr = ctypes.addressof(buf)
  desc = make_memref_type(len(shape))()
  desc.basePtr, desc.data, desc.offset = addr, addr, 0
  stride = 1
  for d in range(len(shape) - 1, -1, -1):
    desc.sizes[d] = shape[d]
    desc.strides[d] = stride
    stride *= shape[d]
  return desc, buf


def _read_output_floats(
    desc: ctypes.Structure, shape: tuple[int, ...]
) -> list[float]:
  n = math.prod(shape)
  if n == 0:
    return []
  if not desc.data:
    raise ValueError("Output memref has null data pointer")
  if desc.offset < 0:
    raise ValueError(f"Output memref has negative offset: {desc.offset}")
  rank = len(shape)
  sizes = [int(desc.sizes[d]) for d in range(rank)] if rank else []
  strides = [int(desc.strides[d]) for d in range(rank)] if rank else []
  if tuple(sizes) != shape:
    raise ValueError(
        f"Output shape mismatch: expected {shape}, got {tuple(sizes)}"
    )
  if any(s < 0 for s in strides):
    raise ValueError(f"Output memref has negative stride: {strides}")
  arr = ctypes.cast(desc.data, ctypes.POINTER(ctypes.c_float))
  if rank == 0:
    vals = [float(arr[desc.offset])]
  else:
    vals = []

    def _walk(dim: int, off: int) -> None:
      st = strides[dim]
      if dim == rank - 1:
        for k in range(sizes[dim]):
          vals.append(float(arr[off + k * st]))
      else:
        for k in range(sizes[dim]):
          _walk(dim + 1, off + k * st)

    _walk(0, int(desc.offset))
  if not all(math.isfinite(v) for v in vals):
    raise ValueError("Non-finite float value in model output")
  return vals


def run_so(
    so_path: pathlib.Path,
    manifest_path: pathlib.Path,
    input_paths: list[pathlib.Path],
    *,
    expected_path: pathlib.Path | None = None,
    runs: int = 1,
    function: str | None = None,
) -> dict[str, Any]:
  if runs < 1:
    raise ValueError(f"runs must be >= 1, got {runs}")
  entry, by_name = _parse_manifest(manifest_path, function=function)
  if len(input_paths) != len(entry["args"]):
    raise ValueError(
        f"Expected {len(entry['args'])} input(s), got {len(input_paths)}"
    )

  lib = ctypes.CDLL(str(so_path))
  free_fn = ctypes.CDLL(None).free
  free_fn.argtypes = [ctypes.c_void_p]
  free_fn.restype = None

  entry_fn = getattr(lib, entry["ciface_name"])
  entry_fn.argtypes = [ctypes.c_void_p] * (1 + len(entry["args"]))
  entry_fn.restype = None

  in_descs, bufs, enc_specs = [], [], []
  for i, in_path in enumerate(input_paths):
    efn = by_name.get(f"{entry['name']}__encrypt__arg{i}")
    in_shape = efn["args"][0] if (efn and efn["args"]) else entry["args"][i]
    enc_rank = (
        len(efn["results"][0])
        if (efn and efn["results"])
        else len(entry["args"][i])
    )
    desc, buf = _make_input_memref(in_path, in_shape)
    in_descs.append(desc)
    bufs.append(buf)
    sym = getattr(lib, f"_mlir_ciface_{entry['name']}__encrypt__arg{i}", None)
    if sym is not None:
      sym.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
      sym.restype = None
    enc_specs.append((sym, make_memref_type(enc_rank)))
  input_addrs = {ctypes.addressof(b) for b in bufs}

  eval_out_t = make_memref_type(len(entry["results"][0]))
  dfn = by_name.get(f"{entry['name']}__decrypt__result0")
  out_shape = (
      dfn["results"][0] if (dfn and dfn["results"]) else entry["results"][0]
  )
  dec_out_t = make_memref_type(len(out_shape))
  dec_sym = getattr(
      lib, f"_mlir_ciface_{entry['name']}__decrypt__result0", None
  )
  if dec_sym is not None:
    dec_sym.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    dec_sym.restype = None

  enc_times, eval_times, dec_times, outputs = [], [], [], []
  for _ in range(runs):
    to_free: set[int] = set()
    try:
      t0 = time.perf_counter()
      eval_args = []
      for desc, (esym, etype) in zip(in_descs, enc_specs):
        if esym is None:
          eval_args.append(desc)
        else:
          enc_desc = etype()
          esym(ctypes.byref(enc_desc), ctypes.byref(desc))
          if enc_desc.basePtr and enc_desc.basePtr not in input_addrs:
            to_free.add(int(enc_desc.basePtr))
          eval_args.append(enc_desc)
      enc_times.append(time.perf_counter() - t0)

      t1 = time.perf_counter()
      out_desc = eval_out_t()
      entry_fn(ctypes.byref(out_desc), *(ctypes.byref(d) for d in eval_args))
      if out_desc.basePtr and out_desc.basePtr not in input_addrs:
        to_free.add(int(out_desc.basePtr))
      eval_times.append(time.perf_counter() - t1)

      t2 = time.perf_counter()
      if dec_sym is None:
        final_desc = out_desc
      else:
        dec_desc = dec_out_t()
        dec_sym(ctypes.byref(dec_desc), ctypes.byref(out_desc))
        if dec_desc.basePtr and dec_desc.basePtr not in input_addrs:
          to_free.add(int(dec_desc.basePtr))
        final_desc = dec_desc
      dec_times.append(time.perf_counter() - t2)

      outputs = _read_output_floats(final_desc, out_shape)
    finally:
      for ptr in to_free:
        free_fn(ctypes.c_void_p(ptr))

  max_abs_err: float | None = None
  if expected_path is not None:
    exp_raw = expected_path.read_bytes()
    if len(exp_raw) != len(outputs) * 4:
      raise ValueError(
          f"{expected_path}: expected {len(outputs) * 4} bytes, got"
          f" {len(exp_raw)}"
      )
    exp = struct.unpack(f"<{len(outputs)}f", exp_raw)
    if not all(math.isfinite(v) for v in exp):
      raise ValueError(f"{expected_path}: contains non-finite float")
    max_abs_err = max((abs(a - b) for a, b in zip(outputs, exp)), default=0.0)

  rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
      1 if sys.platform == "darwin" else 1024
  )
  return {
      "encrypt_time_s": round(sum(enc_times) / runs, 9),
      "eval_time_s": round(sum(eval_times) / runs, 9),
      "decrypt_time_s": round(sum(dec_times) / runs, 9),
      "eval_time_min_s": round(min(eval_times), 9),
      "eval_time_max_s": round(max(eval_times), 9),
      "peak_rss_bytes": rss,
      "max_abs_error": max_abs_err,
      "predicted_class": (
          max(range(len(outputs)), key=outputs.__getitem__) if outputs else None
      ),
  }


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description="Run HEIR compiled shared library.")
  p.add_argument("--so", required=True)
  p.add_argument("--manifest", required=True)
  p.add_argument("--input", action="append", required=True)
  p.add_argument("--expected", default=None)
  p.add_argument("--output-json", required=True)
  p.add_argument("--runs", type=int, default=1)
  p.add_argument("--function", default=None)
  a = p.parse_args(argv)
  report = run_so(
      pathlib.Path(a.so),
      pathlib.Path(a.manifest),
      [pathlib.Path(x) for x in a.input],
      expected_path=pathlib.Path(a.expected) if a.expected else None,
      runs=a.runs,
      function=a.function,
  )
  out_p = pathlib.Path(a.output_json)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  out_p.write_text(
      json.dumps(report, sort_keys=True, allow_nan=False) + "\n",
      encoding="utf-8",
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
