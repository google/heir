"""Loader and validator for the inference benchmark model registry."""

from collections.abc import Mapping, Sequence
import dataclasses
import os
import pathlib
import posixpath
import re
import tomllib
import types
from typing import Any

DEFAULT_REGISTRY_PATH = pathlib.Path(__file__).parent / "models.toml"
_ID_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")
_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_REV_RE = re.compile(r"[0-9a-f]{40}")
_SEG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RUNS = frozenset({"none", "cpu", "gpu"})
_TOOLS = frozenset({"heir-opt", "mlir-opt", "mlir-translate", "llc"})
_TASKS = frozenset({"image-classification"})
_MODEL_EXTS = frozenset({".safetensors", ".json", ".txt"})


class RegistryError(ValueError):

  def __init__(self, problems: Sequence[str]):
    self.problems: tuple[str, ...] = tuple(problems)
    super().__init__("\n".join(self.problems))


@dataclasses.dataclass(frozen=True)
class HuggingFaceSource:
  repo: str
  revision: str
  files: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Dataset:
  id: str
  source: HuggingFaceSource
  split: str
  input_column: str
  label_column: str
  license: str
  config: str | None = None


@dataclasses.dataclass(frozen=True)
class PipelineStep:
  tool: str
  flags: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Pipeline:
  id: str
  description: str
  run: str
  steps: tuple[PipelineStep, ...]


@dataclasses.dataclass(frozen=True)
class Model:
  id: str
  source: HuggingFaceSource
  task: str
  license: str
  dataset: str
  pipelines: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Registry:
  schema_version: int
  datasets: Mapping[str, Dataset]
  pipelines: Mapping[str, Pipeline]
  models: Mapping[str, Model]


def is_valid_id(value: Any) -> bool:
  return isinstance(value, str) and bool(_ID_RE.fullmatch(value))


def is_safe_relative_path(value: Any) -> bool:
  return (
      isinstance(value, str)
      and bool(value)
      and all(_SEG_RE.fullmatch(s) for s in value.split("/"))
  )


def _ok_str(val: Any, loc: str, probs: list[str]) -> str | None:
  if (
      not isinstance(val, str)
      or not val.strip()
      or any(ord(c) < 32 or ord(c) == 127 for c in val)
  ):
    probs.append(f"{loc}: invalid string")
    return None
  return val


def _req(
    tbl: Mapping[str, Any],
    k: str,
    pfx: str,
    probs: list[str],
    ch: frozenset[str] | None = None,
) -> str | None:
  v = (
      _ok_str(tbl[k], f"{pfx}.{k}", probs)
      if k in tbl
      else (probs.append(f"{pfx}.{k}: missing") or None)
  )
  if v is not None and ch is not None and v not in ch:
    probs.append(f"{pfx}.{k}: unsupported {v!r}")
    return None
  return v


def _req_list(
    tbl: Mapping[str, Any],
    k: str,
    pfx: str,
    probs: list[str],
    allow_empty: bool = False,
) -> list[str] | None:
  raw = tbl.get(k)
  if not isinstance(raw, list) or (not allow_empty and not raw):
    probs.append(f"{pfx}.{k}: invalid list")
    return None
  vals = [_ok_str(x, f"{pfx}.{k}[{i}]", probs) for i, x in enumerate(raw)]
  return (
      [v for v in vals if v is not None]
      if all(v is not None for v in vals)
      else None
  )


def _parse_src(
    tbl: Mapping[str, Any], pfx: str, is_m: bool, probs: list[str]
) -> HuggingFaceSource | None:
  k = _req(tbl, "source", pfx, probs, frozenset({"huggingface"}))
  repo, rev = _req(tbl, "repo", pfx, probs), _req(tbl, "revision", pfx, probs)
  if repo and not _REPO_RE.fullmatch(repo):
    probs.append(f"{pfx}.repo: invalid {repo!r}")
    repo = None
  if rev and not _REV_RE.fullmatch(rev):
    probs.append(f"{pfx}.revision: must be 40-char lowercase hex")
    rev = None
  files = _req_list(tbl, "files", pfx, probs)
  ok = files is not None
  if files is not None:
    seen, has_st = set(), False
    for i, path in enumerate(files):
      ext = posixpath.splitext(path.rsplit("/", 1)[-1])[1]
      if path.lower() in seen or not is_safe_relative_path(path):
        probs.append(f"{pfx}.files[{i}]: invalid/dup {path!r}")
        ok = False
      elif (is_m and ext not in _MODEL_EXTS) or (
          not is_m and ext != ".parquet"
      ):
        probs.append(f"{pfx}.files[{i}]: bad ext {path!r}")
        ok = False
      has_st = has_st or ext == ".safetensors"
      seen.add(path.lower())
    if is_m and not has_st:
      probs.append(f"{pfx}.files: needs .safetensors")
      ok = False
  return (
      HuggingFaceSource(repo, rev, tuple(files))
      if k and repo and rev and ok and files
      else None
  )


def _tables(
    raw: Mapping[str, Any], sec: str, probs: list[str]
) -> dict[str, Mapping[str, Any]]:
  if sec not in raw:
    return {}
  s = raw[sec]
  if not isinstance(s, dict):
    return probs.append(f"{sec}: must be a table") or {}
  out: dict[str, Mapping[str, Any]] = {}
  for eid, tbl in s.items():
    if not is_valid_id(eid):
      probs.append(f"{sec}.{eid}: invalid id")
    if isinstance(tbl, dict):
      out[eid] = tbl
    else:
      probs.append(f"{sec}.{eid}: must be a table")
  return out


def parse_registry(text: str) -> Registry:
  try:
    raw = tomllib.loads(text)
  except tomllib.TOMLDecodeError as exc:
    raise RegistryError([f"toml: {exc}"]) from exc
  probs: list[str] = [
      f"{k}: unknown key"
      for k in raw
      if k not in {"schema_version", "datasets", "pipelines", "models"}
  ]
  if (
      isinstance(raw.get("schema_version"), bool)
      or raw.get("schema_version") != 1
  ):
    probs.append("schema_version: must be 1")

  ds_map, raw_ds = {}, _tables(raw, "datasets", probs)
  for eid, tbl in raw_ds.items():
    p = f"datasets.{eid}"
    probs.extend(
        f"{p}.{k}: unknown"
        for k in tbl
        if k
        not in {
            "source",
            "repo",
            "revision",
            "files",
            "split",
            "input_column",
            "label_column",
            "license",
            "config",
        }
    )
    src = _parse_src(tbl, p, False, probs)
    vals = {
        k: _req(tbl, k, p, probs)
        for k in ("split", "input_column", "label_column", "license")
    }
    cfg = (
        _ok_str(tbl["config"], f"{p}.config", probs)
        if "config" in tbl
        else None
    )
    if src and all(vals.values()) and ("config" not in tbl or cfg is not None):
      ds_map[eid] = Dataset(eid, src, config=cfg, **vals)  # type: ignore[arg-type]

  p_map, raw_p = {}, _tables(raw, "pipelines", probs)
  for eid, tbl in raw_p.items():
    p = f"pipelines.{eid}"
    probs.extend(
        f"{p}.{k}: unknown"
        for k in tbl
        if k not in {"description", "run", "steps"}
    )
    desc, run, raw_st = (
        _req(tbl, "description", p, probs),
        _req(tbl, "run", p, probs, _RUNS),
        tbl.get("steps"),
    )
    steps: list[PipelineStep] = []
    if not isinstance(raw_st, list) or not raw_st:
      probs.append(f"{p}.steps: must be non-empty list")
    else:
      for i, st in enumerate(raw_st):
        sp = f"{p}.steps[{i}]"
        if not isinstance(st, dict):
          probs.append(f"{sp}: must be table")
          continue
        probs.extend(
            f"{sp}.{k}: unknown" for k in st if k not in {"tool", "flags"}
        )
        tool, flags = _req(st, "tool", sp, probs, _TOOLS), _req_list(
            st, "flags", sp, probs, True
        )
        if tool and flags is not None:
          steps.append(PipelineStep(tool, tuple(flags)))
      if desc and run and len(steps) == len(raw_st):
        p_map[eid] = Pipeline(eid, desc, run, tuple(steps))

  m_map: dict[str, Model] = {}
  for eid, tbl in _tables(raw, "models", probs).items():
    p = f"models.{eid}"
    probs.extend(
        f"{p}.{k}: unknown"
        for k in tbl
        if k
        not in {
            "source",
            "repo",
            "revision",
            "files",
            "task",
            "license",
            "dataset",
            "pipelines",
        }
    )
    src, task, lic = (
        _parse_src(tbl, p, True, probs),
        _req(tbl, "task", p, probs, _TASKS),
        _req(tbl, "license", p, probs),
    )
    ds = _req(tbl, "dataset", p, probs)
    if ds and ds not in raw_ds:
      probs.append(f"{p}.dataset: unknown {ds!r}")
      ds = None
    pipes = _req_list(tbl, "pipelines", p, probs)
    if pipes and (
        len(set(pipes)) != len(pipes) or any(x not in raw_p for x in pipes)
    ):
      probs.append(f"{p}.pipelines: invalid or duplicate")
      pipes = None
    if src and task and lic and ds and pipes:
      m_map[eid] = Model(eid, src, task, lic, ds, tuple(pipes))

  if probs:
    raise RegistryError(probs)
  return Registry(
      1,
      types.MappingProxyType(ds_map),
      types.MappingProxyType(p_map),
      types.MappingProxyType(m_map),
  )


def load_registry(
    path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH,
) -> Registry:
  return parse_registry(pathlib.Path(path).read_text(encoding="utf-8"))
