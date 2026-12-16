"""Loader for the inference benchmark model registry."""

from collections.abc import Mapping
import dataclasses
import os
import pathlib
import posixpath
import re
import tomllib
from typing import Any

DEFAULT_REGISTRY_PATH = pathlib.Path(__file__).parent / "models.toml"
_ID_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")
_REV_RE = re.compile(r"[0-9a-f]{40}")
_SEG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MODEL_EXTS = frozenset({".safetensors", ".json", ".txt", ".py"})


class RegistryError(ValueError):
  """Raised when models.toml cannot be parsed or fails validation."""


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
  input_type: str
  input_shape: tuple[int, ...]
  license: str
  dataset: str
  pipelines: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Registry:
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


def _parse_source(
    tbl: Mapping[str, Any], loc: str, *, is_model: bool
) -> HuggingFaceSource:
  if tbl["source"] != "huggingface":
    raise RegistryError(f"{loc}.source: expected 'huggingface'")
  repo = tbl["repo"]
  if (
      not isinstance(repo, str)
      or len(parts := repo.split("/")) != 2
      or not all(_SEG_RE.fullmatch(p) for p in parts)
  ):
    raise RegistryError(f"{loc}.repo: expected 'owner/name', got {repo!r}")
  rev = tbl["revision"]
  if not isinstance(rev, str) or not _REV_RE.fullmatch(rev):
    raise RegistryError(f"{loc}.revision: must be a 40-char lowercase hex SHA")
  raw_files = tbl["files"]
  if not isinstance(raw_files, list) or not raw_files:
    raise RegistryError(f"{loc}.files: must be a non-empty list")
  files = tuple(raw_files)
  if not all(is_safe_relative_path(f) for f in files) or len(
      {f.lower() for f in files}
  ) != len(files):
    raise RegistryError(f"{loc}.files: invalid or duplicate relative path")
  exts = [posixpath.splitext(f)[1] for f in files]
  if is_model:
    if any(e not in _MODEL_EXTS for e in exts) or ".safetensors" not in exts:
      raise RegistryError(
          f"{loc}.files: models allow {_MODEL_EXTS} and require .safetensors"
      )
  elif any(e != ".parquet" for e in exts):
    raise RegistryError(f"{loc}.files: datasets allow only .parquet")
  return HuggingFaceSource(repo=repo, revision=rev, files=files)


def parse_registry(text: str) -> Registry:
  try:
    raw = tomllib.loads(text)

    datasets: dict[str, Dataset] = {}
    for eid, tbl in raw.get("datasets", {}).items():
      if not is_valid_id(eid):
        raise RegistryError(f"datasets.{eid}: invalid id")
      datasets[eid] = Dataset(
          id=eid,
          source=_parse_source(tbl, f"datasets.{eid}", is_model=False),
          split=tbl["split"],
          input_column=tbl["input_column"],
          label_column=tbl["label_column"],
          license=tbl["license"],
          config=tbl.get("config"),
      )

    pipelines: dict[str, Pipeline] = {}
    for eid, tbl in raw.get("pipelines", {}).items():
      if not is_valid_id(eid):
        raise RegistryError(f"pipelines.{eid}: invalid id")
      steps = tuple(
          PipelineStep(tool=s["tool"], flags=tuple(s["flags"]))
          for s in tbl["steps"]
      )
      if not steps:
        raise RegistryError(f"pipelines.{eid}.steps: must be non-empty")
      pipelines[eid] = Pipeline(
          id=eid, description=tbl["description"], run=tbl["run"], steps=steps
      )

    models: dict[str, Model] = {}
    for eid, tbl in raw.get("models", {}).items():
      if not is_valid_id(eid):
        raise RegistryError(f"models.{eid}: invalid id")
      ds = tbl["dataset"]
      if ds not in datasets:
        raise RegistryError(f"models.{eid}.dataset: unknown {ds!r}")
      pipes = tuple(tbl["pipelines"])
      if not pipes or any(p not in pipelines for p in pipes):
        raise RegistryError(f"models.{eid}.pipelines: unknown or empty")
      raw_shape = tbl["input_shape"]
      if (
          not isinstance(raw_shape, list)
          or not raw_shape
          or any(
              isinstance(d, bool) or not isinstance(d, int) or d <= 0
              for d in raw_shape
          )
      ):
        raise RegistryError(
            f"models.{eid}.input_shape: must be non-empty positive ints"
        )
      models[eid] = Model(
          id=eid,
          source=_parse_source(tbl, f"models.{eid}", is_model=True),
          input_type=tbl["input_type"],
          input_shape=tuple(raw_shape),
          license=tbl["license"],
          dataset=ds,
          pipelines=pipes,
      )
  except (tomllib.TOMLDecodeError, KeyError, TypeError, AttributeError) as exc:
    raise RegistryError(f"invalid registry: {exc}") from exc

  return Registry(datasets, pipelines, models)


def load_registry(
    path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH,
) -> Registry:
  return parse_registry(pathlib.Path(path).read_text(encoding="utf-8"))
