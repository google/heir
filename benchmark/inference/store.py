"""Filesystem-backed store for inference benchmark result records."""

import os
import pathlib

from benchmark.inference import _common
from benchmark.inference import records


class ResultExistsError(Exception):
  """Raised when writing would violate the result overwrite policy."""


class ResultStore:
  """Filesystem store for benchmark phase result JSON records."""

  def __init__(self, root: str | os.PathLike[str]) -> None:
    self._root = pathlib.Path(root)

  @property
  def root(self) -> pathlib.Path:
    return self._root

  def path_for(self, key: records.ResultKey) -> pathlib.Path:
    if not isinstance(key, records.ResultKey):
      raise records.RecordError("key: must be a ResultKey")
    rdir = self._root / "results" / key.run_id
    if key.phase in records.RUN_PHASES:
      return rdir / f"{key.phase}.json"
    if key.phase in records.MODEL_PHASES:
      return rdir / key.model / f"{key.phase}.json"
    return rdir / key.model / key.pipeline / f"{key.phase}.json"

  def read(self, key: records.ResultKey) -> records.Result | None:
    path = self.path_for(key)
    try:
      res = records.result_from_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
      return None
    except UnicodeDecodeError as exc:
      raise records.RecordError(f"{path}: invalid UTF-8: {exc}") from exc
    if res.key != key:
      raise records.RecordError(f"{path}: key mismatch")
    return res

  def write(self, result: records.Result) -> pathlib.Path:
    if not isinstance(result, records.Result):
      raise records.RecordError("result: must be a Result")
    path = self.path_for(result.key)
    try:
      ex = self.read(result.key)
    except records.RecordError:
      ex = None
    if ex is not None and not (
        ex.status == "infra_error" and result.attempt == ex.attempt + 1
    ):
      raise ResultExistsError(
          f"Result exists at {path} ({ex.status}, #{ex.attempt})"
      )
    _common.atomic_write_text(path, records.result_to_json(result))
    return path

  def list_runs(self) -> list[str]:
    rdir = self._root / "results"
    if not rdir.is_dir():
      return []
    return sorted(
        e.name
        for e in rdir.iterdir()
        if e.is_dir() and records.is_valid_run_id(e.name)
    )

  def load_run(self, run_id: str) -> tuple[list[records.Result], list[str]]:
    if not records.is_valid_run_id(run_id):
      raise records.RecordError(f"invalid run_id {run_id!r}")
    run_dir = self._root / "results" / run_id
    if not run_dir.is_dir():
      return [], []
    probs, files = [], []
    for dp, dns, fns in os.walk(
        run_dir, onerror=lambda e: probs.append(f"{e.filename or run_dir}: {e}")
    ):
      dns[:] = [d for d in dns if not d.startswith(".")]
      for fn in fns:
        p = pathlib.Path(dp) / fn
        if not fn.startswith(".") and fn.endswith(".json") and p.is_file():
          files.append(p)
    out = []
    for fp in sorted(files, key=lambda p: p.relative_to(run_dir).as_posix()):
      rel = fp.relative_to(self._root).as_posix()
      try:
        res = records.result_from_json(fp.read_text(encoding="utf-8"))
        if fp != (exp := self.path_for(res.key)):
          probs.append(
              f"{rel}: belongs at {exp.relative_to(self._root).as_posix()}"
          )
        else:
          out.append(res)
      except (OSError, UnicodeDecodeError, records.RecordError) as exc:
        probs.append(f"{rel}: {exc}")
    return out, sorted(probs)
