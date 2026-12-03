"""Filesystem-backed store and phase-execution helpers for benchmark records."""

from collections.abc import Callable, Iterable
import datetime
import hashlib
import os
import pathlib
import tempfile
import time
from typing import Any, TypeVar

from benchmark.inference import records

_K = TypeVar("_K")


def atomic_write_bytes(path: pathlib.Path, content: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path: str | None = None
  try:
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
      tmp_path = tmp.name
      tmp.write(content)
    os.replace(tmp_path, path)
    tmp_path = None
  finally:
    if tmp_path is not None:
      pathlib.Path(tmp_path).unlink(missing_ok=True)


def atomic_write_text(path: pathlib.Path, content: str) -> None:
  atomic_write_bytes(path, content.encode("utf-8"))


def collect_artifacts(
    root: pathlib.Path, paths: Iterable[pathlib.Path]
) -> tuple[records.Artifact, ...]:
  seen: set[pathlib.Path] = set()
  arts = []
  for p in paths:
    if p not in seen and p.is_file():
      seen.add(p)
      with p.open("rb") as f:
        sha, sz = hashlib.file_digest(f, "sha256").hexdigest(), f.tell()
      arts.append(records.Artifact(p.relative_to(root).as_posix(), sha, sz))
  return tuple(sorted(arts, key=lambda a: a.path))


class ResultStore:
  """Filesystem store for benchmark phase result JSON records."""

  def __init__(self, root: str | os.PathLike[str]) -> None:
    self._root = pathlib.Path(root)

  @property
  def root(self) -> pathlib.Path:
    return self._root

  def path_for(self, key: records.ResultKey) -> pathlib.Path:
    rdir = self._root / "results" / key.run_id
    if key.phase in records.MODEL_PHASES:
      return rdir / key.model / f"{key.phase}.json"
    assert key.pipeline is not None
    return rdir / key.model / key.pipeline / f"{key.phase}.json"

  def read(self, key: records.ResultKey) -> records.Result | None:
    path = self.path_for(key)
    try:
      res = records.result_from_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
      return None
    if res.key != key:
      raise ValueError(f"{path}: key mismatch")
    return res

  def write(self, result: records.Result) -> pathlib.Path:
    path = self.path_for(result.key)
    try:
      ex = self.read(result.key)
    except ValueError:
      ex = None
    if ex is not None and not (
        ex.status == "infra_error" and result.attempt == ex.attempt + 1
    ):
      raise FileExistsError(
          f"Result exists at {path} ({ex.status}, #{ex.attempt})"
      )
    atomic_write_text(path, records.result_to_json(result))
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
      raise ValueError(f"invalid run_id {run_id!r}")
    run_dir = self._root / "results" / run_id
    if not run_dir.is_dir():
      return [], []
    out, probs = [], []
    for fp in sorted(run_dir.rglob("*.json")):
      if (
          fp.is_symlink()
          or any(p.startswith(".") for p in fp.relative_to(run_dir).parts)
          or not fp.is_file()
      ):
        continue
      rel = fp.relative_to(self._root).as_posix()
      try:
        res = records.result_from_json(fp.read_text(encoding="utf-8"))
        if fp != self.path_for(res.key):
          probs.append(f"{rel}: unexpected path for {res.key}")
        else:
          out.append(res)
      except (OSError, ValueError) as exc:
        probs.append(f"{rel}: {exc}")
    return out, sorted(probs)


def write_phase_result(
    rs: ResultStore,
    key: records.ResultKey,
    status: str,
    reason: str,
    started_dt: datetime.datetime,
    start_mono: float,
    now_fn: Callable[[], datetime.datetime],
    attempt: int,
    details: dict[str, Any],
    artifacts: tuple[records.Artifact, ...] = (),
) -> records.Result:
  finished_dt = max(started_dt, now_fn())
  res = records.Result(
      key,
      status,
      started_dt.astimezone(datetime.timezone.utc).strftime(
          "%Y-%m-%dT%H:%M:%SZ"
      ),
      finished_dt.astimezone(datetime.timezone.utc).strftime(
          "%Y-%m-%dT%H:%M:%SZ"
      ),
      reason,
      attempt,
      {
          **details,
          "wall_time_s": round(max(0.0, time.monotonic() - start_mono), 6),
      },
      artifacts,
  )
  rs.write(res)
  return res


def run_all_with_retries(
    rs: ResultStore,
    items: Iterable[
        tuple[_K, records.ResultKey, Callable[[int], records.Result]]
    ],
    max_attempts: int = 3,
) -> dict[_K, records.Result]:
  if max_attempts < 1:
    raise ValueError("max_attempts must be >= 1")
  out: dict[_K, records.Result] = {}
  for item_id, key, runner in items:
    try:
      ex = rs.read(key)
    except ValueError:
      ex = None
    if ex is not None and (
        ex.status != "infra_error" or ex.attempt >= max_attempts
    ):
      out[item_id] = ex
    else:
      out[item_id] = runner(ex.attempt + 1 if ex is not None else 1)
  return out
