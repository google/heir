"""Shared filesystem, hashing, formatting, and retry helpers."""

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
_BAD = frozenset({"\u0085", "\u2028", "\u2029"})


def utc_now() -> datetime.datetime:
  return datetime.datetime.now(datetime.timezone.utc)


def format_utc(dt: datetime.datetime) -> str:
  if dt.tzinfo is None or dt.utcoffset() is None:
    raise ValueError("datetime must be timezone-aware")
  return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_line(msg: str, *, fallback: str = "") -> str:
  s = "".join(
      " " if ord(c) < 32 or ord(c) == 127 or c in _BAD else c for c in msg
  )
  return " ".join(s.split()) or fallback


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest(), f.tell()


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
      tmp.flush()
    os.replace(tmp_path, path)
    tmp_path = None
  finally:
    if tmp_path is not None:
      try:
        os.unlink(tmp_path)
      except OSError:
        pass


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
      sha, sz = sha256_file(p)
      arts.append(records.Artifact(p.relative_to(root).as_posix(), sha, sz))
  return tuple(sorted(arts, key=lambda a: a.path))


def write_phase_result(
    rs: Any,
    key: records.ResultKey,
    status: str,
    reason: str,
    started_dt: datetime.datetime,
    start_mono: float,
    now_fn: Any,
    attempt: int,
    details: dict[str, Any],
    artifacts: tuple[records.Artifact, ...] = (),
) -> records.Result:
  details["wall_time_s"] = round(max(0.0, time.monotonic() - start_mono), 6)
  res = records.Result(
      key,
      status,
      format_utc(started_dt),
      format_utc(max(started_dt, now_fn())),
      reason,
      attempt,
      details,
      artifacts,
  )
  rs.write(res)
  return res


def run_all_with_retries(
    rs: Any,
    items: Iterable[
        tuple[_K, records.ResultKey, Callable[[int], records.Result]]
    ],
    max_attempts: int = 3,
) -> dict[_K, records.Result]:
  if (
      isinstance(max_attempts, bool)
      or not isinstance(max_attempts, int)
      or max_attempts < 1
  ):
    raise ValueError("max_attempts must be >= 1")
  out: dict[_K, records.Result] = {}
  for item_id, key, runner in items:
    try:
      ex = rs.read(key)
    except records.RecordError:
      ex = None
    if ex is not None and (
        ex.status != "infra_error" or ex.attempt >= max_attempts
    ):
      out[item_id] = ex
    else:
      out[item_id] = runner(ex.attempt + 1 if ex is not None else 1)
  return out
