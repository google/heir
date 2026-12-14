"""Result records and JSON serialization for the inference benchmark."""

from collections.abc import Mapping
import dataclasses
import datetime
import json
import re
from typing import Any

from benchmark.inference import registry

STATUSES = ("ok", "failed", "timed_out", "not_run", "infra_error")
MODEL_PHASES = ("fetch", "baseline", "export")
PIPELINE_PHASES = ("compile", "diagnose", "cpu_accuracy")
PHASES = MODEL_PHASES + PIPELINE_PHASES

_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")
_RUN_ID_RE = re.compile(r"([0-9]{8}T[0-9]{6}Z)_([0-9a-f]{7,40})")


def sanitize_line(msg: str, *, fallback: str = "") -> str:
  cleaned = "".join(c if c.isprintable() else " " for c in msg)
  return " ".join(cleaned.split()) or fallback


def is_valid_commit(value: Any) -> bool:
  return isinstance(value, str) and bool(_COMMIT_RE.fullmatch(value))


def is_valid_run_id(value: Any) -> bool:
  if not isinstance(value, str) or not (m := _RUN_ID_RE.fullmatch(value)):
    return False
  try:
    datetime.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ")
    return True
  except ValueError:
    return False


def make_run_id(started: datetime.datetime, commit: str) -> str:
  if started.tzinfo is None:
    raise ValueError("started: must be tz-aware datetime")
  if not is_valid_commit(commit):
    raise ValueError("commit: must be 7-40 lowercase hex chars")
  utc = started.astimezone(datetime.timezone.utc)
  return f"{utc:%Y%m%dT%H%M%SZ}_{commit}"


@dataclasses.dataclass(frozen=True)
class ResultKey:
  run_id: str
  phase: str
  model: str
  pipeline: str | None = None

  def __post_init__(self) -> None:
    if not is_valid_run_id(self.run_id) or self.phase not in PHASES:
      raise ValueError(f"invalid key: {self.run_id!r}, {self.phase!r}")
    if not registry.is_valid_id(self.model):
      raise ValueError(f"invalid model {self.model!r}")
    if self.phase in MODEL_PHASES and self.pipeline is not None:
      raise ValueError(f"phase {self.phase!r} forbids pipeline")
    if self.phase in PIPELINE_PHASES and not registry.is_valid_id(
        self.pipeline
    ):
      raise ValueError(f"invalid pipeline {self.pipeline!r}")


@dataclasses.dataclass(frozen=True)
class Artifact:
  path: str
  sha256: str
  size: int

  def __post_init__(self) -> None:
    if not registry.is_safe_relative_path(self.path):
      raise ValueError(f"unsafe artifact path: {self.path!r}")
    if not isinstance(self.sha256, str) or not self.sha256:
      raise ValueError(f"invalid sha256: {self.sha256!r}")
    if (
        isinstance(self.size, bool)
        or not isinstance(self.size, int)
        or self.size < 0
    ):
      raise ValueError(f"invalid artifact size: {self.size!r}")


@dataclasses.dataclass(frozen=True)
class Result:
  key: ResultKey
  status: str
  started_at: str
  finished_at: str
  reason: str = ""
  attempt: int = 1
  details: Mapping[str, Any] = dataclasses.field(
      default_factory=dict, hash=False
  )
  artifacts: tuple[Artifact, ...] = ()

  def __post_init__(self) -> None:
    if self.status not in STATUSES:
      raise ValueError(f"invalid status: {self.status!r}")
    if (
        isinstance(self.attempt, bool)
        or not isinstance(self.attempt, int)
        or self.attempt < 1
    ):
      raise ValueError(f"invalid attempt: {self.attempt!r}")
    if not all(
        isinstance(s, str)
        for s in (self.started_at, self.finished_at, self.reason)
    ):
      raise ValueError("started_at, finished_at, and reason must be strings")
    if not isinstance(self.details, Mapping):
      raise ValueError("details must be a mapping")
    object.__setattr__(self, "details", dict(self.details))


def result_to_json(result: Result) -> str:
  return (
      json.dumps(
          {
              "run_id": result.key.run_id,
              "phase": result.key.phase,
              "model": result.key.model,
              "pipeline": result.key.pipeline,
              "status": result.status,
              "reason": result.reason,
              "started_at": result.started_at,
              "finished_at": result.finished_at,
              "attempt": result.attempt,
              "details": dict(result.details),
              "artifacts": [dataclasses.asdict(a) for a in result.artifacts],
          },
          sort_keys=True,
          indent=2,
          allow_nan=False,
      )
      + "\n"
  )


def result_from_json(text: str) -> Result:
  try:
    raw = json.loads(text)
    return Result(
        ResultKey(raw["run_id"], raw["phase"], raw["model"], raw["pipeline"]),
        raw["status"],
        raw["started_at"],
        raw["finished_at"],
        raw.get("reason", ""),
        raw.get("attempt", 1),
        raw.get("details", {}),
        tuple(Artifact(**a) for a in raw.get("artifacts", ())),
    )
  except (KeyError, TypeError) as exc:
    raise ValueError(f"Invalid result JSON: {exc}") from exc
