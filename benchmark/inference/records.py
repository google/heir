"""Result records and JSON serialization for the inference benchmark."""

from collections.abc import Mapping
import dataclasses
import datetime
import json
import re
from typing import Any

from benchmark.inference import registry

SCHEMA_VERSION = 1
STATUSES = ("ok", "failed", "timed_out", "not_run", "superseded", "infra_error")
RUN_PHASES = ("build",)
MODEL_PHASES = ("fetch", "baseline", "export")
PIPELINE_PHASES = ("compile", "diagnose", "gpu_run", "cpu_accuracy")
PHASES = RUN_PHASES + MODEL_PHASES + PIPELINE_PHASES

_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RUN_ID_RE = re.compile(r"([0-9]{8}T[0-9]{6}Z)_([0-9a-f]{40})")
_UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_BAD = frozenset({"\u0085", "\u2028", "\u2029"})


class RecordError(ValueError):
  """Raised when a benchmark result record or identifier is invalid."""


def _parse_utc(val: Any, field: str) -> datetime.datetime:
  if not isinstance(val, str) or not _UTC_RE.fullmatch(val):
    raise RecordError(f"{field}: bad UTC format")
  try:
    return datetime.datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=datetime.timezone.utc
    )
  except ValueError as exc:
    raise RecordError(f"{field}: {exc}") from exc


def make_run_id(started: datetime.datetime, commit: str) -> str:
  if (
      not isinstance(started, datetime.datetime)
      or not started.tzinfo
      or started.utcoffset() is None
  ):
    raise RecordError("started: must be tz-aware datetime")
  if not isinstance(commit, str) or not _HEX40_RE.fullmatch(commit):
    raise RecordError("commit: must be 40-char lowercase hex")
  utc = started.astimezone(datetime.timezone.utc)
  rid = f"{utc:%Y%m%dT%H%M%SZ}_{commit}"
  if utc.year < 1000 or not is_valid_run_id(rid):
    raise RecordError(f"invalid run_id {rid!r}")
  return rid


def is_valid_run_id(value: Any) -> bool:
  if not isinstance(value, str) or not (m := _RUN_ID_RE.fullmatch(value)):
    return False
  try:
    datetime.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ")
    return True
  except ValueError:
    return False


@dataclasses.dataclass(frozen=True)
class ResultKey:
  run_id: str
  phase: str
  model: str | None = None
  pipeline: str | None = None

  def __post_init__(self) -> None:
    if not is_valid_run_id(self.run_id) or self.phase not in PHASES:
      raise RecordError(f"invalid key: {self.run_id!r}, {self.phase!r}")
    if self.phase in RUN_PHASES and (
        self.model is not None or self.pipeline is not None
    ):
      raise RecordError(f"phase {self.phase!r} forbids model/pipeline")
    if self.phase not in RUN_PHASES and not registry.is_valid_id(self.model):
      raise RecordError(f"invalid model {self.model!r}")
    if self.phase in MODEL_PHASES and self.pipeline is not None:
      raise RecordError(f"phase {self.phase!r} forbids pipeline")
    if self.phase in PIPELINE_PHASES and not registry.is_valid_id(
        self.pipeline
    ):
      raise RecordError(f"invalid pipeline {self.pipeline!r}")


@dataclasses.dataclass(frozen=True)
class Artifact:
  path: str
  sha256: str
  size: int

  def __post_init__(self) -> None:
    bad_sz = (
        isinstance(self.size, bool)
        or not isinstance(self.size, int)
        or self.size < 0
    )
    if (
        not registry.is_safe_relative_path(self.path)
        or not isinstance(self.sha256, str)
        or not _SHA256_RE.fullmatch(self.sha256)
        or bad_sz
    ):
      raise RecordError(f"invalid artifact: {self.path!r}")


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
    if not isinstance(self.key, ResultKey) or self.status not in STATUSES:
      raise RecordError("invalid key or status")
    if not isinstance(self.reason, str) or any(
        ord(c) < 32 or ord(c) == 127 or c in _BAD for c in self.reason
    ):
      raise RecordError("reason: invalid string")
    if (self.status == "ok" and self.reason) or (
        self.status != "ok" and not self.reason.strip()
    ):
      raise RecordError(f"reason invalid for {self.status!r}")
    if _parse_utc(self.finished_at, "finished_at") < _parse_utc(
        self.started_at, "started_at"
    ):
      raise RecordError("finished_at < started_at")
    if (
        isinstance(self.attempt, bool)
        or not isinstance(self.attempt, int)
        or self.attempt < 1
    ):
      raise RecordError("attempt: must be int >= 1")
    if not isinstance(self.details, Mapping):
      raise RecordError("details: must be Mapping")
    object.__setattr__(self, "details", dict(self.details))
    if (
        not isinstance(self.artifacts, tuple)
        or any(not isinstance(a, Artifact) for a in self.artifacts)
        or len({a.path for a in self.artifacts}) != len(self.artifacts)
    ):
      raise RecordError("artifacts: invalid")


def result_to_json(result: Result) -> str:
  return (
      json.dumps(
          {
              "schema_version": SCHEMA_VERSION,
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
    if (
        not isinstance(raw, dict)
        or isinstance(raw.get("schema_version"), bool)
        or raw.get("schema_version") != SCHEMA_VERSION
        or not isinstance(raw.get("artifacts"), list)
    ):
      raise RecordError("invalid result JSON")
    return Result(
        ResultKey(raw["run_id"], raw["phase"], raw["model"], raw["pipeline"]),
        raw["status"],
        raw["started_at"],
        raw["finished_at"],
        raw["reason"],
        raw["attempt"],
        raw["details"],
        tuple(Artifact(**a) for a in raw["artifacts"]),
    )
  except RecordError:
    raise
  except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
    raise RecordError(f"Invalid result JSON: {exc}") from exc
