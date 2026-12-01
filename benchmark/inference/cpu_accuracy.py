"""CPU accuracy and latency evaluation phase for the inference benchmark."""

from collections.abc import Callable, Sequence
import datetime
import json
import math
import os
import pathlib
import posixpath
import re
import shutil
import sys
import time
from typing import Any

from benchmark.inference import _common
from benchmark.inference import compile as compile_phase
from benchmark.inference import cpu_runner
from benchmark.inference import export
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RUNS = 1
_EXPORT_KEY_RE = re.compile(r"[0-9a-f]{16}")


def _is_int(v: Any) -> bool:
  return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
  return (
      isinstance(v, (int, float))
      and not isinstance(v, bool)
      and math.isfinite(float(v))
  )


def _ensure_no_symlink(root: pathlib.Path, path: pathlib.Path) -> None:
  root_r = root.resolve()
  cur = path
  while True:
    if cur.is_symlink():
      raise records.RecordError(f"Refusing symlink inside store: {cur}")
    if cur == root or cur == root_r or cur.parent == cur:
      break
    cur = cur.parent


def cpu_accuracy_dir_for(
    result_store: store.ResultStore,
    run_id: str,
    model_id: str,
    pipeline_id: str,
) -> pathlib.Path:
  if (
      not records.is_valid_run_id(run_id)
      or not registry.is_valid_id(model_id)
      or not registry.is_valid_id(pipeline_id)
  ):
    raise records.RecordError("invalid run_id, model_id, or pipeline_id")
  cdir = (
      result_store.root
      / "runs"
      / run_id
      / model_id
      / pipeline_id
      / "cpu_accuracy"
  )
  _ensure_no_symlink(result_store.root, cdir)
  return cdir


def verify_artifact_checksum(
    result_store: store.ResultStore, artifact: records.Artifact
) -> pathlib.Path:
  p = result_store.root / artifact.path
  _ensure_no_symlink(result_store.root, p)
  if not p.is_file():
    raise records.RecordError(f"Artifact missing on disk: {artifact.path}")
  sha, size = _common.sha256_file(p)
  if size != artifact.size or sha != artifact.sha256:
    raise records.RecordError(
        f"Artifact checksum/size mismatch: {artifact.path}"
    )
  return p


def _parse_report(path: pathlib.Path, *, need_err: bool) -> dict[str, Any]:
  raw = json.loads(
      path.read_text(encoding="utf-8"),
      parse_constant=lambda t: (_ for _ in ()).throw(
          ValueError(f"bad JSON {t}")
      ),
  )
  if not isinstance(raw, dict):
    raise ValueError("Runner report must be a JSON object")
  out: dict[str, Any] = {}
  for f in (
      "encrypt_time_s",
      "eval_time_s",
      "decrypt_time_s",
      "eval_time_min_s",
      "eval_time_max_s",
  ):
    if f not in raw or not _is_num(raw[f]) or float(raw[f]) < 0.0:
      raise ValueError(f"Invalid runner report field {f!r}")
    out[f] = float(raw[f])
  if (
      "peak_rss_bytes" not in raw
      or not _is_int(raw["peak_rss_bytes"])
      or raw["peak_rss_bytes"] < 0
  ):
    raise ValueError("Invalid runner report field 'peak_rss_bytes'")
  out["peak_rss_bytes"] = int(raw["peak_rss_bytes"])
  err = raw.get("max_abs_error")
  if err is None:
    if need_err:
      raise ValueError("Runner report missing 'max_abs_error'")
    out["max_abs_error"] = None
  elif not _is_num(err) or float(err) < 0.0:
    raise ValueError("Invalid runner report field 'max_abs_error'")
  else:
    out["max_abs_error"] = float(err)
  pred = raw.get("predicted_class")
  if pred is not None and not _is_int(pred):
    raise ValueError("Invalid runner report field 'predicted_class'")
  out["predicted_class"] = pred
  return out


def _resolve_runner_cmd(
    runner_cmd: Sequence[str] | None,
    runner_bin: str | os.PathLike[str] | None,
) -> tuple[list[str] | None, str | None]:
  if runner_cmd is not None:
    cmd = list(runner_cmd)
    return (cmd, None) if cmd else (None, "runner_cmd must be non-empty")
  if runner_bin is not None:
    rp = pathlib.Path(os.fspath(runner_bin))
    if not rp.is_file() or not os.access(rp, os.X_OK):
      return None, f"CPU runner binary missing or not executable: {rp}"
    return [str(rp)], None
  if sys.executable:
    rp = pathlib.Path(cpu_runner.__file__).resolve()
    if rp.is_file():
      return [sys.executable, str(rp)], None
  bin_p = pathlib.Path(cpu_runner.__file__).with_name("cpu_runner_bin")
  if bin_p.is_file() and os.access(bin_p, os.X_OK):
    return [str(bin_p)], None
  py_exe = shutil.which("python3") or shutil.which("python")
  rp = pathlib.Path(cpu_runner.__file__).resolve()
  if py_exe and rp.is_file():
    return [py_exe, str(rp)], None
  return None, f"CPU runner unavailable: {rp}"


def _precheck_and_paths(
    result_store: store.ResultStore,
    run_id: str,
    model: registry.Model,
    pipeline_id: str,
) -> tuple[str, str, dict[str, Any]]:
  ckey = records.ResultKey(run_id, "compile", model.id, pipeline_id)
  ekey = records.ResultKey(run_id, "export", model.id)
  try:
    cres = result_store.read(ckey)
    eres = result_store.read(ekey)
  except records.RecordError as exc:
    return "not_run", _common.sanitize_line(f"Result unreadable: {exc}"), {}
  if cres is None or cres.status != "ok":
    st = cres.status if cres else "missing"
    return "not_run", f"Compile {st} for {model.id}/{pipeline_id}", {}
  if eres is None or eres.status != "ok":
    st = eres.status if eres else "missing"
    return "not_run", f"Export {st} for {model.id}", {}

  so_art = next((a for a in cres.artifacts if a.path.endswith(".so")), None)
  mf_art = next(
      (
          a
          for a in cres.artifacts
          if posixpath.basename(a.path) == "interface_manifest.json"
      ),
      None,
  )
  if so_art is None or mf_art is None:
    return (
        "not_run",
        "Compile result missing .so or interface_manifest.json",
        {},
    )

  _ensure_no_symlink(result_store.root, result_store.root / so_art.path)
  _ensure_no_symlink(result_store.root, result_store.root / mf_art.path)
  try:
    so_p = verify_artifact_checksum(result_store, so_art)
    mf_p = verify_artifact_checksum(result_store, mf_art)
  except (records.RecordError, OSError) as exc:
    return "infra_error", _common.sanitize_line(str(exc)), {}

  raw_ek = eres.details.get("export_key")
  if not isinstance(raw_ek, str) or not _EXPORT_KEY_RE.fullmatch(raw_ek):
    return "infra_error", f"Export missing valid export_key for {model.id}", {}
  edir = export.export_dir_for(result_store, model.id, raw_ek)
  try:
    em = export.load_export_manifest(edir)
  except (OSError, records.RecordError) as exc:
    return (
        "infra_error",
        _common.sanitize_line(f"Export manifest invalid: {exc}"),
        {},
    )
  if (em.model_id, em.model_revision, em.export_key) != (
      model.id,
      model.source.revision,
      raw_ek,
  ):
    return (
        "infra_error",
        f"Export manifest metadata mismatch for {model.id}",
        {},
    )
  if em.sample_input is None:
    return (
        "not_run",
        f"Export manifest has no sample_input.bin for {model.id}",
        {},
    )

  sample_paths: dict[str, Any] = {
      "so_p": so_p,
      "mf_p": mf_p,
      "so_sha256": so_art.sha256,
      "mf_sha256": mf_art.sha256,
      "calibrated": em.calibrated,
  }
  for name, sf in (("in_p", em.sample_input), ("out_p", em.sample_output)):
    if sf is None:
      sample_paths[name] = None
      continue
    sp = edir / sf.path
    _ensure_no_symlink(result_store.root, sp)
    if not sp.is_file():
      return "not_run", f"{sf.path} missing on disk", {}
    art = records.Artifact(
        sp.relative_to(result_store.root).as_posix(), sf.sha256, sf.size_bytes
    )
    try:
      sample_paths[name] = verify_artifact_checksum(result_store, art)
    except (records.RecordError, OSError) as exc:
      return "infra_error", _common.sanitize_line(str(exc)), {}
  return "ok", "", sample_paths


def run_cpu_accuracy(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    pipeline_id: str,
    *,
    runner_cmd: Sequence[str] | None = None,
    runner_bin: str | os.PathLike[str] | None = None,
    runs: int = DEFAULT_RUNS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    now: Callable[[], datetime.datetime] | None = None,
    attempt: int = 1,
) -> records.Result:
  if model_id not in reg.models or pipeline_id not in reg.pipelines:
    raise KeyError(f"Unknown model/pipeline: {model_id!r}/{pipeline_id!r}")
  if (
      not _is_int(runs)
      or runs < 1
      or not _is_num(timeout_s)
      or float(timeout_s) <= 0.0
  ):
    raise ValueError("runs must be >= 1 and timeout_s must be > 0")
  now_fn, model, pipe = (
      now or _common.utc_now,
      reg.models[model_id],
      reg.pipelines[pipeline_id],
  )
  key = records.ResultKey(run_id, "cpu_accuracy", model_id, pipeline_id)
  cdir = cpu_accuracy_dir_for(result_store, run_id, model_id, pipeline_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {"stage": "cpu_accuracy:precheck", "runs": runs}
  produced: list[pathlib.Path] = []
  status, reason = "not_run", ""

  if pipe.run != "cpu":
    reason = "pipeline run mode is not cpu"
  else:
    st, msg, ctx = _precheck_and_paths(result_store, run_id, model, pipeline_id)
    if st != "ok":
      status, reason = st, msg
    else:
      details["calibrated"] = ctx["calibrated"]
      cmd_prefix, cmd_err = _resolve_runner_cmd(runner_cmd, runner_bin)
      if cmd_prefix is None:
        status, reason = "infra_error", _common.sanitize_line(
            cmd_err or "missing runner"
        )
      else:
        cdir.mkdir(parents=True, exist_ok=True)
        rep_p, so_p, se_p = (
            cdir / "report.json",
            cdir / "stdout.log",
            cdir / "stderr.log",
        )
        rep_p.unlink(missing_ok=True)
        details.update({
            "stage": "cpu_accuracy:run",
            "so_sha256": ctx["so_sha256"],
            "manifest_sha256": ctx["mf_sha256"],
        })
        argv = [
            *cmd_prefix,
            f"--so={ctx['so_p']}",
            f"--manifest={ctx['mf_p']}",
            f"--input={ctx['in_p']}",
            *(
                [f"--expected={ctx['out_p']}"]
                if ctx["out_p"] is not None
                else []
            ),
            f"--output-json={rep_p}",
            f"--runs={runs}",
        ]
        try:
          rc, tout, _, _, _ = compile_phase.run_tool_process(
              argv, so_p, se_p, timeout_s
          )
        except OSError as exc:
          produced.extend([so_p, se_p])
          status, reason = "infra_error", _common.sanitize_line(
              f"Runner launch failed: {exc}"
          )
        else:
          produced.extend([rep_p, so_p, se_p])
          se_txt = (
              se_p.read_text(encoding="utf-8", errors="replace")
              if se_p.is_file()
              else ""
          )
          ferr = compile_phase.extract_first_error_line(se_txt)
          if tout or rc != 0 or not rep_p.is_file():
            if tout:
              fkind, status, base = (
                  "timeout",
                  "timed_out",
                  f"CPU runner timed out after {timeout_s}s",
              )
            elif rc != 0:
              fkind = compile_phase.classify_failure(rc, se_txt)
              status = "failed"
              base = f"CPU runner failed ({fkind}, rc={rc})"
            else:
              fkind, status, base = (
                  "error",
                  "failed",
                  "CPU runner exited 0 without report.json",
              )
            details.update({
                "failure_kind": fkind,
                "first_error_line": ferr,
                "returncode": rc,
            })
            reason = _common.sanitize_line(f"{base}: {ferr}" if ferr else base)
          else:
            try:
              details.update(
                  _parse_report(rep_p, need_err=(ctx["out_p"] is not None))
              )
            except (
                OSError,
                UnicodeDecodeError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
              status = "failed"
              details.update({
                  "failure_kind": "error",
                  "first_error_line": ferr,
                  "returncode": rc,
              })
              reason = _common.sanitize_line(f"Invalid runner report: {exc}")
            else:
              status, reason, details["stage"] = "ok", "", "cpu_accuracy:done"

  return _common.write_phase_result(
      result_store,
      key,
      status,
      reason,
      started_dt,
      start_mono,
      now_fn,
      attempt,
      details,
      _common.collect_artifacts(result_store.root, produced),
  )


def run_cpu_accuracy_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    runner_cmd: Sequence[str] | None = None,
    runner_bin: str | os.PathLike[str] | None = None,
    runs: int = DEFAULT_RUNS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    now: Callable[[], datetime.datetime] | None = None,
) -> dict[tuple[str, str], records.Result]:
  if not records.is_valid_run_id(run_id):
    raise records.RecordError(f"run_id: invalid {run_id!r}")
  items = [
      (
          (mid, pid),
          records.ResultKey(run_id, "cpu_accuracy", mid, pid),
          lambda att, m=mid, p=pid: run_cpu_accuracy(
              result_store,
              run_id,
              reg,
              m,
              p,
              runner_cmd=runner_cmd,
              runner_bin=runner_bin,
              runs=runs,
              timeout_s=timeout_s,
              now=now,
              attempt=att,
          ),
      )
      for mid, m in reg.models.items()
      for pid in m.pipelines
  ]
  return _common.run_all_with_retries(
      result_store, items, max_attempts=max_attempts
  )
