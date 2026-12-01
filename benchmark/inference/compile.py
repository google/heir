"""Compilation phase for the inference benchmark."""

from collections.abc import Callable
import datetime
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from benchmark.inference import _common
from benchmark.inference import export
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_ATTEMPTS = 3
FAILURE_KINDS = frozenset({"error", "crash", "timeout", "oom"})
TOOL_OUTPUT_EXT = {
    "heir-opt": ".mlir",
    "mlir-opt": ".mlir",
    "mlir-translate": ".ll",
    "llc": ".o",
}

_ERROR_MARKERS = (
    "error:",
    "llvm error:",
    "assertion ",
    "assertion failed",
    "check failed",
    "segmentation fault",
    "fatal:",
)
_NOISE_PREFIXES = (
    "warning: logging before initgoogle()",
    "pass manager with ",
)
_OOM_MARKERS = ("std::bad_alloc", "cannot allocate memory", "out of memory")
_CRASH_MARKERS = (
    "Segmentation fault",
    "Assertion ",
    "assertion failed",
    "Check failed",
    "SIGSEGV",
    "SIGABRT",
    "PLEASE submit a bug report",
)
_NORM_RULES = (
    (re.compile(r"/(?:[A-Za-z0-9_@.+~-]+/)+[A-Za-z0-9_@.+~-]*"), "<PATH>"),
    (re.compile(r"\b[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){2,}"), "<PATH>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(?<![A-Za-z0-9_])%[A-Za-z0-9_.-]+"), "<SSA>"),
    (re.compile(r":\d+:\d+"), ":<N>:<N>"),
    (re.compile(r"\b\d+\b"), "<N>"),
)


def compute_pipeline_hash(pipeline: registry.Pipeline) -> str:
  payload = [[s.tool, list(s.flags)] for s in pipeline.steps]
  return hashlib.sha256(
      json.dumps(payload, separators=(",", ":")).encode("utf-8")
  ).hexdigest()[:16]


def normalize_error_line(line: str) -> str:
  text = _common.sanitize_line(line)
  for pat, repl in _NORM_RULES:
    text = pat.sub(repl, text)
  return text


def compute_failure_signature(
    stage: str, pass_name: str | None, first_error_line: str
) -> str:
  payload = [stage, pass_name or "", normalize_error_line(first_error_line)]
  return hashlib.sha256(
      json.dumps(payload, separators=(",", ":")).encode("utf-8")
  ).hexdigest()[:16]


def extract_first_error_line(stderr_text: str) -> str:
  first = ""
  fallback = ""
  for raw in stderr_text.splitlines():
    if line := _common.sanitize_line(raw):
      low = line.lower()
      fallback = fallback or line
      if not first and not low.startswith(_NOISE_PREFIXES):
        first = line
      if any(m in low for m in _ERROR_MARKERS):
        first = line
        break
  chosen = first or fallback
  return (chosen[:253].rstrip() + "...") if len(chosen) > 256 else chosen


def classify_failure(
    returncode: int, stderr_text: str, *, timed_out: bool = False
) -> str:
  if timed_out:
    return "timeout"
  low = stderr_text.lower()
  if returncode in (-signal.SIGKILL, 128 + signal.SIGKILL) or any(
      m in low for m in _OOM_MARKERS
  ):
    return "oom"
  if (
      returncode < 0
      or returncode > 128
      or any(m in stderr_text for m in _CRASH_MARKERS)
  ):
    return "crash"
  return "error"


def compile_dir_for(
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
  return result_store.root / "runs" / run_id / model_id / pipeline_id


def is_safe_tool_name(tool: str) -> bool:
  return (
      isinstance(tool, str)
      and "/" not in tool
      and "\\" not in tool
      and registry.is_safe_relative_path(tool)
  )


def load_verified_export(
    result_store: store.ResultStore, run_id: str, model: registry.Model
) -> tuple[str, pathlib.Path | None, str | None, dict[str, Any]]:
  try:
    exp = result_store.read(records.ResultKey(run_id, "export", model.id))
  except records.RecordError as exc:
    return "not_run", None, f"Export unreadable: {exc}", {}
  if exp is None or exp.status != "ok":
    return (
        "not_run",
        None,
        f"Export missing or status={exp.status if exp else 'missing'!r}",
        {},
    )
  ekey = exp.details.get("export_key")
  if not isinstance(ekey, str) or not re.fullmatch(r"[0-9a-f]{16}", ekey):
    return (
        "infra_error",
        None,
        f"Export missing valid export_key for {model.id}",
        {},
    )
  edir = export.export_dir_for(result_store, model.id, ekey)
  mlir = edir / "model.mlir"
  try:
    mf = export.load_export_manifest(edir)
  except (OSError, records.RecordError) as exc:
    return (
        "infra_error",
        None,
        f"Export manifest invalid: {exc}",
        {"export_key": ekey},
    )
  if (mf.model_id, mf.model_revision, mf.export_key) != (
      model.id,
      model.source.revision,
      ekey,
  ) or not mlir.is_file():
    return (
        "infra_error",
        None,
        f"Exported MLIR/manifest mismatch or missing for {model.id}",
        {"export_key": ekey},
    )
  return "ok", mlir, None, {"export_key": ekey, "mlir_sha256": mf.mlir_sha256}


def run_tool_process(
    argv: list[str],
    stdout_path: pathlib.Path,
    stderr_path: pathlib.Path,
    timeout_s: float,
    *,
    cwd: pathlib.Path | None = None,
) -> tuple[int, bool, float, float, int]:
  step_start = time.monotonic()
  with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
    proc = subprocess.Popen(
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=out_f,
        stderr=err_f,
        cwd=cwd,
        start_new_session=True,
    )
    lock, reaped, timed_out = threading.Lock(), False, False

    def _on_timeout() -> None:
      nonlocal timed_out
      with lock:
        if not reaped:
          timed_out = True
          try:
            os.killpg(proc.pid, signal.SIGKILL)
          except ProcessLookupError:
            pass

    timer = threading.Timer(timeout_s, _on_timeout)
    timer.daemon = True
    timer.start()
    try:
      os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
      with lock:
        timer.cancel()
        reaped = True
        _, raw_status, rusage = os.wait4(proc.pid, 0)
    finally:
      timer.cancel()
      with lock:
        already, reaped = reaped, True
      if not already:
        try:
          os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        try:
          _, cs, _ = os.wait4(proc.pid, 0)
          proc.returncode = os.waitstatus_to_exitcode(cs)
        except ChildProcessError:
          proc.returncode = proc.returncode or -signal.SIGKILL

  rc = os.waitstatus_to_exitcode(raw_status)
  proc.returncode = rc
  wall_s = round(max(0.0, time.monotonic() - step_start), 6)
  cpu_s = round(max(0.0, float(rusage.ru_utime) + float(rusage.ru_stime)), 6)
  rss = max(
      0, int(rusage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
  )
  return rc, timed_out, wall_s, cpu_s, rss


def compile_model_pipeline(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    pipeline_id: str,
    *,
    tools_dir: str | os.PathLike[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    now: Callable[[], datetime.datetime] | None = None,
    attempt: int = 1,
) -> records.Result:
  if model_id not in reg.models or pipeline_id not in reg.pipelines:
    raise KeyError(f"Unknown model/pipeline: {model_id!r}/{pipeline_id!r}")
  if timeout_s <= 0:
    raise ValueError("timeout_s must be positive")
  now_fn, model, pipe = (
      now or _common.utc_now,
      reg.models[model_id],
      reg.pipelines[pipeline_id],
  )
  key = records.ResultKey(run_id, "compile", model_id, pipeline_id)
  cdir = compile_dir_for(result_store, run_id, model_id, pipeline_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {
      "stage": "compile:precheck",
      "pipeline_hash": compute_pipeline_hash(pipe),
      "model_revision": model.source.revision,
      "steps": [],
      "cpu_time_s": 0.0,
      "peak_rss_bytes": 0,
  }
  produced: list[pathlib.Path] = []
  status, reason = "ok", ""

  pre_st, mlir_p, pre_msg, extra = load_verified_export(
      result_store, run_id, model
  )
  details.update(extra)
  tool_paths = []
  for s in pipe.steps:
    if not is_safe_tool_name(s.tool):
      raise records.RecordError(f"Unsafe tool name: {s.tool!r}")
    tool_paths.append(pathlib.Path(tools_dir) / s.tool)
  missing = next(
      (p for p in tool_paths if not p.is_file() or not os.access(p, os.X_OK)),
      None,
  )

  if pre_st != "ok" or mlir_p is None:
    status, reason = pre_st, _common.sanitize_line(
        pre_msg or "compile precheck failed"
    )
  elif missing is not None:
    status, reason = "infra_error", _common.sanitize_line(
        f"Compiler tool missing: {missing}"
    )
  else:
    cdir.mkdir(parents=True, exist_ok=True)
    deadline, cur_in, total_cpu, max_rss, steps = (
        start_mono + timeout_s,
        mlir_p,
        0.0,
        0,
        [],
    )
    for idx, (step, tpath) in enumerate(zip(pipe.steps, tool_paths)):
      stem = f"step_{idx:02d}_{step.tool}"
      out_p = cdir / f"{stem}{TOOL_OUTPUT_EXT.get(step.tool, '.out')}"
      so_p, se_p = cdir / f"{stem}.stdout.log", cdir / f"{stem}.stderr.log"
      out_p.unlink(missing_ok=True)
      rem, stage = (
          deadline - time.monotonic(),
          f"compile:step_{idx}:{step.tool}",
      )
      if rem <= 0:
        so_p.write_bytes(b"")
        se_p.write_bytes(b"")
        rc, tout, swall, scpu, srss = -signal.SIGKILL, True, 0.0, 0.0, 0
      else:
        try:
          rc, tout, swall, scpu, srss = run_tool_process(
              [str(tpath), *step.flags, str(cur_in), "-o", str(out_p)],
              so_p,
              se_p,
              rem,
          )
        except OSError as exc:
          produced.extend([so_p, se_p])
          status, reason = "infra_error", _common.sanitize_line(
              f"Step {idx} ({step.tool}) launch failed: {exc}"
          )
          details.update({
              "stage": stage,
              "failed_step_index": idx,
              "failed_tool": step.tool,
          })
          break
      total_cpu, max_rss = total_cpu + scpu, max(max_rss, srss)
      produced.extend([so_p, se_p] + ([out_p] if out_p.is_file() else []))
      se_txt = se_p.read_text(encoding="utf-8", errors="replace")
      ok = rc == 0 and not tout and out_p.is_file()
      steps.append({
          "index": idx,
          "tool": step.tool,
          "flags": list(step.flags),
          "status": "ok" if ok else ("timed_out" if tout else "failed"),
          "returncode": rc,
          "wall_time_s": swall,
          "cpu_time_s": scpu,
          "peak_rss_bytes": srss,
      })
      if ok:
        cur_in = out_p
        continue
      fkind = (
          "timeout" if tout else classify_failure(rc if rc != 0 else 1, se_txt)
      )
      status, ferr = (
          "timed_out" if tout else "failed"
      ), extract_first_error_line(se_txt)
      base = (
          f"Step {idx} ({step.tool}) timed out after {timeout_s}s"
          if tout
          else (
              f"Step {idx} ({step.tool}) produced no {out_p.name}"
              if rc == 0
              else f"Step {idx} ({step.tool}) failed ({fkind}, rc={rc})"
          )
      )
      reason = _common.sanitize_line(f"{base}: {ferr}" if ferr else base)
      details.update({
          "stage": stage,
          "failed_step_index": idx,
          "failed_tool": step.tool,
          "failure_kind": fkind,
          "first_error_line": ferr,
          "signature": compute_failure_signature(stage, None, ferr),
      })
      break
    else:
      details["stage"] = "compile:done"
    details.update({
        "steps": steps,
        "cpu_time_s": round(total_cpu, 6),
        "peak_rss_bytes": max_rss,
    })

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


def compile_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    tools_dir: str | os.PathLike[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    now: Callable[[], datetime.datetime] | None = None,
) -> dict[tuple[str, str], records.Result]:
  if not records.is_valid_run_id(run_id):
    raise records.RecordError(f"run_id: invalid {run_id!r}")
  items = [
      (
          (mid, pid),
          records.ResultKey(run_id, "compile", mid, pid),
          lambda att, m=mid, p=pid: compile_model_pipeline(
              result_store,
              run_id,
              reg,
              m,
              p,
              tools_dir=tools_dir,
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
