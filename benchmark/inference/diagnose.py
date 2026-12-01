"""Diagnose phase and IR dump retention policy for the inference benchmark."""

from collections.abc import Callable, Sequence
import dataclasses
import datetime
import json
import os
import pathlib
import posixpath
import re
import shutil
import time
from typing import Any

from benchmark.inference import _common
from benchmark.inference import compile as compile_phase
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

MLIR_OPT_TOOLS = frozenset({"heir-opt", "mlir-opt"})
DEFAULT_MAX_ATTEMPTS = 3
_PASS_MGR_RE = re.compile(
    r"^[ \t]*Pass Manager with \d+ pass(?:es)?:[ \t]*$", re.MULTILINE
)
_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.$-]*")
_DUMP_RE = re.compile(r"((?:\d+_)+)([^/\\]+)\.mlir")


@dataclasses.dataclass(frozen=True)
class DumpPolicy:
  max_predecessors: int = 3
  elide_elements_larger_than: int = 100
  max_model_bytes: int = 50 * 1024 * 1024
  max_run_bytes: int = 200 * 1024 * 1024

  def __post_init__(self) -> None:
    for name in (
        "max_predecessors",
        "elide_elements_larger_than",
        "max_model_bytes",
        "max_run_bytes",
    ):
      v = getattr(self, name)
      if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{name}: must be int >= 0")


DEFAULT_DUMP_POLICY = DumpPolicy()


@dataclasses.dataclass(frozen=True)
class IrDump:
  path: pathlib.Path
  rel_path: str
  sequence: tuple[int, ...]
  pass_name: str
  size_bytes: int


def parse_pass_pipeline(text: str) -> tuple[str, ...]:
  if not isinstance(text, str) or not text.strip():
    return ()
  hdr = _PASS_MGR_RE.search(text)
  body = text[hdr.end() :] if hdr else text
  out, i, n, pd, bd, q = [], 0, len(body), 0, 0, None
  while i < n:
    ch = body[i]
    if bd > 0:
      if q:
        i += 2 if ch == "\\" else 1
        q = None if ch == q and body[i - 2 : i] != "\\\\" else q
      else:
        q = ch if ch in ('"', "'") else None
        bd += 1 if ch == "{" else (-1 if ch == "}" else 0)
        i += 1
      continue
    if ch == "{":
      bd, i = 1, i + 1
      continue
    pd += 1 if ch == "(" else (-1 if ch == ")" else 0)
    if pd < 0:
      return ()
    out.append(ch)
    i += 1
    if hdr and pd == 0 and ch == ")":
      break
  if bd != 0 or q is not None or pd != 0:
    return ()
  passes, prev, depth = [], "", 0
  for m in re.finditer(
      r"([A-Za-z0-9][A-Za-z0-9_.$-]*|\(|\)|,|\S)", "".join(out)
  ):
    tok = m.group(0)
    if tok == "(":
      if not passes or prev in ("(", ")", ","):
        return ()
      passes.pop()
      depth += 1
    elif tok == ")":
      if depth == 0 or prev in ("(", ",", ""):
        return ()
      depth -= 1
    elif tok == ",":
      if prev in ("(", ",", ""):
        return ()
    elif (prev and prev not in ("(", ",")) or not _IDENT_RE.fullmatch(tok):
      return ()
    else:
      passes.append(tok)
    prev = tok
  return tuple(passes) if passes and depth == 0 and prev != "," else ()


def discover_ir_dumps(dump_dir: pathlib.Path) -> list[IrDump]:
  if not dump_dir.is_dir():
    return []
  dumps = []
  for dp, _, fns in os.walk(dump_dir):
    for fn in fns:
      fp = pathlib.Path(dp) / fn
      if fp.is_file() and (m := _DUMP_RE.fullmatch(fn)):
        seq = tuple(int(p) for p in m.group(1).rstrip("_").split("_"))
        dumps.append(
            IrDump(
                fp,
                fp.relative_to(dump_dir).as_posix(),
                seq,
                m.group(2),
                fp.stat().st_size,
            )
        )
  return sorted(dumps, key=lambda d: (d.sequence, d.rel_path))


def prune_ir_dumps(
    dump_dir: pathlib.Path,
    dumps: Sequence[IrDump],
    policy: DumpPolicy,
    *,
    remaining_run_bytes: int | None = None,
) -> tuple[list[IrDump], bool]:
  ordered = sorted(dumps, key=lambda d: (d.sequence, d.rel_path))
  mk = 1 + policy.max_predecessors
  trunc = len(ordered) > mk
  drop, kept = (
      (list(ordered[:-mk]), list(ordered[-mk:]))
      if trunc
      else ([], list(ordered))
  )
  budget = (
      policy.max_model_bytes
      if remaining_run_bytes is None
      else min(policy.max_model_bytes, max(0, remaining_run_bytes))
  )
  total = sum(d.size_bytes for d in kept)
  while kept and total > budget:
    d = kept.pop(0)
    total -= d.size_bytes
    drop.append(d)
    trunc = True
  for d in drop:
    d.path.unlink(missing_ok=True)
  for dp, _, _ in os.walk(dump_dir, topdown=False):
    if (p := pathlib.Path(dp)) != dump_dir:
      try:
        p.rmdir()
      except OSError:
        pass
  return kept, trunc


def diagnose_dir_for(
    rs: store.ResultStore, run_id: str, model_id: str, pipeline_id: str
) -> pathlib.Path:
  return (
      compile_phase.compile_dir_for(rs, run_id, model_id, pipeline_id)
      / "diagnose"
  )


def _resolve_pass_index(
    pp: Sequence[str], dumps: Sequence[IrDump], pname: str | None
) -> int | None:
  if pname is None or not pp:
    return None
  occ = [i for i, n in enumerate(pp) if n == pname]
  if len(occ) <= 1:
    return occ[0] if occ else None
  pi, last = 0, -1
  for d in dumps:
    while pi < len(pp) and pp[pi] != d.pass_name:
      pi += 1
    if pi >= len(pp):
      return occ[0]
    last, pi = pi, pi + 1
  return last if pp[last] == pname else occ[0]


def diagnose_model_pipeline(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    pipeline_id: str,
    *,
    tools_dir: str | os.PathLike[str],
    policy: DumpPolicy = DEFAULT_DUMP_POLICY,
    timeout_s: float = compile_phase.DEFAULT_TIMEOUT_S,
    force: bool = False,
    remaining_run_bytes: int | None = None,
    now: Callable[[], datetime.datetime] | None = None,
    attempt: int = 1,
) -> records.Result:
  if model_id not in reg.models or pipeline_id not in reg.pipelines:
    raise KeyError(f"Unknown model/pipeline: {model_id!r}/{pipeline_id!r}")
  if timeout_s <= 0 or (
      remaining_run_bytes is not None
      and (isinstance(remaining_run_bytes, bool) or remaining_run_bytes < 0)
  ):
    raise ValueError("invalid timeout_s or remaining_run_bytes")

  now_fn, model, pipe = (
      now or _common.utc_now,
      reg.models[model_id],
      reg.pipelines[pipeline_id],
  )
  key = records.ResultKey(run_id, "diagnose", model_id, pipeline_id)
  diag_dir = diagnose_dir_for(result_store, run_id, model_id, pipeline_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {
      "stage": "diagnose:precheck",
      "elide_elements_larger_than": policy.elide_elements_larger_than,
      "dumps_discovered": 0,
      "dumps_kept": 0,
      "dumps_bytes": 0,
      "dumps_truncated": False,
      "cpu_time_s": 0.0,
      "peak_rss_bytes": 0,
  }
  produced: list[pathlib.Path] = []

  def _done(st: str, msg: str) -> records.Result:
    return _common.write_phase_result(
        result_store,
        key,
        st,
        _common.sanitize_line(msg),
        started_dt,
        start_mono,
        now_fn,
        attempt,
        details,
        _common.collect_artifacts(result_store.root, produced),
    )

  try:
    cr = result_store.read(
        records.ResultKey(run_id, "compile", model_id, pipeline_id)
    )
  except records.RecordError as exc:
    return _done("not_run", f"Compile unreadable: {exc}")
  if cr is None or cr.status not in ("ok", "failed", "timed_out"):
    return _done(
        "not_run", f"Compile status={cr.status if cr else 'missing'!r}"
    )
  if cr.status == "ok" and not force:
    return _done("not_run", "compile succeeded")
  idx = 0 if cr.status == "ok" else cr.details.get("failed_step_index")
  if (
      isinstance(idx, bool)
      or not isinstance(idx, int)
      or not (0 <= idx < len(pipe.steps))
  ):
    return _done("infra_error", "Missing valid failed_step_index")
  step = pipe.steps[idx]
  if not compile_phase.is_safe_tool_name(step.tool):
    raise records.RecordError(f"Unsafe tool: {step.tool!r}")
  stage = f"compile:step_{idx}:{step.tool}"
  details.update(
      {"target_step_index": idx, "target_tool": step.tool, "stage": stage}
  )
  if step.tool not in MLIR_OPT_TOOLS:
    return _done("not_run", f"Step {idx} ({step.tool}) not an MLIR opt tool")
  tpath = pathlib.Path(tools_dir) / step.tool
  if not tpath.is_file() or not os.access(tpath, os.X_OK):
    return _done("infra_error", f"Tool missing: {tpath}")
  if idx == 0:
    _, in_p, err, _ = compile_phase.load_verified_export(
        result_store, run_id, model
    )
  else:
    prev = pipe.steps[idx - 1]
    rel = posixpath.join(
        "runs",
        run_id,
        model_id,
        pipeline_id,
        f"step_{idx - 1:02d}_{prev.tool}{compile_phase.TOOL_OUTPUT_EXT.get(prev.tool, '.out')}",
    )
    in_p = (
        result_store.root / rel
        if any(a.path == rel for a in cr.artifacts)
        else None
    )
    err = (
        None
        if (in_p and in_p.is_file())
        else f"Missing step {idx - 1} input: {rel}"
    )
  if err or in_p is None:
    return _done("infra_error", err or "Diagnostic input missing")

  shutil.rmtree(diag_dir, ignore_errors=True)
  dump_dir = diag_dir / "ir_dumps"
  dump_dir.mkdir(parents=True, exist_ok=True)
  so_p, se_p, out_p, pj_p = (
      diag_dir / "diagnose.stdout.log",
      diag_dir / "diagnose.stderr.log",
      diag_dir / ".diagnose_output.mlir",
      diag_dir / "pass_pipeline.json",
  )
  argv = [
      str(tpath),
      *step.flags,
      "--dump-pass-pipeline",
      "--mlir-print-ir-before-all",
      f"--mlir-print-ir-tree-dir={dump_dir}",
      "--mlir-disable-threading",
      f"--mlir-elide-elementsattrs-if-larger={policy.elide_elements_larger_than}",
      f"--mlir-elide-resource-strings-if-larger={policy.elide_elements_larger_than}",
      str(in_p),
      "-o",
      str(out_p),
  ]
  try:
    rc, tout, _, scpu, srss = compile_phase.run_tool_process(
        argv, so_p, se_p, timeout_s
    )
  except OSError as exc:
    out_p.unlink(missing_ok=True)
    produced.extend([so_p, se_p])
    return _done("infra_error", f"Diagnose step {idx} launch failed: {exc}")

  out_p.unlink(missing_ok=True)
  se_txt = se_p.read_text(encoding="utf-8", errors="replace")
  pp, disc = parse_pass_pipeline(se_txt), discover_ir_dumps(dump_dir)
  if rc == 0 and not tout:
    repro, pname, pidx, fkind, ferr, sig, st, msg = (
        False,
        None,
        None,
        None,
        "",
        None,
        "ok",
        "",
    )
    details["note"] = "diagnostic run exited 0"
  else:
    repro, pname = True, (disc[-1].pass_name if disc else None)
    pidx = _resolve_pass_index(pp, disc, pname)
    fkind = "timeout" if tout else compile_phase.classify_failure(rc, se_txt)
    st, msg = ("timed_out" if tout else "ok"), (
        f"Diagnose step {idx} ({step.tool}) timed out" if tout else ""
    )
    ferr = compile_phase.extract_first_error_line(se_txt)
    sig = compile_phase.compute_failure_signature(stage, pname, ferr)
  kept, trunc = prune_ir_dumps(
      dump_dir, disc, policy, remaining_run_bytes=remaining_run_bytes
  )
  _common.atomic_write_text(
      pj_p,
      json.dumps(
          {
              "schema_version": 1,
              "model_id": model_id,
              "pipeline_id": pipeline_id,
              "step_index": idx,
              "tool": step.tool,
              "passes": list(pp),
              "pass_count": len(pp),
              "reproduced": repro,
              "attributed_pass": pname,
              "attributed_pass_index": pidx,
              "dumps_truncated": trunc,
              "kept_dumps": [
                  {
                      "path": d.rel_path,
                      "sequence": list(d.sequence),
                      "pass_name": d.pass_name,
                      "size_bytes": d.size_bytes,
                  }
                  for d in kept
              ],
          },
          sort_keys=True,
          indent=2,
      )
      + "\n",
  )
  details.update({
      "cpu_time_s": scpu,
      "peak_rss_bytes": srss,
      "dumps_discovered": len(disc),
      "pass_count": len(pp),
      "reproduced": repro,
      "pass_name": pname,
      "pass_index": pidx,
      "failure_kind": fkind,
      "first_error_line": ferr,
      "signature": sig,
      "dumps_kept": len(kept),
      "dumps_bytes": sum(d.size_bytes for d in kept),
      "dumps_truncated": trunc,
  })
  produced.extend([so_p, se_p, pj_p, *(d.path for d in kept)])
  return _done(st, msg)


def _dump_bytes(res: records.Result) -> int:
  return sum(a.size for a in res.artifacts if "/diagnose/ir_dumps/" in a.path)


def diagnose_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    tools_dir: str | os.PathLike[str],
    policy: DumpPolicy = DEFAULT_DUMP_POLICY,
    timeout_s: float = compile_phase.DEFAULT_TIMEOUT_S,
    force: bool = False,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    now: Callable[[], datetime.datetime] | None = None,
) -> dict[tuple[str, str], records.Result]:
  if not records.is_valid_run_id(run_id):
    raise records.RecordError(f"invalid run_id {run_id!r}")
  used = 0
  for mid, m in reg.models.items():
    for pid in m.pipelines:
      try:
        ex = result_store.read(records.ResultKey(run_id, "diagnose", mid, pid))
      except records.RecordError:
        ex = None
      if ex is not None and (
          ex.status != "infra_error" or ex.attempt >= max_attempts
      ):
        used += _dump_bytes(ex)

  def _run(mid: str, pid: str, att: int) -> records.Result:
    nonlocal used
    res = diagnose_model_pipeline(
        result_store,
        run_id,
        reg,
        mid,
        pid,
        tools_dir=tools_dir,
        policy=policy,
        timeout_s=timeout_s,
        force=force,
        remaining_run_bytes=max(0, policy.max_run_bytes - used),
        now=now,
        attempt=att,
    )
    used += _dump_bytes(res)
    return res

  items = [
      (
          (mid, pid),
          records.ResultKey(run_id, "diagnose", mid, pid),
          lambda att, m=mid, p=pid: _run(m, p, att),
      )
      for mid, m in reg.models.items()
      for pid in m.pipelines
  ]
  return _common.run_all_with_retries(result_store, items, max_attempts)
