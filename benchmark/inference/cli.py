"""Command-line entry point for the HEIR inference benchmark pipeline."""

import argparse
from collections.abc import Callable, Mapping, Sequence
import contextlib
import datetime
import math
import pathlib
import re
import sys
from typing import Any, TextIO

from benchmark.inference import _common
from benchmark.inference import baseline
from benchmark.inference import compile as compile_phase
from benchmark.inference import cpu_accuracy
from benchmark.inference import diagnose
from benchmark.inference import export
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import site
from benchmark.inference import store

PHASES = (
    "fetch",
    "baseline",
    "export",
    "compile",
    "diagnose",
    "cpu_accuracy",
    "site",
    "all",
)
_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
      prog="inference_ci", description="Run HEIR inference benchmark."
  )
  p.add_argument("--phase", required=True, choices=PHASES)
  p.add_argument("--store", required=True)
  p.add_argument("--registry", default=None)
  rg = p.add_mutually_exclusive_group()
  rg.add_argument("--run-id", default=None)
  rg.add_argument("--commit", default=None)
  p.add_argument("--tools-dir", default=None)
  p.add_argument(
      "--timeout-s", type=float, default=compile_phase.DEFAULT_TIMEOUT_S
  )
  p.add_argument(
      "--max-attempts", type=int, default=compile_phase.DEFAULT_MAX_ATTEMPTS
  )
  p.add_argument("--runner-runs", type=int, default=cpu_accuracy.DEFAULT_RUNS)
  p.add_argument(
      "--baseline-max-samples",
      type=int,
      default=baseline.DEFAULT_MAX_SAMPLES,
  )
  p.add_argument("--force-diagnose", action="store_true")
  p.add_argument("--hf-base-url", default=fetch.DEFAULT_BASE_URL)
  p.add_argument("--max-predecessors", type=int, default=None)
  p.add_argument("--elide-elements-larger-than", type=int, default=None)
  p.add_argument("--max-model-dump-bytes", type=int, default=None)
  p.add_argument("--max-run-dump-bytes", type=int, default=None)
  p.add_argument("--site-output", default=None)
  return p


def _fmt(results: Mapping[Any, records.Result]) -> str:
  c: dict[str, int] = {}
  for r in results.values():
    c[r.status] = c.get(r.status, 0) + 1
  return " ".join(
      [f"total={len(results)}"]
      + [f"{s}={c[s]}" for s in records.STATUSES if c.get(s, 0)]
  )


def main(
    argv: Sequence[str] | None = None,
    *,
    baseline_runner: baseline.BaselineRunner | None = None,
    exporter: export.Exporter | None = None,
    runner_cmd: Sequence[str] | None = None,
    now: Callable[[], datetime.datetime] | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
  out_s, err_s = out or sys.stdout, err or sys.stderr
  parser = build_parser()
  try:
    with contextlib.redirect_stdout(out_s), contextlib.redirect_stderr(err_s):
      a = parser.parse_args(list(argv) if argv is not None else None)
      if not a.store.strip():
        parser.error("--store must be non-empty")
      if a.run_id is not None and not records.is_valid_run_id(a.run_id):
        parser.error(f"invalid --run-id {a.run_id!r}")
      if a.commit is not None and not _COMMIT_RE.fullmatch(a.commit):
        parser.error(f"invalid --commit {a.commit!r}")
      if a.phase != "site" and a.run_id is None and a.commit is None:
        parser.error(f"--run-id or --commit required for --phase={a.phase}")
      if a.phase in ("compile", "diagnose", "all") and not a.tools_dir:
        parser.error(f"--tools-dir required for --phase={a.phase}")
      if a.site_output is not None and a.phase not in ("site", "all"):
        parser.error("--site-output only valid with --phase=site or all")
      if (
          not math.isfinite(a.timeout_s)
          or a.timeout_s <= 0
          or a.max_attempts < 1
          or a.runner_runs < 1
          or a.baseline_max_samples < 0
      ):
        parser.error(
            "invalid --timeout-s, --max-attempts, --runner-runs, or"
            " --baseline-max-samples"
        )
      d = diagnose.DEFAULT_DUMP_POLICY
      try:
        policy = diagnose.DumpPolicy(
            d.max_predecessors
            if a.max_predecessors is None
            else a.max_predecessors,
            d.elide_elements_larger_than
            if a.elide_elements_larger_than is None
            else a.elide_elements_larger_than,
            d.max_model_bytes
            if a.max_model_dump_bytes is None
            else a.max_model_dump_bytes,
            d.max_run_bytes
            if a.max_run_dump_bytes is None
            else a.max_run_dump_bytes,
        )
      except ValueError as exc:
        parser.error(str(exc))
      reg_p = (
          pathlib.Path(a.registry)
          if a.registry
          else registry.DEFAULT_REGISTRY_PATH
      )
      try:
        reg = registry.load_registry(reg_p)
      except (registry.RegistryError, OSError, UnicodeDecodeError) as exc:
        parser.error(f"failed to load registry {reg_p}: {exc}")
  except SystemExit as exc:
    return (
        0
        if exc.code is None
        else (exc.code if isinstance(exc.code, int) else 2)
    )

  now_fn = now or _common.utc_now
  rid = a.run_id or (
      records.make_run_id(now_fn(), a.commit.ljust(40, "0"))
      if a.commit
      else None
  )
  rs = store.ResultStore(a.store)
  has_cpu = any(
      reg.pipelines[pid].run == "cpu"
      for m in reg.models.values()
      for pid in m.pipelines
  )
  if a.phase == "all":
    phases = ("fetch", "baseline", "export", "compile", "diagnose")
    if has_cpu:
      phases += ("cpu_accuracy",)
    phases += ("site",)
  else:
    phases = (a.phase,)
  try:
    for ph in phases:
      if ph == "site":
        print(
            "site:"
            f" path={site.generate_site(rs, reg, now=now_fn, output_path=a.site_output)}",
            file=out_s,
        )
        continue
      assert rid is not None
      if ph == "fetch":
        res = fetch.fetch_all(
            rs,
            rid,
            reg,
            base_url=a.hf_base_url,
            timeout_s=a.timeout_s,
            max_attempts=a.max_attempts,
            clock=now_fn,
        )
      elif ph == "baseline":
        res = baseline.baseline_all(
            rs,
            rid,
            reg,
            runner=baseline_runner,
            max_samples=(
                None if a.baseline_max_samples == 0 else a.baseline_max_samples
            ),
            max_attempts=a.max_attempts,
            now=now_fn,
        )
      elif ph == "export":
        res = export.export_all(
            rs,
            rid,
            reg,
            exporter=exporter,
            max_attempts=a.max_attempts,
            now=now_fn,
        )
      elif ph == "compile":
        res = compile_phase.compile_all(
            rs,
            rid,
            reg,
            tools_dir=a.tools_dir,
            timeout_s=a.timeout_s,
            max_attempts=a.max_attempts,
            now=now_fn,
        )
      elif ph == "diagnose":
        res = diagnose.diagnose_all(
            rs,
            rid,
            reg,
            tools_dir=a.tools_dir,
            policy=policy,
            timeout_s=a.timeout_s,
            force=a.force_diagnose,
            max_attempts=a.max_attempts,
            now=now_fn,
        )
      else:
        res = cpu_accuracy.run_cpu_accuracy_all(
            rs,
            rid,
            reg,
            runner_cmd=runner_cmd,
            runs=a.runner_runs,
            timeout_s=a.timeout_s,
            max_attempts=a.max_attempts,
            now=now_fn,
        )
      print(f"{ph} ({rid}): {_fmt(res)}", file=out_s)
  except (
      store.ResultExistsError,
      records.RecordError,
      OSError,
      ValueError,
  ) as exc:
    print(f"Fatal error: {exc}", file=err_s)
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
