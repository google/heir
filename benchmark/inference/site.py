"""Self-contained static HTML dashboard generator for the inference benchmark."""

from collections.abc import Callable, Mapping, Sequence
import datetime
import html
import json
import math
import os
import pathlib
import posixpath
import tempfile
from typing import Any
import zipfile

from benchmark.inference import _common
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

SCHEMA_VERSION = 1
_MAX_ZIP_ARTIFACT_BYTES = 20 * 1024 * 1024
_STDERR_MAX_LINES = 80
_STDERR_MAX_BYTES = 16 * 1024
STAGE_BUCKETS = (
    "compile_done",
    "compile_failed",
    "export",
    "fetch",
    "not_run",
)
_STAGE_COLORS = {
    "compile_done": "#16a34a",
    "compile_failed": "#dc2626",
    "export": "#d97706",
    "fetch": "#2563eb",
    "not_run": "#cbd5e1",
}
_LABELS = {
    "ok": "OK",
    "failed": "Failed",
    "timed_out": "Timed Out",
    "not_run": "Not Run",
    "infra_error": "Infra Error",
    "superseded": "Superseded",
}


def _h(v: Any) -> str:
  return html.escape(str(v), quote=True)


def _safe_json(payload: Any) -> str:
  raw = json.dumps(
      payload, sort_keys=True, separators=(",", ":"), allow_nan=False
  )
  return (
      raw.replace("&", "\\u0026")
      .replace("<", "\\u003c")
      .replace(">", "\\u003e")
      .replace("\u2028", "\\u2028")
      .replace("\u2029", "\\u2029")
  )


def site_path_for(result_store: store.ResultStore) -> pathlib.Path:
  return result_store.root / "site" / "index.html"


def _unavail_reason(
    has_runs: bool,
    fr: records.Result | None,
    er: records.Result | None,
    cr: records.Result | None,
    dr: records.Result | None,
    repro: bool | None,
    pname: str | None,
) -> str:
  if not has_runs:
    return "no runs recorded"
  if cr is None or cr.status == "not_run":
    if er and er.status not in ("ok", "not_run"):
      return f"export {er.status}: {er.reason}"
    if er is None or er.status == "not_run":
      return (
          "fetch not run"
          if (fr is None or fr.status == "not_run")
          else (
              f"fetch {fr.status}: {fr.reason}"
              if fr.status != "ok"
              else "export not run"
          )
      )
    return cr.reason if cr and cr.reason else "compile not run"
  if cr.status == "ok":
    return "compile succeeded"
  if cr.status in ("infra_error", "superseded"):
    return f"compile {cr.status}: {cr.reason}"
  if dr is None or dr.status == "not_run":
    return dr.reason if (dr and dr.reason) else "diagnose not run"
  if dr.status in ("failed", "infra_error", "timed_out", "superseded"):
    return f"diagnose {dr.status}: {dr.reason}"
  return (
      "did not reproduce"
      if repro is False
      else (
          "no IR dumps captured before failure" if repro and not pname else ""
      )
  )


def _artifact_kind_and_rank(path: str) -> tuple[str, int]:
  name = posixpath.basename(path)
  if name.endswith("stderr.log"):
    return "stderr", 0
  if name == "pass_pipeline.json":
    return "pass_pipeline", 1
  if name.endswith(".mlir"):
    return "mlir", 2
  if name.endswith("stdout.log"):
    return "stdout", 3
  return "other", 4


def _collect_pair_artifacts(
    cr: records.Result | None,
    dr: records.Result | None,
) -> list[dict[str, Any]]:
  seen: set[str] = set()
  items: list[tuple[int, dict[str, Any]]] = []
  for res in (cr, dr):
    if res is None:
      continue
    for a in res.artifacts:
      if a.path in seen:
        continue
      seen.add(a.path)
      kind, rank = _artifact_kind_and_rank(a.path)
      items.append((rank, {"path": a.path, "size": a.size, "kind": kind}))
  items.sort(key=lambda item: (item[0], item[1]["path"]))
  return [entry for _, entry in items]


def _build_pair_row(
    reg: registry.Registry,
    mid: str,
    pid: str,
    has_runs: bool,
    m_res: Mapping[tuple[str, str], records.Result],
    p_res: Mapping[tuple[str, str, str], records.Result],
    *,
    run_id: str | None = None,
    artifacts_expired: bool = False,
    store_root: pathlib.Path | None = None,
    include_details: bool = False,
) -> dict[str, Any]:
  model, pipe = reg.models[mid], reg.pipelines[pid]
  fr, br, er, cr, dr, ar = (
      m_res.get(("fetch", mid)),
      m_res.get(("baseline", mid)),
      m_res.get(("export", mid)),
      p_res.get(("compile", mid, pid)),
      p_res.get(("diagnose", mid, pid)),
      p_res.get(("cpu_accuracy", mid, pid)),
  )
  bd, cd, dd, ad = (
      br.details if br else {},
      cr.details if cr else {},
      dr.details if dr else {},
      ar.details if ar else {},
  )
  b_ok = br is not None and br.status == "ok"
  b_acc = _num(bd.get("accuracy")) if b_ok else None
  raw_cnt = bd.get("sample_count") if b_ok else None
  b_cnt = (
      raw_cnt
      if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool)
      else None
  )
  b_lat = _num(bd.get("latency_mean_s")) if b_ok else None
  if not has_runs:
    stage = "not_run"
  elif cr and cr.status != "not_run":
    stage = cd.get("stage") or (
        "compile:done" if cr.status == "ok" else "compile"
    )
  else:
    stage = (
        "export"
        if (er and er.status != "not_run")
        else ("fetch" if (fr and fr.status != "not_run") else "not_run")
    )

  repro = (
      dd.get("reproduced") if isinstance(dd.get("reproduced"), bool) else None
  )
  pcount = (
      dd.get("pass_count")
      if isinstance(dd.get("pass_count"), int)
      and not isinstance(dd.get("pass_count"), bool)
      else None
  )
  if repro:
    pname, pidx = dd.get("pass_name") or None, (
        dd.get("pass_index") if isinstance(dd.get("pass_index"), int) else None
    )
    fkind, ferr, sig = (
        dd.get("failure_kind") or cd.get("failure_kind"),
        dd.get("first_error_line") or cd.get("first_error_line", ""),
        dd.get("signature") or cd.get("signature"),
    )
  else:
    pname, pidx = None, None
    failed = cr is not None and cr.status in ("failed", "timed_out")
    fkind, ferr, sig = (
        (cd.get("failure_kind") if failed else None),
        (cd.get("first_error_line", "") if failed else ""),
        (cd.get("signature") if failed else None),
    )

  has_m = cr is not None and (
      cr.status in ("ok", "failed", "timed_out") or bool(cd.get("steps"))
  )
  def_r = "no runs recorded" if not has_runs else "not run"

  artifacts: list[dict[str, Any]] = []
  detail_page: str | None = None
  if include_details and run_id is not None:
    artifacts = _collect_pair_artifacts(cr, dr)
    failed_or_timed_out = (
        cr is not None and cr.status in ("failed", "timed_out")
    ) or (dr is not None and dr.status in ("failed", "timed_out"))
    has_disk_artifacts = store_root is not None and any(
        registry.is_safe_relative_path(a["path"])
        and not (store_root / a["path"]).is_symlink()
        and (store_root / a["path"]).is_file()
        for a in artifacts
    )
    if failed_or_timed_out or has_disk_artifacts:
      detail_page = f"details/{run_id}__{model.id}__{pipe.id}.html"

  return {
      "model_id": model.id,
      "model_repo": model.source.repo,
      "model_revision": model.source.revision,
      "model_license": model.license,
      "dataset_id": model.dataset,
      "pipeline_id": pipe.id,
      "pipeline_description": pipe.description,
      "status": cr.status if cr else "not_run",
      "stage_reached": stage,
      "phases": {
          n: (
              {"status": r.status, "reason": r.reason}
              if r
              else {"status": "not_run", "reason": def_r}
          )
          for n, r in (
              ("fetch", fr),
              ("baseline", br),
              ("export", er),
              ("compile", cr),
              ("diagnose", dr),
              ("cpu_accuracy", ar),
          )
      },
      "baseline_accuracy": b_acc,
      "baseline_sample_count": b_cnt,
      "baseline_latency_mean_s": b_lat,
      "cpu_run": {
          "status": ar.status if ar else "not_run",
          "reason": ar.reason if ar else def_r,
          "eval_time_s": ad.get("eval_time_s"),
          "max_abs_error": ad.get("max_abs_error"),
          "predicted_class": ad.get("predicted_class"),
          "calibrated": ad.get("calibrated"),
      },
      "failing_pass": {
          "pass_name": pname,
          "pass_index": pidx,
          "pass_count": pcount,
          "reproduced": repro,
      },
      "failure_kind": fkind or None,
      "first_error_line": ferr or "",
      "signature": sig or None,
      "compile_wall_time_s": cd.get("wall_time_s") if has_m else None,
      "compile_cpu_time_s": cd.get("cpu_time_s") if has_m else None,
      "compile_peak_rss_bytes": cd.get("peak_rss_bytes") if has_m else None,
      "unavailable_reason": _unavail_reason(
          has_runs, fr, er, cr, dr, repro, pname
      ),
      "run_id": run_id if include_details else None,
      "artifacts_expired": artifacts_expired if include_details else False,
      "detail_page": detail_page,
      "artifacts": artifacts,
  }


def build_site_data(
    result_store: store.ResultStore,
    reg: registry.Registry,
    *,
    generated_at: datetime.datetime | None = None,
    artifact_retention_days: int = 90,
) -> dict[str, Any]:
  gen_dt = generated_at or _common.utc_now()
  gen_date = gen_dt.astimezone(datetime.timezone.utc).date()
  run_ids = result_store.list_runs()
  latest_id = run_ids[-1] if run_ids else None
  pairs = sorted(
      (mid, pid) for mid, m in reg.models.items() for pid in m.pipelines
  )
  runs_sum, probs, sigs, latest_rows = [], [], {}, []
  timelines = {
      f"{mid}::{pid}": {"model_id": mid, "pipeline_id": pid, "points": []}
      for mid, pid in pairs
  }
  prev_commit: str | None = None
  last_ck: dict[tuple[str, str], dict[str, Any] | None] = {
      p: None for p in pairs
  }

  for rid in run_ids:
    run_d = datetime.datetime.strptime(rid[:16], "%Y%m%dT%H%M%SZ").date()
    commit, expired = (
        rid[17:],
        (gen_date - run_d).days > artifact_retention_days,
    )
    commit_range = f"{prev_commit}..{commit}" if prev_commit else None
    r_res, r_probs = result_store.load_run(rid)
    probs.extend(r_probs)
    mr = {
        (r.key.phase, r.key.model): r
        for r in r_res
        if r.key.phase in records.MODEL_PHASES and r.key.model
    }
    pr = {
        (r.key.phase, r.key.model, r.key.pipeline): r
        for r in r_res
        if r.key.phase in records.PIPELINE_PHASES
        and r.key.model
        and r.key.pipeline
    }
    counts = {st: 0 for st in records.STATUSES}
    stage_counts = {b: 0 for b in STAGE_BUCKETS}
    for mid, pid in pairs:
      is_latest = rid == latest_id
      row = _build_pair_row(
          reg,
          mid,
          pid,
          True,
          mr,
          pr,
          run_id=rid,
          artifacts_expired=expired,
          store_root=result_store.root,
          include_details=is_latest,
      )
      if is_latest:
        latest_rows.append(row)
      fr, er, cr = (
          mr.get(("fetch", mid)),
          mr.get(("export", mid)),
          pr.get(("compile", mid, pid)),
      )
      cd, st = cr.details if cr else {}, row["status"]
      counts[st] = counts.get(st, 0) + 1
      bucket = (
          ("compile_done" if st == "ok" else "compile_failed")
          if cr and st != "not_run"
          else row["stage_reached"]
      )
      stage_counts[bucket] += 1
      pts = timelines[f"{mid}::{pid}"]["points"]
      comp_key = {
          "model_revision": (
              cd.get("model_revision")
              or (er and er.details.get("model_revision"))
              or (fr and fr.details.get("model_revision"))
              or reg.models[mid].source.revision
          ),
          "export_key": cd.get("export_key") or (
              er and er.details.get("export_key")
          ),
          "pipeline_hash": cd.get("pipeline_hash"),
      }
      has_m = cr is not None and (
          st in ("ok", "failed", "timed_out") or bool(cd.get("steps"))
      )
      series_break = (
          has_m
          and last_ck[(mid, pid)] is not None
          and comp_key != last_ck[(mid, pid)]
      )
      if has_m:
        last_ck[(mid, pid)] = comp_key
      pts.append({
          "run_id": rid,
          "run_date": run_d.isoformat(),
          "commit": commit,
          "status": st,
          "stage_bucket": bucket,
          "stage_changed": bool(pts) and pts[-1]["stage_bucket"] != bucket,
          "comparability_key": comp_key,
          "series_break": series_break,
          "compile_wall_time_s": row["compile_wall_time_s"],
          "compile_peak_rss_bytes": row["compile_peak_rss_bytes"],
          "failing_pass": row["failing_pass"]["pass_name"],
          "signature": row["signature"],
          "artifacts_expired": expired,
      })
    runs_sum.append({
        "run_id": rid,
        "run_date": run_d.isoformat(),
        "commit": commit,
        "prev_commit": prev_commit,
        "commit_range": commit_range,
        "artifacts_expired": expired,
        "counts": counts,
        "stage_counts": stage_counts,
        "problem_count": len(r_probs),
    })
    prev_commit = commit
    for (_, mid, pid), cr in sorted(
        (k, v) for k, v in pr.items() if k[0] == "compile"
    ):
      if cr.status not in ("failed", "timed_out"):
        continue
      dr = pr.get(("diagnose", mid, pid))
      dd, cd = dr.details if dr else {}, cr.details
      ud = bool(dd.get("reproduced") and dd.get("signature"))
      sig = dd.get("signature") if ud else cd.get("signature")
      if not sig:
        continue
      pname = (dd.get("pass_name") or None) if ud else None
      stage = (dd.get("stage") if ud else None) or cd.get("stage", "")
      err = (dd.get("first_error_line") if ud else None) or cd.get(
          "first_error_line", ""
      )
      g = sigs.setdefault(
          sig,
          {
              "signature": sig,
              "count": 0,
              "first_seen_run": rid,
              "last_seen_run": rid,
              "pass_name": pname,
              "stage": stage,
              "sample_error_line": err,
              "models": set(),
          },
      )
      g["count"] += 1
      g["last_seen_run"] = rid
      g["pass_name"], g["stage"], g["sample_error_line"] = (
          g["pass_name"] or pname,
          g["stage"] or stage,
          g["sample_error_line"] or err,
      )
      g["models"].add(mid)

  if latest_id is None:
    latest_rows = [_build_pair_row(reg, m, p, False, {}, {}) for m, p in pairs]
  sc = {st: 0 for st in records.STATUSES}
  for r in latest_rows:
    sc[r["status"]] = sc.get(r["status"], 0) + 1
  return {
      "schema_version": SCHEMA_VERSION,
      "generated_at": _common.format_utc(gen_dt),
      "artifact_retention_days": artifact_retention_days,
      "latest_run_id": latest_id,
      "run_count": len(run_ids),
      "row_count": len(latest_rows),
      "problem_count": len(probs),
      "status_counts": sc,
      "latest_rows": latest_rows,
      "signatures": sorted(
          ({**g, "models": sorted(g["models"])} for g in sigs.values()),
          key=lambda x: (-x["count"], x["signature"]),
      ),
      "runs": runs_sum,
      "timelines": timelines,
      "problems": probs,
  }


def _fmt_bytes(val: int | None) -> str:
  if val is None:
    return "not available"
  for u, d in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
    if val >= d:
      return f"{val / d:.1f} {u}"
  return f"{val} B"


def _render_baseline_cell(r: Mapping[str, Any]) -> str:
  bp = (r.get("phases") or {}).get("baseline") or {}
  bst = bp.get("status", "not_run")
  bacc = _num(r.get("baseline_accuracy"))
  bsc = r.get("baseline_sample_count")
  blat = _num(r.get("baseline_latency_mean_s"))
  if bst == "ok" and (bacc is not None or blat is not None):
    acc_s = f"{bacc * 100:.1f}%" if bacc is not None else "n/a"
    cnt_s = (
        f" ({bsc})"
        if isinstance(bsc, int) and not isinstance(bsc, bool)
        else ""
    )
    lat_s = f" \u00b7 {blat * 1000:.1f}ms" if blat is not None else ""
    return _h(acc_s + cnt_s + lat_s)
  if bst == "ok":
    return '<span class="muted">not available</span>'
  if bst in ("failed", "timed_out", "infra_error"):
    bre = bp.get("reason") or ""
    return (
        f'<span class="chip st-{_h(bst)}">{_h(_LABELS.get(bst, bst))}</span>'
        '<div class="muted">not available'
        + (f" ({_h(bre)})" if bre else "")
        + "</div>"
    )
  bre = bp.get("reason") or "not run"
  return f'<span class="muted">not available ({_h(bre)})</span>'


def _render_row(r: Mapping[str, Any]) -> str:
  phases = " ".join(
      f'<span class="chip st-{_h(r["phases"][p]["status"])}" title="{_h(p)}:'
      f' {_h(r["phases"][p]["reason"])}">{_h(p)}:{_h(r["phases"][p]["status"])}</span>'
      for p in (
          "fetch",
          "baseline",
          "export",
          "compile",
          "diagnose",
          "cpu_accuracy",
      )
  )
  fp, un = r["failing_pass"], r["unavailable_reason"]
  pos = (
      f" (#{fp['pass_index'] + 1}/{fp['pass_count']})"
      if fp["pass_index"] is not None and fp["pass_count"] is not None
      else ""
  )
  pass_h = (
      f'<code>{_h(fp["pass_name"])}</code>{_h(pos)}'
      if fp["pass_name"]
      else (
          '<span class="muted">not'
          f' available{f" ({_h(un)})" if un else ""}</span>'
      )
  )
  dp = r.get("detail_page")
  dp_h = (
      f'<div class="sub"><a href="{_h(dp)}">Details &amp; IR dumps'
      " &rarr;</a></div>"
      if isinstance(dp, str) and registry.is_safe_relative_path(dp)
      else ""
  )
  if r["signature"]:
    k_html = (
        f'<span class="chip">{_h(r["failure_kind"])}</span> '
        if r["failure_kind"]
        else ""
    )
    e_html = (
        f'<div class="err">{_h(r["first_error_line"])}</div>'
        if r["first_error_line"]
        else ""
    )
    fail_h = f'{k_html}<code>{_h(r["signature"])}</code>{e_html}{dp_h}'
  else:
    base_fail = (
        '<span class="muted">-</span>'
        if r["status"] == "ok"
        else (
            "<span"
            f" class=\"muted\">{_h(un or r['phases']['compile']['reason'] or 'not available')}</span>"
        )
    )
    fail_h = f"{base_fail}{dp_h}"
  w, c, rss = (
      r["compile_wall_time_s"],
      r["compile_cpu_time_s"],
      r["compile_peak_rss_bytes"],
  )
  met_h = (
      f'<span class="muted">not available{f" ({_h(un)})" if un else ""}</span>'
      if (w is None and c is None and rss is None)
      else (
          "<div>wall:"
          f" {_h(f'{w:.3f}s' if w is not None else 'not available')}</div><div>cpu:"
          f" {_h(f'{c:.3f}s' if c is not None else 'not available')}</div><div>rss:"
          f" {_h(_fmt_bytes(rss))}</div>"
      )
  )
  base_h = _render_baseline_cell(r)
  cpu = r.get("cpu_run") or {}
  cst = cpu.get("status", "not_run")
  if cst == "ok":
    ev, err, cls, cal = (
        _num(cpu.get("eval_time_s")),
        _num(cpu.get("max_abs_error")),
        cpu.get("predicted_class"),
        cpu.get("calibrated"),
    )
    cal_h = (
        f' <span class="chip">{"cal" if cal else "uncal"}</span>'
        if isinstance(cal, bool)
        else ""
    )
    cpu_h = (
        "<div>eval:"
        f" {_h(f'{ev:.3f}s' if ev is not None else 'n/a')}{cal_h}</div><div>err:"
        f" {_h(f'{err:.2e}' if err is not None else 'n/a')}</div><div>cls:"
        f" {_h(cls if cls is not None else 'n/a')}</div>"
    )
  elif cst in ("failed", "timed_out", "infra_error"):
    cre = cpu.get("reason") or ""
    cpu_h = (
        f'<span class="chip st-{_h(cst)}">{_h(_LABELS.get(cst, cst))}</span>'
        + (f'<div class="err">{_h(cre)}</div>' if cre else "")
    )
  else:
    cpu_h = f'<span class="muted">{_h(cpu.get("reason") or "not run")}</span>'
  return (
      f'<tr data-status="{_h(r["status"])}"'
      f' data-pipeline="{_h(r["pipeline_id"])}"><td><b>{_h(r["model_id"])}</b><div'
      f' class="sub"><code>{_h(r["model_repo"])}</code> @'
      f' <code>{_h(str(r["model_revision"])[:12])}</code></div><div'
      f' class="sub">dataset: {_h(r["dataset_id"])} | license:'
      f' {_h(r["model_license"])}</div></td><td><code>{_h(r["pipeline_id"])}</code><div'
      f' class="sub">{_h(r["pipeline_description"])}</div></td><td><span'
      ' class="chip'
      f' st-{_h(r["status"])}">{_h(_LABELS.get(r["status"], r["status"]))}</span></td><td><code>{_h(r["stage_reached"])}</code></td><td>{phases}</td><td>{pass_h}</td><td>{fail_h}</td><td'
      f' class="nowrap">{met_h}</td><td class="nowrap">{base_h}</td><td'
      f' class="nowrap">{cpu_h}</td></tr>'
  )


def _num(v: Any) -> float | None:
  is_n = isinstance(v, (int, float)) and not isinstance(v, bool)
  return float(v) if is_n and math.isfinite(v) else None


def _render_stage_chart_svg(runs_d: Sequence[Mapping[str, Any]]) -> str:
  if not runs_d:
    return '<div class="muted" style="padding:12px">No runs recorded.</div>'
  n, bw, gap, pad_l, pad_t, ph, pad_b = len(runs_d), 20, 6, 8, 8, 96, 22
  w = max(280, pad_l * 2 + n * (bw + gap) - gap)
  h, step, bars = pad_t + ph + pad_b, max(1, (n + 5) // 6), []
  for i, r in enumerate(runs_d):
    x, sc = pad_l + i * (bw + gap), r.get("stage_counts", {})
    tot, y = sum(int(sc.get(b, 0)) for b in STAGE_BUCKETS), pad_t + ph
    for b in STAGE_BUCKETS if tot > 0 else ():
      if (cnt := int(sc.get(b, 0))) > 0:
        bh = cnt / tot * ph
        y -= bh
        bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{bh:.1f}"'
            f' fill="{_STAGE_COLORS[b]}"><title>{_h(r["run_id"])}'
            f' ({_h(r.get("run_date", ""))}): {_h(b)}={_h(cnt)}</title></rect>'
        )
    if i % step == 0 or i == n - 1:
      lbl = str(r.get("run_date") or r["run_id"])[-5:]
      bars.append(
          f'<text x="{x + bw / 2:.1f}" y="{h - 5}" text-anchor="middle"'
          f' font-size="10" fill="#64748b">{_h(lbl)}</text>'
      )
  leg = "".join(
      f'<span class="leg"><i style="background:{_STAGE_COLORS[b]}"></i>'
      f"{_h(b)}</span>"
      for b in STAGE_BUCKETS
  )
  return (
      f'<div class="chart-box"><div class="legend">{leg}</div>'
      f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"'
      f' aria-label="Stage progression over time">{"".join(bars)}</svg></div>'
  )


def _render_sparkline_svg(
    points: Sequence[Mapping[str, Any]], width: int = 240, height: int = 44
) -> str:
  vals = [
      v for p in points if (v := _num(p.get("compile_wall_time_s"))) is not None
  ]
  if not vals:
    return '<span class="muted">no compile timing</span>'
  pad, m = 5.0, len(points)
  pw, ph, vmin, vmax = width - 2 * pad, height - 2 * pad, min(vals), max(vals)
  segs, cur = [], []
  for i, p in enumerate(points):
    if (v := _num(p.get("compile_wall_time_s"))) is None:
      if cur:
        segs.append(cur)
        cur = []
      continue
    if (brk := bool(p.get("series_break"))) and cur:
      segs.append(cur)
      cur = []
    x = pad + (i / (m - 1)) * pw if m > 1 else width / 2
    y = (
        pad + ph / 2
        if vmax == vmin
        else pad + (1.0 - (v - vmin) / (vmax - vmin)) * ph
    )
    cur.append((x, y, f"{p.get('run_id', '')}: {v:.3f}s", brk))
  if cur:
    segs.append(cur)
  elems: list[str] = []
  for seg in segs:
    if len(seg) >= 2:
      pts_s = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in seg)
      elems.append(
          '<polyline fill="none" stroke="#2563eb" stroke-width="1.8"'
          f' points="{pts_s}"/>'
      )
    elems.extend(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6"'
        f' fill="{"#dc2626" if brk else "#2563eb"}">'
        f"<title>{_h(lbl)}</title></circle>"
        for x, y, lbl, brk in seg
    )
  return (
      f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}"'
      f' height="{height}" role="img" aria-label="Compile wall time sparkline">'
      f'{"".join(elems)}</svg>'
  )


def _fmt_run_id(run_id: str, *, include_time: bool = True) -> str:
  """Formats YYYYMMDDTHHMMSSZ_<40-hex> as a compact human-readable label."""
  if len(run_id) >= 24 and run_id[8] == "T" and run_id[15] == "Z":
    date_s = f"{run_id[0:4]}-{run_id[4:6]}-{run_id[6:8]}"
    commit_s = run_id[17:25]
    if include_time:
      return f"{date_s} {run_id[9:11]}:{run_id[11:13]} UTC ({commit_s})"
    return f"{date_s} ({commit_s})"
  return run_id


def _run_id_code(run_id: str, *, include_time: bool = True) -> str:
  short = _fmt_run_id(run_id, include_time=include_time)
  return f'<code title="{_h(run_id)}">{_h(short)}</code>'


def _render_timelines(timelines_d: Mapping[str, Any]) -> str:
  if not timelines_d:
    return '<div class="muted">No model histories recorded.</div>'
  cards: list[str] = []
  for tl in sorted(
      timelines_d.values(), key=lambda t: (t["model_id"], t["pipeline_id"])
  ):
    pts = tl.get("points", [])
    last = pts[-1] if pts else None
    st_chip = (
        f'<span class="chip st-{_h(last["status"])}">'
        f'{_h(_LABELS.get(last["status"], last["status"]))}</span>'
        f' <code>{_h(last["stage_bucket"])}</code>'
        if last
        else '<span class="muted">no runs</span>'
    )
    rows_l: list[str] = []
    for p in reversed(pts):
      w, rss = _num(p.get("compile_wall_time_s")), p.get(
          "compile_peak_rss_bytes"
      )
      fp, sig = p.get("failing_pass"), p.get("signature")
      pf = f"<code>{_h(fp)}</code>" if fp else "-"
      sf = f" / <code>{_h(sig)}</code>" if sig else ""
      chg = (
          ' <span class="chip st-changed">changed</span>'
          if p.get("stage_changed")
          else ""
      )
      brk = (
          '<span class="chip st-break">break</span> '
          if p.get("series_break")
          else ""
      )
      exp = "expired" if p.get("artifacts_expired") else "active"
      rows_l.append(
          f'<tr><td class="nowrap">{_run_id_code(p["run_id"])}</td>'
          f'<td><code>{_h(p["stage_bucket"])}</code>{chg}</td>'
          f'<td><span class="chip st-{_h(p["status"])}">'
          f'{_h(_LABELS.get(p["status"], p["status"]))}</span></td>'
          f'<td>{_h(f"{w:.3f}s") if w is not None else "-"}</td>'
          f'<td>{_h(_fmt_bytes(rss)) if rss is not None else "-"}</td>'
          f"<td>{pf}{sf}</td>"
          f'<td>{brk}<span class="chip st-{exp}">{exp}</span></td></tr>'
      )
    rows = (
        "".join(rows_l)
        or '<tr><td colspan="7" class="muted">No runs recorded.</td></tr>'
    )
    cards.append(
        f'<details class="hist-card"><summary><b>{_h(tl["model_id"])}</b>'
        f' <code>{_h(tl["pipeline_id"])}</code> {st_chip}'
        f' <span class="sub">({_h(len(pts))} runs)</span></summary>'
        '<div class="hist-body"><div class="spark-row"><span class="sub">'
        f"Compile wall time:</span>{_render_sparkline_svg(pts)}</div>"
        '<div class="wrap"><table><thead><tr><th>Run</th><th>Stage</th>'
        "<th>Status</th><th>Wall</th><th>RSS</th><th>Pass / Sig</th>"
        f"<th>Notes</th></tr></thead><tbody>{rows}</tbody></table></div>"
        "</div></details>"
    )
  return "".join(cards)


_CSS = """
*{box-sizing:border-box}body{margin:0;padding:24px;font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a;font-size:14px}
a{color:#2563eb;text-decoration:none}a:hover{text-decoration:underline}
main{max-width:1360px;margin:0 auto}header{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;margin-bottom:18px;padding-bottom:12px;border-bottom:1px solid #e2e8f0}
h1{margin:0;font-size:22px}h2{margin:24px 0 8px;font-size:17px}.sub,.muted{color:#64748b;font-size:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-bottom:18px}
.card,.wrap,.banner,.warn,.hist-card{background:#fff;border:1px solid #e2e8f0;border-radius:8px}.card{padding:12px}.card b{font-size:20px;display:block}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}
.controls select,.controls input{padding:6px 10px;border:1px solid #e2e8f0;border-radius:6px;background:#fff;font-size:13px}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:left}th,td{padding:9px 12px;border-bottom:1px solid #e2e8f0;vertical-align:top}
th{background:#f1f5f9;font-size:12px;text-transform:uppercase;color:#334155}code,.err{font-family:ui-monospace,monospace;font-size:12px}
.err{color:#7f1d1d;min-width:280px;max-width:560px;word-break:break-word}.chip{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:600;background:#e2e8f0;color:#1e293b;margin:1px 2px;white-space:nowrap}
.meta{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-top:6px;color:#475569;font-size:13px}.meta code{background:#f1f5f9;padding:2px 6px;border-radius:4px;color:#0f172a}
.st-ok,.st-active{background:#dcfce7;color:#166534}.st-failed,.st-break{background:#fee2e2;color:#991b1b}.st-timed_out{background:#fef3c7;color:#92400e}
.st-not_run,.st-expired{background:#f1f5f9;color:#475569}.st-infra_error{background:#f3e8ff;color:#6b21a8}.st-superseded{background:#e2e8f0;color:#334155}.st-changed{background:#dbeafe;color:#1e40af}
.banner,.warn{padding:12px 16px;margin-bottom:14px}.warn{border-color:#f59e0b;background:#fffbeb}.nowrap{white-space:nowrap;font-size:12px}tr.hidden{display:none}
.chart-box{padding:12px;overflow-x:auto}.legend{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:8px;font-size:12px}.leg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.hist-card{margin-bottom:8px}.hist-card summary{cursor:pointer;padding:10px 14px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}.hist-body{padding:0 14px 12px}.spark-row{display:flex;align-items:center;gap:10px;margin:4px 0 8px}.spark{border:1px solid #e2e8f0;border-radius:4px;background:#f8fafc}
.log{margin:0;background:#0f172a;color:#e2e8f0;padding:12px;border-radius:6px;overflow-x:auto;font-family:ui-monospace,monospace;font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-word}
.kv th{width:170px;background:#f8fafc;text-transform:none;font-size:13px;color:#475569}
"""

_CLIENT_JS = r"""
(function(){
  var s=document.getElementById("filter-status"),p=document.getElementById("filter-pipeline"),q=document.getElementById("filter-search"),c=document.getElementById("filter-count"),tb=document.getElementById("ladder-tbody");
  if(!s||!p||!q||!tb)return;
  var rows=Array.prototype.slice.call(tb.querySelectorAll("tr[data-status]"));
  function apply(){
    var sv=s.value,pv=p.value,qv=q.value.trim().toLowerCase(),n=0;
    for(var i=0;i<rows.length;i++){
      var r=rows[i],ok=(!sv||r.getAttribute("data-status")===sv)&&(!pv||r.getAttribute("data-pipeline")===pv)&&(!qv||r.textContent.toLowerCase().indexOf(qv)!==-1);
      r.classList.toggle("hidden",!ok);if(ok)n++;
    }
    if(c)c.textContent="Showing "+n+" of "+rows.length;
  }
  s.addEventListener("change",apply);p.addEventListener("change",apply);q.addEventListener("input",apply);
})();
"""

_HTML_TMPL = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HEIR Inference Benchmark</title><style>{css}</style></head>
<body><main>
<header><div><h1>HEIR Inference Benchmark</h1><div class="meta"><span>Latest Run: {latest_run}</span><span>Total Runs: <b>{run_count}</b></span></div></div>
<div class="sub">Generated: <code>{generated_at}</code></div></header>
{banner}{warnings}<section class="cards">{cards}</section>
<h2>Latest Ladder Grid</h2><div class="controls">
<select id="filter-status" aria-label="Filter by status"><option value="">All statuses</option>{status_opts}</select>
<select id="filter-pipeline" aria-label="Filter by pipeline"><option value="">All pipelines</option>{pipe_opts}</select>
<input id="filter-search" type="search" placeholder="Filter model, pass, signature, error..." aria-label="Search rows">
<span id="filter-count" class="sub">Showing {row_count} of {row_count}</span></div>
<div class="wrap"><table id="ladder-table"><thead><tr><th>Model</th><th>Pipeline</th><th>Status</th><th>Stage</th><th>Phases</th><th>Failing Pass</th><th>Failure / Reason</th><th>Compile Metrics</th><th>Baseline</th><th>CPU Run</th></tr></thead>
<tbody id="ladder-tbody">{ladder}</tbody></table></div>
<h2>Failure Signatures</h2><div class="wrap"><table id="signatures-table"><thead><tr><th>Signature</th><th>Count</th><th>Pass</th><th>Stage</th><th>Models</th><th>First Seen</th><th>Last Seen</th><th>Sample Error</th></tr></thead>
<tbody>{sigs}</tbody></table></div>
<h2>Stage Progression Over Time</h2><div class="wrap" id="stage-chart">{stage_chart}</div>
<h2>Recent Runs</h2><div class="wrap"><table id="runs-table"><thead><tr><th>Run ID</th><th>Commit Range</th><th>Artifacts</th><th>OK</th><th>Failed</th><th>Timed Out</th><th>Not Run</th><th>Infra Error</th><th>Superseded</th><th>Problems</th></tr></thead>
<tbody>{runs}</tbody></table></div>
<h2>Per-Model History</h2><section id="model-histories">{timelines}</section>
</main><script id="site-data" type="application/json">{site_json}</script><script>{js}</script></body></html>
"""


def render_html(data: Mapping[str, Any]) -> str:
  sc, rows = data.get("status_counts", {}), data.get("latest_rows", [])
  sigs_d, runs_d, probs = (
      data.get("signatures", []),
      data.get("runs", []),
      data.get("problems", []),
  )
  cards = "".join(
      [
          '<div class="card"><div class="sub">Total'
          f' Pairs</div><b>{_h(data.get("row_count", 0))}</b></div>'
      ]
      + [
          '<div class="card"><div'
          f' class="sub">{_h(_LABELS[st])}</div><b>{_h(sc.get(st, 0))}</b></div>'
          for st in records.STATUSES
      ]
  )
  banner = (
      ""
      if data.get("run_count")
      else '<div class="banner">No benchmark runs have been recorded yet.</div>'
  )
  warnings = (
      '<section id="store-warnings" class="warn"><strong>Store Warnings'
      f' ({_h(len(probs))})</strong><ul>{"".join(f"<li><code>{_h(p)}</code></li>" for p in probs)}</ul></section>'
      if probs
      else ""
  )

  def _sig_row(s: Mapping[str, Any]) -> str:
    p_cell = (
        f'<code>{_h(s["pass_name"])}</code>'
        if s["pass_name"]
        else '<span class="muted">not available</span>'
    )
    return (
        f'<tr><td class="nowrap"><code>{_h(s["signature"])}</code></td><td'
        f' class="nowrap">{_h(s["count"])}</td><td'
        f' class="nowrap">{p_cell}</td><td'
        f' class="nowrap"><code>{_h(s["stage"] or "-")}</code></td><td>{_h(", ".join(s["models"]))}</td><td'
        f' class="nowrap">{_run_id_code(s["first_seen_run"], include_time=False)}</td><td'
        f' class="nowrap">{_run_id_code(s["last_seen_run"], include_time=False)}</td><td'
        f' class="err">{_h(s["sample_error_line"] or "-")}</td></tr>'
    )

  def _run_row(r: Mapping[str, Any]) -> str:
    cr = r.get("commit_range")
    if cr and ".." in cr:
      a, b = cr.split("..", 1)
      cr_h = f'<code title="{_h(cr)}">{_h(a[:8])}..{_h(b[:8])}</code>'
    else:
      cr_h = '<span class="muted">initial</span>'
    exp = bool(r.get("artifacts_expired"))
    badge = (
        f'<span class="chip st-{"expired" if exp else "active"}">'
        f'{"expired" if exp else "active"}</span>'
    )
    return (
        f'<tr><td class="nowrap">{_run_id_code(r["run_id"])}</td>'
        f'<td class="nowrap">{cr_h}</td>'
        f"<td>{badge}</td>"
        + "".join(
            f'<td>{_h(r["counts"].get(st, 0))}</td>' for st in records.STATUSES
        )
        + f'<td>{_h(r["problem_count"])}</td></tr>'
    )

  sigs = (
      "".join(_sig_row(s) for s in sigs_d)
      or '<tr><td colspan="8" class="muted">No failure signatures recorded.</td></tr>'
  )
  runs = (
      "".join(_run_row(r) for r in reversed(runs_d))
      or '<tr><td colspan="10" class="muted">No runs recorded.</td></tr>'
  )
  return _HTML_TMPL.format(
      css=_CSS,
      js=_CLIENT_JS,
      site_json=_safe_json(data),
      latest_run=_run_id_code(data["latest_run_id"])
      if data.get("latest_run_id")
      else '<span class="muted">No runs recorded</span>',
      run_count=_h(data.get("run_count", 0)),
      generated_at=_h(data.get("generated_at", "")),
      banner=banner,
      warnings=warnings,
      cards=cards,
      row_count=_h(len(rows)),
      status_opts="".join(
          f'<option value="{_h(st)}">{_h(_LABELS[st])}</option>'
          for st in records.STATUSES
      ),
      pipe_opts="".join(
          f'<option value="{_h(pid)}">{_h(pid)}</option>'
          for pid in sorted({str(r["pipeline_id"]) for r in rows})
      ),
      ladder="".join(_render_row(r) for r in rows)
      or '<tr><td colspan="10" class="muted">No registered (model, pipeline) pairs.</td></tr>',
      sigs=sigs,
      stage_chart=_render_stage_chart_svg(runs_d),
      runs=runs,
      timelines=_render_timelines(data.get("timelines", {})),
  )


def _read_stderr_excerpt(store_root: pathlib.Path, rel_path: str) -> str | None:
  if not registry.is_safe_relative_path(rel_path):
    return None
  p = store_root / rel_path
  if p.is_symlink() or not p.is_file():
    return None
  try:
    with p.open("rb") as f:
      f.seek(0, os.SEEK_END)
      size = f.tell()
      offset = max(0, size - _STDERR_MAX_BYTES)
      f.seek(offset, os.SEEK_SET)
      chunk = f.read(_STDERR_MAX_BYTES)
  except OSError:
    return None
  text = chunk.decode("utf-8", errors="replace")
  lines = text.splitlines()
  if offset > 0 and len(lines) > 1:
    lines = lines[1:]
  return "\n".join(lines[-_STDERR_MAX_LINES:])


def render_detail_html(
    row: Mapping[str, Any], *, store_root: pathlib.Path | None = None
) -> str:
  model_id = str(row.get("model_id", ""))
  pipeline_id = str(row.get("pipeline_id", ""))
  run_id = row.get("run_id")
  status = str(row.get("status", "not_run"))
  stage = str(row.get("stage_reached", "-"))
  fp = row.get("failing_pass") or {}
  pname = fp.get("pass_name")
  pidx = fp.get("pass_index")
  pcount = fp.get("pass_count")
  un = str(row.get("unavailable_reason") or "")
  if pname:
    pos = (
        f" (#{pidx + 1}/{pcount})"
        if isinstance(pidx, int)
        and not isinstance(pidx, bool)
        and isinstance(pcount, int)
        and not isinstance(pcount, bool)
        else ""
    )
    pass_h = f"<code>{_h(pname)}</code>{_h(pos)}"
  else:
    pass_h = (
        '<span class="muted">not'
        f' available{f" ({_h(un)})" if un else ""}</span>'
    )
  fkind = row.get("failure_kind")
  fkind_h = (
      f'<span class="chip">{_h(fkind)}</span>'
      if fkind
      else '<span class="muted">-</span>'
  )
  sig = row.get("signature")
  ferr = row.get("first_error_line") or ""
  sig_h = (
      f"<code>{_h(sig)}</code>" if sig else '<span class="muted">-</span>'
  ) + (f'<div class="err">{_h(ferr)}</div>' if ferr else "")

  w, c, rss = (
      row.get("compile_wall_time_s"),
      row.get("compile_cpu_time_s"),
      row.get("compile_peak_rss_bytes"),
  )
  met_h = (
      '<span class="muted">not available</span>'
      if (w is None and c is None and rss is None)
      else (
          f"wall: {_h(f'{w:.3f}s' if w is not None else 'not available')} | "
          f"cpu: {_h(f'{c:.3f}s' if c is not None else 'not available')} | "
          f"rss: {_h(_fmt_bytes(rss))}"
      )
  )
  run_h = (
      _run_id_code(str(run_id))
      if isinstance(run_id, str) and run_id
      else '<span class="muted">not available</span>'
  )

  expired = bool(row.get("artifacts_expired"))
  art_rows: list[str] = []
  for art in row.get("artifacts") or ():
    path = str(art.get("path", ""))
    kind = str(art.get("kind", "other"))
    raw_sz = art.get("size")
    sz = (
        raw_sz
        if isinstance(raw_sz, int) and not isinstance(raw_sz, bool)
        else None
    )
    if expired:
      path_h = (
          f'<code>{_h(path)}</code> <span class="chip'
          ' st-expired">expired</span>'
      )
    elif registry.is_safe_relative_path(path):
      path_h = f'<a href="../../{_h(path)}"><code>{_h(path)}</code></a>'
    else:
      path_h = (
          f'<code>{_h(path)}</code> <span class="chip st-failed">invalid'
          " path</span>"
      )
    art_rows.append(
        f'<tr><td>{path_h}</td><td><span class="chip">{_h(kind)}</span></td>'
        f'<td class="nowrap">{_h(_fmt_bytes(sz))}</td></tr>'
    )
  arts_body = (
      "".join(art_rows)
      or '<tr><td colspan="3" class="muted">No artifacts recorded.</td></tr>'
  )

  excerpts: list[str] = []
  if expired:
    stderr_h = (
        '<div class="banner muted">Artifacts expired; stderr excerpts are no'
        " longer available.</div>"
    )
  elif store_root is not None:
    for art in row.get("artifacts") or ():
      path = str(art.get("path", ""))
      if art.get("kind") == "stderr" or path.endswith("stderr.log"):
        txt = _read_stderr_excerpt(store_root, path)
        if txt is not None:
          body = (
              f'<pre class="log">{_h(txt)}</pre>'
              if txt
              else '<div class="muted">(empty)</div>'
          )
          excerpts.append(
              '<div class="card" style="margin-bottom:10px">'
              f'<div class="sub" style="margin-bottom:6px"><code>{_h(path)}'
              f"</code></div>{body}</div>"
          )
    stderr_h = (
        "".join(excerpts)
        or '<div class="banner muted">No stderr excerpts available.</div>'
    )
  else:
    stderr_h = '<div class="banner muted">No stderr excerpts available.</div>'

  return (
      '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta'
      ' name="viewport" content="width=device-width,'
      f' initial-scale=1"><title>HEIR Benchmark Details — {_h(model_id)} /'
      f" {_h(pipeline_id)}</title><style>{_CSS}</style></head><body><main><header><div><div"
      ' class="sub" style="margin-bottom:6px"><a href="../index.html">&larr;'
      f" Back to Dashboard</a></div><h1>{_h(model_id)} /"
      f' <code>{_h(pipeline_id)}</code></h1><div class="meta"><span>Run ID:'
      f' {run_h}</span><span class="chip'
      f' st-{_h(status)}">{_h(_LABELS.get(status, status))}</span></div></div></header><h2>Summary</h2><div'
      ' class="wrap"><table'
      f' class="kv"><tbody><tr><th>Model</th><td><b>{_h(model_id)}</b> <span'
      f' class="sub"><code>{_h(row.get("model_repo", ""))}</code> @'
      f' <code>{_h(str(row.get("model_revision", ""))[:12])}</code></span></td></tr><tr><th>Pipeline</th><td><code>{_h(pipeline_id)}</code>'
      " <span"
      f' class="sub">{_h(row.get("pipeline_description", ""))}</span></td></tr><tr><th>Run'
      f' ID</th><td>{run_h}</td></tr><tr><th>Status</th><td><span class="chip'
      f' st-{_h(status)}">{_h(_LABELS.get(status, status))}</span></td></tr><tr><th>Stage</th><td><code>{_h(stage)}</code></td></tr><tr><th>Failure'
      f" Kind</th><td>{fkind_h}</td></tr><tr><th>Failing"
      f" Pass</th><td>{pass_h}</td></tr><tr><th>Signature</th><td>{sig_h}</td></tr><tr><th>Compile"
      f" Metrics</th><td>{met_h}</td></tr></tbody></table></div><h2>Artifacts"
      " &amp; IR Dumps</h2><div"
      f' class="wrap"><table><thead><tr><th>Artifact</th><th>Kind</th><th>Size</th></tr></thead><tbody>{arts_body}</tbody></table></div><h2>Stderr'
      f" Excerpt</h2>{stderr_h}</main></body></html>\n"
  )


def _write_report_zip(
    zip_path: pathlib.Path,
    index_path: pathlib.Path,
    detail_files: Sequence[tuple[str, pathlib.Path]],
    data: Mapping[str, Any],
    store_root: pathlib.Path,
) -> None:
  zip_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path: str | None = None
  try:
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=zip_path.parent,
        prefix=f".{zip_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
      tmp_path = tmp.name
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
      zf.write(index_path, arcname="site/index.html")
      for dp, dpath in detail_files:
        zf.write(dpath, arcname=f"site/{dp}")
      latest_id = data.get("latest_run_id")
      if isinstance(latest_id, str) and latest_id:
        run_prefix = f"runs/{latest_id}/"
        added: set[str] = set()
        for row in data.get("latest_rows") or ():
          if not row.get("detail_page"):
            continue
          for art in row.get("artifacts") or ():
            rel = art.get("path")
            if (
                not isinstance(rel, str)
                or rel in added
                or not rel.startswith(run_prefix)
                or not registry.is_safe_relative_path(rel)
            ):
              continue
            src = store_root / rel
            if (
                not src.is_symlink()
                and src.is_file()
                and src.stat().st_size <= _MAX_ZIP_ARTIFACT_BYTES
            ):
              zf.write(src, arcname=rel)
              added.add(rel)
    os.replace(tmp_path, zip_path)
    tmp_path = None
  finally:
    if tmp_path is not None:
      try:
        os.unlink(tmp_path)
      except OSError:
        pass


def generate_site(
    result_store: store.ResultStore,
    reg: registry.Registry,
    *,
    now: Callable[[], datetime.datetime] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    artifact_retention_days: int = 90,
    bundle_zip: bool = True,
) -> pathlib.Path:
  target = (
      pathlib.Path(output_path) if output_path else site_path_for(result_store)
  )
  site_dir = target.parent
  data = build_site_data(
      result_store,
      reg,
      generated_at=(now or _common.utc_now)(),
      artifact_retention_days=artifact_retention_days,
  )
  _common.atomic_write_text(target, render_html(data))

  detail_files: list[tuple[str, pathlib.Path]] = []
  for row in data["latest_rows"]:
    dp = row.get("detail_page")
    if isinstance(dp, str) and registry.is_safe_relative_path(dp):
      detail_path = site_dir / dp
      _common.atomic_write_text(
          detail_path,
          render_detail_html(row, store_root=result_store.root),
      )
      detail_files.append((dp, detail_path))

  if bundle_zip:
    _write_report_zip(
        site_dir / "report.zip",
        target,
        detail_files,
        data,
        result_store.root,
    )
  return target
