"""Unit tests for the static site generator."""

import datetime
import json
import pathlib
import posixpath
import re
import tempfile
import zipfile

from absl.testing import absltest
from benchmark.inference import _common
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import site
from benchmark.inference import store
from benchmark.inference import test_helpers

TS = "2026-11-26T00:10:00Z"
NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 20, 0, tzinfo=datetime.timezone.utc
)


class SiteTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.rs = store.ResultStore(pathlib.Path(self._td.name) / "store")
    self.reg = test_helpers.make_registry()

  def test_empty_and_populated_store_render_and_xss_safety(self):
    empty_html = site.render_html(
        site.build_site_data(self.rs, self.reg, generated_at=NOW())
    )
    self.assertIn("No runs recorded", empty_html)
    self.assertIn("not available (no runs recorded)", empty_html)

    rid = test_helpers.RUN_ID
    self.rs.write(
        records.Result(records.ResultKey(rid, "fetch", "m_one"), "ok", TS, TS)
    )
    self.rs.write(
        records.Result(records.ResultKey(rid, "export", "m_one"), "ok", TS, TS)
    )
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "compile", "m_one", "p_heir"),
            "failed",
            TS,
            TS,
            reason="fail",
            details={
                "stage": "compile:step_0:heir-opt",
                "failure_kind": "error",
                "first_error_line": '<script>alert("xss")</script>',
                "signature": "1111222233334444",
                "wall_time_s": 0.5,
                "cpu_time_s": 0.4,
                "peak_rss_bytes": 2048,
            },
        )
    )
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "diagnose", "m_one", "p_heir"),
            "ok",
            TS,
            TS,
            details={
                "stage": "compile:step_0:heir-opt",
                "reproduced": True,
                "pass_name": "secretize\u2028",
                "pass_index": 1,
                "pass_count": 2,
                "failure_kind": "error",
                "first_error_line": "</script><img onerror=alert(1)>",
                "signature": "1111222233334444",
            },
        )
    )
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "cpu_accuracy", "m_one", "p_heir"),
            "ok",
            TS,
            TS,
            details={
                "eval_time_s": 0.125,
                "max_abs_error": 1e-5,
                "predicted_class": 1,
                "calibrated": True,
            },
        )
    )
    (self.rs.root / "results" / rid / "corrupt.json").write_text(
        "{bad", encoding="utf-8"
    )

    out_path = site.generate_site(self.rs, self.reg, now=NOW)
    self.assertEqual(out_path, site.site_path_for(self.rs))
    html_txt = out_path.read_text(encoding="utf-8")
    self.assertIn('data-status="failed"', html_txt)
    self.assertIn('data-pipeline="p_heir"', html_txt)
    self.assertIn('id="store-warnings"', html_txt)
    self.assertIn("Stage Progression Over Time", html_txt)
    self.assertIn("Baseline", html_txt)
    self.assertIn("baseline:not_run", html_txt)
    self.assertIn("CPU Run", html_txt)
    self.assertIn("cpu_accuracy:ok", html_txt)
    self.assertIn("eval: 0.125s", html_txt)
    self.assertIn("cls: 1", html_txt)
    self.assertIn("Per-Model History", html_txt)
    self.assertIn('<details class="hist-card">', html_txt)
    self.assertNotIn("<script>alert", html_txt)
    self.assertNotIn("<img onerror", html_txt)
    self.assertNotIn("innerHTML", html_txt)
    self.assertNotIn("localStorage", html_txt)
    self.assertNotIn("http://", html_txt)
    self.assertNotIn("https://", html_txt)

    detail_path = out_path.parent / "details" / f"{rid}__m_one__p_heir.html"
    self.assertTrue(detail_path.is_file())
    detail_txt = detail_path.read_text(encoding="utf-8")
    self.assertIn("Back to Dashboard", detail_txt)
    self.assertNotIn("<script>alert", detail_txt)
    self.assertNotIn("<img onerror", detail_txt)
    self.assertNotIn("innerHTML", detail_txt)
    self.assertNotIn("localStorage", detail_txt)
    self.assertNotIn("http://", detail_txt)
    self.assertNotIn("https://", detail_txt)

    self.assertTrue((out_path.parent / "report.zip").is_file())

    m = re.search(
        r'<script id="site-data" type="application/json">(.*?)</script>',
        html_txt,
        re.DOTALL,
    )
    self.assertIsNotNone(m)
    data = json.loads(m.group(1))
    self.assertEqual(data["run_count"], 1)
    self.assertEqual(data["problem_count"], 1)
    self.assertEqual(data["signatures"][0]["count"], 1)
    self.assertNotIn("stage_history", data)

  def _write_run(
      self,
      ts_c: str,
      ts_i: str,
      commit: str,
      f_st="ok",
      e_st="ok",
      c_st=None,
      c_det=None,
      d_det=None,
  ):
    rid = f"{ts_c}_{commit}"
    for ph, p, st, det in (
        ("fetch", None, f_st, {}),
        ("export", None, e_st, {}),
        ("compile", "p_heir", c_st, c_det or {}),
        ("diagnose", "p_heir", "ok" if d_det else None, d_det or {}),
    ):
      if st is not None:
        self.rs.write(
            records.Result(
                records.ResultKey(rid, ph, "m_one", p),
                st,
                ts_i,
                ts_i,
                reason="" if st == "ok" else f"{ph} err",
                details=det,
            )
        )

  def test_history_progression_commit_range_and_retention(self):
    c0, c1, c2 = "a" * 40, "b" * 40, "c" * 40
    # 91 days before NOW (2026-11-26) -> expired; 90 days -> active; 1 day -> active.
    self._write_run(
        "20260827T000000Z",
        "2026-08-27T00:00:00Z",
        c0,
        c_st="failed",
        c_det={"wall_time_s": 0.9, "peak_rss_bytes": 1024, "signature": "sig0"},
        d_det={"reproduced": True, "pass_name": "p0", "signature": "sig0"},
    )
    self._write_run(
        "20260828T000000Z", "2026-08-28T00:00:00Z", c1, e_st="failed"
    )
    self._write_run(
        "20261125T000000Z",
        "2026-11-25T00:00:00Z",
        c2,
        c_st="ok",
        c_det={"wall_time_s": 1.1, "peak_rss_bytes": 2048},
    )
    data = site.build_site_data(self.rs, self.reg, generated_at=NOW())
    runs = data["runs"]
    self.assertEqual(
        [r["commit_range"] for r in runs], [None, f"{c0}..{c1}", f"{c1}..{c2}"]
    )
    self.assertEqual(
        [r["artifacts_expired"] for r in runs], [True, False, False]
    )
    self.assertEqual(
        [r["stage_counts"] for r in runs],
        [
            {
                "compile_done": 0,
                "compile_failed": 1,
                "export": 0,
                "fetch": 0,
                "not_run": 2,
            },
            {
                "compile_done": 0,
                "compile_failed": 0,
                "export": 1,
                "fetch": 0,
                "not_run": 2,
            },
            {
                "compile_done": 1,
                "compile_failed": 0,
                "export": 0,
                "fetch": 0,
                "not_run": 2,
            },
        ],
    )
    pts = data["timelines"]["m_one::p_heir"]["points"]
    self.assertEqual(
        [p["stage_bucket"] for p in pts],
        ["compile_failed", "export", "compile_done"],
    )
    self.assertEqual([p["stage_changed"] for p in pts], [False, True, True])
    self.assertTrue(pts[0]["artifacts_expired"])
    self.assertEqual(
        (pts[0]["compile_wall_time_s"], pts[0]["compile_peak_rss_bytes"]),
        (0.9, 1024),
    )
    self.assertEqual(
        (pts[0]["failing_pass"], pts[0]["signature"]), ("p0", "sig0")
    )
    html_txt = site.render_html(data)
    self.assertIn("expired", html_txt)
    self.assertIn("active", html_txt)
    self.assertIn(f"{c0[:12]}..{c1[:12]}", html_txt)

  def test_series_break_and_sparkline_edge_cases(self):
    specs = [
        ("20261120T000000Z", "2026-11-20T00:00:00Z", "1" * 40, "e1", "p1", 1.0),
        ("20261121T000000Z", "2026-11-21T00:00:00Z", "2" * 40, "e1", "p1", 1.5),
        ("20261122T000000Z", "2026-11-22T00:00:00Z", "3" * 40, "e2", "p1", 2.0),
        ("20261123T000000Z", "2026-11-23T00:00:00Z", "4" * 40, "e2", "p2", 2.5),
        ("20261124T000000Z", "2026-11-24T00:00:00Z", "5" * 40, "e2", "p2", 3.0),
    ]
    for tc, ti, cm, ek, ph, wt in specs:
      self._write_run(
          tc,
          ti,
          cm,
          c_st="ok",
          c_det={"export_key": ek, "pipeline_hash": ph, "wall_time_s": wt},
      )
    data = site.build_site_data(self.rs, self.reg, generated_at=NOW())
    pts = data["timelines"]["m_one::p_heir"]["points"]
    self.assertEqual(
        [p["series_break"] for p in pts], [False, False, True, True, False]
    )
    spark = site._render_sparkline_svg(pts)
    self.assertEqual((spark.count("<polyline"), spark.count("<circle")), (2, 5))
    single = site._render_sparkline_svg(
        [{"run_id": "r1", "compile_wall_time_s": 0.0, "series_break": False}]
    )
    self.assertEqual(
        (single.count("<polyline"), single.count("<circle")), (0, 1)
    )
    zeros = site._render_sparkline_svg([
        {"run_id": "r1", "compile_wall_time_s": 0.0, "series_break": False},
        {"run_id": "r2", "compile_wall_time_s": 0.0, "series_break": False},
    ])
    self.assertEqual(zeros.count("<polyline"), 1)
    xss_html = site.render_html({
        **data,
        "timelines": {
            "bad": {
                "model_id": "<script>alert(1)</script>",
                "pipeline_id": '"onclick="x()',
                "points": [{
                    "run_id": "<img onerror=alert(2)>",
                    "stage_bucket": "compile_failed",
                    "stage_changed": True,
                    "status": "failed",
                    "compile_wall_time_s": 1.0,
                    "compile_peak_rss_bytes": 512,
                    "failing_pass": "</script><b onfocus=x>",
                    "signature": "<svg onload=x>",
                    "series_break": True,
                    "artifacts_expired": True,
                }],
            }
        },
    })
    for bad in (
        "<script>alert(1)</script>",
        "<img onerror=alert(2)>",
        "<svg onload=x>",
    ):
      self.assertNotIn(bad, xss_html)

  def test_baseline_column_ok_and_unavailable(self):
    rid = test_helpers.RUN_ID
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "baseline", "m_one"),
            "ok",
            TS,
            TS,
            details={
                "accuracy": 0.973,
                "sample_count": 256,
                "latency_mean_s": 0.0182,
            },
        )
    )
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "baseline", "m_two"),
            "failed",
            TS,
            TS,
            reason="baseline oom",
        )
    )
    data = site.build_site_data(self.rs, self.reg, generated_at=NOW())
    by_pair = {
        (r["model_id"], r["pipeline_id"]): r for r in data["latest_rows"]
    }
    r1 = by_pair[("m_one", "p_heir")]
    self.assertAlmostEqual(r1["baseline_accuracy"], 0.973)
    self.assertEqual(r1["baseline_sample_count"], 256)
    self.assertAlmostEqual(r1["baseline_latency_mean_s"], 0.0182)
    self.assertEqual(r1["phases"]["baseline"], {"status": "ok", "reason": ""})
    r2 = by_pair[("m_two", "p_heir")]
    self.assertIsNone(r2["baseline_accuracy"])
    self.assertIsNone(r2["baseline_sample_count"])
    self.assertIsNone(r2["baseline_latency_mean_s"])
    self.assertEqual(
        r2["phases"]["baseline"],
        {"status": "failed", "reason": "baseline oom"},
    )
    html_txt = site.render_html(data)
    self.assertIn("baseline:ok", html_txt)
    self.assertIn("97.3% (256)", html_txt)
    self.assertIn("18.2ms", html_txt)
    self.assertIn("baseline:failed", html_txt)
    self.assertIn("not available (baseline oom)", html_txt)

  def _seed_failure_with_artifacts(self, rid: str, *, include_oversized=False):
    cdir = self.rs.root / "runs" / rid / "m_one" / "p_heir"
    ddir = cdir / "diagnose"
    dump_dir = ddir / "ir_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    c_out = cdir / "step_00_heir-opt.stdout.log"
    c_err = cdir / "step_00_heir-opt.stderr.log"
    d_out = ddir / "diagnose.stdout.log"
    d_err = ddir / "diagnose.stderr.log"
    pp_json = ddir / "pass_pipeline.json"
    ir_dump = dump_dir / "0_canonicalize.mlir"

    c_out.write_text("compile stdout\n", encoding="utf-8")
    stderr_lines = [f"line {i}" for i in range(95)]
    stderr_lines.append('error: bad op <script>alert("stderr")</script>')
    c_err.write_text("\n".join(stderr_lines) + "\n", encoding="utf-8")
    d_out.write_text("diagnose stdout\n", encoding="utf-8")
    d_err.write_text("diagnose stderr line\n", encoding="utf-8")
    pp_json.write_text('{"passes": ["canonicalize"]}\n', encoding="utf-8")
    ir_dump.write_text("module {}\n", encoding="utf-8")

    c_paths = [c_out, c_err]
    if include_oversized:
      big = cdir / "huge.mlir"
      with big.open("wb") as f:
        f.truncate(20 * 1024 * 1024 + 1)
      c_paths.append(big)

    self.rs.write(
        records.Result(
            records.ResultKey(rid, "compile", "m_one", "p_heir"),
            "failed",
            TS,
            TS,
            reason="step 0 failed",
            details={
                "stage": "compile:step_0:heir-opt",
                "failure_kind": "error",
                "first_error_line": "error: bad op",
                "signature": "aaaa1111bbbb2222",
                "wall_time_s": 0.5,
                "cpu_time_s": 0.4,
                "peak_rss_bytes": 4096,
            },
            artifacts=_common.collect_artifacts(self.rs.root, c_paths),
        )
    )
    self.rs.write(
        records.Result(
            records.ResultKey(rid, "diagnose", "m_one", "p_heir"),
            "ok",
            TS,
            TS,
            details={
                "stage": "compile:step_0:heir-opt",
                "reproduced": True,
                "pass_name": "secretize",
                "pass_index": 1,
                "pass_count": 2,
                "failure_kind": "error",
                "first_error_line": "error: bad op",
                "signature": "aaaa1111bbbb2222",
            },
            artifacts=_common.collect_artifacts(
                self.rs.root, [d_out, d_err, pp_json, ir_dump]
            ),
        )
    )

  def test_detail_pages_artifacts_stderr_and_expired(self):
    rid = test_helpers.RUN_ID
    self._seed_failure_with_artifacts(rid)
    out_path = site.generate_site(self.rs, self.reg, now=NOW)
    index_txt = out_path.read_text(encoding="utf-8")
    slug = f"{rid}__m_one__p_heir.html"
    self.assertIn(f'href="details/{slug}"', index_txt)
    self.assertIn("Details &amp; IR dumps &rarr;", index_txt)

    data = site.build_site_data(self.rs, self.reg, generated_at=NOW())
    row = next(
        r
        for r in data["latest_rows"]
        if r["model_id"] == "m_one" and r["pipeline_id"] == "p_heir"
    )
    self.assertEqual(row["detail_page"], f"details/{slug}")
    kinds = [a["kind"] for a in row["artifacts"]]
    self.assertEqual(
        kinds, ["stderr", "stderr", "pass_pipeline", "mlir", "stdout", "stdout"]
    )

    detail_txt = (out_path.parent / "details" / slug).read_text(
        encoding="utf-8"
    )
    self.assertIn('href="../index.html"', detail_txt)
    for rel in (
        f"runs/{rid}/m_one/p_heir/step_00_heir-opt.stderr.log",
        f"runs/{rid}/m_one/p_heir/diagnose/diagnose.stderr.log",
        f"runs/{rid}/m_one/p_heir/diagnose/pass_pipeline.json",
        f"runs/{rid}/m_one/p_heir/diagnose/ir_dumps/0_canonicalize.mlir",
    ):
      self.assertIn(f'href="../../{rel}"', detail_txt)

    self.assertIn("diagnose stderr line", detail_txt)
    self.assertIn("line 94", detail_txt)
    self.assertNotIn("line 0\n", detail_txt)
    self.assertIn(
        "&lt;script&gt;alert(&quot;stderr&quot;)&lt;/script&gt;", detail_txt
    )
    for bad in (
        "<script>alert",
        "<img onerror",
        "innerHTML",
        "localStorage",
        "http://",
        "https://",
    ):
      self.assertNotIn(bad, detail_txt)

    # XSS check on direct render_detail_html with unsafe artifact path
    xss_detail = site.render_detail_html(
        {
            **row,
            "model_id": "<script>alert(1)</script>",
            "artifacts": [
                {"path": "javascript:alert(1)", "size": 10, "kind": "other"}
            ],
        },
        store_root=self.rs.root,
    )
    self.assertNotIn("<script>alert(1)</script>", xss_detail)
    self.assertNotIn('href="../../javascript:', xss_detail)

    # Expired artifacts case
    expired_now = lambda: NOW() + datetime.timedelta(days=91)
    site.generate_site(self.rs, self.reg, now=expired_now)
    expired_detail = (out_path.parent / "details" / slug).read_text(
        encoding="utf-8"
    )
    self.assertIn("st-expired", expired_detail)
    self.assertNotIn(f'href="../../runs/{rid}/', expired_detail)

  def test_report_zip_bundle_and_unzipped_navigation(self):
    rid = test_helpers.RUN_ID
    self._seed_failure_with_artifacts(rid, include_oversized=True)

    custom_out = pathlib.Path(self._td.name) / "custom_site" / "index.html"
    site.generate_site(
        self.rs, self.reg, now=NOW, output_path=custom_out, bundle_zip=False
    )
    self.assertTrue(custom_out.is_file())
    self.assertFalse((custom_out.parent / "report.zip").exists())

    out_path = site.generate_site(
        self.rs, self.reg, now=NOW, output_path=custom_out, bundle_zip=True
    )
    zip_path = out_path.parent / "report.zip"
    self.assertTrue(zip_path.is_file())
    slug = f"{rid}__m_one__p_heir.html"
    expected_entries = {
        "site/index.html",
        f"site/details/{slug}",
        f"runs/{rid}/m_one/p_heir/step_00_heir-opt.stderr.log",
        f"runs/{rid}/m_one/p_heir/step_00_heir-opt.stdout.log",
        f"runs/{rid}/m_one/p_heir/diagnose/diagnose.stderr.log",
        f"runs/{rid}/m_one/p_heir/diagnose/diagnose.stdout.log",
        f"runs/{rid}/m_one/p_heir/diagnose/pass_pipeline.json",
        f"runs/{rid}/m_one/p_heir/diagnose/ir_dumps/0_canonicalize.mlir",
    }
    with zipfile.ZipFile(zip_path, "r") as zf:
      names = set(zf.namelist())
      self.assertTrue(expected_entries.issubset(names), names)
      self.assertNotIn(f"runs/{rid}/m_one/p_heir/huge.mlir", names)
      unzip_dir = pathlib.Path(self._td.name) / "unzipped"
      zf.extractall(unzip_dir)

    unzipped_index = unzip_dir / "site" / "index.html"
    unzipped_detail = (unzipped_index.parent / f"details/{slug}").resolve()
    self.assertTrue(unzipped_detail.is_file())
    detail_html = unzipped_detail.read_text(encoding="utf-8")
    self.assertTrue(
        (unzipped_detail.parent / "../index.html").resolve().is_file()
    )
    for href in re.findall(r'href="(\.\./\.\./runs/[^"]+)"', detail_html):
      if href.endswith("/huge.mlir"):
        continue
      resolved = pathlib.Path(
          posixpath.normpath((unzipped_detail.parent / href).as_posix())
      )
      self.assertTrue(resolved.is_file(), f"Broken link after unzip: {href}")


if __name__ == "__main__":
  absltest.main()
