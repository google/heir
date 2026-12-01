"""Hermetic end-to-end tests for the inference benchmark CLI."""

import datetime
import io
import json
import pathlib
import re
import tempfile

from absl.testing import absltest
from benchmark.inference import cli
from benchmark.inference import records
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 30, 0, tzinfo=datetime.timezone.utc
)
FAKE_OPT = """dump=""; out=""; inp=""
while [ "$#" -gt 0 ]; do
  case "$1" in -o) out="$2"; shift 2;; --mlir-print-ir-tree-dir=*) dump="${1#--mlir-print-ir-tree-dir=}"; shift;; -*) shift;; *) inp="$1"; shift;; esac
done
if grep -q "m_two" "$inp"; then
  printf 'Pass Manager with 2 passes:\\nbuiltin.module(canonicalize,secretize)\\n' >&2
  [ -n "$dump" ] && mkdir -p "$dump" && printf '//ir\\n' > "$dump/0_canonicalize.mlir" && printf '//ir\\n' > "$dump/1_secretize.mlir"
  printf 'error: bad op\\n' >&2; exit 1
fi
cat "$inp" > "$out"
"""


class CliTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.tmp = pathlib.Path(self._td.name)
    self.store_dir, self.tools_dir = self.tmp / "store", self.tmp / "tools"
    test_helpers.write_fake_tool(self.tools_dir, "heir-opt", FAKE_OPT)
    test_helpers.write_fake_tool(self.tools_dir, "mlir-opt", FAKE_OPT)
    self.reg_path = self.tmp / "models.toml"
    test_helpers.make_registry(self.reg_path)
    self.run_id = records.make_run_id(NOW(), test_helpers.COMMIT)

  def test_end_to_end_phase_all_and_commit_derivation(self):
    routes = {
        f"/datasets/org/ds-one/resolve/{test_helpers.REV_DS}/data/test.parquet": (
            b"pq"
        ),
        f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json": b"{}",
        f"/org/model-one/resolve/{test_helpers.REV_M1}/model.safetensors": (
            b"w1"
        ),
        f"/org/model-one/resolve/{test_helpers.REV_M1}/preprocessor_config.json": (
            b"{}"
        ),
        f"/org/model-two/resolve/{test_helpers.REV_M2}/config.json": b"{}",
        f"/org/model-two/resolve/{test_helpers.REV_M2}/model.safetensors": (
            b"w2"
        ),
    }
    out, err = io.StringIO(), io.StringIO()
    with test_helpers.MockHFServer(routes) as srv:
      rc = cli.main(
          [
              "--phase=all",
              f"--store={self.store_dir}",
              f"--registry={self.reg_path}",
              f"--run-id={self.run_id}",
              f"--tools-dir={self.tools_dir}",
              f"--hf-base-url={srv.base_url}",
          ],
          baseline_runner=test_helpers.StubBaselineRunner(),
          exporter=test_helpers.StubExporter(),
          now=NOW,
          out=out,
          err=err,
      )
      self.assertEqual(rc, 0, err.getvalue())
      out2, err2 = io.StringIO(), io.StringIO()
      self.assertEqual(
          cli.main(
              [
                  "--phase=fetch",
                  f"--store={self.store_dir}",
                  f"--registry={self.reg_path}",
                  "--commit=deadbeef",
                  f"--hf-base-url={srv.base_url}",
              ],
              now=NOW,
              out=out2,
              err=err2,
          ),
          0,
          err2.getvalue(),
      )

    rs = store.ResultStore(self.store_dir)
    self.assertEqual(
        rs.read(records.ResultKey(self.run_id, "baseline", "m_one")).status,
        "ok",
    )
    self.assertEqual(
        rs.read(
            records.ResultKey(self.run_id, "compile", "m_one", "p_heir")
        ).status,
        "ok",
    )
    self.assertEqual(
        rs.read(
            records.ResultKey(self.run_id, "diagnose", "m_two", "p_heir")
        ).details["pass_name"],
        "secretize",
    )
    html_txt = (self.store_dir / "site" / "index.html").read_text(
        encoding="utf-8"
    )
    data = json.loads(
        re.search(
            r'<script id="site-data" type="application/json">(.*?)</script>',
            html_txt,
            re.DOTALL,
        ).group(1)
    )
    self.assertEqual(
        {
            (r["model_id"], r["pipeline_id"]): r["status"]
            for r in data["latest_rows"]
        }[("m_two", "p_heir")],
        "failed",
    )

  def test_exit_codes_2_and_1(self):
    bad_reg = self.tmp / "bad.toml"
    bad_reg.write_text("schema_version = 99\n", encoding="utf-8")
    for argv in (
        ["--phase=site", "--store=", f"--registry={self.reg_path}"],
        [
            "--phase=fetch",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
        ],
        [
            "--phase=compile",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
            f"--run-id={self.run_id}",
        ],
        ["--phase=site", f"--store={self.store_dir}", f"--registry={bad_reg}"],
        [
            "--phase=site",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
            "--timeout-s=nan",
        ],
        [
            "--phase=fetch",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
            f"--run-id={self.run_id}",
            "--site-output=/tmp/x.html",
        ],
        [
            "--phase=cpu_accuracy",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
            f"--run-id={self.run_id}",
            "--runner-runs=0",
        ],
        [
            "--phase=baseline",
            f"--store={self.store_dir}",
            f"--registry={self.reg_path}",
            f"--run-id={self.run_id}",
            "--baseline-max-samples=-1",
        ],
    ):
      self.assertEqual(
          cli.main(argv, out=io.StringIO(), err=io.StringIO()), 2, argv
      )
    err1 = io.StringIO()
    self.assertEqual(
        cli.main(
            [
                "--phase=site",
                "--store=/dev/null/store",
                f"--registry={self.reg_path}",
            ],
            out=io.StringIO(),
            err=err1,
        ),
        1,
    )
    self.assertIn("Fatal error:", err1.getvalue())

  def test_phase_all_runs_cpu_accuracy_for_cpu_pipeline(self):
    cpu_reg_p = self.tmp / "cpu.toml"
    cpu_reg_p.write_text(
        self.reg_path.read_text("utf-8").replace(
            'run = "none"', 'run = "cpu"', 1
        ),
        encoding="utf-8",
    )
    routes = {
        f"/datasets/org/ds-one/resolve/{test_helpers.REV_DS}/data/test.parquet": (
            b"pq"
        ),
        f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json": b"{}",
        f"/org/model-one/resolve/{test_helpers.REV_M1}/model.safetensors": (
            b"w1"
        ),
        f"/org/model-one/resolve/{test_helpers.REV_M1}/preprocessor_config.json": (
            b"{}"
        ),
        f"/org/model-two/resolve/{test_helpers.REV_M2}/config.json": b"{}",
        f"/org/model-two/resolve/{test_helpers.REV_M2}/model.safetensors": (
            b"w2"
        ),
    }
    rs = store.ResultStore(self.tmp / "cpu_store")
    out, err = io.StringIO(), io.StringIO()
    with test_helpers.MockHFServer(routes) as srv:
      rc = cli.main(
          [
              "--phase=all",
              f"--store={rs.root}",
              f"--registry={cpu_reg_p}",
              f"--run-id={self.run_id}",
              f"--tools-dir={self.tools_dir}",
              "--runner-runs=2",
              f"--hf-base-url={srv.base_url}",
          ],
          baseline_runner=test_helpers.StubBaselineRunner(),
          exporter=test_helpers.StubExporter(),
          now=NOW,
          out=out,
          err=err,
      )
    self.assertEqual(rc, 0, err.getvalue())
    self.assertIn("cpu_accuracy", out.getvalue())
    self.assertEqual(
        rs.read(
            records.ResultKey(self.run_id, "cpu_accuracy", "m_one", "p_heir")
        ).status,
        "not_run",
    )

  def test_phase_baseline_standalone(self):
    rs = store.ResultStore(self.tmp / "base_store")
    reg = test_helpers.make_registry()
    test_helpers.seed_fetched_model(rs, reg.models["m_one"])
    test_helpers.seed_fetched_dataset(rs, reg.datasets["ds_one"])
    out, err = io.StringIO(), io.StringIO()
    rc = cli.main(
        [
            "--phase=baseline",
            f"--store={rs.root}",
            f"--registry={self.reg_path}",
            f"--run-id={self.run_id}",
            "--baseline-max-samples=0",
        ],
        baseline_runner=test_helpers.StubBaselineRunner(),
        now=NOW,
        out=out,
        err=err,
    )
    self.assertEqual(rc, 0, err.getvalue())
    self.assertIn("baseline", out.getvalue())
    r1 = rs.read(records.ResultKey(self.run_id, "baseline", "m_one"))
    self.assertEqual(r1.status, "ok")
    self.assertIsNone(r1.details["inputs"]["max_samples"])
    self.assertEqual(
        rs.read(records.ResultKey(self.run_id, "baseline", "m_two")).status,
        "not_run",
    )


if __name__ == "__main__":
  absltest.main()
