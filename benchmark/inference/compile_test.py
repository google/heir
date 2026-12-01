"""Unit tests for the compilation phase."""

import datetime
import pathlib
import signal
import tempfile

from absl.testing import absltest
from benchmark.inference import compile as compile_phase
from benchmark.inference import records
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc
)
OK_SCRIPT = """in_p=""
out_p=""
while [ "$#" -gt 0 ]; do
  case "$1" in -o) out_p="$2"; shift 2;; -*) shift;; *) in_p="$1"; shift;; esac
done
cat "$in_p" > "$out_p"
"""


class CompileTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.tmp = pathlib.Path(self._td.name)
    self.rs = store.ResultStore(self.tmp / "store")
    self.tools = self.tmp / "tools"
    self.reg = test_helpers.make_registry()

  def test_normalization_signature_and_classification(self):
    line = "/tmp/build/m.mlir:12:4: error: bad %arg0 at 0xdeadbeef count 42"
    norm = compile_phase.normalize_error_line(line)
    self.assertNotIn("/tmp/build", norm)
    self.assertIn("<PATH>", norm)
    self.assertIn("<SSA>", norm)
    self.assertIn("<HEX>", norm)
    s1 = compile_phase.compute_failure_signature(
        "compile:step_0:heir-opt", "secretize", line
    )
    s2 = compile_phase.compute_failure_signature(
        "compile:step_0:heir-opt",
        "secretize",
        "/x/y/z.mlir:9:1: error: bad %x at 0x1 count 99",
    )
    self.assertEqual(s1, s2)
    self.assertEqual(
        compile_phase.classify_failure(0, "", timed_out=True), "timeout"
    )
    self.assertEqual(compile_phase.classify_failure(-signal.SIGKILL, ""), "oom")
    self.assertEqual(compile_phase.classify_failure(1, "std::bad_alloc"), "oom")
    self.assertEqual(
        compile_phase.classify_failure(-signal.SIGSEGV, ""), "crash"
    )
    self.assertEqual(
        compile_phase.classify_failure(1, "error: invalid op"), "error"
    )

  def test_multi_step_success_and_missing_export_or_tool(self):
    r_no_exp = compile_phase.compile_model_pipeline(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        "m_two",
        "p_two",
        tools_dir=self.tools,
        now=NOW,
    )
    self.assertEqual(r_no_exp.status, "not_run")

    run2 = f"20261126T001500Z_{'3' * 40}"
    test_helpers.seed_export_ok(self.rs, self.reg, "m_two", run2)
    r_no_tool = compile_phase.compile_model_pipeline(
        self.rs,
        run2,
        self.reg,
        "m_two",
        "p_two",
        tools_dir=self.tools,
        now=NOW,
    )
    self.assertEqual(r_no_tool.status, "infra_error")

    test_helpers.write_fake_tool(self.tools, "heir-opt", OK_SCRIPT)
    test_helpers.write_fake_tool(self.tools, "mlir-opt", OK_SCRIPT)
    r_ok = compile_phase.compile_model_pipeline(
        self.rs,
        run2,
        self.reg,
        "m_two",
        "p_two",
        tools_dir=self.tools,
        attempt=2,
        now=NOW,
    )
    self.assertEqual(r_ok.status, "ok", r_ok.reason)
    self.assertEqual(len(r_ok.details["steps"]), 2)
    self.assertEqual(r_ok.details["stage"], "compile:done")

  def test_failure_timeout_and_cwd_in_run_tool_process(self):
    test_helpers.seed_export_ok(self.rs, self.reg, "m_one")
    test_helpers.write_fake_tool(
        self.tools,
        "heir-opt",
        "echo 'model.mlir:1:1: error: bad op' >&2\nexit 1\n",
    )
    r_fail = compile_phase.compile_model_pipeline(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        "m_one",
        "p_heir",
        tools_dir=self.tools,
        now=NOW,
    )
    self.assertEqual(r_fail.status, "failed")
    self.assertEqual(r_fail.details["failure_kind"], "error")

    run2 = f"20261126T002000Z_{'2' * 40}"
    test_helpers.seed_export_ok(self.rs, self.reg, "m_one", run2)
    test_helpers.write_fake_tool(self.tools, "heir-opt", "sleep 5\n")
    r_to = compile_phase.compile_model_pipeline(
        self.rs,
        run2,
        self.reg,
        "m_one",
        "p_heir",
        tools_dir=self.tools,
        timeout_s=0.1,
        now=NOW,
    )
    self.assertEqual(r_to.status, "timed_out")
    self.assertEqual(r_to.details["failure_kind"], "timeout")

    # Verify cwd parameter in run_tool_process.
    so, se = self.tmp / "pwd.out", self.tmp / "pwd.err"
    rc, tout, *_ = compile_phase.run_tool_process(
        ["/bin/sh", "-c", "pwd"], so, se, 5.0, cwd=self.tools
    )
    self.assertEqual(rc, 0)
    self.assertFalse(tout)
    self.assertEqual(
        pathlib.Path(so.read_text().strip()).resolve(), self.tools.resolve()
    )
    absl_err = (
        "WARNING: Logging before InitGoogle() is written to STDERR\n"
        "Pass Manager with 143 passes:\n"
        "F0000 00:00:1.0 123 logging.cc:48] assert.h assertion failed at x\n"
    )
    self.assertIn(
        "assertion failed", compile_phase.extract_first_error_line(absl_err)
    )
    self.assertEqual(compile_phase.classify_failure(-6, absl_err), "crash")


if __name__ == "__main__":
  absltest.main()
