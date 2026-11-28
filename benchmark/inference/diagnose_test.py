"""Unit tests for the diagnose phase and IR dump retention."""

import datetime
import pathlib
import tempfile

from absl.testing import absltest
from benchmark.inference import compile as compile_phase
from benchmark.inference import diagnose
from benchmark.inference import records
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc
)
DIAG_TOOL = """tree=""
out=""
in_p=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2;;
    --mlir-print-ir-tree-dir=*) tree="${1#--mlir-print-ir-tree-dir=}"; shift;;
    -*) shift;;
    *) in_p="$1"; shift;;
  esac
done
printf 'Pass Manager with 3 passes:\\nbuiltin.module(func.func(canonicalize, cse), secret-to-bgv{deg=1024})\\n' >&2
if [ -n "$tree" ]; then
  mkdir -p "$tree/m/f"
  printf '%020d\\n' 0 > "$tree/m/f/0_0_canonicalize.mlir"
  printf '%020d\\n' 1 > "$tree/m/f/0_1_cse.mlir"
  printf '%020d\\n' 2 > "$tree/m/1_secret-to-bgv.mlir"
fi
if [ "${DIAG_FAIL:-1}" = "1" ]; then
  printf 'model.mlir:1:1: error: bad secret-to-bgv\\n' >&2
  exit 1
fi
cat "$in_p" > "$out"
"""


class DiagnoseTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.tmp = pathlib.Path(self._td.name)
    self.rs = store.ResultStore(self.tmp / "store")
    self.tools = self.tmp / "tools"
    self.reg = test_helpers.make_registry()

  def test_parse_pass_pipeline(self):
    self.assertEqual(diagnose.parse_pass_pipeline(""), ())
    self.assertEqual(diagnose.parse_pass_pipeline("builtin.module()"), ())
    self.assertEqual(
        diagnose.parse_pass_pipeline("builtin.module(canonicalize) extra"), ()
    )
    self.assertEqual(
        diagnose.parse_pass_pipeline('builtin.module(p{a="}")'), ()
    )
    compact = (
        'builtin.module(func.func(canonicalize, cse), p{opt="\\"}",'
        " nested={a,b}})"
    )
    self.assertEqual(
        diagnose.parse_pass_pipeline(compact), ("canonicalize", "cse", "p")
    )
    stderr = (
        "Pass Manager with 2 passes:\nbuiltin.module(canonicalize,"
        " secretize)\nerror: fail\n"
    )
    self.assertEqual(
        diagnose.parse_pass_pipeline(stderr), ("canonicalize", "secretize")
    )

  def test_discover_and_prune_ir_dumps(self):
    ddir = self.tmp / "dumps"
    (ddir / "sub").mkdir(parents=True)
    for idx, name in enumerate(("0_a", "1_b", "2_c", "3_d")):
      (ddir / "sub" / f"{name}.mlir").write_bytes(b"x" * 20)
    disc = diagnose.discover_ir_dumps(ddir)
    self.assertEqual([d.pass_name for d in disc], ["a", "b", "c", "d"])
    kept, trunc = diagnose.prune_ir_dumps(
        ddir,
        disc,
        diagnose.DumpPolicy(max_predecessors=1, max_model_bytes=30),
        remaining_run_bytes=25,
    )
    self.assertTrue(trunc)
    self.assertEqual([d.pass_name for d in kept], ["d"])

  def test_diagnose_attribution_and_run_budget(self):
    test_helpers.seed_export_ok(self.rs, self.reg, "m_one")
    test_helpers.seed_export_ok(self.rs, self.reg, "m_two")
    test_helpers.write_fake_tool(self.tools, "heir-opt", DIAG_TOOL)
    test_helpers.write_fake_tool(self.tools, "mlir-opt", DIAG_TOOL)

    compile_phase.compile_all(
        self.rs, test_helpers.RUN_ID, self.reg, tools_dir=self.tools, now=NOW
    )
    res = diagnose.diagnose_all(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        tools_dir=self.tools,
        policy=diagnose.DumpPolicy(
            max_predecessors=2, max_model_bytes=100, max_run_bytes=50
        ),
        now=NOW,
    )
    d1 = res[("m_one", "p_heir")]
    self.assertEqual(d1.status, "ok", d1.reason)
    self.assertTrue(d1.details["reproduced"])
    self.assertEqual(d1.details["pass_name"], "secret-to-bgv")
    self.assertEqual(d1.details["pass_index"], 2)
    self.assertEqual(d1.details["pass_count"], 3)
    self.assertLessEqual(
        sum(r.details["dumps_bytes"] for r in res.values()), 50
    )


if __name__ == "__main__":
  absltest.main()
