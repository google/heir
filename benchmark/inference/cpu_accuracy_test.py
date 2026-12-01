"""Hermetic unit tests for cpu_runner and cpu_accuracy."""

import datetime
import hashlib
import json
import os
import pathlib
import struct
import tempfile

from absl.testing import absltest
from benchmark.inference import compile as compile_phase
from benchmark.inference import cpu_accuracy
from benchmark.inference import cpu_runner
from benchmark.inference import export
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 15, 0, tzinfo=datetime.timezone.utc
)
RUN_ID = test_helpers.RUN_ID
IN_BYTES = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
OUT_BYTES = struct.pack("<2f", 3.0, 10.0)


def _find_test_so() -> pathlib.Path:
  local = pathlib.Path(__file__).with_name("libtest_model.so")
  if local.is_file():
    return local
  sd = os.environ.get("TEST_SRCDIR", "")
  return (
      pathlib.Path(sd)
      / "google3/third_party/heir/benchmark/inference/libtest_model.so"
  )


def _make_cpu_registry(two_models: bool = False) -> registry.Registry:
  extra = ""
  if two_models:
    extra = f"""
[models.m_two]
source = "huggingface"
repo = "org/model-two"
revision = "{test_helpers.REV_M2}"
files = ["config.json", "model.safetensors"]
task = "image-classification"
license = "mit"
dataset = "ds_one"
pipelines = ["p_cpu"]
"""
  return registry.parse_registry(f"""schema_version = 1
[pipelines.p_cpu]
description = "CPU pipeline"
run = "cpu"
[[pipelines.p_cpu.steps]]
tool = "heir-opt"
flags = ["--canonicalize"]
[pipelines.p_none]
description = "Compile only"
run = "none"
[[pipelines.p_none.steps]]
tool = "heir-opt"
flags = ["--canonicalize"]
[datasets.ds_one]
source = "huggingface"
repo = "org/ds-one"
revision = "{test_helpers.REV_DS}"
split = "test"
files = ["data/test.parquet"]
input_column = "image"
label_column = "label"
license = "mit"
[models.m_one]
source = "huggingface"
repo = "org/model-one"
revision = "{test_helpers.REV_M1}"
files = ["config.json", "model.safetensors"]
task = "image-classification"
license = "apache-2.0"
dataset = "ds_one"
pipelines = ["p_cpu", "p_none"]
{extra}""")


def _seed_export(
    rs: store.ResultStore,
    reg: registry.Registry,
    model_id: str,
    *,
    in_bytes: bytes | None = IN_BYTES,
    out_bytes: bytes | None = OUT_BYTES,
    calibrated: bool = True,
) -> pathlib.Path:
  test_helpers.seed_fetched_model(rs, reg.models[model_id])

  class _Exp:

    def versions(self) -> export.ToolVersions:
      return test_helpers.VERSIONS

    def export(
        self, m: registry.Model, m_dir: pathlib.Path
    ) -> export.ExportPayload:
      del m_dir
      return export.ExportPayload(
          f"module @{m.id} {{}}\n",
          "main",
          (1, 4),
          "float32",
          (1, 2),
          "float32",
          test_helpers.VERSIONS,
          in_bytes,
          out_bytes,
          calibrated=calibrated,
      )

  res = export.export_model(rs, RUN_ID, reg, model_id, exporter=_Exp())
  assert res.status == "ok", res.reason
  return export.export_dir_for(rs, model_id, res.details["export_key"])


def _seed_compile(
    rs: store.ResultStore,
    model_id: str,
    pipeline_id: str,
    *,
    so_bytes: bytes | None = None,
    manifest_obj: dict[str, object] | None = None,
    include_so: bool = True,
    include_manifest: bool = True,
) -> tuple[pathlib.Path | None, pathlib.Path | None]:
  cdir = compile_phase.compile_dir_for(rs, RUN_ID, model_id, pipeline_id)
  cdir.mkdir(parents=True, exist_ok=True)
  arts: list[records.Artifact] = []
  so_p = mf_p = None
  if include_so:
    so_p = cdir / "model.so"
    data = _find_test_so().read_bytes() if so_bytes is None else so_bytes
    so_p.write_bytes(data)
    arts.append(
        records.Artifact(
            so_p.relative_to(rs.root).as_posix(),
            hashlib.sha256(data).hexdigest(),
            len(data),
        )
    )
  if include_manifest:
    mf_p = cdir / "interface_manifest.json"
    obj = manifest_obj or {
        "functions": [{
            "name": "main",
            "params": [{
                "index": 0,
                "type": {"memref": {"shape": [1, 4], "element_type": "f32"}},
            }],
            "return_type": {"memref": {"shape": [1, 2], "element_type": "f32"}},
            "interface": {"roles": ["entry"]},
        }]
    }
    raw = json.dumps(obj).encode("utf-8")
    mf_p.write_bytes(raw)
    arts.append(
        records.Artifact(
            mf_p.relative_to(rs.root).as_posix(),
            hashlib.sha256(raw).hexdigest(),
            len(raw),
        )
    )
  arts.sort(key=lambda a: a.path)
  rs.write(
      records.Result(
          records.ResultKey(RUN_ID, "compile", model_id, pipeline_id),
          "ok",
          "2026-11-26T00:10:00Z",
          "2026-11-26T00:10:05Z",
          details={"stage": "compile:done"},
          artifacts=tuple(arts),
      )
  )
  return so_p, mf_p


class CpuAccuracyTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.tmp = pathlib.Path(self._td.name)
    self.rs = store.ResultStore(self.tmp / "store")
    self.rs.root.mkdir()

  def test_real_so_end_to_end_and_both_manifest_formats(self):
    reg = _make_cpu_registry()
    _seed_export(self.rs, reg, "m_one", calibrated=True)
    _seed_compile(self.rs, "m_one", "p_cpu")
    res = cpu_accuracy.run_cpu_accuracy(
        self.rs, RUN_ID, reg, "m_one", "p_cpu", runs=3, now=NOW
    )
    se_p = (
        cpu_accuracy.cpu_accuracy_dir_for(self.rs, RUN_ID, "m_one", "p_cpu")
        / "stderr.log"
    )
    se_txt = se_p.read_text("utf-8", errors="replace") if se_p.is_file() else ""
    self.assertEqual(res.status, "ok", f"{res.reason}\n{se_txt}")
    self.assertLess(res.details["max_abs_error"], 1e-6)
    self.assertEqual(res.details["predicted_class"], 1)
    self.assertTrue(res.details["calibrated"])
    self.assertGreater(res.details["peak_rss_bytes"], 0)
    self.assertGreaterEqual(res.details["eval_time_s"], 0.0)
    self.assertLessEqual(
        res.details["eval_time_min_s"], res.details["eval_time_max_s"]
    )

    # Test simple manifest format + direct cpu_runner.run_so.
    in_p = self.tmp / "in.bin"
    in_p.write_bytes(IN_BYTES)
    mf_p = self.tmp / "simple.json"
    mf_p.write_text(
        json.dumps({
            "functions": [{
                "name": "main",
                "ciface_name": "_mlir_ciface_main",
                "args": [{"shape": [1, 4], "element_type": "float32"}],
                "results": [{"shape": [1, 2], "element_type": "float32"}],
            }]
        }),
        encoding="utf-8",
    )
    rep = cpu_runner.run_so(_find_test_so(), mf_p, [in_p], runs=2)
    self.assertIsNone(rep["max_abs_error"])
    self.assertEqual(rep["predicted_class"], 1)

  def test_tamper_rejection_and_symlink_refusal(self):
    for case in (
        "so",
        "manifest",
        "sample_input",
        "sample_output",
        "missing_so",
    ):
      rs = store.ResultStore(self.tmp / f"s_{case}")
      rs.root.mkdir()
      reg = _make_cpu_registry()
      edir = _seed_export(rs, reg, "m_one")
      so_p, mf_p = _seed_compile(rs, "m_one", "p_cpu", so_bytes=b"ELF")
      assert so_p and mf_p
      if case == "so":
        so_p.write_bytes(b"BAD")
      elif case == "manifest":
        mf_p.write_bytes(b"{}")
      elif case == "sample_input":
        (edir / "sample_input.bin").write_bytes(b"BAD")
      elif case == "sample_output":
        (edir / "sample_output.bin").write_bytes(b"BAD")
      else:
        so_p.unlink()
      sentinel = self.tmp / f"ran_{case}"
      runner = test_helpers.write_fake_tool(
          self.tmp / f"bin_{case}", "r", f'touch "{sentinel}"\n'
      )
      res = cpu_accuracy.run_cpu_accuracy(
          rs, RUN_ID, reg, "m_one", "p_cpu", runner_bin=runner, now=NOW
      )
      self.assertEqual(res.status, "infra_error", case)
      self.assertFalse(sentinel.exists(), case)

    ext = self.tmp / "ext.so"
    ext.write_bytes(b"x")
    reg = _make_cpu_registry()
    _seed_export(self.rs, reg, "m_one")
    so_p, _ = _seed_compile(self.rs, "m_one", "p_cpu", so_bytes=b"ELF")
    assert so_p
    so_p.unlink()
    so_p.symlink_to(ext)
    with self.assertRaises(records.RecordError):
      cpu_accuracy.run_cpu_accuracy(
          self.rs, RUN_ID, reg, "m_one", "p_cpu", now=NOW
      )

  def test_preconditions_timeout_and_retries(self):
    reg = _make_cpu_registry(two_models=True)
    self.assertEqual(
        cpu_accuracy.run_cpu_accuracy(
            self.rs, RUN_ID, reg, "m_one", "p_none", now=NOW
        ).status,
        "not_run",
    )
    self.assertEqual(
        cpu_accuracy.run_cpu_accuracy(
            self.rs, RUN_ID, reg, "m_one", "p_cpu", now=NOW
        ).status,
        "not_run",
    )
    rs_to = store.ResultStore(self.tmp / "s_to")
    rs_to.root.mkdir()
    _seed_export(rs_to, reg, "m_one")
    _seed_compile(rs_to, "m_one", "p_cpu", so_bytes=b"ELF")
    slow = test_helpers.write_fake_tool(self.tmp / "t", "slow", "sleep 5\n")
    res_to = cpu_accuracy.run_cpu_accuracy(
        rs_to,
        RUN_ID,
        reg,
        "m_one",
        "p_cpu",
        runner_bin=slow,
        timeout_s=0.1,
        now=NOW,
    )
    self.assertEqual(res_to.status, "timed_out")

    rs2 = store.ResultStore(self.tmp / "s_retry")
    rs2.root.mkdir()
    for mid in ("m_one", "m_two"):
      _seed_export(rs2, reg, mid)
      _seed_compile(rs2, mid, "p_cpu")
    r1 = cpu_accuracy.run_cpu_accuracy_all(
        rs2,
        RUN_ID,
        reg,
        runner_bin=self.tmp / "missing",
        max_attempts=2,
        now=NOW,
    )
    self.assertEqual(r1[("m_one", "p_cpu")].status, "infra_error")
    r2 = cpu_accuracy.run_cpu_accuracy_all(
        rs2, RUN_ID, reg, max_attempts=2, now=NOW
    )
    self.assertEqual(
        (r2[("m_one", "p_cpu")].status, r2[("m_one", "p_cpu")].attempt),
        ("ok", 2),
    )
    self.assertEqual(r2[("m_one", "p_none")].status, "not_run")


if __name__ == "__main__":
  absltest.main()
