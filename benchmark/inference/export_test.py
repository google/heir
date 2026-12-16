"""Unit tests for the Torch-MLIR export phase."""

import builtins
import dataclasses
import datetime
import importlib.metadata
import json
import pathlib
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from benchmark.inference import export
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc
)


class ExportTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.rs = store.ResultStore(pathlib.Path(self._td.name) / "store")
    self.reg = test_helpers.make_registry()

  def test_export_key_and_dir_validation(self):
    m1 = self.reg.models["m_one"]
    v1 = test_helpers.VERSIONS
    v2 = export.ToolVersions("2.9.0", v1.torch_mlir, v1.transformers)
    k1 = export.compute_export_key(m1, v1)
    m_rev = dataclasses.replace(
        m1, source=dataclasses.replace(m1.source, revision="f" * 40)
    )
    self.assertNotEqual(k1, export.compute_export_key(m_rev, v1))
    self.assertNotEqual(k1, export.compute_export_key(m1, v2))
    self.assertNotEqual(
        k1,
        export.compute_export_key(
            dataclasses.replace(m1, input_shape=(1, 784)), v1
        ),
    )
    self.assertNotEqual(
        k1,
        export.compute_export_key(
            dataclasses.replace(m1, input_type="other"), v1
        ),
    )
    self.assertTrue(
        export.export_dir_for(self.rs, "m_one", k1).as_posix().endswith(k1)
    )
    for mid, key in (
        ("../evil", k1),
        ("Bad-Id", k1),
        ("m_one", "../escape"),
        ("m_one", "short"),
        ("m_one", "A" * 16),
    ):
      with self.assertRaises(ValueError):
        export.export_dir_for(self.rs, mid, key)

  def test_export_happy_path_caching_and_recovery(self):
    self.assertEqual(
        export.export_model(
            self.rs,
            test_helpers.RUN_ID,
            self.reg,
            "m_one",
            exporter=test_helpers.StubExporter(),
            now=NOW,
        ).status,
        "not_run",
    )
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    stub = test_helpers.StubExporter()
    r1 = export.export_model(
        self.rs,
        f"20261126T001500Z_{'3' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertEqual(r1.status, "ok", r1.reason)
    self.assertEqual(r1.started_at, "2026-11-26T00:10:00Z")
    self.assertFalse(r1.details["cached"])
    edir = export.export_dir_for(self.rs, "m_one", r1.details["export_key"])
    self.assertEqual(export.load_export_manifest(edir).model_id, "m_one")

    r2 = export.export_model(
        self.rs,
        f"20261126T002000Z_{'2' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertTrue(r2.details["cached"])

    # Missing sample file or corrupt manifest triggers a clean re-export.
    (edir / "sample_input.bin").unlink()
    r3 = export.export_model(
        self.rs,
        f"20261126T002500Z_{'4' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertEqual(r3.status, "ok", r3.reason)
    self.assertFalse(r3.details["cached"])

    # Unsafe sample path in cached manifest triggers a clean re-export.
    mf_path = edir / "export_manifest.json"
    mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
    mf_data["sample_input"]["path"] = "../escape.bin"
    mf_path.write_text(json.dumps(mf_data), encoding="utf-8")
    r_unsafe = export.export_model(
        self.rs,
        f"20261126T002700Z_{'7' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertEqual(r_unsafe.status, "ok", r_unsafe.reason)
    self.assertFalse(r_unsafe.details["cached"])

    mf_path.write_text("{bad", encoding="utf-8")
    with self.assertRaises(ValueError):
      export.load_export_manifest(edir)
    r4 = export.export_model(
        self.rs,
        f"20261126T003000Z_{'5' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertEqual(r4.status, "ok", r4.reason)
    self.assertFalse(r4.details["cached"])

  def test_export_without_samples_and_unexpected_error(self):
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])

    class NoSamples(test_helpers.StubExporter):

      def export(self, model, model_dir):
        return dataclasses.replace(
            super().export(model, model_dir),
            sample_input_bytes=None,
            sample_output_bytes=None,
        )

    r_ok = export.export_model(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        "m_one",
        exporter=NoSamples(),
        now=NOW,
    )
    self.assertEqual(r_ok.status, "ok", r_ok.reason)
    edir = export.export_dir_for(self.rs, "m_one", r_ok.details["export_key"])
    mf = export.load_export_manifest(edir)
    self.assertIsNone(mf.sample_input)
    self.assertIsNone(mf.sample_output)

    class Boom(test_helpers.StubExporter):

      def versions(self):
        return export.ToolVersions("9.9.9", "1", "1")

      def export(self, model, model_dir):
        raise RuntimeError("boom")

    r_fail = export.export_model(
        self.rs,
        f"20261126T003500Z_{'6' * 40}",
        self.reg,
        "m_one",
        exporter=Boom(),
        now=NOW,
    )
    self.assertEqual(r_fail.status, "failed")
    self.assertIn("RuntimeError: boom", r_fail.reason)

  def test_export_all_retries_infra_error(self):
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_two"])
    calls = {"n": 0}

    class Flaky(test_helpers.StubExporter):

      def export(self, model, model_dir):
        if model.id == "m_one" and (
            calls.__setitem__("n", calls["n"] + 1) or calls["n"] == 1
        ):
          raise export.ExportError("oom", status="infra_error")
        if model.id == "m_two":
          raise export.ExportError("bad op")
        return super().export(model, model_dir)

    exp = Flaky()
    r1 = export.export_all(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        exporter=exp,
        max_attempts=2,
        now=NOW,
    )
    self.assertEqual(
        (r1["m_one"].status, r1["m_two"].status), ("infra_error", "failed")
    )
    r2 = export.export_all(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        exporter=exp,
        max_attempts=2,
        now=NOW,
    )
    self.assertEqual((r2["m_one"].status, r2["m_one"].attempt), ("ok", 2))

  def test_torch_mlir_exporter_lazy_imports_and_modes(self):
    orig = builtins.__import__

    def no_deps(name, *a, **kw):
      if name in ("torch", "transformers", "torch_mlir"):
        raise ImportError(name)
      return orig(name, *a, **kw)

    with mock.patch("builtins.__import__", side_effect=no_deps):
      with self.assertRaises(export.ExportError) as ctx:
        export.TorchMlirExporter().versions()
      self.assertEqual(ctx.exception.status, "infra_error")

    bad_model = dataclasses.replace(
        self.reg.models["m_one"], input_type="text_tokens"
    )
    with self.assertRaises(export.ExportError) as ctx:
      export.TorchMlirExporter().export(bad_model, pathlib.Path("/unused"))
    self.assertEqual(ctx.exception.status, "failed")

    class FakeTensor:

      def __init__(self, shape, vals):
        self.shape, self._vals = shape, vals

      def detach(self):
        return self

      def cpu(self):
        return self

      def contiguous(self):
        return self

      def to(self, _):
        return self

      def reshape(self, *shape):
        assert shape == (-1,), shape
        return self

      def tolist(self):
        return self._vals

    class FakeMod:

      def eval(self):
        return self

      def __call__(self, *a):
        return self.forward(*a)

    mdir = test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    fake_model = mock.MagicMock()
    fake_model.eval.return_value = fake_model
    fake_model.return_value = types.SimpleNamespace(
        logits=FakeTensor((1, 2), [0.1, 0.2])
    )
    fake_torch = types.SimpleNamespace(
        __version__="2.8.0",
        float32="f32",
        nn=types.SimpleNamespace(Module=FakeMod),
        zeros=lambda s, dtype=None: FakeTensor(s, [0.0]),
        no_grad=lambda: mock.MagicMock(
            __enter__=lambda s: None, __exit__=lambda s, *a: None
        ),
    )
    fake_tfm = types.SimpleNamespace(
        AutoModel=mock.MagicMock(
            from_pretrained=mock.MagicMock(return_value=fake_model)
        ),
        AutoModelForImageClassification=mock.MagicMock(
            from_pretrained=mock.MagicMock(return_value=fake_model)
        ),
    )
    fake_tm = types.SimpleNamespace(
        __version__=" ",
        fx=types.SimpleNamespace(
            OutputType=types.SimpleNamespace(LINALG_ON_TENSORS="linalg"),
            export_and_import=mock.MagicMock(return_value="module {}\n"),
        ),
    )
    with mock.patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "transformers": fake_tfm,
            "torch_mlir": fake_tm,
            "torch_mlir.fx": fake_tm.fx,
        },
    ):
      with mock.patch.object(
          importlib.metadata,
          "version",
          side_effect=lambda dist: (
              "4.48.0"
              if dist == "transformers"
              else (_ for _ in ()).throw(
                  importlib.metadata.PackageNotFoundError(dist)
              )
          ),
      ):
        vers = export.TorchMlirExporter().versions()
      self.assertEqual(vers, export.ToolVersions("2.8.0", "unknown", "4.48.0"))

      payload = export.TorchMlirExporter().export(
          self.reg.models["m_one"], mdir
      )
      fake_tfm.AutoModelForImageClassification.from_pretrained.side_effect = (
          ValueError("not an image classification auto_map")
      )
      # Raw tensor return (no .logits), as used by custom AutoModel classes.
      fake_model.return_value = FakeTensor((1, 10), [0.0] * 10)
      py_model = dataclasses.replace(
          self.reg.models["m_one"],
          source=dataclasses.replace(
              self.reg.models["m_one"].source,
              files=(*self.reg.models["m_one"].source.files, "modeling_mlp.py"),
          ),
      )
      fallback_payload = export.TorchMlirExporter().export(py_model, mdir)
    self.assertEqual(payload.input_shape, (1, 3, 32, 32))
    self.assertEqual(payload.output_shape, (1, 2))
    self.assertEqual(fallback_payload.input_shape, (1, 3, 32, 32))
    self.assertEqual(fallback_payload.output_shape, (1, 10))
    self.assertEqual(
        fake_tfm.AutoModelForImageClassification.from_pretrained.call_args_list[
            0
        ].kwargs,
        {
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
        },
    )
    self.assertEqual(
        fake_tfm.AutoModel.from_pretrained.call_args.kwargs,
        {
            "local_files_only": True,
            "trust_remote_code": True,
            "use_safetensors": True,
        },
    )


if __name__ == "__main__":
  absltest.main()
