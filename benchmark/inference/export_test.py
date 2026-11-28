"""Unit tests for the Torch-MLIR export phase."""

import builtins
import datetime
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

  def test_export_happy_path_caching_and_missing_fetch(self):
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
    self.assertFalse(r1.details["cached"])
    self.assertEqual(
        export.load_export_manifest(
            export.export_dir_for(self.rs, "m_one", r1.details["export_key"])
        ).model_id,
        "m_one",
    )
    r2 = export.export_model(
        self.rs,
        f"20261126T002000Z_{'2' * 40}",
        self.reg,
        "m_one",
        exporter=stub,
        now=NOW,
    )
    self.assertTrue(r2.details["cached"])

  def test_export_all_retries_infra_error(self):
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_two"])
    calls = {"n": 0}

    class Flaky(test_helpers.StubExporter):

      def export(self, model, model_dir):
        if model.id == "m_one" and (
            calls.__setitem__("n", calls["n"] + 1) or calls["n"] == 1
        ):
          raise export.InfraExportError("oom")
        if model.id == "m_two":
          raise export.PermanentExportError("bad op")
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

  def test_torch_mlir_exporter_lazy_imports_and_safety_flags(self):
    orig = builtins.__import__

    def no_deps(name, *a, **kw):
      if name in ("torch", "transformers", "torch_mlir"):
        raise ImportError(name)
      return orig(name, *a, **kw)

    with mock.patch("builtins.__import__", side_effect=no_deps):
      with self.assertRaises(export.InfraExportError):
        export.TorchMlirExporter().versions()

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

      def reshape(self, _):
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
        __version__="4.48.0",
        AutoConfig=mock.MagicMock(
            from_pretrained=mock.MagicMock(
                return_value=types.SimpleNamespace(
                    num_channels=3, image_size=32
                )
            )
        ),
        AutoImageProcessor=mock.MagicMock(
            from_pretrained=mock.MagicMock(
                return_value=types.SimpleNamespace(
                    size={"height": 32, "width": 32}
                )
            )
        ),
        AutoModelForImageClassification=mock.MagicMock(
            from_pretrained=mock.MagicMock(return_value=fake_model)
        ),
    )
    fake_tm = types.SimpleNamespace(
        __version__="20260101.1",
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
      payload = export.TorchMlirExporter().export(
          self.reg.models["m_one"], mdir
      )
    self.assertEqual(payload.input_shape, (1, 3, 32, 32))
    self.assertEqual(
        fake_tfm.AutoModelForImageClassification.from_pretrained.call_args.kwargs,
        {
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
        },
    )
    # Transformers 5.x SizeDict exposes height/width as attributes, not a dict.
    self.assertEqual(
        export._infer_image_input_shape(
            types.SimpleNamespace(num_channels=3, image_size=None),
            types.SimpleNamespace(
                size=types.SimpleNamespace(height=224, width=224)
            ),
        ),
        (1, 3, 224, 224),
    )


if __name__ == "__main__":
  absltest.main()
