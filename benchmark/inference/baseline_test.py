"""Unit tests for the cleartext PyTorch baseline phase."""

import builtins
import datetime
import json
import pathlib
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from benchmark.inference import baseline
from benchmark.inference import records
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc
)


class _FakeCol:

  def __init__(self, vals):
    self._vals = vals

  def to_pylist(self):
    return list(self._vals)


class _FakePred:

  def __init__(self, val):
    self._val = val

  def item(self):
    return self._val


class _FakeLogits:

  def __init__(self, scores):
    self._scores = scores

  def argmax(self, dim=-1):
    del dim
    return _FakePred(
        max(range(len(self._scores)), key=self._scores.__getitem__)
    )


class BaselineTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.rs = store.ResultStore(pathlib.Path(self._td.name) / "store")
    self.reg = test_helpers.make_registry()

  def test_missing_fetched_model_or_dataset_returns_not_run(self):
    stub = test_helpers.StubBaselineRunner()
    r1 = baseline.baseline_model(
        self.rs, test_helpers.RUN_ID, self.reg, "m_one", runner=stub, now=NOW
    )
    self.assertEqual(r1.status, "not_run")
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    r2 = baseline.baseline_model(
        self.rs,
        f"20261126T001200Z_{'2' * 40}",
        self.reg,
        "m_one",
        runner=stub,
        now=NOW,
    )
    self.assertEqual(r2.status, "not_run")
    self.assertEqual(stub.calls, 0)

  def test_happy_path_and_idempotent_cache_hit(self):
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    test_helpers.seed_fetched_dataset(self.rs, self.reg.datasets["ds_one"])
    stub = test_helpers.StubBaselineRunner()
    r1 = baseline.baseline_model(
        self.rs, test_helpers.RUN_ID, self.reg, "m_one", runner=stub, now=NOW
    )
    self.assertEqual(r1.status, "ok", r1.reason)
    self.assertEqual(r1.key.phase, "baseline")
    self.assertFalse(r1.details["cached"])
    self.assertEqual(r1.details["accuracy"], 0.75)
    self.assertIn("latency_p95_s", r1.details)
    self.assertEqual(stub.calls, 1)
    bdir = baseline.baseline_dir_for(
        self.rs, "m_one", r1.details["baseline_key"]
    )
    bjson = json.loads((bdir / "baseline.json").read_text("utf-8"))
    self.assertEqual(bjson["sample_count"], 4)
    self.assertEqual(len(r1.artifacts), 1)
    self.assertTrue(r1.artifacts[0].path.endswith("/baseline.json"))

    r2 = baseline.baseline_model(
        self.rs,
        f"20261126T002000Z_{'2' * 40}",
        self.reg,
        "m_one",
        runner=stub,
        now=NOW,
    )
    self.assertEqual(r2.status, "ok")
    self.assertTrue(r2.details["cached"])
    self.assertEqual(stub.calls, 1)
    self.assertEqual(
        baseline.compute_baseline_key(
            test_helpers.REV_M1,
            test_helpers.REV_DS,
            test_helpers.BASELINE_VERSIONS,
            None,
        ),
        baseline.compute_baseline_key(
            test_helpers.REV_M1,
            test_helpers.REV_DS,
            test_helpers.BASELINE_VERSIONS,
            0,
        ),
    )
    with self.assertRaises(records.RecordError):
      baseline.compute_baseline_key(
          "bad", test_helpers.REV_DS, test_helpers.BASELINE_VERSIONS, 10
      )

  def test_permanent_and_infra_errors_with_retries(self):
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    test_helpers.seed_fetched_model(self.rs, self.reg.models["m_two"])
    test_helpers.seed_fetched_dataset(self.rs, self.reg.datasets["ds_one"])
    calls = {"n": 0}

    class Flaky(test_helpers.StubBaselineRunner):

      def evaluate(self, model, dataset, model_dir, dataset_dir, **kw):
        if model.id == "m_one" and (
            calls.__setitem__("n", calls["n"] + 1) or calls["n"] == 1
        ):
          raise baseline.InfraBaselineError("transient oom")
        if model.id == "m_two":
          raise baseline.PermanentBaselineError("corrupt weights")
        return super().evaluate(model, dataset, model_dir, dataset_dir, **kw)

    flaky = Flaky()
    r1 = baseline.baseline_all(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        runner=flaky,
        max_attempts=2,
        now=NOW,
    )
    self.assertEqual(
        (r1["m_one"].status, r1["m_two"].status), ("infra_error", "failed")
    )
    r2 = baseline.baseline_all(
        self.rs,
        test_helpers.RUN_ID,
        self.reg,
        runner=flaky,
        max_attempts=2,
        now=NOW,
    )
    self.assertEqual((r2["m_one"].status, r2["m_one"].attempt), ("ok", 2))
    self.assertEqual(r2["m_two"].status, "failed")

  def test_torch_baseline_runner_missing_deps_and_evaluation(self):
    orig = builtins.__import__

    def no_deps(name, *a, **kw):
      if name.split(".")[0] in ("torch", "transformers", "pyarrow", "PIL"):
        raise ImportError(name)
      return orig(name, *a, **kw)

    mdir = test_helpers.seed_fetched_model(self.rs, self.reg.models["m_one"])
    ddir = test_helpers.seed_fetched_dataset(
        self.rs, self.reg.datasets["ds_one"]
    )
    with mock.patch("builtins.__import__", side_effect=no_deps):
      with self.assertRaises(baseline.InfraBaselineError):
        baseline.TorchBaselineRunner().versions()
      with self.assertRaises(baseline.InfraBaselineError):
        baseline.TorchBaselineRunner().evaluate(
            self.reg.models["m_one"], self.reg.datasets["ds_one"], mdir, ddir
        )

    fake_table = {
        "image": _FakeCol([{"bytes": b"img0"}, b"img1", {"bytes": b"img2"}]),
        "label": _FakeCol([1, 0, 1]),
    }
    preds = [[0.1, 0.9], [0.2, 0.8], [0.9, 0.1]]
    idx = {"i": 0}
    fake_model = mock.MagicMock()
    fake_model.eval.return_value = fake_model

    def run_model(**_):
      sc = preds[idx["i"]]
      idx["i"] += 1
      return types.SimpleNamespace(logits=_FakeLogits(sc))

    fake_model.side_effect = run_model
    fake_proc = mock.MagicMock(
        side_effect=lambda images, return_tensors: {"pixel_values": images}
    )
    fake_tfm = types.SimpleNamespace(
        __version__="4.48.0",
        AutoImageProcessor=mock.MagicMock(
            from_pretrained=mock.MagicMock(return_value=fake_proc)
        ),
        AutoModelForImageClassification=mock.MagicMock(
            from_pretrained=mock.MagicMock(return_value=fake_model)
        ),
    )
    fake_torch = types.SimpleNamespace(
        __version__="2.8.0",
        no_grad=lambda: mock.MagicMock(
            __enter__=lambda s: None, __exit__=lambda s, *a: None
        ),
    )
    fake_pq = types.SimpleNamespace(
        read_table=mock.MagicMock(return_value=fake_table)
    )
    fake_pa = types.SimpleNamespace(parquet=fake_pq)
    fake_pil_img = types.SimpleNamespace(
        open=mock.MagicMock(
            side_effect=lambda bio: types.SimpleNamespace(
                convert=lambda mode: (bio.read(), mode)
            )
        )
    )
    fake_pil = types.SimpleNamespace(Image=fake_pil_img)

    with mock.patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "transformers": fake_tfm,
            "pyarrow": fake_pa,
            "pyarrow.parquet": fake_pq,
            "PIL": fake_pil,
            "PIL.Image": fake_pil_img,
        },
    ):
      metrics = baseline.TorchBaselineRunner().evaluate(
          self.reg.models["m_one"],
          self.reg.datasets["ds_one"],
          mdir,
          ddir,
          max_samples=2,
      )
    self.assertEqual((metrics.correct, metrics.sample_count), (1, 2))
    self.assertAlmostEqual(metrics.accuracy, 0.5)
    self.assertEqual(metrics.hardware["device"], "cpu")
    self.assertEqual(
        fake_tfm.AutoImageProcessor.from_pretrained.call_args.kwargs,
        {"local_files_only": True, "trust_remote_code": False},
    )
    self.assertEqual(
        fake_tfm.AutoModelForImageClassification.from_pretrained.call_args.kwargs,
        {
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
        },
    )
    fake_pq.read_table.assert_called_once_with(
        ddir / "data/test.parquet", columns=["image", "label"]
    )


if __name__ == "__main__":
  absltest.main()
