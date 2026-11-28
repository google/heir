"""Unit tests for ResultStore."""

import pathlib
import tempfile

from absl.testing import absltest
from benchmark.inference import records
from benchmark.inference import store

RUN_1 = f"20261126T001000Z_{'1' * 40}"
RUN_2 = f"20261126T002000Z_{'2' * 40}"
TS = "2026-11-26T00:10:00Z"


class StoreTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.rs = store.ResultStore(pathlib.Path(self._td.name) / "store")

  def test_read_write_and_overwrite_policy(self):
    key = records.ResultKey(RUN_1, "fetch", "m_one")
    self.assertIsNone(self.rs.read(key))

    infra = records.Result(key, "infra_error", TS, TS, reason="503", attempt=1)
    self.rs.write(infra)
    self.assertEqual(self.rs.read(key), infra)

    with self.assertRaises(store.ResultExistsError):
      self.rs.write(records.Result(key, "ok", TS, TS, attempt=1))

    ok = records.Result(key, "ok", TS, TS, attempt=2)
    self.rs.write(ok)
    self.assertEqual(self.rs.read(key), ok)

    with self.assertRaises(store.ResultExistsError):
      self.rs.write(
          records.Result(key, "failed", TS, TS, reason="x", attempt=3)
      )

  def test_corrupt_record_replaced_and_load_run_reports_problems(self):
    k1 = records.ResultKey(RUN_1, "fetch", "m_one")
    p1 = self.rs.path_for(k1)
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text("{corrupt", encoding="utf-8")
    with self.assertRaises(records.RecordError):
      self.rs.read(k1)

    ok = records.Result(k1, "ok", TS, TS)
    self.rs.write(ok)
    self.assertEqual(self.rs.read(k1), ok)

    k2 = records.ResultKey(RUN_2, "compile", "m_one", "p_heir")
    self.rs.write(records.Result(k2, "ok", TS, TS))
    bad = self.rs.root / "results" / RUN_2 / "bad.json"
    bad.write_text("{bad", encoding="utf-8")
    misplaced = self.rs.root / "results" / RUN_2 / "wrong.json"
    misplaced.write_text(
        records.result_to_json(
            records.Result(
                records.ResultKey(RUN_2, "fetch", "m_one"), "ok", TS, TS
            )
        ),
        encoding="utf-8",
    )

    self.assertEqual(self.rs.list_runs(), [RUN_1, RUN_2])
    loaded, problems = self.rs.load_run(RUN_2)
    self.assertEqual(len(loaded), 1)
    self.assertEqual(len(problems), 2)


if __name__ == "__main__":
  absltest.main()
