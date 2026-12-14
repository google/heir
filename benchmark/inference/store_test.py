"""Unit tests for ResultStore and phase execution helpers."""

import datetime
import pathlib
import tempfile
import time
from unittest import mock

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

    with self.assertRaises(FileExistsError):
      self.rs.write(records.Result(key, "ok", TS, TS, attempt=1))

    ok = records.Result(key, "ok", TS, TS, attempt=2)
    self.rs.write(ok)
    self.assertEqual(self.rs.read(key), ok)

    with self.assertRaises(FileExistsError):
      self.rs.write(
          records.Result(key, "failed", TS, TS, reason="x", attempt=3)
      )

  def test_corrupt_record_replaced_and_load_run_reports_problems(self):
    self.assertEqual(self.rs.list_runs(), [])
    self.assertEqual(self.rs.load_run(RUN_1), ([], []))
    with self.assertRaises(ValueError):
      self.rs.load_run("not-a-run-id")

    k1 = records.ResultKey(RUN_1, "fetch", "m_one")
    p1 = self.rs.path_for(k1)
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text("{corrupt", encoding="utf-8")
    with self.assertRaises(ValueError):
      self.rs.read(k1)

    ok = records.Result(k1, "ok", TS, TS)
    self.rs.write(ok)
    self.assertEqual(self.rs.read(k1), ok)

    # Non-directory entries and invalid run_id dirs must be ignored by list_runs.
    stray_file = self.rs.root / "results" / f"20261126T003000Z_{'3' * 40}"
    stray_file.write_text("not a dir", encoding="utf-8")
    (self.rs.root / "results" / "not-a-run-id").mkdir()

    k2 = records.ResultKey(RUN_2, "compile", "m_one", "p_heir")
    self.rs.write(records.Result(k2, "ok", TS, TS))
    bad = self.rs.root / "results" / RUN_2 / "bad.json"
    bad.write_text("{bad", encoding="utf-8")
    hidden = self.rs.root / "results" / RUN_2 / ".tmp" / "ignored.json"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text("{bad", encoding="utf-8")
    ext = pathlib.Path(self._td.name) / "ext.json"
    ext.write_text("{bad", encoding="utf-8")
    (self.rs.root / "results" / RUN_2 / "sym.json").symlink_to(ext)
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

  def test_helpers_atomic_write_artifacts_and_retries(self):
    fail_dir = self.rs.root / "atomic_fail"
    fail_target = fail_dir / "out.bin"
    with mock.patch("os.replace", side_effect=OSError("disk full")):
      with self.assertRaises(OSError):
        store.atomic_write_bytes(fail_target, b"data")
    self.assertFalse(fail_target.exists())
    self.assertEqual(list(fail_dir.iterdir()), [])

    art_p = self.rs.root / "runs" / "a.txt"
    store.atomic_write_text(art_p, "hello")
    arts = store.collect_artifacts(
        self.rs.root, [art_p, art_p, self.rs.root / "missing.txt"]
    )
    self.assertEqual(len(arts), 1)
    self.assertEqual(arts[0].path, "runs/a.txt")
    self.assertEqual(arts[0].size, 5)

    dt = datetime.datetime(2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc)
    k = records.ResultKey(RUN_1, "fetch", "m_one")
    details = {"x": 1}
    r1 = store.write_phase_result(
        self.rs,
        k,
        "infra_error",
        "503",
        dt,
        time.monotonic(),
        lambda: dt,
        1,
        details,
        arts,
    )
    self.assertNotIn("wall_time_s", details)
    self.assertGreaterEqual(r1.details["wall_time_s"], 0.0)
    self.assertLess(r1.details["wall_time_s"], 1.0)
    self.assertEqual(r1.status, "infra_error")

    seen_attempts = []
    res = store.run_all_with_retries(
        self.rs,
        [(
            "m_one",
            k,
            lambda att: (
                seen_attempts.append(att)
                or store.write_phase_result(
                    self.rs,
                    k,
                    "ok",
                    "",
                    dt,
                    time.monotonic(),
                    lambda: dt,
                    att,
                    {},
                )
            ),
        )],
        max_attempts=2,
    )
    self.assertEqual(seen_attempts, [2])
    self.assertEqual(res["m_one"].status, "ok")
    # Calling again must not re-run a finished 'ok' record.
    res2 = store.run_all_with_retries(
        self.rs, [("m_one", k, lambda att: self.fail("should not retry"))], 2
    )
    self.assertEqual(res2["m_one"].attempt, 2)

  def test_run_all_with_retries_edge_cases(self):
    with self.assertRaises(ValueError):
      store.run_all_with_retries(self.rs, [], max_attempts=0)

    dt = datetime.datetime(2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc)

    def write_ok(key, seen):
      def _run(att):
        seen.append(att)
        return store.write_phase_result(
            self.rs, key, "ok", "", dt, time.monotonic(), lambda: dt, att, {}
        )

      return _run

    # Starting from a missing record runs with attempt=1.
    k_missing = records.ResultKey(RUN_1, "fetch", "m_missing")
    seen_missing = []
    res = store.run_all_with_retries(
        self.rs, [("m_missing", k_missing, write_ok(k_missing, seen_missing))]
    )
    self.assertEqual(seen_missing, [1])
    self.assertEqual(res["m_missing"].status, "ok")

    # attempt >= max_attempts retry cap stops retrying infra_error.
    k_cap = records.ResultKey(RUN_1, "fetch", "m_cap")
    self.rs.write(records.Result(k_cap, "infra_error", TS, TS, "503", 1))
    self.rs.write(records.Result(k_cap, "infra_error", TS, TS, "503", 2))
    res_cap = store.run_all_with_retries(
        self.rs,
        [("m_cap", k_cap, lambda att: self.fail("should not exceed cap"))],
        max_attempts=2,
    )
    self.assertEqual(res_cap["m_cap"].status, "infra_error")
    self.assertEqual(res_cap["m_cap"].attempt, 2)

    # Recovering from corrupt JSON and invalid field types resets to attempt=1.
    for mid, body in (
        ("m_corrupt", "{corrupt"),
        (
            "m_bad_attempt",
            records.result_to_json(
                records.Result(
                    records.ResultKey(RUN_1, "fetch", "m_bad_attempt"),
                    "infra_error",
                    TS,
                    TS,
                )
            ).replace('"attempt": 1', '"attempt": "1"'),
        ),
    ):
      k_bad = records.ResultKey(RUN_1, "fetch", mid)
      p = self.rs.path_for(k_bad)
      p.parent.mkdir(parents=True, exist_ok=True)
      p.write_text(body, encoding="utf-8")
      seen_bad = []
      out = store.run_all_with_retries(
          self.rs, [(mid, k_bad, write_ok(k_bad, seen_bad))], max_attempts=2
      )
      self.assertEqual(seen_bad, [1])
      self.assertEqual(out[mid].status, "ok")


if __name__ == "__main__":
  absltest.main()
