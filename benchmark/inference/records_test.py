"""Unit tests for result records and JSON serialization."""

import datetime

from absl.testing import absltest
from benchmark.inference import records

COMMIT = "a" * 40
TS1 = "2026-11-26T00:10:00Z"
TS2 = "2026-11-26T00:11:00Z"


class RecordsTest(absltest.TestCase):

  def test_run_id_and_key_scoping(self):
    dt = datetime.datetime(2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc)
    rid = records.make_run_id(dt, COMMIT)
    self.assertEqual(rid, f"20261126T001000Z_{COMMIT}")
    self.assertTrue(records.is_valid_run_id(rid))
    self.assertFalse(records.is_valid_run_id("20261126T001000Z_short"))
    with self.assertRaises(records.RecordError):
      records.make_run_id(datetime.datetime(2026, 11, 26), COMMIT)

    self.assertEqual(records.ResultKey(rid, "build").phase, "build")
    self.assertEqual(records.ResultKey(rid, "fetch", "m_one").model, "m_one")
    self.assertEqual(
        records.ResultKey(rid, "compile", "m_one", "p_heir").pipeline, "p_heir"
    )
    for bad in (
        (rid, "build", "m_one", None),
        (rid, "fetch", None, None),
        (rid, "fetch", "m_one", "p_heir"),
        (rid, "compile", "m_one", None),
        (rid, "unknown", None, None),
    ):
      with self.assertRaises(records.RecordError):
        records.ResultKey(*bad)

  def test_result_validation_and_json_roundtrip(self):
    rid = f"20261126T001000Z_{COMMIT}"
    key = records.ResultKey(rid, "compile", "m_one", "p_heir")
    art = records.Artifact("runs/x.mlir", "b" * 64, 12)
    res = records.Result(
        key,
        "ok",
        TS1,
        TS2,
        attempt=1,
        details={"wall_time_s": 1.25},
        artifacts=(art,),
    )
    rt = records.result_from_json(records.result_to_json(res))
    self.assertEqual(rt, res)
    self.assertEqual(rt.details, {"wall_time_s": 1.25})

    for kwargs in (
        {"status": "ok", "reason": "unexpected"},
        {"status": "failed", "reason": ""},
        {"status": "failed", "reason": "bad\nline"},
        {"status": "ok", "started_at": TS2, "finished_at": TS1},
        {"status": "ok", "attempt": 0},
        {"status": "ok", "artifacts": (art, art)},
    ):
      with self.assertRaises(records.RecordError):
        records.Result(
            key=key,
            started_at=kwargs.pop("started_at", TS1),
            finished_at=kwargs.pop("finished_at", TS2),
            **kwargs,
        )

    for bad_json in ("{", '{"schema_version": 99}', '{"schema_version": 1}'):
      with self.assertRaises(records.RecordError):
        records.result_from_json(bad_json)


if __name__ == "__main__":
  absltest.main()
