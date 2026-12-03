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
    short_rid = records.make_run_id(dt, "deadbeef1234")
    self.assertEqual(short_rid, "20261126T001000Z_deadbeef1234")
    self.assertTrue(records.is_valid_run_id(short_rid))
    for bad_rid in (
        "20261126T001000Z_short",
        "20261126T001000Z_abc123",
        "99999999T999999Z_deadbeef",
    ):
      self.assertFalse(records.is_valid_run_id(bad_rid))
    with self.assertRaises(ValueError):
      records.make_run_id(datetime.datetime(2026, 11, 26), COMMIT)

    self.assertEqual(records.ResultKey(rid, "fetch", "m_one").model, "m_one")
    self.assertEqual(
        records.ResultKey(rid, "compile", "m_one", "p_heir").pipeline, "p_heir"
    )
    for bad in (
        (rid, "fetch", "", None),
        (rid, "fetch", "m_one", "p_heir"),
        (rid, "compile", "m_one", None),
        (rid, "unknown", "m_one", None),
    ):
      with self.assertRaises(ValueError):
        records.ResultKey(*bad)

  def test_result_validation_sanitize_and_json_roundtrip(self):
    self.assertEqual(records.sanitize_line("a\nb\x00\tc"), "a b c")
    self.assertEqual(records.sanitize_line("  \n ", fallback="err"), "err")

    rid = f"20261126T001000Z_{COMMIT}"
    key = records.ResultKey(rid, "compile", "m_one", "p_heir")
    art = records.Artifact("runs/x.mlir", "b" * 64, 12)
    with self.assertRaises(ValueError):
      records.Artifact("../evil.so", "b" * 64, 12)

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

    with self.assertRaises(ValueError):
      records.Result(key, "bogus", TS1, TS2)

    for bad_json in ("{", "{}"):
      with self.assertRaises(ValueError):
        records.result_from_json(bad_json)


if __name__ == "__main__":
  absltest.main()
