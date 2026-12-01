"""Unit tests for the HuggingFace Hub fetch phase."""

import datetime
import json
import pathlib
import tempfile

from absl.testing import absltest
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import store
from benchmark.inference import test_helpers

NOW = lambda: datetime.datetime(
    2026, 11, 26, 0, 10, 0, tzinfo=datetime.timezone.utc
)


def _routes(model_bytes: bytes = b"weights", ds_bytes: bytes = b"parquet"):
  return {
      f"/datasets/org/ds-one/resolve/{test_helpers.REV_DS}/data/test.parquet": (
          ds_bytes
      ),
      f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json": b"{}",
      f"/org/model-one/resolve/{test_helpers.REV_M1}/model.safetensors": (
          model_bytes
      ),
      f"/org/model-one/resolve/{test_helpers.REV_M1}/preprocessor_config.json": (
          b"{}"
      ),
  }


class FetchTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._td = tempfile.TemporaryDirectory()
    self.addCleanup(self._td.cleanup)
    self.rs = store.ResultStore(pathlib.Path(self._td.name) / "store")
    self.reg = test_helpers.make_registry()

  def test_fetch_model_caches_and_redownloads_on_corruption(self):
    with test_helpers.MockHFServer(_routes()) as srv:
      r1 = fetch.fetch_model(
          self.rs,
          test_helpers.RUN_ID,
          self.reg,
          "m_one",
          base_url=srv.base_url,
          clock=NOW,
      )
      self.assertEqual(r1.status, "ok", r1.reason)
      self.assertFalse(r1.details["model_cached"])
      r2 = fetch.fetch_entry(
          self.rs, self.reg.models["m_one"], base_url=srv.base_url
      )
      self.assertTrue(r2.cached)
      (r2.entry_dir / "config.json").write_bytes(b"corrupted")
      r3 = fetch.fetch_entry(
          self.rs, self.reg.models["m_one"], base_url=srv.base_url
      )
      self.assertFalse(r3.cached)
      self.assertEqual((r3.entry_dir / "config.json").read_bytes(), b"{}")

  def test_transient_permanent_errors_and_retries(self):
    calls = {"n": 0}

    def flaky_handler(h):
      calls["n"] += 1
      if calls["n"] == 1:
        h.send_response(503)
        h.end_headers()
      else:
        h.send_response(200)
        h.send_header("Content-Length", "2")
        h.end_headers()
        h.wfile.write(b"{}")

    routes = _routes()
    routes[f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json"] = (
        flaky_handler
    )
    # m_two gets 404 (not in routes) -> failed immediately without retry.
    with test_helpers.MockHFServer(routes) as srv:
      res1 = fetch.fetch_all(
          self.rs,
          test_helpers.RUN_ID,
          self.reg,
          base_url=srv.base_url,
          max_attempts=2,
          clock=NOW,
      )
      self.assertEqual(res1["m_one"].status, "infra_error")
      self.assertEqual(res1["m_two"].status, "failed")
      res2 = fetch.fetch_all(
          self.rs,
          test_helpers.RUN_ID,
          self.reg,
          base_url=srv.base_url,
          max_attempts=2,
          clock=NOW,
      )
      self.assertEqual(res2["m_one"].status, "ok")
      self.assertEqual(res2["m_one"].attempt, 2)
      self.assertEqual(res2["m_two"].status, "failed")

  def test_security_redirects_and_size_cap(self):
    def redir_file(h):
      h.send_response(302)
      h.send_header("Location", "file:///etc/passwd")
      h.end_headers()

    routes = _routes()
    routes[f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json"] = (
        redir_file
    )
    with test_helpers.MockHFServer(routes) as srv:
      with self.assertRaises(fetch.PermanentFetchError):
        fetch.fetch_entry(
            self.rs, self.reg.models["m_one"], base_url=srv.base_url
        )

    with test_helpers.MockHFServer(_routes(model_bytes=b"x" * 100)) as srv:
      with self.assertRaises(fetch.PermanentFetchError):
        fetch.fetch_entry(
            self.rs,
            self.reg.models["m_one"],
            base_url=srv.base_url,
            max_file_bytes=10,
        )

    # HTTPS base URL must reject downgrade redirect to http://.
    handler = fetch._SafeRedirectHandler(frozenset({"https"}))
    with self.assertRaises(fetch.PermanentFetchError):
      handler.redirect_request(None, None, 302, "", {}, "http://example.com/a")


if __name__ == "__main__":
  absltest.main()
