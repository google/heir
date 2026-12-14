"""Unit tests for the HuggingFace Hub fetch phase."""

import dataclasses
import datetime
import json
import pathlib
import tempfile
import urllib.error
import urllib.request

from absl.testing import absltest
from benchmark.inference import fetch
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
          now=NOW,
      )
      self.assertEqual(r1.status, "ok", r1.reason)
      self.assertFalse(r1.details["model_cached"])
      # 3 model files + 1 dataset file + 2 manifests.
      self.assertLen(r1.artifacts, 6)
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

      # Mismatched manifest metadata must invalidate cache and re-download.
      mf = json.loads(r3.manifest_path.read_text(encoding="utf-8"))
      mf["repo"] = "other/repo"
      r3.manifest_path.write_text(json.dumps(mf), encoding="utf-8")
      r4 = fetch.fetch_entry(
          self.rs, self.reg.models["m_one"], base_url=srv.base_url
      )
      self.assertFalse(r4.cached)
      self.assertEqual(
          json.loads(r4.manifest_path.read_text(encoding="utf-8"))["repo"],
          "org/model-one",
      )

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
          now=NOW,
      )
      self.assertEqual(res1["m_one"].status, "infra_error")
      self.assertEqual(res1["m_two"].status, "failed")
      res2 = fetch.fetch_all(
          self.rs,
          test_helpers.RUN_ID,
          self.reg,
          base_url=srv.base_url,
          max_attempts=2,
          now=NOW,
      )
      self.assertEqual(res2["m_one"].status, "ok")
      self.assertEqual(res2["m_one"].attempt, 2)
      self.assertEqual(res2["m_two"].status, "failed")

  def test_security_redirects_validation_and_size_cap(self):
    for bad_loc in (
        "file:///etc/passwd",
        "ftp://example.com/a",
        "http://[::1",
    ):

      def make_redir(loc):
        def handler(h):
          h.send_response(302)
          h.send_header("Location", loc)
          h.end_headers()

        return handler

      routes = _routes()
      routes[f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json"] = (
          make_redir(bad_loc)
      )
      with test_helpers.MockHFServer(routes) as srv:
        with self.assertRaises(fetch.FetchError) as cm:
          fetch.fetch_entry(
              self.rs, self.reg.models["m_one"], base_url=srv.base_url
          )
        self.assertEqual(cm.exception.status, "failed")

    handler = fetch._SecureRedirectHandler()
    https_req = urllib.request.Request("https://huggingface.co/org/model")
    with self.assertRaises(urllib.error.HTTPError):
      handler.redirect_request(
          https_req, None, 302, "", {}, "http://example.com/a"
      )

    def truncated_handler(h):
      h.send_response(200)
      h.send_header("Content-Length", "100")
      h.end_headers()
      h.wfile.write(b"short")

    trunc_routes = _routes()
    trunc_routes[
        f"/org/model-one/resolve/{test_helpers.REV_M1}/config.json"
    ] = truncated_handler
    with test_helpers.MockHFServer(trunc_routes) as srv:
      with self.assertRaises(fetch.FetchError) as cm:
        fetch.fetch_entry(
            self.rs, self.reg.models["m_one"], base_url=srv.base_url
        )
      self.assertEqual(cm.exception.status, "infra_error")
      self.assertFalse(
          (
              fetch.entry_dir_for(
                  self.rs, "model", "m_one", test_helpers.REV_M1
              )
              / "config.json"
          ).exists()
      )

    with test_helpers.MockHFServer(_routes(model_bytes=b"x" * 100)) as srv:
      with self.assertRaises(fetch.FetchError) as cm:
        fetch.fetch_entry(
            self.rs,
            self.reg.models["m_one"],
            base_url=srv.base_url,
            max_file_bytes=10,
        )
      self.assertEqual(cm.exception.status, "failed")

    m = self.reg.models["m_one"]
    for bad_base in ("file:///etc", "http://", "http://[::1"):
      with self.assertRaises(ValueError):
        fetch.fetch_entry(self.rs, m, base_url=bad_base)
    with self.assertRaises(ValueError):
      fetch.entry_dir_for(self.rs, "other", "m_one", test_helpers.REV_M1)
    with self.assertRaises(ValueError):
      fetch.entry_dir_for(self.rs, "model", "../evil", test_helpers.REV_M1)
    with self.assertRaises(ValueError):
      fetch.entry_dir_for(self.rs, "model", "m_one", "../rev")
    with self.assertRaises(ValueError):
      bad_repo = dataclasses.replace(
          m, source=dataclasses.replace(m.source, repo="../evil")
      )
      fetch.fetch_entry(self.rs, bad_repo, base_url="https://huggingface.co")
    with self.assertRaises(ValueError):
      bad_files = dataclasses.replace(
          m, source=dataclasses.replace(m.source, files=("manifest.json",))
      )
      fetch.fetch_entry(self.rs, bad_files, base_url="https://huggingface.co")


if __name__ == "__main__":
  absltest.main()
