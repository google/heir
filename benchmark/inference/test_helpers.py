"""Shared test fixtures and stubs for benchmark/inference unit tests."""

import hashlib
import http.server
import json
import pathlib
import stat
import threading
from typing import Any

from benchmark.inference import export
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

COMMIT, REV_DS, REV_M1, REV_M2 = "1" * 40, "a" * 40, "b" * 40, "c" * 40
RUN_ID = f"20261126T001000Z_{COMMIT}"
VERSIONS = export.ToolVersions("2.8.0", "20260101.1", "4.48.0")


def make_registry(toml_path: pathlib.Path | None = None) -> registry.Registry:
  text = f"""[pipelines.p_heir]
description = "HEIR pipeline"
run = "none"
[[pipelines.p_heir.steps]]
tool = "heir-opt"
flags = ["--canonicalize", "--secretize"]
[pipelines.p_two]
description = "Two-step pipeline"
run = "none"
[[pipelines.p_two.steps]]
tool = "heir-opt"
flags = ["--secretize"]
[[pipelines.p_two.steps]]
tool = "mlir-opt"
flags = ["--canonicalize"]
[datasets.ds_one]
source = "huggingface"
repo = "org/ds-one"
revision = "{REV_DS}"
split = "test"
files = ["data/test.parquet"]
input_column = "image"
label_column = "label"
license = "mit"
[models.m_one]
source = "huggingface"
repo = "org/model-one"
revision = "{REV_M1}"
files = ["config.json", "model.safetensors", "preprocessor_config.json"]
input_type = "image_tensors"
input_shape = [1, 3, 32, 32]
license = "apache-2.0"
dataset = "ds_one"
pipelines = ["p_heir"]
[models.m_two]
source = "huggingface"
repo = "org/model-two"
revision = "{REV_M2}"
files = ["config.json", "model.safetensors"]
input_type = "image_tensors"
input_shape = [1, 3, 32, 32]
license = "mit"
dataset = "ds_one"
pipelines = ["p_heir", "p_two"]
"""
  if toml_path is not None:
    toml_path.write_text(text, encoding="utf-8")
  return registry.parse_registry(text)


def seed_fetched_model(
    rs: store.ResultStore, model: registry.Model
) -> pathlib.Path:
  data = {
      "config.json": b'{"num_channels": 3, "image_size": 32}',
      "model.safetensors": b"weights",
      "preprocessor_config.json": b'{"size": {"height": 32, "width": 32}}',
  }
  mdir = fetch.entry_dir_for(rs, "model", model.id, model.source.revision)
  mdir.mkdir(parents=True, exist_ok=True)
  mfiles = []
  for rel in sorted(model.source.files):
    blob = data.get(rel, b"stub")
    (mdir / rel).parent.mkdir(parents=True, exist_ok=True)
    (mdir / rel).write_bytes(blob)
    mfiles.append({
        "path": rel,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "size_bytes": len(blob),
        "url": (
            f"https://huggingface.co/{model.source.repo}/"
            f"resolve/{model.source.revision}/{rel}"
        ),
    })
  (mdir / "manifest.json").write_text(
      json.dumps({
          "kind": "model",
          "id": model.id,
          "repo": model.source.repo,
          "revision": model.source.revision,
          "files": mfiles,
      }),
      encoding="utf-8",
  )
  return mdir


class StubExporter:

  def versions(self) -> export.ToolVersions:
    return VERSIONS

  def export(
      self, model: registry.Model, model_dir: pathlib.Path
  ) -> export.ExportPayload:
    del model_dir
    return export.ExportPayload(
        mlir_text=f"module @{model.id} {{}}\n",
        entry_point="main",
        input_shape=model.input_shape,
        input_dtype="float32",
        output_shape=(1, 2),
        output_dtype="float32",
        sample_input_bytes=b"\x00" * 8,
        sample_output_bytes=b"\x00" * 8,
    )


def seed_export_ok(
    rs: store.ResultStore,
    reg: registry.Registry,
    model_id: str,
    run_id: str = RUN_ID,
) -> records.Result:
  seed_fetched_model(rs, reg.models[model_id])
  res = export.export_model(rs, run_id, reg, model_id, exporter=StubExporter())
  assert res.status == "ok", res.reason
  return res


def write_fake_tool(
    tools_dir: pathlib.Path, name: str, body: str
) -> pathlib.Path:
  tools_dir.mkdir(parents=True, exist_ok=True)
  p = tools_dir / name
  p.write_text("#!/bin/sh\n" + body.lstrip("\n"), encoding="utf-8")
  p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
  return p


class MockHFServer:

  def __init__(self, routes: dict[str, Any]):
    class Handler(http.server.BaseHTTPRequestHandler):

      def log_message(self, *args):
        del args

      def do_GET(self):  # pylint: disable=invalid-name
        entry = routes.get(self.path)
        if callable(entry):
          entry(self)
        else:
          body = b"not found" if entry is None else entry
          self.send_response(404 if entry is None else 200)
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)

    self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    self._thread = threading.Thread(
        target=self._httpd.serve_forever, daemon=True
    )

  @property
  def base_url(self) -> str:
    h, port = self._httpd.server_address
    return f"http://{h}:{port}"

  def __enter__(self):
    self._thread.start()
    return self

  def __exit__(self, *args):
    self._httpd.shutdown()
    self._httpd.server_close()
    self._thread.join(timeout=5)
