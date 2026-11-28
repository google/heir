"""Shared test fixtures and stubs for benchmark/inference unit tests."""

import hashlib
import http.server
import json
import pathlib
import stat
import threading
from typing import Any

from benchmark.inference import baseline
from benchmark.inference import export
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

COMMIT, REV_DS, REV_M1, REV_M2 = "1" * 40, "a" * 40, "b" * 40, "c" * 40
RUN_ID = f"20261126T001000Z_{COMMIT}"
VERSIONS = export.ToolVersions("2.8.0", "20260101.1", "4.48.0")
BASELINE_VERSIONS = baseline.BaselineVersions("2.8.0", "4.48.0")


def make_registry(toml_path: pathlib.Path | None = None) -> registry.Registry:
  text = f"""schema_version = 1
[pipelines.p_heir]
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
task = "image-classification"
license = "apache-2.0"
dataset = "ds_one"
pipelines = ["p_heir"]
[models.m_two]
source = "huggingface"
repo = "org/model-two"
revision = "{REV_M2}"
files = ["config.json", "model.safetensors"]
task = "image-classification"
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
    (mdir / rel).write_bytes(blob)
    mfiles.append({
        "path": rel,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "size_bytes": len(blob),
        "url": f"https://huggingface.co/{model.source.repo}/resolve/{model.source.revision}/{rel}",
    })
  (mdir / "manifest.json").write_text(
      json.dumps({
          "schema_version": 1,
          "kind": "model",
          "id": model.id,
          "source": "huggingface",
          "repo": model.source.repo,
          "revision": model.source.revision,
          "files": mfiles,
      }),
      encoding="utf-8",
  )
  return mdir


def seed_fetched_dataset(
    rs: store.ResultStore, dataset: registry.Dataset
) -> pathlib.Path:
  ddir = fetch.entry_dir_for(rs, "dataset", dataset.id, dataset.source.revision)
  ddir.mkdir(parents=True, exist_ok=True)
  dfiles = []
  for rel in sorted(dataset.source.files):
    p = ddir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = b"parquet-stub"
    p.write_bytes(blob)
    dfiles.append({
        "path": rel,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "size_bytes": len(blob),
        "url": f"https://huggingface.co/datasets/{dataset.source.repo}/resolve/{dataset.source.revision}/{rel}",
    })
  (ddir / "manifest.json").write_text(
      json.dumps({
          "schema_version": 1,
          "kind": "dataset",
          "id": dataset.id,
          "source": "huggingface",
          "repo": dataset.source.repo,
          "revision": dataset.source.revision,
          "files": dfiles,
      }),
      encoding="utf-8",
  )
  return ddir


class StubBaselineRunner:

  def __init__(self) -> None:
    self.calls = 0

  def versions(self) -> baseline.BaselineVersions:
    return BASELINE_VERSIONS

  def evaluate(
      self,
      model: registry.Model,
      dataset: registry.Dataset,
      model_dir: pathlib.Path,
      dataset_dir: pathlib.Path,
      *,
      max_samples: int | None = baseline.DEFAULT_MAX_SAMPLES,
  ) -> baseline.BaselineMetrics:
    del model, dataset, model_dir, dataset_dir
    self.calls += 1
    n = 4 if max_samples is None else min(4, max_samples)
    return baseline.BaselineMetrics(
        accuracy=0.75,
        correct=max(1, (3 * n) // 4),
        sample_count=n,
        latency_mean_s=0.01,
        latency_p50_s=0.01,
        latency_p95_s=0.02,
        hardware={"arch": "x86_64", "cpu_count": 4, "device": "cpu"},
        versions=BASELINE_VERSIONS,
    )


class StubExporter:

  def versions(self) -> export.ToolVersions:
    return VERSIONS

  def export(
      self, model: registry.Model, model_dir: pathlib.Path
  ) -> export.ExportPayload:
    del model_dir
    return export.ExportPayload(
        f"module @{model.id} {{}}\n",
        "main",
        (1, 3, 32, 32),
        "float32",
        (1, 2),
        "float32",
        VERSIONS,
        b"\x00" * 8,
        b"\x00" * 8,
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
