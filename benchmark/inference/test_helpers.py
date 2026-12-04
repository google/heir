"""Shared test fixtures and stubs for benchmark/inference unit tests."""

import pathlib

from benchmark.inference import registry

COMMIT, REV_DS, REV_M1, REV_M2 = "1" * 40, "a" * 40, "b" * 40, "c" * 40
RUN_ID = f"20261126T001000Z_{COMMIT}"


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
license = "apache-2.0"
dataset = "ds_one"
pipelines = ["p_heir"]
[models.m_two]
source = "huggingface"
repo = "org/model-two"
revision = "{REV_M2}"
files = ["config.json", "model.safetensors"]
input_type = "image_tensors"
license = "mit"
dataset = "ds_one"
pipelines = ["p_heir", "p_two"]
"""
  if toml_path is not None:
    toml_path.write_text(text, encoding="utf-8")
  return registry.parse_registry(text)
