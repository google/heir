"""Unit tests for the inference benchmark model registry."""

import pathlib
import tempfile

from absl.testing import absltest
from benchmark.inference import registry
from benchmark.inference import test_helpers

REV = 'a' * 40


class RegistryTest(absltest.TestCase):

  def test_default_models_toml_loads_and_validates(self):
    reg = registry.load_registry()
    self.assertIn('vit_tiny_mnist', reg.models)
    self.assertEqual(reg.models['vit_tiny_mnist'].input_shape, (1, 3, 224, 224))
    self.assertEqual(reg.models['mlp_mnist'].input_shape, (1, 784))
    self.assertIn('modeling_mlp.py', reg.models['mlp_mnist'].source.files)
    self.assertIn('ckks_lattigo', reg.pipelines)
    self.assertIn('mnist_test', reg.datasets)

  def test_load_registry_from_file_and_helpers(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / 'models.toml'
      expected = test_helpers.make_registry(p)
      loaded = registry.load_registry(p)
      self.assertEqual(set(loaded.models), set(expected.models))
    self.assertTrue(registry.is_valid_id('vit_tiny_1'))
    self.assertFalse(registry.is_valid_id('Bad-Id'))
    self.assertTrue(registry.is_safe_relative_path('dir/model.safetensors'))
    for bad in ('', '/abs.json', '../x.json', 'a\\b.json', 'a//b.json'):
      self.assertFalse(registry.is_safe_relative_path(bad))

  def test_invalid_registries_rejected(self):
    base = f"""[pipelines.p1]
description = "p"
run = "none"
[[pipelines.p1.steps]]
tool = "heir-opt"
flags = ["--secretize"]
[datasets.ds1]
source = "huggingface"
repo = "org/ds"
revision = "{REV}"
split = "test"
files = ["data.parquet"]
input_column = "x"
label_column = "y"
license = "mit"
[models.m1]
source = "huggingface"
repo = "org/m"
revision = "{REV}"
files = ["config.json", "model.safetensors"]
input_type = "image_tensors"
input_shape = [1, 3, 32, 32]
license = "mit"
dataset = "ds1"
pipelines = ["p1"]
"""
    bad_cases = [
        base.replace('source = "huggingface"', 'source = "local"', 1),
        base.replace('repo = "org/m"', 'repo = "../evil/m"'),
        base.replace('repo = "org/m"', 'repo = "https://evil.com/m"'),
        base.replace(f'revision = "{REV}"', 'revision = "main"', 1),
        base.replace(f'revision = "{REV}"', f'revision = "{"A" * 40}"', 1),
        base.replace(
            'files = ["config.json", "model.safetensors"]',
            'files = "model.safetensors"',
        ),
        base.replace('"model.safetensors"', '"model.bin"'),
        base.replace('"model.safetensors"', '"weights.txt"'),
        base.replace('"data.parquet"', '"data.csv"'),
        base.replace('"config.json"', '"../secret.json"'),
        base.replace('"config.json"', '"MODEL.SAFETENSORS"'),
        base.replace('input_shape = [1, 3, 32, 32]', 'input_shape = []'),
        base.replace('input_shape = [1, 3, 32, 32]', 'input_shape = [1, 0]'),
        base.replace('input_shape = [1, 3, 32, 32]', 'input_shape = [1, -1]'),
        base.replace('input_shape = [1, 3, 32, 32]', 'input_shape = [1, true]'),
        base.replace('input_shape = [1, 3, 32, 32]', 'input_shape = "1,3"'),
        base.replace('dataset = "ds1"', 'dataset = "missing"'),
        base.replace('pipelines = ["p1"]', 'pipelines = ["missing"]'),
        'not valid toml ====',
    ]
    for doc in bad_cases:
      with self.assertRaises(registry.RegistryError):
        registry.parse_registry(doc)


if __name__ == '__main__':
  absltest.main()
