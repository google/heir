# Inference Benchmark

Pipeline for periodic end-to-end benchmarking of pre-trained HuggingFace models
through HEIR. Phases currently implemented: `fetch`, `baseline`, `export`,
`compile`, `diagnose`, `cpu_accuracy`, and `site`.

## Registry (`models.toml`, `registry.py`)

`models.toml` uses `schema_version = 1` with `[datasets.<id>]`,
`[pipelines.<id>]`, and `[models.<id>]`:

- **Immutable revisions**: `revision` must be a 40-char lowercase hex commit.
- **Safe explicit files**: POSIX relative paths only; models allow
  `.safetensors`, `.json`, `.txt` (must include `.safetensors`); datasets allow
  `.parquet`.
- **Closed schema**: Entry IDs match `^[a-z0-9][a-z0-9_]{0,63}$`; dangling
  references and unknown keys are rejected.

## Phases and Store Layout

- **Store (`store.py`, `records.py`)**: Records are JSON (`schema_version = 1`)
  under `results/<run_id>/` (`YYYYMMDDTHHMMSSZ_<40-hex>`). Existing final records
  cannot be overwritten (`ResultExistsError`); `infra_error` records can be
  retried with `attempt == existing.attempt + 1`.
- **Fetch (`fetch.py`)**: Downloads pinned HF files into
  `inputs/hf/{models,datasets}/<id>/<rev>/` without auth headers, blocking
  unsafe redirects and enforcing `max_file_bytes`, with SHA-256 `manifest.json`
  caching.
- **Baseline (`baseline.py`)**: Lazily imports `torch`, `transformers`,
  `pyarrow.parquet`, and `PIL.Image` (`local_files_only=True`,
  `trust_remote_code=False`, `use_safetensors=True`) to measure cleartext CPU
  accuracy and per-sample latency into
  `inputs/baseline/<model>/<baseline_key>/baseline.json`.
- **Export (`export.py`)**: Lazily imports `torch`, `transformers`, and
  `torch_mlir` (`local_files_only=True`, `trust_remote_code=False`,
  `use_safetensors=True`), lowering models to Linalg-on-Tensors MLIR under
  `inputs/export/<model>/<export_key>/`.
- **Compile (`compile.py`)**: Runs pipeline tools sequentially (`shell=False`,
  `stdin=DEVNULL`, `os.waitid`/`os.wait4`/`os.killpg` timeout accounting) under
  `runs/<run_id>/<model>/<pipeline>/` and classifies failures with normalized
  `signature` hashes.
- **Diagnose (`diagnose.py`)**: Re-runs failing `heir-opt`/`mlir-opt` steps with
  `--dump-pass-pipeline` and `--mlir-print-ir-before-all` to attribute the
  failing pass while bounding retained IR dumps via `DumpPolicy`.
- **CPU Accuracy (`cpu_accuracy.py`, `cpu_runner.py`)**: For `run = "cpu"`
  pipelines, verifies SHA-256 checksums of the compiled `.so`,
  `interface_manifest.json`, and exported sample binaries, then runs the pure
  Python `ctypes` runner in an isolated subprocess to measure latency, peak RSS,
  `max_abs_error`, and `predicted_class`.
- **Site (`site.py`)**: Renders a self-contained HTML dashboard at
  `site/index.html` with server-side HTML, safe JSON escaping, a small client
  row-filter script, and zero external requests or browser storage.

## Quickstart

1. Install export dependencies in a Python 3.13 virtualenv:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install --pre torch-mlir torchvision \
  --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  -f https://github.com/llvm/torch-mlir-release/releases/expanded_assets/dev-wheels
pip install -r benchmark/inference/requirements.txt
```

2. Build `heir-opt` and run the pipeline:

```bash
bazel build -c opt //tools:heir-opt
python3 -m benchmark.inference.cli \
  --phase=all \
  --store=/path/to/store \
  --commit="$(git rev-parse HEAD)" \
  --tools-dir=bazel-bin/tools
```

3. Open `/path/to/store/site/index.html` in a browser, or run individual phases:

```bash
python3 -m benchmark.inference.cli --phase=site --store=/path/to/store
```

## Running Tests

```bash
bazel test //benchmark/inference/...
```

<!-- mdformat global-off -->
