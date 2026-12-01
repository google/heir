"""Cleartext PyTorch baseline evaluation phase for the inference benchmark."""

from collections.abc import Callable, Mapping
import dataclasses
import datetime
import hashlib
import importlib.metadata
import io
import json
import math
import os
import pathlib
import platform
import re
import time
import typing
from typing import Any, Protocol

from benchmark.inference import _common
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

SCHEMA_VERSION = 1
DEFAULT_MAX_SAMPLES = 256
DEFAULT_MAX_ATTEMPTS = 3
_REV_RE = re.compile(r"[0-9a-f]{40}")
_KEY_RE = re.compile(r"[0-9a-f]{16}")


class BaselineError(RuntimeError):  # pylint: disable=g-bad-exception-name
  status: str = "failed"


class PermanentBaselineError(BaselineError):
  status = "failed"


class InfraBaselineError(BaselineError):
  status = "infra_error"


@dataclasses.dataclass(frozen=True)
class BaselineVersions:
  torch: str
  transformers: str


@dataclasses.dataclass(frozen=True)
class BaselineMetrics:
  accuracy: float
  correct: int
  sample_count: int
  latency_mean_s: float
  latency_p50_s: float
  latency_p95_s: float
  hardware: dict[str, Any]
  versions: BaselineVersions


@typing.runtime_checkable
class BaselineRunner(Protocol):

  def versions(self) -> BaselineVersions:
    ...

  def evaluate(
      self,
      model: registry.Model,
      dataset: registry.Dataset,
      model_dir: pathlib.Path,
      dataset_dir: pathlib.Path,
      *,
      max_samples: int | None = DEFAULT_MAX_SAMPLES,
  ) -> BaselineMetrics:
    ...


def _normalize_max_samples(max_samples: int | None) -> int | None:
  if max_samples is None:
    return None
  if (
      isinstance(max_samples, bool)
      or not isinstance(max_samples, int)
      or max_samples < 0
  ):
    raise records.RecordError(
        f"max_samples: must be >= 0 or None, got {max_samples!r}"
    )
  return None if max_samples == 0 else max_samples


def compute_baseline_key(
    model_revision: str,
    dataset_revision: str,
    versions: BaselineVersions,
    max_samples: int | None,
) -> str:
  for name, rev in (
      ("model_revision", model_revision),
      ("dataset_revision", dataset_revision),
  ):
    if not isinstance(rev, str) or not _REV_RE.fullmatch(rev):
      raise records.RecordError(f"{name}: must be 40-char hex")
  canonical = json.dumps(
      {
          "model_revision": model_revision,
          "dataset_revision": dataset_revision,
          "max_samples": _normalize_max_samples(max_samples),
          **dataclasses.asdict(versions),
      },
      sort_keys=True,
      separators=(",", ":"),
  ).encode("utf-8")
  return hashlib.sha256(canonical).hexdigest()[:16]


def baseline_dir_for(
    result_store: store.ResultStore, model_id: str, baseline_key: str
) -> pathlib.Path:
  if (
      not registry.is_valid_id(model_id)
      or not isinstance(baseline_key, str)
      or not _KEY_RE.fullmatch(baseline_key)
  ):
    raise records.RecordError(
        f"Invalid model_id/baseline_key: {model_id!r}/{baseline_key!r}"
    )
  return result_store.root / "inputs" / "baseline" / model_id / baseline_key


def _pkg_ver(mod: Any, dist: str) -> str:
  ver = getattr(mod, "__version__", None)
  if isinstance(ver, str) and ver.strip():
    return _common.sanitize_line(ver)
  try:
    return _common.sanitize_line(importlib.metadata.version(dist))
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


def _percentile(sorted_vals: list[float], q: float) -> float:
  if len(sorted_vals) == 1:
    return sorted_vals[0]
  pos = (len(sorted_vals) - 1) * q
  lo = int(pos)
  hi = min(lo + 1, len(sorted_vals) - 1)
  return sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo)


def _extract_image_bytes(entry: Any) -> bytes:
  raw = entry.get("bytes") if isinstance(entry, Mapping) else entry
  if isinstance(raw, (bytes, bytearray, memoryview)) and raw:
    return bytes(raw)
  raise PermanentBaselineError(
      f"Unsupported or empty image entry: {type(entry).__name__}"
  )


class TorchBaselineRunner:
  """Default cleartext PyTorch baseline runner."""

  def _import_deps(self, *, full: bool = True) -> dict[str, Any]:
    names = (
        ("torch", "transformers", "pyarrow.parquet", "PIL.Image")
        if full
        else ("torch", "transformers")
    )
    mods: dict[str, Any] = {}
    missing: list[str] = []
    for name in names:
      try:
        mod = __import__(name)
        for part in name.split(".")[1:]:
          mod = getattr(mod, part)
        mods[name] = mod
      except (ImportError, AttributeError):
        missing.append(name)
    if missing:
      raise InfraBaselineError(
          f"Missing baseline dependencies: {', '.join(missing)}"
      )
    return mods

  def versions(self) -> BaselineVersions:
    mods = self._import_deps(full=False)
    return BaselineVersions(
        _pkg_ver(mods["torch"], "torch"),
        _pkg_ver(mods["transformers"], "transformers"),
    )

  def evaluate(
      self,
      model: registry.Model,
      dataset: registry.Dataset,
      model_dir: pathlib.Path,
      dataset_dir: pathlib.Path,
      *,
      max_samples: int | None = DEFAULT_MAX_SAMPLES,
  ) -> BaselineMetrics:
    if model.task != "image-classification":
      raise PermanentBaselineError(f"Unsupported task: {model.task!r}")
    limit = _normalize_max_samples(max_samples)
    mods = self._import_deps(full=True)
    torch_mod, tfm_mod = mods["torch"], mods["transformers"]
    pq_mod, pil_img = mods["pyarrow.parquet"], mods["PIL.Image"]
    versions = BaselineVersions(
        _pkg_ver(torch_mod, "torch"), _pkg_ver(tfm_mod, "transformers")
    )
    mpath = str(model_dir)
    try:
      cfg_path = model_dir / "config.json"
      raw_cfg = (
          json.loads(cfg_path.read_text(encoding="utf-8"))
          if cfg_path.is_file()
          else {}
      )
      is_mlp = isinstance(raw_cfg, dict) and raw_cfg.get("model_type") == "mlp"
      proc: Any = None
      fallback_hw: tuple[int, int] | None = None
      if is_mlp:
        st_torch = __import__("safetensors.torch", fromlist=["load_file"])
        sd = st_torch.load_file(str(model_dir / "model.safetensors"))
        in_sz = int(raw_cfg["input_size"])
        hid_sz = int(raw_cfg["hidden_size"])
        out_sz = int(raw_cfg["output_size"])
        hf_model = torch_mod.nn.Sequential(
            torch_mod.nn.Linear(in_sz, hid_sz),
            torch_mod.nn.ReLU(),
            torch_mod.nn.Linear(hid_sz, hid_sz),
            torch_mod.nn.ReLU(),
            torch_mod.nn.Linear(hid_sz, out_sz),
        ).eval()
        for idx, prefix in (
            (0, "input_layer"),
            (2, "mid_layer"),
            (4, "output_layer"),
        ):
          hf_model[idx].weight.data.copy_(sd[f"{prefix}.weight"])
          hf_model[idx].bias.data.copy_(sd[f"{prefix}.bias"])
      else:
        try:
          proc = tfm_mod.AutoImageProcessor.from_pretrained(
              mpath, local_files_only=True, trust_remote_code=False
          )
        except OSError:
          if "preprocessor_config.json" in model.source.files:
            raise
          cfg = tfm_mod.AutoConfig.from_pretrained(
              mpath, local_files_only=True, trust_remote_code=False
          )
          sz = getattr(cfg, "image_size", None)
          if isinstance(sz, int) and sz > 0:
            fallback_hw = (sz, sz)
          else:
            raise
        hf_model = tfm_mod.AutoModelForImageClassification.from_pretrained(
            mpath,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()

      correct = 0
      latencies: list[float] = []
      with torch_mod.no_grad():
        for rel in dataset.source.files:
          if limit is not None and len(latencies) >= limit:
            break
          table = pq_mod.read_table(
              dataset_dir / rel,
              columns=[dataset.input_column, dataset.label_column],
          )
          for entry, raw_label in zip(
              table[dataset.input_column].to_pylist(),
              table[dataset.label_column].to_pylist(),
          ):
            if limit is not None and len(latencies) >= limit:
              break
            if isinstance(raw_label, bool) or not isinstance(raw_label, int):
              raise PermanentBaselineError(
                  f"Unsupported label value: {raw_label!r}"
              )
            raw_img = pil_img.open(io.BytesIO(_extract_image_bytes(entry)))
            if is_mlp:
              vals = [px / 255.0 for px in raw_img.convert("L").getdata()]
              inp_tensor = torch_mod.tensor(
                  vals, dtype=torch_mod.float32
              ).reshape(1, -1)
              t0 = time.perf_counter()
              out = hf_model(inp_tensor)
            elif proc is not None:
              inputs = proc(images=raw_img.convert("RGB"), return_tensors="pt")
              t0 = time.perf_counter()
              out = hf_model(**inputs)
            else:
              assert fallback_hw is not None
              rgb = raw_img.convert("RGB").resize(fallback_hw)
              w_px, h_px = rgb.size
              data = list(rgb.getdata())
              inp_tensor = (
                  torch_mod.tensor(data, dtype=torch_mod.float32)
                  .reshape(h_px, w_px, 3)
                  .permute(2, 0, 1)
                  .unsqueeze(0)
                  / 255.0
              )
              t0 = time.perf_counter()
              out = hf_model(inp_tensor)
            dt = max(0.0, time.perf_counter() - t0)
            logits = out.logits if hasattr(out, "logits") else out
            if int(logits.argmax(dim=-1).item()) == raw_label:
              correct += 1
            latencies.append(dt)

      if not latencies:
        raise PermanentBaselineError(
            f"Dataset {dataset.id} produced 0 evaluation samples"
        )
      slat = sorted(latencies)
      n = len(slat)
      return BaselineMetrics(
          accuracy=correct / n,
          correct=correct,
          sample_count=n,
          latency_mean_s=sum(slat) / n,
          latency_p50_s=_percentile(slat, 0.50),
          latency_p95_s=_percentile(slat, 0.95),
          hardware={
              "arch": platform.machine(),
              "cpu_count": os.cpu_count() or 1,
              "device": "cpu",
          },
          versions=versions,
      )
    except BaselineError:
      raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
      raise PermanentBaselineError(
          f"Baseline evaluation failed for {model.id}: {exc}"
      ) from exc


def _valid_fetched(
    rs: store.ResultStore,
    kind: str,
    entry_id: str,
    src: registry.HuggingFaceSource,
) -> pathlib.Path | None:
  edir = fetch.entry_dir_for(rs, kind, entry_id, src.revision)
  mpath = edir / "manifest.json"
  try:
    raw = (
        json.loads(mpath.read_text(encoding="utf-8"))
        if mpath.is_file()
        else None
    )
  except (OSError, UnicodeDecodeError, json.JSONDecodeError):
    return None
  if (
      not isinstance(raw, dict)
      or raw.get("kind") not in (None, kind)
      or raw.get("id") != entry_id
      or raw.get("revision") != src.revision
      or any(not (edir / f).is_file() for f in src.files)
  ):
    return None
  return edir


def _valid_metrics(m: Any, vers: BaselineVersions) -> bool:
  if not isinstance(m, BaselineMetrics) or m.versions != vers:
    return False
  if (
      isinstance(m.sample_count, bool)
      or not isinstance(m.sample_count, int)
      or m.sample_count <= 0
      or isinstance(m.correct, bool)
      or not isinstance(m.correct, int)
      or not 0 <= m.correct <= m.sample_count
      or not isinstance(m.hardware, dict)
  ):
    return False
  nums = (m.accuracy, m.latency_mean_s, m.latency_p50_s, m.latency_p95_s)
  return (
      not any(
          isinstance(x, bool)
          or not isinstance(x, (int, float))
          or not math.isfinite(float(x))
          for x in nums
      )
      and 0.0 <= m.accuracy <= 1.0
      and m.latency_mean_s >= 0.0
      and m.latency_p50_s >= 0.0
      and m.latency_p95_s >= 0.0
  )


def _load_cached(
    bpath: pathlib.Path,
    model: registry.Model,
    dataset: registry.Dataset,
    bkey: str,
    vers: BaselineVersions,
    eff_max: int | None,
) -> BaselineMetrics | None:
  if not bpath.is_file():
    return None
  try:
    raw = json.loads(bpath.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != SCHEMA_VERSION
        or raw.get("model_id") != model.id
        or raw.get("model_revision") != model.source.revision
        or raw.get("dataset_id") != dataset.id
        or raw.get("dataset_revision") != dataset.source.revision
        or raw.get("max_samples") != eff_max
        or raw.get("baseline_key") != bkey
        or isinstance(raw.get("correct"), bool)
        or isinstance(raw.get("sample_count"), bool)
    ):
      return None
    m = BaselineMetrics(
        float(raw["accuracy"]),
        int(raw["correct"]),
        int(raw["sample_count"]),
        float(raw["latency_mean_s"]),
        float(raw["latency_p50_s"]),
        float(raw["latency_p95_s"]),
        raw["hardware"],
        BaselineVersions(**raw["versions"]),
    )
    return m if _valid_metrics(m, vers) else None
  except (
      OSError,
      UnicodeDecodeError,
      json.JSONDecodeError,
      KeyError,
      TypeError,
      ValueError,
  ):
    return None


def baseline_model(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    *,
    runner: BaselineRunner | None = None,
    max_samples: int | None = DEFAULT_MAX_SAMPLES,
    now: Callable[[], datetime.datetime] | None = None,
    attempt: int = 1,
) -> records.Result:
  if model_id not in reg.models:
    raise KeyError(f"Unknown model id: {model_id!r}")
  eff_max = _normalize_max_samples(max_samples)
  now_fn, model = now or _common.utc_now, reg.models[model_id]
  dataset = reg.datasets[model.dataset]
  key = records.ResultKey(run_id, "baseline", model_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {
      "inputs": {
          "model_repo": model.source.repo,
          "model_revision": model.source.revision,
          "dataset_id": dataset.id,
          "dataset_repo": dataset.source.repo,
          "dataset_revision": dataset.source.revision,
          "max_samples": eff_max,
      }
  }
  artifacts, status, reason = (), "ok", ""
  mdir = _valid_fetched(result_store, "model", model.id, model.source)
  ddir = _valid_fetched(result_store, "dataset", dataset.id, dataset.source)
  if mdir is None or ddir is None:
    missing = "model" if mdir is None else "dataset"
    status, reason = "not_run", _common.sanitize_line(
        f"Fetched {missing} missing or invalid for {model.id}"
    )
  else:
    impl = runner if runner is not None else TorchBaselineRunner()
    try:
      vers = impl.versions()
      bkey = compute_baseline_key(
          model.source.revision, dataset.source.revision, vers, eff_max
      )
      details.update(
          {"baseline_key": bkey, "versions": dataclasses.asdict(vers)}
      )
      bpath = baseline_dir_for(result_store, model_id, bkey) / "baseline.json"
      metrics = _load_cached(bpath, model, dataset, bkey, vers, eff_max)
      cached = metrics is not None
      if metrics is None:
        metrics = impl.evaluate(model, dataset, mdir, ddir, max_samples=eff_max)
        if not _valid_metrics(metrics, vers):
          raise PermanentBaselineError(
              "BaselineRunner returned invalid metrics or mismatched versions"
          )
      metrics_dict = {
          "accuracy": metrics.accuracy,
          "correct": metrics.correct,
          "sample_count": metrics.sample_count,
          "latency_mean_s": metrics.latency_mean_s,
          "latency_p50_s": metrics.latency_p50_s,
          "latency_p95_s": metrics.latency_p95_s,
          "hardware": dict(metrics.hardware),
      }
      if not cached:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "model_id": model.id,
            "model_revision": model.source.revision,
            "dataset_id": dataset.id,
            "dataset_revision": dataset.source.revision,
            "max_samples": eff_max,
            "baseline_key": bkey,
            "versions": dataclasses.asdict(vers),
            **metrics_dict,
        }
        _common.atomic_write_text(
            bpath,
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
            + "\n",
        )
      details["cached"] = cached
      details.update(metrics_dict)
      artifacts = _common.collect_artifacts(result_store.root, [bpath])
    except BaselineError as exc:
      status, reason = exc.status, _common.sanitize_line(
          str(exc), fallback="baseline failed"
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      status, reason = "failed", _common.sanitize_line(
          f"Unexpected {type(exc).__name__}: {exc}", fallback="baseline failed"
      )

  return _common.write_phase_result(
      result_store,
      key,
      status,
      reason,
      started_dt,
      start_mono,
      now_fn,
      attempt,
      details,
      artifacts,
  )


def baseline_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    runner: BaselineRunner | None = None,
    max_samples: int | None = DEFAULT_MAX_SAMPLES,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    now: Callable[[], datetime.datetime] | None = None,
) -> dict[str, records.Result]:
  if not records.is_valid_run_id(run_id):
    raise records.RecordError(f"run_id: invalid {run_id!r}")
  impl = runner if runner is not None else TorchBaselineRunner()
  items = [
      (
          mid,
          records.ResultKey(run_id, "baseline", mid),
          lambda att, m=mid: baseline_model(
              result_store,
              run_id,
              reg,
              m,
              runner=impl,
              max_samples=max_samples,
              now=now,
              attempt=att,
          ),
      )
      for mid in reg.models
  ]
  return _common.run_all_with_retries(result_store, items, max_attempts)
