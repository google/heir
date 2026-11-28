"""Torch-MLIR export phase for the inference benchmark."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import os
import pathlib
import re
import struct
import time
import typing
from typing import Any, Protocol

from benchmark.inference import _common
from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

SCHEMA_VERSION = 1
DEFAULT_MAX_ATTEMPTS = 3
_REV_RE = re.compile(r"[0-9a-f]{40}")
_KEY_RE = re.compile(r"[0-9a-f]{16}")


class ExportError(RuntimeError):  # pylint: disable=g-bad-exception-name
  status: str = "failed"


class PermanentExportError(ExportError):
  status = "failed"


class InfraExportError(ExportError):
  status = "infra_error"


@dataclasses.dataclass(frozen=True)
class ToolVersions:
  torch: str
  torch_mlir: str
  transformers: str


@dataclasses.dataclass(frozen=True)
class ExportPayload:
  mlir_text: str
  entry_point: str
  input_shape: tuple[int, ...]
  input_dtype: str
  output_shape: tuple[int, ...]
  output_dtype: str
  versions: ToolVersions
  sample_input_bytes: bytes | None = None
  sample_output_bytes: bytes | None = None
  calibrated: bool = False


@dataclasses.dataclass(frozen=True)
class SampleFile:
  path: str
  sha256: str
  size_bytes: int


@dataclasses.dataclass(frozen=True)
class ExportManifest:
  schema_version: int
  model_id: str
  model_revision: str
  export_key: str
  entry_point: str
  input_shape: tuple[int, ...]
  input_dtype: str
  output_shape: tuple[int, ...]
  output_dtype: str
  calibrated: bool
  versions: ToolVersions
  mlir_sha256: str
  mlir_size_bytes: int
  sample_input: SampleFile | None = None
  sample_output: SampleFile | None = None


@typing.runtime_checkable
class Exporter(Protocol):

  def versions(self) -> ToolVersions:
    ...

  def export(
      self, model: registry.Model, model_dir: pathlib.Path
  ) -> ExportPayload:
    ...


def compute_export_key(model_revision: str, versions: ToolVersions) -> str:
  if not isinstance(model_revision, str) or not _REV_RE.fullmatch(
      model_revision
  ):
    raise records.RecordError("model_revision: must be 40-char hex")
  canonical = json.dumps(
      {"model_revision": model_revision, **dataclasses.asdict(versions)},
      sort_keys=True,
      separators=(",", ":"),
  ).encode("utf-8")
  return hashlib.sha256(canonical).hexdigest()[:16]


def export_dir_for(
    result_store: store.ResultStore, model_id: str, export_key: str
) -> pathlib.Path:
  if (
      not registry.is_valid_id(model_id)
      or not isinstance(export_key, str)
      or not _KEY_RE.fullmatch(export_key)
  ):
    raise records.RecordError(
        f"Invalid model_id/export_key: {model_id!r}/{export_key!r}"
    )
  return result_store.root / "inputs" / "export" / model_id / export_key


def load_export_manifest(export_dir: str | os.PathLike[str]) -> ExportManifest:
  mpath = pathlib.Path(export_dir) / "export_manifest.json"
  try:
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
      raise records.RecordError(f"{mpath}: invalid export manifest")
    vers = ToolVersions(**raw["versions"])
    if raw["export_key"] != compute_export_key(raw["model_revision"], vers):
      raise records.RecordError(f"{mpath}: export_key mismatch")
    return ExportManifest(**{
        **raw,
        "input_shape": tuple(raw["input_shape"]),
        "output_shape": tuple(raw["output_shape"]),
        "versions": vers,
        "sample_input": (
            SampleFile(**raw["sample_input"])
            if raw.get("sample_input")
            else None
        ),
        "sample_output": (
            SampleFile(**raw["sample_output"])
            if raw.get("sample_output")
            else None
        ),
    })
  except records.RecordError:
    raise
  except (
      UnicodeDecodeError,
      json.JSONDecodeError,
      KeyError,
      TypeError,
      ValueError,
  ) as exc:
    raise records.RecordError(f"{mpath}: {exc}") from exc


def _pkg_ver(mod: Any, dist: str) -> str:
  ver = getattr(mod, "__version__", None)
  if isinstance(ver, str) and ver.strip():
    return _common.sanitize_line(ver)
  try:
    return _common.sanitize_line(importlib.metadata.version(dist))
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


def _pos(v: Any) -> int | None:
  return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _infer_image_input_shape(
    config: Any, proc: Any
) -> tuple[int, int, int, int]:
  ch = _pos(getattr(config, "num_channels", None)) or _pos(
      getattr(proc, "num_channels", None)
  )
  if (
      ch is None
      and proc is not None
      and isinstance(getattr(proc, "image_mean", None), Sequence)
      and not isinstance(proc.image_mean, (str, bytes))
      and proc.image_mean
  ):
    ch = len(proc.image_mean)
  hw = None
  for sz in (getattr(proc, "size", None), getattr(config, "image_size", None)):
    if (d := _pos(sz)) is not None:
      hw = (d, d)
    elif isinstance(sz, Mapping):
      if (h := _pos(sz.get("height"))) and (w := _pos(sz.get("width"))):
        hw = (h, w)
      elif s := _pos(sz.get("shortest_edge")):
        hw = (s, s)
    elif (
        isinstance(sz, Sequence)
        and not isinstance(sz, (str, bytes))
        and len(sz) == 2
        and (h := _pos(sz[0]))
        and (w := _pos(sz[1]))
    ):
      hw = (h, w)
    elif sz is not None:
      if (h := _pos(getattr(sz, "height", None))) and (
          w := _pos(getattr(sz, "width", None))
      ):
        hw = (h, w)
      elif s := _pos(getattr(sz, "shortest_edge", None)):
        hw = (s, s)
    if hw is not None:
      return (1, ch or 3, hw[0], hw[1])
  raise PermanentExportError("Unable to infer input image height/width")


def _try_load_safetensors_mlp(
    model_dir: pathlib.Path, torch_mod: Any
) -> tuple[Any, tuple[int, ...]] | None:
  """Loads a 3-layer Linear+ReLU MLP directly from safetensors (no repo code)."""
  cfg_path = model_dir / "config.json"
  if not cfg_path.is_file():
    return None
  cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
  if not isinstance(cfg, dict) or cfg.get("model_type") != "mlp":
    return None
  st_torch = __import__("safetensors.torch", fromlist=["load_file"])
  sd = st_torch.load_file(str(model_dir / "model.safetensors"))
  in_sz = int(cfg["input_size"])
  hid_sz = int(cfg["hidden_size"])
  out_sz = int(cfg["output_size"])
  mlp = torch_mod.nn.Sequential(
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
    mlp[idx].weight.data.copy_(sd[f"{prefix}.weight"])
    mlp[idx].bias.data.copy_(sd[f"{prefix}.bias"])
  return mlp, (1, in_sz)


class TorchMlirExporter:
  """Default exporter backed by PyTorch, Transformers, and Torch-MLIR."""

  def _import_deps(self) -> tuple[Any, Any, Any, Any]:
    missing, mods, out_cls = [], {}, None
    for name in ("torch", "transformers", "torch_mlir"):
      try:
        mods[name] = __import__(name)
      except ImportError:
        missing.append(name)
    if "torch_mlir" in mods:
      try:
        from torch_mlir.fx import OutputType as out_cls  # pylint: disable=g-import-not-at-top
      except ImportError:
        missing.append("torch_mlir.fx")
    if missing:
      raise InfraExportError(
          f"Missing export dependencies: {', '.join(missing)}"
      )
    return mods["torch"], mods["transformers"], mods["torch_mlir"], out_cls

  def versions(self) -> ToolVersions:
    t, tr, tm, _ = self._import_deps()
    return ToolVersions(
        _pkg_ver(t, "torch"),
        _pkg_ver(tm, "torch-mlir"),
        _pkg_ver(tr, "transformers"),
    )

  def export(
      self, model: registry.Model, model_dir: pathlib.Path
  ) -> ExportPayload:
    if model.task != "image-classification":
      raise PermanentExportError(f"Unsupported task: {model.task!r}")
    torch_mod, tfm_mod, tm_mod, out_cls = self._import_deps()
    versions = ToolVersions(
        _pkg_ver(torch_mod, "torch"),
        _pkg_ver(tm_mod, "torch-mlir"),
        _pkg_ver(tfm_mod, "transformers"),
    )
    mpath = str(model_dir)
    try:
      mlp_loaded = _try_load_safetensors_mlp(model_dir, torch_mod)
      if mlp_loaded is not None:
        hf_model, in_shape = mlp_loaded
      else:
        config = tfm_mod.AutoConfig.from_pretrained(
            mpath, local_files_only=True, trust_remote_code=False
        )
        proc = None
        try:
          proc = tfm_mod.AutoImageProcessor.from_pretrained(
              mpath, local_files_only=True, trust_remote_code=False
          )
        except OSError:
          if "preprocessor_config.json" in model.source.files:
            raise
        in_shape = _infer_image_input_shape(config, proc)
        hf_model = tfm_mod.AutoModelForImageClassification.from_pretrained(
            mpath,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()

      class _Wrapper(torch_mod.nn.Module):

        def __init__(self, inner: Any) -> None:
          super().__init__()
          self.inner = inner

        def forward(self, x: Any) -> Any:
          out = self.inner(x)
          return out.logits if hasattr(out, "logits") else out

      wrapper = _Wrapper(hf_model).eval()
      sample_in = torch_mod.zeros(in_shape, dtype=torch_mod.float32)
      with torch_mod.no_grad():
        sample_out = wrapper(sample_in)
        mlir_mod = tm_mod.fx.export_and_import(
            wrapper,
            sample_in,
            output_type=out_cls.LINALG_ON_TENSORS,
            func_name="main",
        )

      def _f32(t: Any) -> bytes:
        t = t.detach().cpu().contiguous().to(torch_mod.float32)
        try:
          if hasattr(t, "numpy"):
            return t.numpy().astype("<f4", copy=False).tobytes()
        except (ImportError, RuntimeError):
          pass
        flat = [float(x) for x in t.reshape(-1).tolist()]
        return struct.pack(f"<{len(flat)}f", *flat)

      return ExportPayload(
          str(mlir_mod),
          "main",
          in_shape,
          "float32",
          tuple(int(d) for d in sample_out.shape),
          "float32",
          versions,
          _f32(sample_in),
          _f32(sample_out),
      )
    except ExportError:
      raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
      raise PermanentExportError(
          f"Torch-MLIR export failed for {model.id}: {exc}"
      ) from exc


def export_model(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    *,
    exporter: Exporter | None = None,
    now: Callable[[], datetime.datetime] | None = None,
    attempt: int = 1,
) -> records.Result:
  if model_id not in reg.models:
    raise KeyError(f"Unknown model id: {model_id!r}")
  now_fn, model = now or _common.utc_now, reg.models[model_id]
  key = records.ResultKey(run_id, "export", model_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {
      "inputs": {
          "model_repo": model.source.repo,
          "model_revision": model.source.revision,
      }
  }
  artifacts, status, reason = (), "ok", ""

  mdir = fetch.entry_dir_for(
      result_store, "model", model.id, model.source.revision
  )
  mpath = mdir / "manifest.json"
  try:
    raw_mf = (
        json.loads(mpath.read_text(encoding="utf-8"))
        if mpath.is_file()
        else None
    )
  except (OSError, UnicodeDecodeError, json.JSONDecodeError):
    raw_mf = None

  if (
      not isinstance(raw_mf, dict)
      or raw_mf.get("id") != model.id
      or raw_mf.get("revision") != model.source.revision
      or any(not (mdir / f).is_file() for f in model.source.files)
  ):
    status, reason = "not_run", _common.sanitize_line(
        f"Fetched model missing or invalid for {model.id}"
    )
  else:
    impl = exporter if exporter is not None else TorchMlirExporter()
    try:
      vers = impl.versions()
      ekey = compute_export_key(model.source.revision, vers)
      details.update({"export_key": ekey, "versions": dataclasses.asdict(vers)})
      edir = export_dir_for(result_store, model_id, ekey)
      manifest: ExportManifest | None = None
      if (edir / "model.mlir").is_file():
        try:
          cm = load_export_manifest(edir)
          if (cm.model_id, cm.model_revision, cm.export_key, cm.versions) == (
              model_id,
              model.source.revision,
              ekey,
              vers,
          ) and all(
              (edir / s.path).is_file()
              for s in (cm.sample_input, cm.sample_output)
              if s
          ):
            manifest = cm
        except (OSError, records.RecordError):
          pass
      if manifest is not None:
        details["cached"] = True
      else:
        payload = impl.export(model, mdir)
        if (
            not isinstance(payload, ExportPayload)
            or not payload.mlir_text.strip()
            or payload.versions != vers
        ):
          raise PermanentExportError(
              "Exporter returned invalid payload or mismatched versions"
          )
        mlir_bytes = payload.mlir_text.encode("utf-8")
        _common.atomic_write_bytes(edir / "model.mlir", mlir_bytes)

        def _ws(name: str, data: bytes | None) -> SampleFile | None:
          if data is None:
            (edir / name).unlink(missing_ok=True)
            return None
          _common.atomic_write_bytes(edir / name, data)
          return SampleFile(name, hashlib.sha256(data).hexdigest(), len(data))

        manifest = ExportManifest(
            SCHEMA_VERSION,
            model.id,
            model.source.revision,
            ekey,
            payload.entry_point,
            payload.input_shape,
            payload.input_dtype,
            payload.output_shape,
            payload.output_dtype,
            payload.calibrated,
            vers,
            hashlib.sha256(mlir_bytes).hexdigest(),
            len(mlir_bytes),
            _ws("sample_input.bin", payload.sample_input_bytes),
            _ws("sample_output.bin", payload.sample_output_bytes),
        )
        _common.atomic_write_text(
            edir / "export_manifest.json",
            json.dumps(dataclasses.asdict(manifest), sort_keys=True, indent=2)
            + "\n",
        )
        details["cached"] = False
      details.update({
          "entry_point": manifest.entry_point,
          "input_shape": list(manifest.input_shape),
          "input_dtype": manifest.input_dtype,
          "output_shape": list(manifest.output_shape),
          "output_dtype": manifest.output_dtype,
          "calibrated": manifest.calibrated,
      })
      artifacts = _common.collect_artifacts(
          result_store.root,
          [edir / "model.mlir", edir / "export_manifest.json"]
          + [
              edir / s.path
              for s in (manifest.sample_input, manifest.sample_output)
              if s
          ],
      )
    except ExportError as exc:
      status, reason = exc.status, _common.sanitize_line(
          str(exc), fallback="export failed"
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      status, reason = "failed", _common.sanitize_line(
          f"Unexpected {type(exc).__name__}: {exc}", fallback="export failed"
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


def export_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    exporter: Exporter | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    now: Callable[[], datetime.datetime] | None = None,
) -> dict[str, records.Result]:
  if not records.is_valid_run_id(run_id):
    raise records.RecordError(f"run_id: invalid {run_id!r}")
  impl = exporter if exporter is not None else TorchMlirExporter()
  items = [
      (
          mid,
          records.ResultKey(run_id, "export", mid),
          lambda att, m=mid: export_model(
              result_store, run_id, reg, m, exporter=impl, now=now, attempt=att
          ),
      )
      for mid in reg.models
  ]
  return _common.run_all_with_retries(result_store, items, max_attempts)
