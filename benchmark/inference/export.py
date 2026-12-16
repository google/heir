"""Torch-MLIR export phase for the inference benchmark."""

from collections.abc import Callable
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
from typing import Any, Protocol

from benchmark.inference import fetch
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

DEFAULT_MAX_ATTEMPTS = 3
_EXPORT_KEY_RE = re.compile(r"[0-9a-f]{16}")


class ExportError(Exception):

  def __init__(self, msg: str, *, status: str = "failed") -> None:
    super().__init__(msg)
    self.status = status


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
  sample_input_bytes: bytes | None = None
  sample_output_bytes: bytes | None = None


@dataclasses.dataclass(frozen=True)
class SampleFile:
  path: str
  sha256: str
  size_bytes: int


@dataclasses.dataclass(frozen=True)
class ExportManifest:
  model_id: str
  model_revision: str
  export_key: str
  entry_point: str
  input_shape: tuple[int, ...]
  input_dtype: str
  output_shape: tuple[int, ...]
  output_dtype: str
  versions: ToolVersions
  mlir_sha256: str
  mlir_size_bytes: int
  sample_input: SampleFile | None = None
  sample_output: SampleFile | None = None


class Exporter(Protocol):

  def versions(self) -> ToolVersions:
    ...

  def export(
      self, model: registry.Model, model_dir: pathlib.Path
  ) -> ExportPayload:
    ...


def compute_export_key(model: registry.Model, versions: ToolVersions) -> str:
  canonical = json.dumps(
      {
          "model_revision": model.source.revision,
          "input_shape": list(model.input_shape),
          "input_type": model.input_type,
          **dataclasses.asdict(versions),
      },
      sort_keys=True,
      separators=(",", ":"),
  ).encode("utf-8")
  return hashlib.sha256(canonical).hexdigest()[:16]


def export_dir_for(
    result_store: store.ResultStore, model_id: str, export_key: str
) -> pathlib.Path:
  if not registry.is_valid_id(model_id):
    raise ValueError(f"Invalid model_id: {model_id!r}")
  if not isinstance(export_key, str) or not _EXPORT_KEY_RE.fullmatch(
      export_key
  ):
    raise ValueError(f"Invalid export_key: {export_key!r}")
  return result_store.root / "inputs" / "export" / model_id / export_key


def load_export_manifest(export_dir: str | os.PathLike[str]) -> ExportManifest:
  mpath = pathlib.Path(export_dir) / "export_manifest.json"
  try:
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    return ExportManifest(
        model_id=raw["model_id"],
        model_revision=raw["model_revision"],
        export_key=raw["export_key"],
        entry_point=raw["entry_point"],
        input_shape=tuple(raw["input_shape"]),
        input_dtype=raw["input_dtype"],
        output_shape=tuple(raw["output_shape"]),
        output_dtype=raw["output_dtype"],
        versions=ToolVersions(**raw["versions"]),
        mlir_sha256=raw["mlir_sha256"],
        mlir_size_bytes=raw["mlir_size_bytes"],
        sample_input=(
            SampleFile(**raw["sample_input"])
            if raw.get("sample_input")
            else None
        ),
        sample_output=(
            SampleFile(**raw["sample_output"])
            if raw.get("sample_output")
            else None
        ),
    )
  except (OSError, KeyError, TypeError, ValueError) as exc:
    raise ValueError(f"{mpath}: {exc}") from exc


def _pkg_ver(mod: Any, dist: str) -> str:
  ver = getattr(mod, "__version__", None)
  if isinstance(ver, str) and ver.strip():
    return records.sanitize_line(ver)
  try:
    return records.sanitize_line(importlib.metadata.version(dist))
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


class TorchMlirExporter:
  """Default exporter backed by PyTorch, Transformers, and Torch-MLIR."""

  def _import_deps(self) -> tuple[Any, Any, Any, Any]:
    try:
      torch_mod = __import__("torch")
      tfm_mod = __import__("transformers")
      tm_mod = __import__("torch_mlir")
      from torch_mlir.fx import OutputType as out_cls  # pylint: disable=g-import-not-at-top
    except ImportError as exc:
      raise ExportError(
          f"Missing export dependency: {exc}", status="infra_error"
      ) from exc
    return torch_mod, tfm_mod, tm_mod, out_cls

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
    if model.input_type != "image_tensors":
      raise ExportError(f"Unsupported input_type: {model.input_type!r}")
    torch_mod, tfm_mod, tm_mod, out_cls = self._import_deps()
    mpath = str(model_dir)
    has_py = any(f.endswith(".py") for f in model.source.files)
    # Pinned 40-char SHAs with human-reviewed .py files run in an ephemeral VM.
    load_kwargs = {
        "local_files_only": True,
        "trust_remote_code": has_py,
        "use_safetensors": True,
    }
    try:
      hf_model = tfm_mod.AutoModelForImageClassification.from_pretrained(
          mpath, **load_kwargs
      )
    except ValueError:
      hf_model = tfm_mod.AutoModel.from_pretrained(mpath, **load_kwargs)
    hf_model = hf_model.eval()

    class _Wrapper(torch_mod.nn.Module):

      def __init__(self, inner: Any) -> None:
        super().__init__()
        self.inner = inner

      def forward(self, x: Any) -> Any:
        out = self.inner(x)
        return out.logits if hasattr(out, "logits") else out

    wrapper = _Wrapper(hf_model).eval()
    sample_in = torch_mod.zeros(model.input_shape, dtype=torch_mod.float32)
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
      flat = [float(x) for x in t.reshape(-1).tolist()]
      return struct.pack(f"<{len(flat)}f", *flat)

    return ExportPayload(
        mlir_text=str(mlir_mod),
        entry_point="main",
        input_shape=model.input_shape,
        input_dtype="float32",
        output_shape=tuple(int(d) for d in sample_out.shape),
        output_dtype="float32",
        sample_input_bytes=_f32(sample_in),
        sample_output_bytes=_f32(sample_out),
    )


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
  now_fn = now or (lambda: datetime.datetime.now(datetime.timezone.utc))
  model = reg.models[model_id]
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
  if not (mdir / "manifest.json").is_file() or any(
      not (mdir / f).is_file() for f in model.source.files
  ):
    status, reason = "not_run", f"Fetched model missing for {model.id}"
  else:
    impl = exporter if exporter is not None else TorchMlirExporter()
    try:
      vers = impl.versions()
      ekey = compute_export_key(model, vers)
      details.update({"export_key": ekey, "versions": dataclasses.asdict(vers)})
      edir = export_dir_for(result_store, model_id, ekey)
      manifest: ExportManifest | None = None
      if (edir / "model.mlir").is_file():
        try:
          cand = load_export_manifest(edir)
          if (
              cand.model_id == model.id
              and cand.model_revision == model.source.revision
              and cand.export_key == ekey
              and cand.input_shape == model.input_shape
              and all(
                  registry.is_safe_relative_path(s.path)
                  and (edir / s.path).is_file()
                  for s in (cand.sample_input, cand.sample_output)
                  if s is not None
              )
          ):
            manifest = cand
        except ValueError:
          pass
      if manifest is not None:
        details["cached"] = True
      else:
        payload = impl.export(model, mdir)
        mlir_bytes = payload.mlir_text.encode("utf-8")
        store.atomic_write_bytes(edir / "model.mlir", mlir_bytes)

        def _ws(name: str, data: bytes | None) -> SampleFile | None:
          if data is None:
            return None
          store.atomic_write_bytes(edir / name, data)
          return SampleFile(name, hashlib.sha256(data).hexdigest(), len(data))

        manifest = ExportManifest(
            model_id=model.id,
            model_revision=model.source.revision,
            export_key=ekey,
            entry_point=payload.entry_point,
            input_shape=payload.input_shape,
            input_dtype=payload.input_dtype,
            output_shape=payload.output_shape,
            output_dtype=payload.output_dtype,
            versions=vers,
            mlir_sha256=hashlib.sha256(mlir_bytes).hexdigest(),
            mlir_size_bytes=len(mlir_bytes),
            sample_input=_ws("sample_input.bin", payload.sample_input_bytes),
            sample_output=_ws("sample_output.bin", payload.sample_output_bytes),
        )
        store.atomic_write_text(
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
      })
      artifacts = store.collect_artifacts(
          result_store.root,
          [edir / "model.mlir", edir / "export_manifest.json"]
          + [
              edir / s.path
              for s in (manifest.sample_input, manifest.sample_output)
              if s
          ],
      )
    except ExportError as exc:
      status, reason = exc.status, records.sanitize_line(
          str(exc), fallback="export failed"
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      status, reason = "failed", records.sanitize_line(
          f"Unexpected {type(exc).__name__}: {exc}", fallback="export failed"
      )

  return store.write_phase_result(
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
  return store.run_all_with_retries(result_store, items, max_attempts)
