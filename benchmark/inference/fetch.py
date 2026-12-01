"""HuggingFace Hub fetch phase for the inference benchmark."""

from collections.abc import Callable
import dataclasses
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import re
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from benchmark.inference import _common
from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

DEFAULT_BASE_URL = "https://huggingface.co"
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_ATTEMPTS = 3
MANIFEST_SCHEMA_VERSION = 1

_CHUNK_SIZE = 1024 * 1024
_REV_RE = re.compile(r"[0-9a-f]{40}")
_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


class FetchError(Exception):
  status: str = "failed"


class TransientFetchError(FetchError):
  status = "infra_error"


class PermanentFetchError(FetchError):
  status = "failed"


@dataclasses.dataclass(frozen=True)
class ManifestFile:
  path: str
  sha256: str
  size_bytes: int
  url: str


@dataclasses.dataclass(frozen=True)
class EntryManifest:
  schema_version: int
  kind: str
  id: str
  source: str
  repo: str
  revision: str
  files: tuple[ManifestFile, ...]


@dataclasses.dataclass(frozen=True)
class FetchEntryResult:
  manifest: EntryManifest
  entry_dir: pathlib.Path
  manifest_path: pathlib.Path
  cached: bool


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Restricts HTTP redirects to allowed schemes and strips auth headers."""

  def __init__(self, allowed_schemes: frozenset[str]) -> None:
    super().__init__()
    self._allowed = allowed_schemes

  def _check(self, url: str) -> None:
    p = urllib.parse.urlsplit(url)
    if p.scheme.lower() not in self._allowed or not p.netloc:
      raise PermanentFetchError(f"Unsafe redirect URL: {url!r}")

  def http_error_302(self, req, fp, code, msg, headers):
    loc = next(
        (v for k, v in headers.items() if k.lower() in ("location", "uri")),
        None,
    )
    if loc is not None:
      self._check(urllib.parse.urljoin(req.full_url, loc))
    return super().http_error_302(req, fp, code, msg, headers)

  http_error_301 = http_error_303 = http_error_307 = http_error_308 = (
      http_error_302
  )

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    self._check(newurl)
    new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
    if new_req is not None:
      for hdrs in (new_req.headers, new_req.unredirected_hdrs):
        for k in [k for k in hdrs if k.lower() == "authorization"]:
          hdrs.pop(k, None)
    return new_req


def _validate_base_url(base_url: str) -> tuple[str, frozenset[str]]:
  p = urllib.parse.urlsplit(base_url)
  sch = p.scheme.lower()
  if sch in ("https", "http") and p.netloc:
    return base_url.rstrip("/"), frozenset(
        {"https"}
    ) if sch == "https" else frozenset({"http", "https"})
  raise PermanentFetchError(f"Unsupported base_url: {base_url!r}")


def entry_dir_for(
    result_store: store.ResultStore, kind: str, entry_id: str, revision: str
) -> pathlib.Path:
  if (
      kind not in ("model", "dataset")
      or not registry.is_valid_id(entry_id)
      or not _REV_RE.fullmatch(revision)
  ):
    raise records.RecordError(
        f"Invalid entry ref: {kind!r}/{entry_id!r}/{revision!r}"
    )
  return result_store.root / "inputs" / "hf" / f"{kind}s" / entry_id / revision


def _load_manifest(
    path: pathlib.Path, kind: str, entry: registry.Model | registry.Dataset
) -> dict[str, ManifestFile] | None:
  try:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (
        raw.get("schema_version"),
        raw.get("kind"),
        raw.get("id"),
        raw.get("repo"),
        raw.get("revision"),
    ) != (
        MANIFEST_SCHEMA_VERSION,
        kind,
        entry.id,
        entry.source.repo,
        entry.source.revision,
    ):
      return None
    by_p = {
        f["path"]: ManifestFile(
            f["path"], f["sha256"], int(f["size_bytes"]), f["url"]
        )
        for f in raw["files"]
        if isinstance(f.get("size_bytes"), int)
        and not isinstance(f["size_bytes"], bool)
        and f["size_bytes"] >= 0
    }
    return by_p if set(by_p) == set(entry.source.files) else None
  except (
      OSError,
      UnicodeDecodeError,
      json.JSONDecodeError,
      KeyError,
      TypeError,
      ValueError,
  ):
    return None


def _download_to_file(
    url: str,
    dest: pathlib.Path,
    allowed_schemes: frozenset[str],
    max_file_bytes: int,
    timeout_s: float,
) -> tuple[str, int]:
  p = urllib.parse.urlsplit(url)
  if p.scheme.lower() not in allowed_schemes or not p.netloc:
    raise PermanentFetchError(f"Unsupported URL: {url!r}")
  opener = urllib.request.build_opener(_SafeRedirectHandler(allowed_schemes))
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp_path: str | None = None
  hasher, nbytes = hashlib.sha256(), 0
  try:
    with opener.open(
        urllib.request.Request(url, method="GET"), timeout=timeout_s
    ) as resp:
      raw_cl = resp.headers.get("Content-Length")
      exp_len: int | None = None
      if raw_cl is not None:
        try:
          exp_len = int(raw_cl.strip())
        except ValueError as exc:
          raise TransientFetchError(
              f"Invalid Content-Length {raw_cl!r}"
          ) from exc
        if exp_len < 0:
          raise TransientFetchError(f"Negative Content-Length {exp_len}")
        if exp_len > max_file_bytes:
          raise PermanentFetchError(
              f"Content-Length {exp_len} > max_file_bytes ({max_file_bytes})"
          )
      with tempfile.NamedTemporaryFile(
          "wb",
          dir=dest.parent,
          prefix=f".{dest.name}.",
          suffix=".tmp",
          delete=False,
      ) as tmp:
        tmp_path = tmp.name
        while chunk := resp.read(_CHUNK_SIZE):
          nbytes += len(chunk)
          if nbytes > max_file_bytes:
            raise PermanentFetchError(
                f"Download {nbytes} > max_file_bytes ({max_file_bytes})"
            )
          hasher.update(chunk)
          tmp.write(chunk)
        tmp.flush()
      if exp_len is not None and nbytes != exp_len:
        raise TransientFetchError(
            f"Transfer mismatch for {url}: {nbytes}/{exp_len}"
        )
    os.replace(tmp_path, dest)
    tmp_path = None
    return hasher.hexdigest(), nbytes
  except FetchError:
    raise
  except urllib.error.HTTPError as exc:
    try:
      cls = (
          PermanentFetchError
          if 300 <= exc.code < 500 and exc.code != 429
          else TransientFetchError
      )
      raise cls(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    finally:
      exc.close()
  except (
      urllib.error.URLError,
      TimeoutError,
      ConnectionError,
      http.client.HTTPException,
      OSError,
  ) as exc:
    raise TransientFetchError(f"Network error fetching {url}: {exc}") from exc
  finally:
    if tmp_path is not None:
      try:
        os.unlink(tmp_path)
      except OSError:
        pass


def fetch_entry(
    result_store: store.ResultStore,
    entry: registry.Model | registry.Dataset,
    *,
    base_url: str = DEFAULT_BASE_URL,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> FetchEntryResult:
  if max_file_bytes < 0 or not isinstance(
      entry, (registry.Model, registry.Dataset)
  ):
    raise ValueError("invalid max_file_bytes or entry")
  if not _REPO_RE.fullmatch(entry.source.repo):
    raise PermanentFetchError(f"Invalid HF repo: {entry.source.repo!r}")
  kind = "model" if isinstance(entry, registry.Model) else "dataset"
  edir = entry_dir_for(result_store, kind, entry.id, entry.source.revision)
  mpath = edir / "manifest.json"
  base, schemes = _validate_base_url(base_url)
  existing = _load_manifest(mpath, kind, entry)
  owner, name = (
      urllib.parse.quote(s, safe="") for s in entry.source.repo.split("/", 1)
  )
  pfx = f"{base}/datasets" if kind == "dataset" else base

  files, cached = [], existing is not None
  for rel in sorted(entry.source.files):
    if not registry.is_safe_relative_path(rel):
      raise records.RecordError(f"Unsafe path: {rel!r}")
    if rel.lower() == "manifest.json":
      raise PermanentFetchError("Reserved path: 'manifest.json'")
    dest = edir / rel
    url = (
        f"{pfx}/{owner}/{name}/resolve/{entry.source.revision}/{'/'.join(urllib.parse.quote(s, safe='') for s in rel.split('/'))}"
    )
    if existing is not None and dest.is_file():
      try:
        if _common.sha256_file(dest) == (
            existing[rel].sha256,
            existing[rel].size_bytes,
        ):
          files.append(existing[rel])
          continue
      except OSError:
        pass
    cached = False
    sha, sz = _download_to_file(url, dest, schemes, max_file_bytes, timeout_s)
    files.append(ManifestFile(rel, sha, sz, url))

  mf = EntryManifest(
      MANIFEST_SCHEMA_VERSION,
      kind,
      entry.id,
      "huggingface",
      entry.source.repo,
      entry.source.revision,
      tuple(files),
  )
  if not cached:
    _common.atomic_write_text(
        mpath,
        json.dumps(dataclasses.asdict(mf), sort_keys=True, indent=2) + "\n",
    )
  return FetchEntryResult(mf, edir, mpath, cached)


def fetch_model(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    model_id: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    attempt: int = 1,
    clock: Callable[[], datetime.datetime] | None = None,
) -> records.Result:
  if model_id not in reg.models:
    raise KeyError(f"Unknown model id: {model_id!r}")
  now_fn, model = clock or _common.utc_now, reg.models[model_id]
  ds = reg.datasets[model.dataset]
  key = records.ResultKey(run_id, "fetch", model_id)
  started_dt, start_mono = now_fn(), time.monotonic()
  details: dict[str, Any] = {
      "inputs": {
          "model_repo": model.source.repo,
          "model_revision": model.source.revision,
          "dataset_id": ds.id,
          "dataset_repo": ds.source.repo,
          "dataset_revision": ds.source.revision,
      }
  }
  arts, status, reason = (), "ok", ""
  try:
    mr = fetch_entry(
        result_store,
        model,
        base_url=base_url,
        max_file_bytes=max_file_bytes,
        timeout_s=timeout_s,
    )
    dr = fetch_entry(
        result_store,
        ds,
        base_url=base_url,
        max_file_bytes=max_file_bytes,
        timeout_s=timeout_s,
    )
    details.update({"model_cached": mr.cached, "dataset_cached": dr.cached})
    arts = _common.collect_artifacts(
        result_store.root,
        [r.entry_dir / f.path for r in (mr, dr) for f in r.manifest.files]
        + [mr.manifest_path, dr.manifest_path],
    )
  except FetchError as exc:
    status, reason = exc.status, _common.sanitize_line(
        str(exc), fallback="fetch failed"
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
      arts,
  )


def fetch_all(
    result_store: store.ResultStore,
    run_id: str,
    reg: registry.Registry,
    *,
    base_url: str = DEFAULT_BASE_URL,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    clock: Callable[[], datetime.datetime] | None = None,
) -> dict[str, records.Result]:
  items = [
      (
          mid,
          records.ResultKey(run_id, "fetch", mid),
          lambda att, m=mid: fetch_model(
              result_store,
              run_id,
              reg,
              m,
              base_url=base_url,
              max_file_bytes=max_file_bytes,
              timeout_s=timeout_s,
              attempt=att,
              clock=clock,
          ),
      )
      for mid in reg.models
  ]
  return _common.run_all_with_retries(result_store, items, max_attempts)
