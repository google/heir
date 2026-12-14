"""HuggingFace Hub fetch phase for the inference benchmark."""

from collections.abc import Callable
import dataclasses
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from benchmark.inference import records
from benchmark.inference import registry
from benchmark.inference import store

DEFAULT_BASE_URL = "https://huggingface.co"
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_ATTEMPTS = 3
_CHUNK_SIZE = 1024 * 1024


class _SecureRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Rejects non-HTTP(S) redirects and HTTPS-to-HTTP downgrades."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    if not newurl.lower().startswith(("http://", "https://")):
      raise urllib.error.HTTPError(
          newurl,
          code,
          f"Insecure redirect to non-HTTP scheme: {newurl}",
          headers,
          fp,
      )
    if req.get_full_url().lower().startswith(
        "https://"
    ) and not newurl.lower().startswith("https://"):
      raise urllib.error.HTTPError(
          newurl,
          code,
          f"Insecure redirect downgrade to HTTP: {newurl}",
          headers,
          fp,
      )
    return super().redirect_request(req, fp, code, msg, headers, newurl)


_SECURE_OPENER = urllib.request.build_opener(_SecureRedirectHandler)


class FetchError(Exception):

  def __init__(self, msg: str, *, status: str = "failed") -> None:
    super().__init__(msg)
    self.status = status


@dataclasses.dataclass(frozen=True)
class FetchEntryResult:
  entry_dir: pathlib.Path
  manifest_path: pathlib.Path
  cached: bool
  artifacts: tuple[records.Artifact, ...]


def entry_dir_for(
    result_store: store.ResultStore, kind: str, entry_id: str, revision: str
) -> pathlib.Path:
  if kind not in ("model", "dataset"):
    raise ValueError(f"Invalid kind: {kind!r}")
  if not registry.is_valid_id(entry_id):
    raise ValueError(f"Invalid entry id: {entry_id!r}")
  if not records.is_valid_commit(revision):
    raise ValueError(f"Invalid revision: {revision!r}")
  return result_store.root / "inputs" / "hf" / f"{kind}s" / entry_id / revision


def _load_manifest(
    path: pathlib.Path, kind: str, entry: registry.Model | registry.Dataset
) -> dict[str, tuple[str, int]] | None:
  try:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (raw["kind"], raw["id"], raw["repo"], raw["revision"]) != (
        kind,
        entry.id,
        entry.source.repo,
        entry.source.revision,
    ):
      return None
    by_p = {f["path"]: (f["sha256"], f["size_bytes"]) for f in raw["files"]}
    return by_p if set(by_p) == set(entry.source.files) else None
  except (OSError, KeyError, TypeError, ValueError):
    return None


def _download_to_file(
    url: str, dest: pathlib.Path, max_file_bytes: int, timeout_s: float
) -> tuple[str, int]:
  if not url.lower().startswith(("http://", "https://")):
    raise FetchError(f"URL must be http or https: {url}")
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp_path: str | None = None
  hasher, nbytes = hashlib.sha256(), 0
  try:
    with _SECURE_OPENER.open(url, timeout=timeout_s) as resp:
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
            raise FetchError(
                f"Download {nbytes} > max_file_bytes ({max_file_bytes})"
            )
          hasher.update(chunk)
          tmp.write(chunk)
      cl = resp.headers.get("Content-Length")
      if (
          not getattr(resp, "chunked", False)
          and cl is not None
          and cl.strip().isdigit()
          and nbytes != int(cl)
      ):
        raise FetchError(
            f"Truncated download for {url}: got {nbytes} of {cl} bytes",
            status="infra_error",
        )
    os.replace(tmp_path, dest)
    tmp_path = None
    return hasher.hexdigest(), nbytes
  except FetchError:
    raise
  except urllib.error.HTTPError as exc:
    try:
      status = (
          "failed"
          if 300 <= exc.code < 500 and exc.code != 429
          else "infra_error"
      )
      raise FetchError(
          f"HTTP {exc.code} fetching {url}: {exc.reason}", status=status
      ) from exc
    finally:
      exc.close()
  except ValueError as exc:
    raise FetchError(f"Invalid URL or redirect fetching {url}: {exc}") from exc
  except (OSError, http.client.HTTPException) as exc:
    raise FetchError(
        f"Error fetching {url}: {exc}", status="infra_error"
    ) from exc
  finally:
    if tmp_path is not None:
      pathlib.Path(tmp_path).unlink(missing_ok=True)


def fetch_entry(
    result_store: store.ResultStore,
    entry: registry.Model | registry.Dataset,
    *,
    base_url: str = DEFAULT_BASE_URL,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> FetchEntryResult:
  kind = "model" if isinstance(entry, registry.Model) else "dataset"
  edir = entry_dir_for(result_store, kind, entry.id, entry.source.revision)
  mpath = edir / "manifest.json"
  parsed_base = urllib.parse.urlsplit(base_url)
  if (
      parsed_base.scheme.lower() not in ("http", "https")
      or not parsed_base.netloc
  ):
    raise ValueError(f"base_url must be http or https: {base_url!r}")
  parts = entry.source.repo.split("/")
  if len(parts) != 2 or not all(
      registry.is_safe_relative_path(p) for p in parts
  ):
    raise ValueError(f"Invalid repo: {entry.source.repo!r}")
  for rel in entry.source.files:
    if (
        not registry.is_safe_relative_path(rel)
        or rel.lower() == "manifest.json"
    ):
      raise ValueError(f"Unsafe path: {rel!r}")
  base = base_url.rstrip("/")
  existing = _load_manifest(mpath, kind, entry)
  owner, name = (urllib.parse.quote(s, safe="") for s in parts)
  pfx = f"{base}/datasets" if kind == "dataset" else base

  mfiles, arts, cached = [], [], existing is not None
  for rel in sorted(entry.source.files):
    dest = edir / rel
    encoded_rel = "/".join(
        urllib.parse.quote(s, safe="") for s in rel.split("/")
    )
    url = f"{pfx}/{owner}/{name}/resolve/{entry.source.revision}/{encoded_rel}"
    sha_sz: tuple[str, int] | None = None
    if existing is not None and dest.is_file():
      with dest.open("rb") as f:
        got = (hashlib.file_digest(f, "sha256").hexdigest(), f.tell())
      if got == existing[rel]:
        sha_sz = got
    if sha_sz is None:
      cached = False
      sha_sz = _download_to_file(url, dest, max_file_bytes, timeout_s)
    sha, sz = sha_sz
    mfiles.append({"path": rel, "sha256": sha, "size_bytes": sz, "url": url})
    arts.append(
        records.Artifact(
            dest.relative_to(result_store.root).as_posix(), sha, sz
        )
    )

  if not cached:
    mbytes = (
        json.dumps(
            {
                "kind": kind,
                "id": entry.id,
                "repo": entry.source.repo,
                "revision": entry.source.revision,
                "files": mfiles,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    store.atomic_write_bytes(mpath, mbytes)
  else:
    mbytes = mpath.read_bytes()
  arts.append(
      records.Artifact(
          mpath.relative_to(result_store.root).as_posix(),
          hashlib.sha256(mbytes).hexdigest(),
          len(mbytes),
      )
  )
  return FetchEntryResult(
      edir, mpath, cached, tuple(sorted(arts, key=lambda a: a.path))
  )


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
    now: Callable[[], datetime.datetime] | None = None,
) -> records.Result:
  now_fn = now or (lambda: datetime.datetime.now(datetime.timezone.utc))
  model = reg.models[model_id]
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
    arts = tuple(sorted((*mr.artifacts, *dr.artifacts), key=lambda a: a.path))
  except FetchError as exc:
    status, reason = exc.status, records.sanitize_line(
        str(exc), fallback="fetch failed"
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
    now: Callable[[], datetime.datetime] | None = None,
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
              now=now,
          ),
      )
      for mid in reg.models
  ]
  return store.run_all_with_retries(result_store, items, max_attempts)
