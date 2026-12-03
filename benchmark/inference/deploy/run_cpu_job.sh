#!/usr/bin/env bash
set -euo pipefail

STORE_DIR="${STORE_DIR:-/mnt/disks/heir-ci}"
REPO_URL="${REPO_URL:-https://github.com/google/heir.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
TIMEOUT_S="${TIMEOUT_S:-600}"

if [[ -z "${WORK_DIR:-}" ]]; then
  WORK_DIR="$(mktemp -d)"
  trap 'rm -rf "$WORK_DIR"' EXIT
fi

if [[ "$REPO_URL" != https://* ]]; then
  echo "ERROR: REPO_URL must start with https:// (got: $REPO_URL)" >&2
  exit 2
fi
if [[ ! "$REPO_BRANCH" =~ ^[A-Za-z0-9._/-]+$ || "$REPO_BRANCH" == -* || "$REPO_BRANCH" == *..* ]]; then
  echo "ERROR: Invalid REPO_BRANCH: $REPO_BRANCH" >&2
  exit 2
fi
if [[ ! "$TIMEOUT_S" =~ ^[0-9]+$ ]]; then
  echo "ERROR: TIMEOUT_S must be a non-negative integer (got: $TIMEOUT_S)" >&2
  exit 2
fi

[[ -d "$STORE_DIR" ]] || {
  echo "ERROR: STORE_DIR ($STORE_DIR) does not exist. In Cloud Batch, verify that the GCS bucket volume is mounted at $STORE_DIR; locally, create the directory or set STORE_DIR." >&2
  exit 2
}
mkdir -p "$WORK_DIR/bin" "$STORE_DIR/bazel-cache"
export PATH="$WORK_DIR/bin:$PATH"

apt-get update -qq && \
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl python3-venv

BAZELISK_VERSION="v1.25.0"
BAZELISK_SHA256="fd8fdff418a1758887520fa42da7e6ae39aefc788cf5e7f7bb8db6934d279fc4"
if ! command -v bazel >/dev/null 2>&1; then
  curl -fsSL \
    "https://github.com/bazelbuild/bazelisk/releases/download/${BAZELISK_VERSION}/bazelisk-linux-amd64" \
    -o "$WORK_DIR/bin/bazel"
  printf '%s  %s\n' "$BAZELISK_SHA256" "$WORK_DIR/bin/bazel" | sha256sum -c -
  chmod +x "$WORK_DIR/bin/bazel"
fi

REPO_DIR="$WORK_DIR/heir"
if [[ -d "$REPO_DIR/.git" ]]; then
  git -C "$REPO_DIR" fetch --depth=1 -- origin "$REPO_BRANCH"
  git -C "$REPO_DIR" checkout -f -B "$REPO_BRANCH" FETCH_HEAD
else
  git clone --depth=1 --branch "$REPO_BRANCH" -- "$REPO_URL" "$REPO_DIR"
fi

cd "$REPO_DIR"
FULL_COMMIT="$(git rev-parse HEAD)"
SHORT_COMMIT="$(git rev-parse --short=12 HEAD)"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_${SHORT_COMMIT}"
TOOLS_DIR="$STORE_DIR/runs/$RUN_ID/bin"
mkdir -p "$TOOLS_DIR"
printf '%s\n' "$FULL_COMMIT" > "$STORE_DIR/runs/$RUN_ID/commit.txt"
bazel build -c opt --disk_cache="$STORE_DIR/bazel-cache" //tools:heir-opt
cp -f bazel-bin/tools/heir-opt "$TOOLS_DIR/heir-opt"

VENV_DIR="$WORK_DIR/venv"
[[ -x "$VENV_DIR/bin/python3" ]] || python3 -m venv "$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
pip install --quiet --upgrade pip
pip install --quiet --pre torchvision \
  --index-url https://download.pytorch.org/whl/nightly/cpu
pip install --quiet -r benchmark/inference/requirements.txt
pip install --quiet --pre --no-index --no-deps torch-mlir \
  -f https://github.com/llvm/torch-mlir-release/releases/expanded_assets/dev-wheels

python3 -m benchmark.inference.cli \
  --phase=all --store="$STORE_DIR" --run-id="$RUN_ID" \
  --tools-dir="$TOOLS_DIR" --timeout-s="$TIMEOUT_S"
