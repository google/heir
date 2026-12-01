#!/usr/bin/env bash
set -euo pipefail

STORE_DIR="${STORE_DIR:-/mnt/disks/heir-ci}"
REPO_URL="${REPO_URL:-https://github.com/google/heir.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
TIMEOUT_S="${TIMEOUT_S:-600}"
WORK_DIR="${WORK_DIR:-/var/tmp/heir-ci-work}"

[[ -d "$STORE_DIR" ]] || { echo "STORE_DIR missing: $STORE_DIR" >&2; exit 2; }
mkdir -p "$WORK_DIR/bin" "$STORE_DIR/bazel-cache"
export PATH="$WORK_DIR/bin:$PATH"

DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl python3-venv

if ! command -v bazel >/dev/null 2>&1; then
  case "$(uname -m)" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    *) echo "Unsupported arch: $(uname -m)" >&2; exit 1 ;;
  esac
  curl -fsSL \
    "https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-${arch}" \
    -o "$WORK_DIR/bin/bazel"
  chmod +x "$WORK_DIR/bin/bazel"
fi

REPO_DIR="$WORK_DIR/heir"
if [[ -d "$REPO_DIR/.git" ]]; then
  git -C "$REPO_DIR" fetch --depth=1 origin "$REPO_BRANCH"
  git -C "$REPO_DIR" checkout -f -B "$REPO_BRANCH" FETCH_HEAD
else
  git clone --depth=1 --branch "$REPO_BRANCH" "$REPO_URL" "$REPO_DIR"
fi

cd "$REPO_DIR"
COMMIT="$(git rev-parse HEAD)"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_${COMMIT}"
TOOLS_DIR="$STORE_DIR/runs/$RUN_ID/bin"
mkdir -p "$TOOLS_DIR"
bazel build -c opt --disk_cache="$STORE_DIR/bazel-cache" //tools:heir-opt
cp -f bazel-bin/tools/heir-opt "$TOOLS_DIR/heir-opt"

VENV_DIR="$WORK_DIR/venv"
[[ -x "$VENV_DIR/bin/python3" ]] || python3 -m venv "$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
pip install --quiet --upgrade pip
pip install --quiet --pre torch-mlir torchvision \
  --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  -f https://github.com/llvm/torch-mlir-release/releases/expanded_assets/dev-wheels
pip install --quiet -r benchmark/inference/requirements.txt

python3 -m benchmark.inference.cli \
  --phase=all --store="$STORE_DIR" --run-id="$RUN_ID" \
  --tools-dir="$TOOLS_DIR" --timeout-s="$TIMEOUT_S"
