#!/usr/bin/env bash
# Build the fork CPU-only with RPC and run the full test suite, including the Potluck fork tests (ctest label
# "potluck"), inside the pinned build container of the linux-amd64-vulkan release build. Used by
# .github/workflows/release.yml (job "test", which every release build waits for) and for local checks.
#
#   .github/potluck/test.sh [--potluck-only] <out-dir>
#
#   --potluck-only: build only what the fork tests need and run only the label "potluck" (the check after an
#                   upstream sync); without it, the whole suite
#   out-dir: receives the ctest logs and JUnit files and test-summary.txt
#
# Environment:
#   JOBS        parallel build and test jobs (default: number of CPUs)
#   BUILD_NICE  niceness of the compiler processes (default 0)
#   POTLUCK_TEST_MODEL  optional path of a real GGUF model for the potluck cases (mounted read-only)
#   POTLUCK_CCACHE_DIR  optional ccache directory on the host, kept between runs (the GitHub workflow caches it)
#
# Exits non-zero when the build or any test fails. Needs network access: the Ubuntu archive snapshot, PyPI and
# download.pytorch.org (Python packages for the Python tests), and Hugging Face (two upstream tests download a
# model and tokenizer files).
set -euo pipefail

potluck_only=0
if [ "${1:-}" = --potluck-only ]; then
  potluck_only=1
  shift
fi
out=${1:?usage: test.sh [--potluck-only] <out-dir>}
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../.." && pwd)

# shellcheck source=toolchain.env
. "$here/toolchain.env"

mkdir -p "$out"
out=$(cd "$out" && pwd)

model_args=()
if [ -n "${POTLUCK_TEST_MODEL:-}" ]; then
  model_args=(-v "$(cd "$(dirname "$POTLUCK_TEST_MODEL")" && pwd)/$(basename "$POTLUCK_TEST_MODEL"):/models/test-model.gguf:ro"
              -e POTLUCK_TEST_MODEL=/models/test-model.gguf)
fi

ccache_args=()
if [ -n "${POTLUCK_CCACHE_DIR:-}" ]; then
  mkdir -p "$POTLUCK_CCACHE_DIR"
  ccache_args=(-v "$(cd "$POTLUCK_CCACHE_DIR" && pwd):/ccache" -e CCACHE_DIR=/ccache)
fi

docker pull --quiet "$VULKAN_IMAGE"
docker run --rm \
  --network bridge \
  --sysctl net.ipv4.ip_local_port_range="32768 50999" \
  -v "$src:/src:ro" \
  -v "$here:/recipe:ro" \
  -v "$out:/out" \
  -e JOBS="${JOBS:-$(nproc)}" \
  -e BUILD_NICE="${BUILD_NICE:-0}" \
  -e POTLUCK_ONLY="$potluck_only" \
  -e HOST_UID="$(id -u)" \
  -e HOST_GID="$(id -g)" \
  "${model_args[@]}" \
  "${ccache_args[@]}" \
  "$VULKAN_IMAGE" bash /recipe/test-in-container.sh
