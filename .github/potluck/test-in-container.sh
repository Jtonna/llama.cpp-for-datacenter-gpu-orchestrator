#!/usr/bin/env bash
# Runs inside the pinned linux-amd64-vulkan build image (see test.sh). Installs the pinned compiler toolchain
# and Python from the same Ubuntu archive snapshot as the release build, the Python packages of the Python
# tests, builds CPU-only with RPC and tests, then runs the test suite: every test except the potluck label in
# parallel, then the potluck label (its cases take turns, see tests/potluck/CMakeLists.txt).
set -uo pipefail

# shellcheck source=toolchain.env
. /recipe/toolchain.env

summary=/out/test-summary.txt
: >"$summary"
note() { echo "$*" | tee -a "$summary"; }
finish() {
  [ -n "${CCACHE_DIR:-}" ] && command -v ccache >/dev/null && ccache -s | tee /out/ccache-stats.txt | head -5
  chown -R "$HOST_UID:$HOST_GID" /out ${CCACHE_DIR:+"$CCACHE_DIR"}
  exit "$1"
}
t0=$(date +%s)

export DEBIAN_FRONTEND=noninteractive
# Packages of the release build without the Vulkan SDK, plus Python, from the release build's archive snapshot.
# The snapshot service has answered 503 for hours at a time. --error-on=any makes a failed index fetch an error
# (plain apt-get update only warns). After the retries, unless POTLUCK_TEST_STRICT_SNAPSHOT=1, the test falls back
# to the live archive, the same versions if it still has them, and says so in the summary: a test run checks the
# code, while release builds (build-in-container.sh) stay on the snapshot only.
toolchain=$(echo "$VULKAN_PACKAGES" | tr ' ' '\n' | grep -E '^(git|cmake|ninja-build|g\+\+)=' | tr '\n' ' ')
# ccache only when a cache directory is mounted; the build finds it by itself (GGML_CCACHE)
extra_pkgs=""
[ -n "${CCACHE_DIR:-}" ] && extra_pkgs="ccache"
apt-get update -qq --error-on=any && apt-get install -y -qq --no-install-recommends ca-certificates >/dev/null || finish 1
source_note="snapshot $VULKAN_APT_SNAPSHOT"
ok=0
for i in 1 2 3; do
  # a slow snapshot can hold one update for many minutes
  if timeout 90 apt-get update -qq --error-on=any --snapshot "$VULKAN_APT_SNAPSHOT"; then ok=1; break; fi
  echo "snapshot index not available (attempt $i), retrying in $((i * 15)) s" >&2
  sleep $((i * 15))
done
# shellcheck disable=SC2086
if [ "$ok" = 1 ] && ! timeout 300 apt-get install -y -qq --no-install-recommends --snapshot "$VULKAN_APT_SNAPSHOT" \
    $toolchain python3 python3-venv $extra_pkgs >/dev/null; then
  echo "install from the snapshot failed or took more than 5 min" >&2
  ok=0
fi
if [ "$ok" = 1 ]; then
  :
elif [ "${POTLUCK_TEST_STRICT_SNAPSHOT:-0}" = 1 ]; then
  note "FAILED: Ubuntu snapshot $VULKAN_APT_SNAPSHOT not reachable"
  finish 1
else
  apt-get update -qq --error-on=any || finish 1
  if apt-get install -y -qq --no-install-recommends $toolchain python3 python3-venv $extra_pkgs >/dev/null; then
    source_note="LIVE ARCHIVE (snapshot unreachable), pinned versions"
  else
    apt-get install -y -qq --no-install-recommends git cmake ninja-build g++ python3 python3-venv $extra_pkgs >/dev/null \
      || { note "FAILED: apt install from the live archive"; finish 1; }
    source_note="LIVE ARCHIVE (snapshot unreachable), versions NOT pinned"
  fi
fi
note "toolchain ($source_note): gcc $(gcc -dumpfullversion), cmake $(cmake --version | head -1 | awk '{print $3}'), $(python3 --version)"

python3 -m venv /venv
if [ "${POTLUCK_ONLY:-0}" = 1 ]; then
  # the fork tests need only gguf-py and its dependencies
  /venv/bin/pip install --quiet --disable-pip-version-check \
    'numpy~=2.2.6; python_version < "3.14"' 'numpy~=2.5.4; python_version >= "3.14"' tqdm pyyaml requests \
    >/out/pip.log 2>&1 || { note "FAILED: pip install (see pip.log)"; finish 1; }
else
# torch from the CPU-only index, as requirements-convert_hf_to_gguf.txt says; jinja2 for test-jinja-py
/venv/bin/pip install --quiet --disable-pip-version-check \
  -r /src/requirements/requirements-convert_hf_to_gguf.txt jinja2==3.1.6 >/out/pip.log 2>&1 \
  || { note "FAILED: pip install (see pip.log)"; finish 1; }
fi
export PATH=/venv/bin:$PATH
note "python packages: $(/venv/bin/pip freeze | grep -iE '^(numpy|torch|transformers|jinja2)=' | tr '\n' ' ')"
t_setup=$(date +%s)

git config --global --add safe.directory /src
cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_RPC=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF \
  >/out/build.log 2>&1 || { note "FAILED: cmake configure (see build.log)"; finish 1; }
targets=()
[ "${POTLUCK_ONLY:-0}" = 1 ] && targets=(--target llama-server ggml-rpc-server potluck-seek-stall llama-fit-params test-llama-archs test-spec-rs-window test-user-tensor-data)
nice -n "$BUILD_NICE" cmake --build /build -j "$JOBS" "${targets[@]}" >>/out/build.log 2>&1 \
  || { tail -50 /out/build.log; note "FAILED: build (see build.log)"; finish 1; }
t_build=$(date +%s)

cd /build || finish 1
if [ "${POTLUCK_ONLY:-0}" = 1 ]; then
  ctest -L potluck --output-on-failure --output-junit /out/ctest-potluck.xml >/out/ctest-potluck.log 2>&1
  rc_potluck=$?
  note "potluck label: $(grep -E 'tests passed, [0-9]+ tests? failed out of' /out/ctest-potluck.log | tail -1) (rc $rc_potluck)"
  grep -E '^\s+[0-9]+ - ' /out/ctest-potluck.log | sed 's/^/failed: /' | tee -a "$summary"
  note "minutes: setup $(( (t_setup - t0) / 60 )), build $(( (t_build - t_setup) / 60 )), potluck tests $(( ($(date +%s) - t_build) / 60 ))"
  [ "$rc_potluck" = 0 ] || finish 1
  finish 0
fi
ctest -LE potluck -j "$JOBS" --output-on-failure --timeout 900 --output-junit /out/ctest-main.xml >/out/ctest-main.log 2>&1
rc_main=$?
t_main=$(date +%s)
ctest -L potluck --output-on-failure --output-junit /out/ctest-potluck.xml >/out/ctest-potluck.log 2>&1
rc_potluck=$?
t_potluck=$(date +%s)

count() { grep -E 'tests passed, [0-9]+ tests? failed out of' "$1" | tail -1; }
note "suite without the potluck label: $(count /out/ctest-main.log) (rc $rc_main)"
note "potluck label:                   $(count /out/ctest-potluck.log) (rc $rc_potluck)"
grep -E '^\s+[0-9]+ - ' /out/ctest-main.log /out/ctest-potluck.log | sed 's/^/failed: /' | tee -a "$summary"
note "minutes: setup $(( (t_setup - t0) / 60 )), build $(( (t_build - t_setup) / 60 )), tests $(( (t_main - t_build) / 60 )), potluck tests $(( (t_potluck - t_main) / 60 )), total $(( (t_potluck - t0) / 60 ))"
tail -30 /out/ctest-potluck.log

if [ "$rc_main" != 0 ] || [ "$rc_potluck" != 0 ]; then
  finish 1
fi
finish 0
