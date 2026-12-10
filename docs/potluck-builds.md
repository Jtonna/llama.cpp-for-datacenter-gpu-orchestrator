# Potluck llama builds

This fork publishes its own builds of `llama-server` and `rpc-server` for
[Potluck](https://github.com/Jtonna/datacenter-gpu-orchestrator), the scheduler
that runs models across a pool of machines. A release is made by
`.github/workflows/release.yml` when a tag `potluck-llama-v*` is pushed. Nothing
is built or published by hand.

## What a release contains

| Asset | What it is |
|---|---|
| `potluck-llama-<tag>-linux-amd64-vulkan.tar.gz` | Machines with an AMD (or other Vulkan) GPU |
| `potluck-llama-<tag>-linux-amd64-cuda.tar.gz` | Machines with an Nvidia GPU |
| `potluck-llama-manifest.json` | What was built, from what, with what, and the checksum and size of every file |
| `SHA256SUMS` | sha256 of every other asset, in `sha256sum` format |

Each archive unpacks to:

```
LICENSE-llama.cpp
<platform>/
  llama-server
  rpc-server
  SHA256SUMS        sha256sum output for the two programs
```

The platform folder has the layout Potluck serves from its programs folder
(`programs/<release>/<platform>/`), so it can be copied there unchanged.

### The programs

- `llama-server` is the host program, `rpc-server` the worker program. Both come
  from the tagged commit and print it: `llama-server --version` answers
  `version: 1.0.0-dev (build <commit count>, commit <short commit>)`.
- Each is a single file: llama and ggml are linked statically
  (`BUILD_SHARED_LIBS=OFF`), the binaries are not stripped, and no shared
  library is shipped beside them. They use what the machine provides:
  - `linux-amd64-vulkan`: the C and C++ runtime, `libgomp.so.1` (GNU OpenMP)
    and `libvulkan.so.1` (the Vulkan loader, with a driver such as Mesa RADV).
    Built on Ubuntu 26.04, so they need glibc 2.43 or newer.
  - `linux-amd64-cuda`: the C and C++ runtime, `libgomp.so.1`, the Nvidia
    driver (`libcuda.so.1`) and the CUDA 13 runtime libraries `libcudart.so.13`,
    `libcublas.so.13`, `libcublasLt.so.13` and `libnccl.so.2`, as provided by
    the image `nvidia/cuda:13.3.1-runtime-ubuntu24.04` or a CUDA 13.3 toolkit
    install. Built on Ubuntu 24.04, so they need glibc 2.38 or newer. GPU code
    is compiled for compute capabilities 7.5, 8.6, 8.9 and 12.0 (RTX 20, RTX 30,
    RTX 40 and RTX 50 series; 7.5 from `potluck-llama-v0.3.3`).
- The manifest lists each platform's exact needs (`needs.glibc_min`,
  `needs.libraries`).

### The manifest

`potluck-llama-manifest.json`, schema `potluck-llama-release/1`:

| Field | Meaning |
|---|---|
| `tag` | The release tag |
| `llama_build` | Full fork commit the programs were built from. This is the value of `builds.llama` in a Potluck `release.json` |
| `build_number` | Commit count, as printed by `--version` |
| `rpc_protocol` | The ggml RPC protocol version (`RPC_PROTO_*` in `ggml/include/ggml-rpc.h`); host and workers of one load must agree |
| `fork.repository`, `fork.commit` | Where the source is |
| `recipe_commit` | The commit whose build recipe (`.github/potluck/`) made the programs: the tagged commit. It equals `fork.commit` unless the release rebuilt an earlier source (below) |
| `upstream.repository`, `upstream.base_commit` | The upstream llama.cpp commit the fork's own commits sit on |
| `source_date_epoch` | Commit time, used as the timestamp of every archive entry |
| `workflow_run` | The run that built the release |
| `platforms.<name>` | `os`, `arch`, `backend` (the name is `<os>-<arch>-<backend>`), `archive` (name, sha256, bytes), `files` (sha256 and bytes of `llama-server` and `rpc-server`), `needs`, `cmake_flags`, `toolchain` (image digest, apt snapshot, compiler and SDK versions), `version_output` |

## How Potluck consumes a release

Potluck serves one program folder per Potluck release, described by its own
`release.json`. To use a llama release there:

1. download the release assets and verify them (below);
2. unpack each platform archive into `programs/<potluck release>/`;
3. set `builds.llama` in that `release.json` to the manifest's `llama_build`;
4. install the release's `llama-server` as Potluck's own host program, so the
   host and the workers run the same build.

Potluck itself re-checks every file against the folder's `SHA256SUMS` when it
starts.

## How to cut a release

Releases are cut from the `potluck` branch, which carries the fork's patches.
Tag the commit to release and push the tag:

```sh
git tag -a potluck-llama-v0.1.0 -m "Potluck llama v0.1.0" <commit>
git push origin potluck-llama-v0.1.0
```

The workflow first runs the workflow `potluck tests` (both jobs, see Tests
below) and stops when a test fails; then it builds both platforms in parallel
(expect about an hour, most of it the CUDA build), assembles the assets, creates the release as a draft, downloads
the uploaded assets again and verifies them, and only then publishes it. A tag
is released once; to rebuild, cut a new tag.

### Tests

The workflow `potluck tests` (`.github/workflows/potluck-tests.yml`) runs on
every push to `potluck` and `sync/**`, on pull requests into `potluck`, and by
hand (`gh workflow run potluck-tests.yml --ref <branch>`). Both of its jobs run
`.github/potluck/test.sh` on GitHub-hosted runners, the same script as a local
run: in the pinned build image of `linux-amd64-vulkan` it installs the same
compiler toolchain from the same Ubuntu archive snapshot (no Vulkan SDK) and
builds CPU-only with RPC. A compiler cache (ccache) is kept between runs.

- `fork additions`: `test.sh --potluck-only`, only the regression tests for
  the fork's own changes (ctest label `potluck`, `tests/potluck/`, described in
  CHANGELOG_FOR_POTLUCK.md, Part 2, "Tests"). The quick check after an upstream
  sync.
- `full suite`: `test.sh`, the whole ctest suite with the Python packages the
  Python tests need (`requirements/requirements-convert_hf_to_gguf.txt`,
  CPU-only `torch`, `jinja2`): every test without the `potluck` label in
  parallel, then the `potluck` label.

The logs, JUnit files and `test-summary.txt` are kept as run artifacts. The
same runs locally (Docker, no GPU):

```sh
.github/potluck/test.sh --potluck-only test-out   # the fork's tests only
JOBS=8 .github/potluck/test.sh test-out           # the whole suite
```

Besides the snapshot, the full suite needs PyPI, download.pytorch.org and
Hugging Face (two upstream tests download a small model and tokenizer files).
When the snapshot service does not answer (it has returned 503 and 404 for
hours at a time), the tests try the index four times (at most 3 minutes each,
with pauses of 30 to 120 s) and the install once (at most 15 minutes), then
install the toolchain from the live Ubuntu archive, the pinned versions where
the archive still has them, and say so in `test-summary.txt`;
`POTLUCK_TEST_STRICT_SNAPSHOT=1` turns this off. Release builds never fall
back: `build-in-container.sh` installs from the snapshot only, so while it is
down a release cannot be built.

### Rebuild an earlier source with a changed recipe

A change to the build recipe alone (a toolchain pin, one more CUDA
architecture) does not change the llama code, but a commit that carries it
would print a new commit in `--version`, and Potluck keys stored measurements
and the same-build check on that commit. To keep the llama build, set
`SOURCE_COMMIT` in `.github/potluck/source.env` to the full sha of the source
commit, commit that together with the recipe change, and tag that commit. The
release then builds the source commit's tree with the tagged commit's recipe:
`llama_build`, `fork.commit` and `--version` name the source commit,
`recipe_commit` the tagged one. `source-commit.sh` refuses the build when the
source commit is not an ancestor of the tag, or when anything outside
`.github/`, `docs/` and `*.md` changed in between. Empty `SOURCE_COMMIT`
again in the first commit that changes the source.

`potluck-llama-v0.3.3` is such a release: the source of `potluck-llama-v0.3.0`
(`81fc5e87f`), with CUDA programs also built for compute capability 7.5.

The same setting also builds a source brought in by a merge: the Qwen4 change
(`de949da2f`, two upstream commits on `81fc5e87f`) was merged into `potluck`,
and `SOURCE_COMMIT` names `de949da2f`, so the programs report the tested commit
as their llama build. Change 7 does the same with the merge of upstream
`5e01c729d`: `SOURCE_COMMIT` names that merge commit (`1493b6c36`), whose
tree is the llama code of the documentation commit after it. The regression
tests added after change 7 change the source (`tests/` and compile-time checks
in `ggml/src/ggml-rpc/ggml-rpc.cpp`), so `SOURCE_COMMIT` is empty again and the
next release builds its tagged commit.

A dry run builds and assembles without publishing: start the workflow by hand
(Actions, "Potluck llama release", "Run workflow") on any branch. The assets
are kept as the run's `release` artifact for seven days.

The same builds run locally with Docker (no GPU needed):

```sh
JOBS=8 .github/potluck/build.sh linux-amd64-vulkan dist
JOBS=8 .github/potluck/build.sh linux-amd64-cuda dist
```

Toolchain versions are pinned in `.github/potluck/toolchain.env`: build images
by digest, Ubuntu packages by exact version from a fixed Ubuntu archive
snapshot. Rebuilding the same commit gives the same programs in behaviour, but
not byte for byte: the compilers embed build paths and temporary file names.

## How to verify a download

```sh
gh release download potluck-llama-v0.1.0 -R Jtonna/llama.cpp-for-datacenter-gpu-orchestrator -D rel
cd rel && sha256sum -c SHA256SUMS
```

then, for a full check of the archives and the programs inside them against the
manifest, from a checkout of this repository:

```sh
.github/potluck/verify.sh rel
```

## Licences

llama.cpp is MIT licensed; its licence is in every archive. The CUDA programs
link dynamically against Nvidia's CUDA runtime, cuBLAS and NCCL, which are not
part of the release: the machine or its container image provides them.
