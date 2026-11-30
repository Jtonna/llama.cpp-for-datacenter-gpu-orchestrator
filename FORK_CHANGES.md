# Fork changes

This repository is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), made for [Potluck](https://github.com/Jtonna/datacenter-gpu-orchestrator), which splits large models across several machines with `llama-server` and `rpc-server`. For general llama.cpp use, go upstream.

The fork changes three things and carries two upstream pull requests:

1. **Parallel upload.** The model loader loads every device's share on its own thread, so RPC workers receive their weights at the same time instead of one after another.
2. **Loader fixes.** Two data races that the parallel load introduced (a shared file position without mmap, an unlocked map lookup with mmap) are fixed.
3. **Direct file load.** An `rpc-server` started with `--model-dir` reads its share from its own copy of the model file after a file identity check, with path confinement, bounded waits, a required mode and progress lines.

4. **Carried from upstream, until merged there.** [#32532](https://github.com/ggml-org/llama.cpp/pull/32532) (`rpc : add SUPPORTS_OP command`: the host asks each worker which operations its backend supports) and [#29791](https://github.com/ggml-org/llama.cpp/pull/29791) (`vulkan: add fp8 and scaled matmul support`). Without them, models whose weights carry a quantisation scale give wrong output, or run on the host's CPU, when split across Vulkan workers.

Upstream base: [`9a278b02b83d476d7c9758c8c91e32392f896e66`](https://github.com/ggml-org/llama.cpp/commit/9a278b02b83d476d7c9758c8c91e32392f896e66) (2026-11-30). The RPC protocol version of this build is 11.0.0 (raised by #32532), so host and workers must both come from it. Build from the `potluck` branch.

What changed, why, the measurements and the technical reference: [CHANGELOG_FOR_POTLUCK.md](CHANGELOG_FOR_POTLUCK.md).
