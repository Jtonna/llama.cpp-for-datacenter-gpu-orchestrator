# Fork changes

This repository is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), made for [Potluck](https://github.com/Jtonna/mixed-hardware-ai-datacenter), which splits large models across several machines with `llama-server` and `rpc-server`. For general llama.cpp use, go upstream.

The fork changes these things:

1. **Parallel upload.** The model loader loads every device's share on its own thread, so RPC workers receive their weights at the same time instead of one after another.
2. **Loader fixes.** Two data races that the parallel load introduced (a shared file position without mmap, an unlocked map lookup with mmap) are fixed.
3. **Direct file load.** An `rpc-server` started with `--model-dir` reads its share from its own copy of the model file after a file identity check, with path confinement, bounded waits, a required mode and progress lines.
4. **Sparse attention for q8_0 caches on Vulkan from 2x the budget** (changelog change 8, `potluck-llama-v0.4.1`). `GGML_VK_FA_SPARSE_MIN_RATIO_Q8` sets the ratio.
5. **Qwen4: one tensor per device hop** (change 9, `potluck-llama-v0.4.1`). The hyper-connection norm runs on its layer's device.
6. **One batched `SUPPORTS_OP` request per new graph** (change 10, `potluck-llama-v0.4.1`), not one per node.
7. **Graph inputs sent to RPC workers as deltas** (change 11, `potluck-llama-v0.4.2`). Command 26 `SET_TENSOR_DELTA`, HELLO bit `1 << 4`; `GGML_RPC_NO_DELTA`, `GGML_RPC_DELTA_MIN_SIZE`, `GGML_RPC_DELTA_MAX_BYTES`.
8. **`llama-fit-params --fit-print json`** (change 12, `potluck-llama-v0.4.3`), with the host's lazily read tensors counted apart.
9. **Five more fused Vulkan ops for Qwen4 decode** (change 13, `potluck-llama-v0.4.3`): mat-vec + scale + silu, split swiglu in the second gate/up mat-vec, the shared expert's gate and add, the expert weighted sum, rms_norm + scale. `GGML_VK_DISABLE_FUSION_MAT_VEC_POST`, `_MAT_VEC_GLU`, `_MAT_VEC_GATE_ADD`, `_MOE_SUM`, `_RMS_NORM_SCALE` turn each off; `GGML_VK_PERF_LOGGER_SEQ` prints a graph dispatch by dispatch.

Regression tests for these changes live in `tests/potluck/` (ctest label `potluck`), with compile-time checks of the RPC wire layout in `ggml/src/ggml-rpc/ggml-rpc.cpp`; the workflow `potluck tests` runs them on every push to `potluck` and `sync/**`.

Until 2026-12-09 the fork also carried two upstream pull requests, [#32532](https://github.com/ggml-org/llama.cpp/pull/32532) (`rpc : add SUPPORTS_OP command`) and [#29791](https://github.com/ggml-org/llama.cpp/pull/29791) (`vulkan: add fp8 and scaled matmul support`). Both are merged upstream now, and the fork uses upstream's versions.

Upstream base: [`f7c9e791ea1695e3c3ae5912e387d707d37284d3`](https://github.com/ggml-org/llama.cpp/commit/f7c9e791ea1695e3c3ae5912e387d707d37284d3) (2026-12-09), merged in. The RPC protocol version is 11.0.0, upstream's own; Potluck still runs host and workers from the same build. Build from the `potluck` branch.

What changed, why, the measurements and the technical reference: [CHANGELOG_FOR_POTLUCK.md](CHANGELOG_FOR_POTLUCK.md).
