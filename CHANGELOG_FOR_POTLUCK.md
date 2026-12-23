# Changelog for Potluck

This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), made for one user: Potluck. For general llama.cpp use, issues and pull requests, go upstream.

This file lists only the changes the fork keeps on `potluck`. Its job: after upstream master is merged into the fork, check that every change below is still in the code and still works. A change that is reverted, dropped, or taken over by upstream leaves this file. Numbers are kept from earlier versions so that other notes still point at the right change; the gaps (5, 6, 7, 23) are changes that are now upstream's own code or were never merged.

## Potluck and this build

[Potluck](https://github.com/Jtonna/mixed-hardware-ai-datacenter) pools mixed Linux machines (game consoles, laptops, desktops) into one cluster that runs large language models behind an OpenAI-compatible API. A model too large for one machine is split across several: one host `llama-server` and one `rpc-server` worker on each other machine. What Potluck relies on (its [agent contract](https://github.com/Jtonna/mixed-hardware-ai-datacenter/blob/main/docs/agent-contract.md)):

- **Same build everywhere.** Host and workers come from the same fork commit; Potluck checks `llama-server --version` and the release's `SHA256SUMS` before it serves a release (sections 5.1, 5.2).
- **Workers.** With the pool setting `worker_model_dir` on, `rpc-server` gets `--model-dir` on the read-only model share (sections 6.2, 8).
- **Host.** `LLAMA_RPC_FILE_LOAD=required` when `worker_model_dir` is on, `LLAMA_RPC_FILE_LOAD=0` when it is off (section 11.1).
- **Logs.** Load progress from the host's `load_progress: fraction=` line and the workers' `[file_load]` lines with `bytes=` and `total=`; a failed load from the `rpc_file_load_required:` and `rpc_file_load_timeout:` tokens (section 6.3).
- **Flags.** `--checkpoint-near-min-step 2048 --ctx-checkpoints-device 2` on every profile (changes 16, 17); `llama-fit-params --fit off --fit-print json` for memory projections (changes 12, 14).

## After an upstream sync

1. Merge upstream into a `sync/**` branch (a merge commit, never a rebase or force-push).
2. Run the fork tests: `.github/potluck/test.sh --potluck-only <out-dir>` (Docker, CPU only), or in a build with `-DGGML_RPC=ON` and tests on: `ctest -L potluck`. The workflow `potluck tests` runs them on every push to `potluck` and `sync/**`. The whole suite: `.github/potluck/test.sh <out-dir>`.
3. The RPC wire layout is checked at compile time in `ggml/src/ggml-rpc/ggml-rpc.cpp` (see change 3). A build failure there means upstream moved a command number, a struct size or a HELLO flag: compare with this file, then update the numbers.
4. Vulkan changes (8, 13, 15, 18, 21, 22) are not run by the CPU tests. Run the `test-backend-ops` commands of each entry on lavapipe and on a PS5 (RADV); the AMD-only paths (18, 21) only run on a PS5.
5. For each entry, check that the named functions still exist and still hold the change; `git log -S'<identifier>' potluck` finds where an identifier came or went.

Upstream base: [`f7c9e791e`](https://github.com/ggml-org/llama.cpp/commit/f7c9e791ea1695e3c3ae5912e387d707d37284d3) (2026-12-09), merged in by `1493b6c36` (upstream `5e01c729d`) and `3e914fdc2`. RPC protocol 11.0.0, upstream's own. Everything the fork adds: `git diff f7c9e791ea16..potluck --stat`.

# Kept changes

## 1. Parallel upload to workers

- **What and why:** the loader loads each model context (one per buffer type, so one per RPC worker) on its own thread, so all workers receive their weights at the same time instead of one after another. On the mmap path each tensor for a device with async sets and events, in that device's own buffer type, goes with `ggml_backend_tensor_set_async` on a backend owned by that load call; each call drains its own backends before it returns. The final cleanup (unmapping unused ranges, the final progress callback) runs only in the last load call to finish (`n_load_active`), so `load_progress: fraction=1.00` means every worker has its data. The user `set_tensor_data` callback of `llama_model_init_from_user` runs under `load_mutex`, one tensor at a time. A cancel (progress callback) or a required-mode refusal sets `load_cancelled` and the other threads stop at their next tensor; so does an exception in a thread, which is rethrown after all have joined. Measured: a 24B model on three workers 129.7 s to 57.2 s (2.27x); output byte-identical to stock on 16 profiles.
- **Files and functions:** `src/llama-model-loader.cpp` `llama_model_loader::load_all_data`; `src/llama-model-loader.h` `load_mutex`, `load_cancelled`, `n_load_active`; `src/llama-model.cpp` `llama_model_base::load_tensors` (the thread per context); `tests/potluck/test-user-tensor-data.cpp`.
- **Limits:** async sets only on the mmap path and not with `--check-tensors`. Without mmap the threads still run in parallel, with blocking sets. A split buffer type (CUDA `-sm row`, SYCL) takes blocking sets.
- **Verify:** `ctest -L potluck -R 'parallel-upload'` (cases `parallel-upload-output`, `parallel-upload-concurrent-mmap`, `parallel-upload-concurrent-no-mmap`, `parallel-upload-final-progress`, `parallel-upload-check-tensors`, `parallel-upload-user-data`).
- **Commits:** `a890dd6e8` on the current base (originally `6cff7a968`); follow-ups in 1a.

### 1a. Parallel load follow-ups (2026-12-23)

- **What and why:** three review findings on change 1, fixed:
  - The final cleanup ran as soon as `size_done` reached `size_data`. A sibling call could still be validating tensors (`--check-tensors` futures that read the mapping) or have uploads in flight. It now runs only in the last active call (`n_load_active`, under `load_mutex`), after that call drained its uploads.
  - The async mmap upload now requires `buft == ggml_backend_dev_buffer_type(dev)`, as upstream's `upload_backend` does. Before, a split buffer type got `set_tensor_async` on the wrong backend, and CUDA asserted. Potluck uses layer split, so it never hit this.
  - The user `set_tensor_data` callback runs under `load_mutex`. mtmd's callback seeks and reads one shared ifstream, so it was unsafe with 2 or more contexts.
  - Also: the async upload backends are local to each `load_all_data` call. The shared `mmap_async_by_buf` map and change 2's lock around its lookup are gone. A worker exception sets `load_cancelled`.
- **Files and functions:**
  - `src/llama-model-loader.cpp`: `load_all_data` (the `n_load_active` guard, the local `mmap_async_backends`, the buft check, the user-callback lock) and `finalize_async_uploads` (now only logs the direct-load summary).
  - `src/llama-model-loader.h`: `n_load_active`.
  - `src/llama-model.cpp`: `load_tensors`.
  - `tests/potluck/` (`test-user-tensor-data.cpp`, three cases).
- **Verify:** `ctest -L potluck -R parallel-upload`.
  - `parallel-upload-final-progress`: one worker is held after 1 MiB. While it is held there is no `fraction=1.00` line, and all three RPC buffers log `async RPC upload enabled`. After the release there is exactly one `fraction=1.00`, after the last `context load completed`.
  - `parallel-upload-check-tensors`: three `--check-tensors` mmap loads, output identical. It does not tell the old and new loaders apart.
  - `parallel-upload-user-data`: `llama_model_init_from_user` on two RPC workers with an mtmd-style shared-stream callback. The callback never runs concurrently, and the logits match a load from the file.
  - With the old loader, `final-progress` and `user-data` fail.
  - Not covered: the split buffer type (needs two GPUs with `-sm row`) and the exception path.
- **Commits:** `bfb4ed5ea` (fix); tests `595b45e38`, `a1d9c877a`, `14697344d`, `9a98d21ab`.

## 2. Two loader thread-safety fixes

- **What and why:** change 1 made two data races that upstream does not have. Without mmap, all threads shared one file position: every read now seeks to its own offset and reads under `file_mutex` (else a thread could read another tensor's bytes: wrong weights, no error). (With mmap, the lookup in the shared async-backend map also took `load_mutex`; since 1a that map is per call and needs no lock.)
- **Files and functions:** `src/llama-model-loader.cpp` `load_all_data`, `load_data_range`; `src/llama-model-loader.h` `file_mutex`.
- **Verify:** `ctest -L potluck -R loader-race` (`loader-race-no-mmap` preloads `libpotluck-seek-stall.so` to stall every seek; `loader-race-mmap` does five mmap loads).
- **Commits:** `0dbe1ac06`, `9ff6d8b9c` (originally `74ab8e0d0`, `a01665d30`).

## 3 and 4. Workers read their share from the model file (direct file load)

- **What and why:** a worker started with `--model-dir DIR` opens the model file inside DIR and reads its share itself; the host sends a file reference (path, offset, size) per tensor instead of the bytes. Potluck keeps each model once on a read-only NFS share, so nothing is written to the consoles and the host sends none of the workers' weights. Measured: 26.5 GB on six workers, 62.5 s cold, 5.0 s reload. Safety: a file identity check before any tensor data (FNV-1a over size, header, 64 sampled 64 KiB blocks), path confinement, bounded waits, a required mode, progress lines, an optional load digest.
- **Files and functions:** `ggml/include/ggml-rpc.h`; `ggml/src/ggml-rpc/ggml-rpc.cpp` (`RPC_CMD_SET_TENSOR_FILE`, `RPC_CMD_FILE_IDENTITY`, HELLO bits, the timeout, the compile-time layout checks); `tools/rpc/rpc-server.cpp` (`--model-dir`); `src/llama-model-loader.cpp` (`LLAMA_RPC_FILE_LOAD`, identity check, announced totals, required-mode failure); `src/llama-model.cpp`; `tools/server/server-context.cpp` (the `load_progress` line).
- **Verify:** `ctest -L potluck -R 'rpc-hello-flags|rpc-path-confinement|file-load|known-gap'`. The build itself checks the wire layout.
- **Commits:** `ee54d8c49` on the current base (originally `4b46c3c8c`, `cb26f3b4d`, `4c2f23594`, `fb295a157`, `03c9c2820`).
- Details: Reference, "Direct file load".

## 8. Sparse attention for q8_0 caches from 2x the budget on Vulkan (`potluck-llama-v0.4.1`)

- **What and why:** upstream turns on Vulkan's sparse flash-attention gather at KV >= 2x the top-k budget for f16 caches but 16x for quantized ones. A q8_0 cache (K and V both q8_0) now uses 2x, as CUDA does. Qwen4 decode on three PS5s at 29.6k: -2.4 ms per token. Exact: the gather skips only `-inf` cells. `GGML_VK_FA_SPARSE_MIN_RATIO_Q8=<n>` sets the ratio; `16` gives back upstream's gate.
- **Files and functions:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_flash_attn`; one case in `tests/test-backend-ops.cpp` (q8_0, 29696 cells, budget 2048).
- **Verify:** `test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT` (lavapipe or a PS5).
- **Commits:** `c013179bd`.

## 9. Qwen4: one tensor per device hop instead of two (`potluck-llama-v0.4.1`)

- **What and why:** the Qwen4 hyper-connection mixer and PLE start with a plain `rms_norm` that has no weight, so the scheduler placed it on the previous layer's device and two f32 tensors crossed every device boundary. Naming it `norm` with its layer (as `build_norm` does) pins it to the layer's device; only the residual crosses. Prefill +32 %, decode -2.5 to -4 ms per token on three PS5s.
- **Files and functions:** `src/models/qwen4exp.cpp` `build_hc_mix`, `build_ple` (`cb(..., "norm", il)`).
- **Verify:** no automated test. With a Qwen4 model split over two devices, `GGML_SCHED_DEBUG=2` shows one input per split boundary, not two.
- **Commits:** `c96a1e243`.

## 10. One SUPPORTS_OP request per new graph, not one per node (`potluck-llama-v0.4.1`)

- **What and why:** `process_ubatch` rebuilt graphs without the batched `SUPPORTS_OP` prefetch that `graph_reserve` does, so each new prompt length cost one blocking request per node per RPC worker (about 2 s on Qwen4 over three consoles). It now calls `ggml_backend_dev_graph_preprocess` after building a graph. "Say hi" time to first token 8.17 to 2.30 s.
- **Files and functions:** `src/llama-context.cpp` `llama_context::process_ubatch`, `graph_reserve` (shared helper `llama_graph_preprocess`).
- **Verify:** `ctest -L potluck -R rpc-supports-op-batched`.
- **Commits:** `8925e84a1`.

## 11. Graph inputs sent as deltas (`potluck-llama-v0.4.2`)

- **What and why:** for graph-input tensors of 4 KiB to 1 MiB the host sends `RPC_CMD_SET_TENSOR_DELTA` with only the 64-byte blocks that changed since its last upload to the same region; the worker patches its own copy and writes the whole region. Qwen4 decode -4.3 ms per token at 27.6k, -7.8 ms at 51.9k. Command 26, HELLO bit `1 << 4`; each side keeps at most 32 MiB of regions per connection. `GGML_RPC_NO_DELTA=1` turns it off; `GGML_RPC_DELTA_MIN_SIZE`, `GGML_RPC_DELTA_MAX_BYTES` for tests.
- **Files and functions:** `ggml/src/ggml-rpc/ggml-rpc.cpp` (client set-tensor path for inputs, server handler for command 26, region drop on `FREE_BUFFER`).
- **Verify:** `ctest -L potluck -R 'set-tensor-delta|rpc-hello-flags'`.
- **Commits:** `6dbd12f17`, `ab75396e6` (worker caps, queue under the lock), tests `8629b8473`, `debaef1f7`, `c961d0e7d`.

## 12. `llama-fit-params --fit-print json`, lazily read host tensors counted apart (`potluck-llama-v0.4.3`, draft parts `potluck-llama-v0.4.4`)

- **What and why:** Potluck's placer asks llama.cpp for each load's memory need. `--fit-print json` prints one JSON object (schema `potluck-fit/1`) with build, context sizes, cache types and per-device `model`, `context`, `compute`, `output`, `self`; the host row splits `model` into `model_resident` and `model_mapped_lazy` (tensors read lazily from the mapped file, e.g. Qwen4's 10,987 MiB `per_layer_token_embd`). With speculative arguments every row gets a `draft` object, including MTP's `h_nextn` rows. `llama_memory_breakdown_data` gains `model_lazy` and `output`, outside `total()`, so `--fit` and the text output are unchanged.
- **Files and functions:** `src/llama-ext.h` (`llama_mtp_h_nextn_dev_size`), `src/llama-model.*`, `src/llama-context.cpp` (memory breakdown), `common/fit.*` (`common_fit_print`, `common_fit_extra_from_params`), `common/arg.cpp`, `common/common.*`, `tools/fit-params/fit-params.cpp`.
- **Verify:** `ctest -L potluck -R fit-print-json`.
- **Commits:** `602c4ba02`, `743dfe82f`, `81cf731b5`, test `5355c7b33`.

## 13. Five more fused Vulkan ops for Qwen4 decode (`potluck-llama-v0.4.3`)

- **What and why:** fewer small dispatches per decoded token on the PS5s: mat-vec results get post ops where the shader stores a finished row (`mmv_post`). Fusions: `MUL_MAT_SCALE_SILU`, `MUL_MAT_GLU` / `MUL_MAT_ID_GLU` (split swiglu), `MUL_MAT_GATE_ADD` (gated shared expert), `MUL_MAT_ID_MUL_SUM` (expert weighted sum), `RMS_NORM_SCALE`. GPU time per stage 4.28 to 4.00 ms. Off switches: `GGML_VK_DISABLE_FUSION_MAT_VEC_POST`, `_MAT_VEC_GLU`, `_MAT_VEC_GATE_ADD`, `_MOE_SUM`, `_RMS_NORM_SCALE`. `GGML_VK_PERF_LOGGER_SEQ=<n>` prints a graph dispatch by dispatch.
- **Files and functions:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_can_fuse_mat_vec_scale_silu`, `ggml_vk_can_fuse_mat_vec_glu`, `ggml_vk_can_fuse_mat_vec_gate_add`, `ggml_vk_can_fuse_moe_sum`, graph optimize), `ggml-vulkan-types.h`, `vulkan-shaders/mul_mat_vec_base.glsl`, `mul_mat_vec_iface.glsl`, `rms_norm.comp`, the `mul_mat_vec_*.comp` shaders; `tests/test-backend-ops.cpp` (`test_mul_mat_scale_silu`, `test_mul_mat_glu`, `test_mul_mat_gate_add`, `test_moe_down_sum`, `test_rms_norm_scale`).
- **Verify:** `test-backend-ops test -b Vulkan0 -o <op>` for `MUL_MAT_SCALE_SILU`, `MUL_MAT_GLU`, `MUL_MAT_ID_GLU`, `MUL_MAT_GATE_ADD`, `MOE_DOWN_SUM`, `RMS_NORM_SCALE`, plus the regression set `MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_ID_FUSION`.
- **Commits:** `f82d459cb`, `52b53ffb0`, `d7aea0d89`, `acbc0499f`, `1ae77b35f`, `c1c2ab7bb`, `a39048915` (test tolerance).

## 14. Run-time backend scratch: reported and estimated (`potluck-llama-v0.4.4`)

- **What and why:** fit's projection missed memory a backend holds outside ggml buffers: the CUDA pool and cuBLAS workspace, Vulkan's `prealloc_*` buffers (on a PS5 flash attention dequantizes all of K and V into `prealloc_x`, 256 MiB at 64k). Both backends export `ggml_backend_get_scratch_size` (held now) and `ggml_backend_graph_scratch_estimate` (after running given nodes). The memory breakdown gains `scratch` (outside `total()`); `--fit-print json` adds `scratch` per row. `llama-fit-params` also sizes outputs and `-np -1` as `llama-server` does. `GGML_SCRATCH_LOG=1` logs each op that grows the scratch. Not estimated: the cuBLAS handle, RPC workers' scratch.
- **Files and functions:** `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_scratch_size`, pool high-water mark), `ggml/src/ggml-cuda/common.cuh`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_backend_vk_scratch_size`, probe mode in `ggml_vk_flash_attn`); `src/llama-context.cpp` (`llama_context::scratch_estimate`, `sched_new`); `common/fit.cpp`; `tools/fit-params/fit-params.cpp`.
- **Verify:** `ctest -L potluck -R fit-print-json` (JSON shape only; the CPU backend has no scratch). The figures need a GPU: on CUDA, `llama-fit-params ... --fit off --fit-print json` against `scratch` in a real server's memory breakdown after one request.
- **Commits:** `df4dbb522`, `fd4990884`, `f35417c92`, `d6e51c20a`.

## 15. Vulkan fusion round 2: delta-net state stored in place (`potluck-llama-v0.4.4`)

- **What and why:** `GATED_DELTA_NET_STATE_CPY`: the delta net writes its new state straight into the recurrent cache (saves a 2 MB copy per layer). `RMS_NORM_MUL` is kept when `RMS_NORM_MUL_ROPE` fails its overlap check. The expert sum of change 13 stages its input when the allocator overlapped it. Stage GPU time 4.00 to 3.87 ms. Off switch: `GGML_VK_DISABLE_FUSION_GDN_STATE_CPY`.
- **Files and functions:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_gated_delta_net`, `ggml_vk_build_graph`, `ggml_backend_vk_graph_compute`; `ggml-vulkan-push-constants.h`; `vulkan-shaders/gated_delta_net.comp`.
- **Verify:** `test-backend-ops test -b Vulkan0 -o GATED_DELTA_NET_CACHE_FUSION`, `-o GATED_DELTA_NET`, `-o MOE_DOWN_SUM` also with `GGML_VK_TEST_MOE_SUM_STAGE_INPUT=1`, `-o RMS_NORM_MUL_ROPE` also with `GGML_VK_TEST_ROPE_FUSION_OVERLAP=1`.
- **Commits:** `ddcaf8c7c`, `ca79a0834`.

## 16. `--checkpoint-near-min-step N` (`potluck-llama-v0.4.4`)

- **What and why:** a short append to a cached prompt made three context checkpoints, each a 63 MiB recurrent-state copy from the devices (0.46 to 0.58 s over 1 GbE). With `--checkpoint-near-min-step N` (env `LLAMA_ARG_CHECKPOINT_NEAR_MIN_STEP`, default 0 = off) a checkpoint before the final batch is skipped while the previous one is at most N tokens back; the one at the end of the prompt is always made.
- **Files and functions:** `tools/server/server-context.cpp` (checkpoint creation in the prompt loop); `common/arg.cpp`, `common/common.h` (`checkpoint_near_min_step`); `tools/server/README.md`.
- **Verify:** no automated test. With `-lv` on a recurrent model (the generated qwen35moe of `spec-ngram-replay` works), a five-turn conversation creates 3 checkpoints per request without the flag and 1 per short append with `--checkpoint-near-min-step 2048`.
- **Commits:** `950f263de`.

## 17. Context checkpoints kept on the devices: `--ctx-checkpoints-device N` (`potluck-llama-v0.4.4`)

- **What and why:** the server keeps the newest N checkpoints of a slot on the devices (`LLAMA_ARG_CTX_CHECKPOINTS_DEVICE`, default 0 = all on the host), so saving and restoring one does not cross the network (553 ms to 22 ms on Qwen4). `llama_state_seq_get_data_dev(ctx, dst, size, seq_id, flags, key)` stores a device copy under a key; `llama_state_seq_free_dev(ctx, key)` frees it. A checkpoint more than `--checkpoint-min-step` past the last host-held one is also copied to the host. A failed device allocation fails the save, and the server falls back to a host checkpoint. Device-held checkpoints stay out of slot save files and the host prompt cache. No RPC change (`RPC_CMD_COPY_TENSOR` copies inside the worker). `-DGGML_RPC_TEST_HOOKS=ON` builds `rpc-server` failure hooks for tests; off in releases.
- **Files and functions:** `include/llama.h`; `src/llama-context.cpp`, `src/llama-context.h` (the keyed device state); `common/common.cpp`, `common/common.h`, `common/arg.cpp`; `tools/server/server-context.cpp` (device-held checkpoints), `tools/server/server-slot-sched.cpp` (prompt cache); `ggml/src/ggml-rpc/ggml-rpc.cpp`, `ggml/src/ggml-rpc/CMakeLists.txt` (test hooks).
- **Verify:** `test-llama-context --models <generated models> --test dev_keys` (part of the main suite, `ctest -R test-llama-context`).
- **Commits:** `bf9798162`, `f5bf12446` (no thinning; `dev_keys` test), `40d926893` (prompt cache), `c00fd3daf` (failed allocation), `117cc2915` (test hooks).

## 18. Faster MoE expert mat-vecs on AMD RDNA (Vulkan) (`potluck-llama-v0.4.5`)

- **What and why:** the experts' down projection ran well below the PS5's memory bandwidth. The q6_K mat-vec reads its scales straight from the block (no shared memory, no barriers; all q6_K mat-vecs). MUL_MAT_ID mat-vecs of q4_K, q5_K, q6_K and iq4_xs with rows of at most 2 super-blocks (k <= 512) use a second pipeline with twice the rows per workgroup, created only on AMD non-GCN devices, but not for the fused weighted sum. q6_K down 32.7 to 24.5 us.
- **Files and functions:** `vulkan-shaders/mul_mat_vec_q6_k.comp` `calc_superblock`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_load_shaders`, `ggml_vk_get_dequantize_mul_mat_vec_id`; `ggml-vulkan-types.h`; perf and eval cases in `tests/test-backend-ops.cpp`.
- **Verify:** on a PS5 only: `test-backend-ops test -b Vulkan0 -o MUL_MAT_ID`, `-o MOE_DOWN_SUM`, `-o MUL_MAT_FUSION`, `-o MUL_MAT -p q6_K`.
- **Commits:** `4fd24aebd`, `0296cbc60`, `91f8a6a8e`, perf cases `5729da05a`.

## 19. KV cells padded to 1024 instead of 256 (`potluck-llama-v0.4.5`)

- **What and why:** `n_kv` rounded to 256 changed the graph shape, and so resent the whole graph to every RPC worker (77 to 143 ms), every 256 tokens. `LLAMA_KV_N_PAD` is 1024; the hybrid indexer cache's k-pool count (Qwen4 QSA layers) pads to the same number of cells. Extra cells stay masked with `-inf`, so the output is unchanged.
- **Files and functions:** `src/llama-kv-cache.h` (`LLAMA_KV_N_PAD`), `src/llama-kv-cache.cpp` `get_n_kv`, `get_n_kv_rows`; `src/llama-memory-hybrid-idx.cpp` `kpool_build_state`, `set_input_kpool`.
- **Verify:** `ctest -L potluck -R kv-pad-graph-reuse`.
- **Commits:** `48b8a076d`, `78c84760c`.

## 20. All devices asked about a new graph at the same time (`potluck-llama-v0.4.5`)

- **What and why:** `llama_graph_preprocess` (change 10's batched `SUPPORTS_OP` per device) calls every device on its own thread and waits for all, so a new graph costs the slowest worker's answer instead of the sum (about -25 ms per new shape with two workers).
- **Files and functions:** `src/llama-context.cpp` `llama_graph_preprocess`.
- **Verify:** `ctest -L potluck -R rpc-supports-op-batched` (one worker only; parallelism is not tested).
- **Commits:** `f67a1e028`.

## 21. Legacy-quant mat-vecs without integer dot: B loaded once, q8_0 two rows from 2 columns (`potluck-llama-v0.4.6`)

- **What and why:** for the MTP verify step (2 columns) on the PS5 (no integer dot). The legacy-quant mat-vec loads B once per workgroup row block and reuses it for every row; q8_0 takes 2 rows per workgroup from 2 columns on, on AMD non-GCN devices. q8_0 verify mat-vecs 3.01 to 2.80 ms per graph per PS5.
- **Files and functions:** `vulkan-shaders/mul_mat_vec.comp` `iter`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_load_shaders`.
- **Verify:** on a PS5: `test-backend-ops test -b Vulkan0 -o MUL_MAT`.
- **Commits:** `ee2039030`, `916b176ed`.

## 22. Fused mat-vec chains for a few result vectors (MTP verify batch) (`potluck-llama-v0.4.6`)

- **What and why:** change 13's fused chains fused only for one token; they now fuse up to `mul_mat_vec_max_cols` columns, so the 2-token MTP verify step keeps them.
- **Files and functions:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_mul_mat_is_plain_mat_vec`, `ggml_vk_can_fuse_mat_vec_scale_silu`, `ggml_vk_can_fuse_mat_vec_gate_add`, `ggml_vk_can_fuse_moe_sum`, `ggml_vk_mul_mat_vec_q_f16`, `ggml_vk_mul_mat_vec_id_q_f16`; `vulkan-shaders/mul_mat_vec_base.glsl` `mmv_post`, `reduce_result_store`.
- **Verify:** `test-backend-ops test -b Vulkan0 -o <op>` for `MUL_MAT_GLU`, `MUL_MAT_ID_GLU`, `MUL_MAT_GATE_ADD`, `MUL_MAT_SCALE_SILU`, `MOE_DOWN_SUM`, `MUL_MAT_ID_FUSION` (the 2-token cases).
- **Commits:** `49df9964a`, perf cases `e8274659b`.

## 24. Recurrent rollback window from every drafter, drafts cut to it (`potluck-llama-v0.4.7`)

- **What and why:** with `--spec-type ngram-mod` the target had no rollback window, so every draft took a 63 MiB recurrent-state checkpoint from the PS5s (2.9 to 9.6x slower at 90-99 % acceptance). `need_n_rs_seq()` now returns the longest draft over every configured type, clamped to `LLAMA_SPEC_RS_SEQ_MAX` = 32; `common_context_cap_draft()` cuts the draft to the window on an `RS` context; ngram-mod looks up no further than the cut. Slot timings gain `draft_ckpt_n`, `draft_ckpt_restore`, `draft_ckpt_bytes`.
- **Files and functions:** `common/common.cpp` `need_n_rs_seq`, `common_context_cap_draft`; `common/common.h`; `common/speculative.cpp` (ngram-mod cut); `tools/server/server-context.cpp`, `tools/server/server-common.*` (cap and counters); `tests/potluck/test-spec-rs-window.cpp`, `tests/test-llama-archs.cpp` `check_draft_rollback`, `check_draft_accept_exact`.
- **Verify:** `ctest -L potluck -R 'spec-rs-window|spec-ngram-replay|draft-rollback-archs'`.
- **Commits:** `37b26d157`.

## Fork build, release and test infrastructure

- **What and why:** upstream's CI workflows are deleted (including any that a sync brings in); `.github/workflows/release.yml` builds and publishes `llama-server` and `rpc-server` from `potluck-llama-v*` tags, and runs the fork tests first; `.github/workflows/potluck-tests.yml` runs them on pushes and pull requests. The regression tests for the fork's changes live in `tests/potluck/` (ctest label `potluck`).
- **Files:** `.github/workflows/release.yml`, `.github/workflows/potluck-tests.yml`, `.github/potluck/*`, `tests/potluck/*`, `tests/CMakeLists.txt`, `docs/potluck-builds.md`, `README.md` (fork notice), `FORK_CHANGES.md`, this file.
- **Verify:** after a sync, `ls .github/workflows` shows only `release.yml` and `potluck-tests.yml`; `potluck tests` passes on the sync branch.
- **Commits:** `a757db077` / `d233535af`, `cc81d31a0` / `73bb99831`, `8ffb6b6d0` / `bc527b779`, `bc62ecabd`, `87e8b5214`, `d318d88a5`, `7cd5faa45`, `762008509`, `1a066b4b6`.

# Reference

## Direct file load

**Worker (`rpc-server`).**

- `--model-dir DIR` (short `-m`) turns it on; `rpc-server` refuses to start if DIR is not a directory. Without it the worker advertises nothing new and refuses the new commands.
- Path confinement: the requested path is never opened as given. Only its trailing components are looked up below `--model-dir`, longest first. Empty paths, NUL bytes and empty, `.` or `..` components are refused. Candidates are resolved to canonical paths (symlinks followed) and must be regular files inside the folder. A refusal keeps the connection, so the host can fall back.
- File identity: host and worker both compute a 64-bit FNV-1a hash (not cryptographic) over the file size, the region up to the start of tensor data (at most 256 MiB), and 64 blocks of 64 KiB at offsets derived from the size. Sizes must match too. The worker serves tensor data only from files that passed the check on the same connection. Corruption outside the hashed ranges is not detected.
- Reads: buffered file reads in chunks of up to 16 MiB, through the page cache, staged for non-CPU devices.
- Progress: `[file_load] progress bytes=N total=M tensors=N tensors_total=K elapsed_ms=N` every 64 MiB or 250 ms, and one `[file_load] done ...` line on the first graph computation after loading or on disconnect. The totals are left out when the host announced none.
- `GGML_RPC_FILE_LOAD_DIGEST=1` appends `digest=<16 hex>` (over exactly the bytes handed to the backend, independent of order) to the `done` line.
- Client-supplied paths and tensor names in log lines are bounded, printable ASCII.

**Host (`llama-server` and the model loader).**

- `LLAMA_RPC_FILE_LOAD`: `0` off; `required` makes every worker that receives tensors read its share itself, or the load fails; any other value (also unset) tries direct load and falls back to socket upload per worker and file.
- Required mode fails the load (`llama-server` exits 1) before any tensor data is sent, with one line per worker and file: `rpc_file_load_required: endpoint=H:P file=PATH reason=R`, `R` one of `no_capability`, `refused`, `identity_mismatch`. It cannot be combined with `--check-tensors` and needs a model loaded from a file path.
- The host announces how many tensors and bytes each worker will read per file (the totals in the worker's progress lines).
- `GGML_RPC_FILE_LOAD_TIMEOUT` (seconds, default 60): the identity check and each file-load request must be answered within this plus 1 s per 8 MiB requested; otherwise the host aborts with `rpc_file_load_timeout: endpoint=... command=... timeout_s=...`. No fallback after a timeout.
- When any worker advertises direct file load, the host skips its whole-file mmap prefetch.
- `llama-server` logs `srv  load_progress: fraction=0.42` at most every 250 ms during a load, with the final `1.00` exactly once.

**Wire format.** Commands `RPC_CMD_SET_TENSOR_FILE` (24) and `RPC_CMD_FILE_IDENTITY` (25) right after upstream's last command `RPC_CMD_SUPPORTS_OP` (23), then change 11's `RPC_CMD_SET_TENSOR_DELTA` (26). HELLO response bits:

| Bit | Meaning |
|---|---|
| `1 << 7` | Retired first version (size check only). Reserved, never advertised. |
| `1 << 6` | File identity check plus file load; set by workers started with `--model-dir`. |
| `1 << 5` | `RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS`: announced totals and reason codes; set with `1 << 6`. |
| `1 << 4` | `SET_TENSOR_DELTA` (change 11); set by every worker of this build. |

The build fails when the layout moves: protocol version other than 11.0; `RPC_CMD_SUPPORTS_OP` other than 23; the fork commands not at 24 to 26 or any command between them and `RPC_CMD_NONE`; the sizes of HELLO and of the fork's requests and answers; the reason codes and status values; the HELLO bits. Every HELLO flag must be listed in one switch compiled with `-Wswitch` as an error, so a flag that upstream adds, or one that takes a fork bit, fails the build.

**Stock peers.** A stock worker of protocol 11.0.0 never sets these bits, so a fork host sends it the weights over the socket (required mode fails with `no_capability`). A stock host never sends the new commands, so a fork worker serves it as stock.

## Tests

`tests/potluck/`, ctest label `potluck`: real `ggml-rpc-server` workers and a `llama-server` host on 127.0.0.1, CPU only, with a random 6-layer F32 llama model generated by `make_model.py`. Outputs are compared at temperature 0 with the same model run without RPC (tokens and top-4 probabilities, exactly). A Python proxy in front of a worker parses the RPC requests, holds a connection or stops the worker. `POTLUCK_TEST_MODEL=/path/model.gguf` runs the cases with a real model.

| Case | Guards |
|---|---|
| `rpc-hello-flags` | Changes 3, 4, 11: protocol 11.0; `1 << 6` and `1 << 5` only with `--model-dir`; `1 << 4` always; `1 << 7` never |
| `rpc-path-confinement` | Changes 3, 4: raw `FILE_IDENTITY` requests; trailing-component lookup; `..`, `.`, empty, NUL, symlinks out, files outside, directories refused; reason codes; refusals keep the connection |
| `parallel-upload-output` | Change 1: three workers, socket upload, output identical on three loads |
| `parallel-upload-concurrent-mmap`, `-no-mmap` | Change 1: each worker's connection is held after 1 MiB of tensor data; passes only when all three workers received data while the others were held |
| `parallel-upload-final-progress`, `-check-tensors`, `-user-data` | Change 1a: final cleanup only after the last load call (no `fraction=1.00` while a worker is held), `--check-tensors` loads, the `llama_model_init_from_user` callback never concurrent |
| `loader-race-no-mmap` | Change 2: every host seek stalls 2 ms (`libpotluck-seek-stall.so`); three loads, output identical |
| `loader-race-mmap` | Change 2: five mmap loads, output identical |
| `file-load-required` | Changes 3, 4: every worker logs `[file_load] done` with `bytes` = `total`; no weight on a socket; `load_progress: fraction=1.00` once; output identical |
| `file-load-no-capability`, `-refused`, `-identity-mismatch` | Required mode: one `rpc_file_load_required:` line with the right reason; exit 1; no tensor data sent |
| `file-load-fallback` | Default mode: a matching worker reads its share, a mismatching and a plain one get theirs over the socket |
| `file-load-timeout` | `GGML_RPC_FILE_LOAD_TIMEOUT=2` and a `SIGSTOP`ped worker: the host aborts with `rpc_file_load_timeout:` |
| `file-load-digest` | Same digest on a second load; swapped shares swap digests |
| `rpc-supports-op-batched` | Changes 10, 20: at most 2 `SUPPORTS_OP` requests per new prompt length, none for a repeated one |
| `set-tensor-delta` | Change 11: patches sent, output identical; `BASE_DROP` with a 64-byte cap; `GGML_RPC_NO_DELTA=1` sends none |
| `kv-pad-graph-reuse` | Change 19: a 700-token decode sends no more `GRAPH_COMPUTE` than a 200-token one |
| `fit-print-json` | Changes 12, 14: one `potluck-fit/1` object; `model_mapped_lazy` on a generated gemma4 with `--lazy-mode on`, 0 with `off`; one RPC row matches the text form; `draft` object only with a draft model |
| `spec-ngram-replay`, `spec-rs-window`, `draft-rollback-archs` | Change 24 |
| `known-gap-unreachable-worker-loads-locally` | In required mode an unreachable endpoint is dropped (upstream `6122b566b`) and the model loads on what is left. Fails when that changes, which is then a decision to make |

**Not covered by tests:** a worker that refuses a read mid-load; the progress lines' rate limits; Vulkan and CUDA (the tests are CPU only; see each entry's `test-backend-ops` command); changes 9 and 16 (no test, see their entries).

## Builds and releases

Release builds come from `potluck-llama-v*` tags; see [docs/potluck-builds.md](docs/potluck-builds.md) for what a release contains, how to cut and verify one, and how Potluck consumes it. Build from the `potluck` branch. Licence: MIT, unchanged from upstream ([LICENSE](LICENSE)).
