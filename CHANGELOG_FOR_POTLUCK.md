# Changelog for Potluck

This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), made for one user: Potluck. For general llama.cpp use, issues and pull requests, go upstream.

## Potluck and this build

[Potluck](https://github.com/Jtonna/mixed-hardware-ai-datacenter) pools mixed Linux machines, such as game consoles, laptops and desktops, into one cluster that runs large language models behind an OpenAI-compatible API. A model too large for one machine is split across several: one host program, `llama-server`, and one `rpc-server` worker on each other machine.

How Potluck uses this build, as its code and its [agent contract](https://github.com/Jtonna/mixed-hardware-ai-datacenter/blob/main/docs/agent-contract.md) show:

- **Same build everywhere.** Host and workers must come from the same fork commit. Potluck checks at start that its own `llama-server` reports (`--version`) the commit its release names, hashes every program file of the release against its `SHA256SUMS`, and refuses to serve the release, and so to start any load, when a check fails (agent contract, sections 5.1 and 5.2).
- **Workers.** Potluck's agent starts `rpc-server` on each worker. When the pool setting `worker_model_dir` is on (it is off by default), the agent adds `--model-dir` pointing at the node's model folder, on the consoles the model share mounted read-only over NFS (sections 6.2 and 8).
- **Host.** For a load on agent workers, Potluck sets `LLAMA_RPC_FILE_LOAD=required` on its host `llama-server` when `worker_model_dir` is on, and `LLAMA_RPC_FILE_LOAD=0` (the host sends the weights) when it is off (section 11.1).
- **Logs.** Potluck reads load progress from the host's `load_progress: fraction=` line and from the workers' `[file_load]` lines that carry `bytes=` and `total=`, and reports a failed load from the `rpc_file_load_required:` and `rpc_file_load_timeout:` tokens in the host log (section 6.3).

## At a glance

| Problem in stock llama.cpp | What the fork changes | Effect |
|---|---|---|
| The host loads one device's share after another, so its workers receive their weights one at a time | Loads all devices' shares at the same time, each worker over its own connection | Measured: 1.75x to 1.86x faster loads with two workers, about 2.1x to 2.35x with three for models of 12B and up |
| On every load the host reads the model and sends the workers' shares over its RPC connections (upstream's optional `rpc-server -c` cache can skip large tensors, but stores the model on the worker's disk) | Each worker reads its share from its own mount (or copy) of the model file | Measured: 26.5 GB on six workers, 62.5 s cold, 5.0 s reload; 3 GB on one worker, 26.6 s cold, 1.8 s reload. No same-day comparison with socket upload |
| (New with direct load) the first version accepted any file of the right size, could wait forever on a stalled worker, fell back to the slow path with only a warning, and showed no progress | Identity check on sampled content, stricter path rules, bounded waits, required mode, progress lines | By design, not measured: in required mode a misconfigured worker fails the load before any tensor data is sent, with one greppable line naming the cause; a worker that stops answering makes the host abort after a bounded wait |

This file has two parts: the change log (what and why, oldest change first), then a technical reference (flags, variables, log lines, wire compatibility).

# Part 1: Change log

## 1. Parallel upload to workers (2026-11-18, `6cff7a968`)

- **What Potluck needed:** models split across two or three consoles loaded slowly, and adding a worker did not make loading faster (stock: 27.2 s, 26.2 s and 28.0 s for the same 4B model on one, two and three workers).
- **What stock llama.cpp did:** the loader keeps one context per buffer type, which for RPC means one per worker device, and loaded these contexts one after another. On the default mmap path each tensor for a worker was sent with a blocking call that returned once its bytes were written to that worker's connection. So only one worker received data at a time while the others waited.
- **What the fork changed:** each context is loaded on its own thread, so all workers receive their shares at the same time, each over its own connection. On the mmap path each tensor is queued with an asynchronous send, and every worker is synchronised once after all threads have finished. Which worker holds which layers, and what is computed, is unchanged.
- **How Potluck uses it:** always; there is no setting. With `worker_model_dir` off it is how the host sends the weights; with it on, the same threads send the workers' file-load requests at the same time.
- **Measured effect:** a 24B model on three workers loads in 57.2 s instead of 129.7 s (2.27x). At temperature 0 with a fixed seed, answers were byte-identical to stock on all 16 tested profiles. Both measured on this commit alone, on 2026-11-19, before changes 2 to 4.

## 2. Two loader thread-safety fixes (2026-11-20, `74ab8e0d0`, `a01665d30`)

- **What Potluck needed:** correct weights on every load.
- **What went wrong:** change 1's parallel load introduced two data races; upstream loads one context at a time and has neither. Without mmap, all threads read through one file handle with one shared position, and seek and read were separate steps, so a thread could read another tensor's bytes: wrong weights, no error. With mmap, a thread looked up the shared table of upload backends without the lock while another thread could still be inserting into it: undefined behaviour (a crash, or a missed lookup that falls back to a slower blocking send).
- **What the fork changed:** every read without mmap positions itself and reads under a file lock; the table lookup takes the load lock.
- **How Potluck uses it:** every load runs through the parallel loader, so one of the two fixes is on its path. In the measured setup the host runs on the server's CPU with no GPU layers and loads with mmap, so the mmap fix applies; the other matters for a host that loads without mmap, for example one with an integrated GPU.
- **Measured effect:** not measured on the cluster. The non-mmap race was reproduced off-cluster (a host with an integrated GPU and two RPC workers, a small model) by stalling one thread around its seek: wrong output on every load before the fix (6 of 6) and the reference output on every load after it (6 of 6). The commit for the mmap race records no reproduction; [issue 1](https://github.com/Jtonna/llama.cpp-for-datacenter-gpu-orchestrator/issues/1) reports it was confirmed with ThreadSanitizer.

## 3. Workers read their share from the model file themselves (2026-11-20, `4b46c3c8c`)

- **What Potluck needed:** faster loads and reloads without giving every console its own copy of every model. The consoles' storage is not to be written with models, so Potluck keeps each model file once, on a file server, and every worker mounts that share read-only.
- **What stock llama.cpp did:** on every load the host program read every tensor from its own copy of the file and sent the workers' shares over its RPC connections. Upstream's optional worker cache (`rpc-server -c`) lets a later load skip tensors over 10 MiB that the worker already holds, but the host still reads and hashes them, and the cache writes the model to the worker's disk, which Potluck does not allow.
- **What the fork changed:** a worker started with `--model-dir` can open the same file at a path inside that folder and read its share itself; the host sends a file reference (path, offset, size) per tensor instead of the bytes. The folder can be a network mount (the tested case) or a local copy (possible, not measured). On a cold load each worker reads its share from the file server over the network, all workers at the same time, and none of it passes through the host. The worker reads with ordinary buffered file reads (no mmap, no direct I/O), so its operating system's page cache keeps what it read, and a repeat load is fast while the worker's share is still in that cache.
- **How Potluck uses it:** when `worker_model_dir` is on, workers get `--model-dir` on the mounted share.
- **Measured effect:** a 26.5 GB model on six workers: 62.5 s cold, 5.0 s reload. See the results below.

## 4. Making direct load safe and visible (2026-11-20, `cb26f3b4d`, `4c2f23594`, `fb295a157`, `03c9c2820`)

- **What Potluck needed:** a load that either uses the right file or fails at once with a clear reason, and progress it can show while a large model loads.
- **What could go wrong with the first version (`4b46c3c8c`):** it compared file sizes only, so any same-size file was accepted; it opened the client's path as given when that path resolved inside the model folder (files resolving outside it were already refused); a worker that stopped answering could hang the load; a worker that refused made the load fall back to the slow upload with only a warning; and a long load showed no progress.
- **What the fork changed:** a file identity check before any tensor data is read; the client's path is never opened as given, only looked up inside `--model-dir`; bounded waits; a required mode that fails the load with one named reason per worker and file; progress lines on the host and on every worker, with totals announced by the host; an optional digest of the bytes a worker loaded; client-supplied strings logged by the worker as bounded, printable text.
- **How Potluck uses it:** it sets required mode when workers read the file, reads the progress lines for its load progress, and turns the two failure tokens into a named load failure.
- **Effect (by design, not measured):** in required mode a misconfigured worker fails the load before any tensor data is sent; a worker that stops answering makes the host abort after a bounded wait (60 s plus 1 s per 8 MiB requested, by default).

## 5. Moved onto current upstream, carrying two upstream pull requests (2026-11-29, `72a990300`)

- **What Potluck needed:** models of a new architecture (`inkling2_loop`, for example Inkling 2 Mini) split across Vulkan workers. Upstream added the architecture after the fork's previous base, so the fork had to move.
- **What went wrong on the way:** through RPC workers on Vulkan the model loaded but its output was wrong, while the same file was correct on a CPU and on a CPU worker. Two causes, both in upstream code:
  - The RPC device told the scheduler that every operation is supported (a stub that returned true). A local backend that cannot run an operation says so and the scheduler runs it elsewhere; through RPC it was sent to the worker anyway and computed wrongly. Seen first as a `SCALE` on a non-contiguous source, then as `MUL_MAT_ID` on weights that carry a quantisation scale.
  - Vulkan cannot yet run a matrix multiply whose weights carry a quantisation scale (upstream `a38695013` added the scale and made Vulkan refuse it). Once workers answered truthfully, those multiplies ran on the host's CPU: correct, but about a third of the speed.
- **What the fork changed:** all of the fork's own changes were moved onto upstream `9a278b02b` (2026-11-30). Changes 1 and 2 applied as they were. Changes 3 and 4 are now one commit, ported to upstream's reworked RPC request handling. On top, the fork carries two upstream pull requests that are open at the time of writing, unchanged apart from merge conflicts:
  - [#32532](https://github.com/ggml-org/llama.cpp/pull/32532) `rpc : add SUPPORTS_OP command`: the host asks each worker which operations its backend supports and caches the answers.
  - [#29791](https://github.com/ggml-org/llama.cpp/pull/29791) `vulkan: add fp8 and scaled matmul support`: Vulkan runs those multiplies on the GPU.
- **How Potluck uses it:** nothing to set. Host and workers must come from this build: the RPC protocol version is now 11.0.0.
- **Measured effect:** Inkling 2 Mini (IQ4_XS file) on two game consoles as Vulkan workers, a CPU-only host, context 4096, `--tensor-split 6,43`, measured on 2026-11-29 and 30 with hand-started programs, not through Potluck. Previous fork build: wrong output, 1 token/s. This base without the two pull requests: wrong output. With #32532 only: correct output, 6.9 tokens/s. With both: correct output, 20.7 tokens/s over a 400-token answer. With both and direct file load in required mode: the same, and each worker read its share itself (`[file_load] done`, all tensors). Not yet measured on this base: the CUDA build, other models, larger contexts, load times.
- **To do when upstream merges them:** move the fork onto the new upstream and drop the two carried commits. Done in change 7: both merged upstream, and upstream's versions replace the carried ones.

## 6. Qwen4 models (2026-12-03, `de949da2f`)

- **What Potluck needed:** models of the Qwen4 architecture, for example Qwen4 35B-A3B.
- **What the fork changed:** two upstream commits cherry-picked unchanged onto change 5 (`81fc5e87f`): upstream `7dca4a8da` (`qwen4exp : simplify the PLE conv graph`, #33380) as `56ebb614b`, and upstream `74e7f4465` (`model: qwen4`, #33626) as `de949da2f`. They were brought into `potluck` by a merge commit; `.github/potluck/source.env` names `de949da2f` as the source, so the programs report that commit as their llama build.
- **Compatibility:** the RPC protocol stays 11.0.0 and the number of operations stays 101, so workers of change 5 and of this build speak the same protocol. Potluck still requires host and workers of one load from the same build.
- **Checked:** the test suite at `de949da2f`: 25 of 25 passed.

## 7. Moved onto upstream of 2026-12-09; the carried pull requests are upstream now (2026-12-09, `1493b6c36`, `3e914fdc2`)

- **What Potluck needed:** current upstream, and an end to carrying upstream pull requests by hand.
- **What the fork changed:** current upstream (`5e01c729d`, 2026-12-09) merged into `potluck` with a merge commit (`1493b6c36`); later the same day upstream `f7c9e791e` was merged in the same way (`3e914fdc2`), four more backend commits (SYCL, HIP, ET, OpenCL) that touch none of the fork's files and merged without conflicts. The upstream base is now `f7c9e791e`. Nothing was rebased or force-pushed. Upstream has meanwhile merged both carried pull requests, [#32532](https://github.com/ggml-org/llama.cpp/pull/32532) as `cdaf1d9e8` and [#29791](https://github.com/ggml-org/llama.cpp/pull/29791) as `779b413a6`, and the two Qwen4 commits of change 6. Where the fork's copies differed, upstream's merged versions were taken:
  - SUPPORTS_OP: upstream's final version keeps only the exact per-layout cache of answers (its key function is now `op_layout_key`); the carried copy's second, shape-independent cache (`supports_op_coarse_cache`, `supports_op_coarse_key`) is gone. The request and answer on the wire are unchanged.
  - Vulkan and `tests/test-chat.cpp`: upstream's files as they are; the fork has no Vulkan or test changes of its own left.
  - Upstream's CI workflows stay deleted, including one that upstream added since the last base (`ci-self-hosted-hrx.yml`); `release.yml` stays the fork's release workflow. Upstream deleted its `CLAUDE.md`; the fork follows.
  - The fork's own changes (1 to 4) are unchanged: the same lines in the same seven files. `RPC_CMD_SET_TENSOR_FILE` and `RPC_CMD_FILE_IDENTITY` stay numbered right after `RPC_CMD_SUPPORTS_OP`, as before.
- **How Potluck uses it:** nothing to set. The first release on this base is `potluck-llama-v0.4.0`; it builds its tagged commit (`SOURCE_COMMIT` in `.github/potluck/source.env` is empty, because the regression tests and the second merge changed the source), so the programs report that commit as their llama build.
- **Compatibility:** the RPC protocol stays 11.0.0, now upstream's own version, and the number of operations stays 101. The command numbers are those of changes 5 and 6, so their workers speak the same protocol as this build; Potluck still requires host and workers of one load from the same build. A stock upstream build of protocol 11.0.0 is no longer refused at connect (see Compatibility with stock peers).
- **Checked:** at `1493b6c36`, built CPU-only with RPC on, on 2026-12-09: the main test suite (label `main`) 25 of 25 passed; of all 78 registered tests 75 passed, the three Python tests failed only because the build container had no `numpy`, `torch` and `jinja2`. A CPU smoke test of direct file load: one `rpc-server --model-dir` worker and `llama-server --rpc` with `LLAMA_RPC_FILE_LOAD=required` on the same machine, TinyLlama 1.1B Q4_K_M, all layers on the worker: the worker logged `[file_load] done` with all 200 tensors (630214656 bytes), the host `load_progress: fraction=1.00`, and a 16-token answer at temperature 0 matched the same model run on the CPU alone. The Vulkan build (`-DGGML_VULKAN=ON`) compiles; not run on a GPU.

## 8. Sparse attention for q8_0 caches from 2x the budget on Vulkan (2026-12-10, `c013179bd`, release `potluck-llama-v0.4.1`)

- **What Potluck needed:** fast decode for Qwen4 at mid-length contexts on the Vulkan consoles with a q8_0 KV cache. On 2026-12-10, Qwen4 on three PS5 workers with a q8_0 cache decoded 3.7 ms/token slower than with an f16 cache at 29.6k context (36.2 vs 32.5 ms), and the same at 1.1k and 40.4k.
- **What stock llama.cpp did:** Qwen4's sparse layers attend only to the cells the model's own indexer picks (top-k, budget `n_kv_max`); every other cell of the mask is `-inf`. Vulkan can gather just those cells instead of walking the whole cache. Upstream turns that gather on at KV >= 2x the budget for an f16 cache, but at 16x for quantized caches (#29639, "breaks even around 16x, measured on RDNA3/RDNA4"). With a 2048 budget, q8_0 took the full walk below 32768 cells, f16 only below 4096: which matches the measurement. The 16x is a speed tuning, not a correctness rule.
- **What the fork changed:** a q8_0 cache (K and V both q8_0) uses the f16 ratio, 2x. `GGML_VK_FA_SPARSE_MIN_RATIO_Q8=<n>` sets the ratio; `16` gives back upstream's gate for an A/B on the same program. Other quantized types keep 16x. One `test-backend-ops` case added: q8_0, 29696 cells, budget 2048.
- **Exactness:** the gather skips only `-inf` cells, which add exactly zero to the softmax, so its output is the dense attention over the same mask up to float rounding order. The CPU backend always runs dense with the same mask. CUDA has the same kind of gather in its tensor-core kernel (NVIDIA Turing and newer, AMD CDNA), on at KV >= max(4096, 2x the cells it gathers); that check does not look at the cache type. So the 2x ratio matches what CUDA does; Vulkan q8_0 was the outlier. The top-k selection is built in the graph and is the same on every backend; the gate changes only how Vulkan computes it. `test-backend-ops` compares the Vulkan result with the CPU on these shapes.
- **How Potluck uses it:** nothing to set. A Vulkan worker with a q8_0 cache takes the sparse path from 4096 cells on.
- **Compatibility:** Vulkan backend only; no RPC change (protocol 11.0.0, 101 operations), so workers of this build and the `potluck-llama-v0.4.0` host speak the same protocol.
- **Release:** in `potluck-llama-v0.4.1` (`128216897`), merged by `4ae49b459`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `3eecdc3f6`: 17 of 17 passed; GitHub `potluck tests` passed.
- **Measured effect:** on 2026-12-10, Qwen4 35B-A3B on three PS5 workers and the CUDA host (host last, split 28/28/28/16, q8_0 cache), the same `rpc-server` with `GGML_VK_FA_SPARSE_MIN_RATIO_Q8=16` (old gate) against the variable unset, 256 greedy tokens, two repetitions: decode -1.0 ms per token at 8k (29.3 to 28.3 ms), -1.3 ms at 16k (31.7 to 30.4), -2.4 ms at 29.6k (35.6 to 33.2), -3.7 ms on a fresh 27.6k prompt (36.3 to 32.6); the same at 1.1k (within noise); prefill unchanged (188 tokens/s at 27.6k); no memory change. Greedy text identical at 1.1k, 16k and 27.6k; different wording from character 266 at 8k and 366 at 29.6k, both coherent. A quality check on a cached 26.7k-token document (20 questions, 10 tool calls): 20 of 20 answers right in both arms, 19 byte-identical; tool calls 9 of 10 with the new gate (one chose `read_file` where `run_command` was asked for) and 10 of 10 with the old.

## 9. Qwen4: one tensor per device hop instead of two (2026-12-10, `c96a1e243`, release `potluck-llama-v0.4.1`)

Made on `potluck` at `cd0148a68`, next to changes 8 and 10 (separate branches); the three touch different files. All three are merged in `release/potluck-llama-v0.4.1`.

- **What Potluck needed:** less time per hop for Qwen4 split across the PS5 workers. On 2026-12-10, with three PS5 workers and a CUDA host, the hidden state crossed every device boundary as two f32 tensors, each fetched by the host with its own blocking `GET_TENSOR` and sent on with its own `SET_TENSOR`. The second fetch cost 0.6-1.0 ms per hop in decode (about 2.3 ms of a 27-28 ms token) and, with its `SET`, about 260 ms per hop of a 2.7 s 512-token prefill ubatch.
- **What stock llama.cpp did:** each Qwen4 hyper-connection mixer starts with a plain `rms_norm` of the residual (no weight), then multiplies by the norm weight. The scheduler places an op by its weights; the plain norm has none, so it went to the previous op's device, which is the previous layer's. The split fell between the norm and its multiply, and the next device needed both the norm output and the residual (which the layer adds back at the end). Upstream already handles this for other models: a tensor named `norm` is pinned to its layer's device (`graph_get_cb` in `llama-context.cpp`), and `build_norm` uses that name. The Qwen4 mixer and its PLE norms do not go through `build_norm` and never used the name.
- **What the fork changed:** `src/models/qwen4exp.cpp` names those plain norms `norm` with their layer, so they run on the layer's own device and only the residual crosses the boundary. The receiving GPU can now fuse the norm with its multiply. No ggml, scheduler or RPC change.
- **Exactness:** the same ops on the same data; only the device of one norm per boundary changes. Between two PS5s that is the same Vulkan code. At the last PS5-to-host hop the norm moves from Vulkan to CUDA, so logits can differ by float rounding order, as with any change of split.
- **How Potluck uses it:** nothing to set. It applies when all layers are offloaded (Potluck uses `--n-gpu-layers 999`) and to any batch under 32 tokens. Only the host program's graph changes; workers are not affected.
- **Compatibility:** no RPC change (protocol 11.0.0, 101 operations). Workers of `potluck-llama-v0.4.0` and of this build speak the same protocol; Potluck still requires host and workers of one load from the same build.
- **Tests:** no new `tests/potluck` test. The change is in `src/models/`, outside the fork's own files listed for tests. Checking it needs a split across at least two devices: the scheduler debug output (`GGML_SCHED_DEBUG=2`) or the RPC trace should show one input per boundary, not two.
- **Release:** in `potluck-llama-v0.4.1` (`128216897`), merged by `55305e9b7`.
- **Checked:** GitHub `potluck tests` on `a0e7c58d5` passed (fork tests and the full suite).
- **Measured effect:** on 2026-12-10, the same cluster (q8_0, context 131072), a hand-started host `llama-server` at `a0e7c58d5` against the live `cd0148a68`, same workers: prefill of a fresh 27.6k prompt 184.5 to 243.7 tokens/s (+32 %; time to first token 149.6 to 113.3 s); one traced 512-token prefill ubatch 2,418 to 1,740 ms (-28 %), with 1 `GET_TENSOR` and 1 `SET_TENSOR` of 16 MiB per hop instead of 2 of each; decode -2.5 to -4 ms per token (24-token chat 28.8 to 24.5 ms, 1.1k 28.8 to 26.1 ms, 27.6k 38.4 to 36.6 ms; one traced token 26.7 to 24.1 ms), about 0.85 ms per PS5 hop; append time to first token unchanged. Output: identical on two of five cases, different wording in the others (from the first characters of the 27.6k summary), all coherent; the tool call parses.

## 10. One SUPPORTS_OP request per new graph, not one per node (2026-12-10, `8925e84a1`, release `potluck-llama-v0.4.1`)

- **What Potluck needed:** a short time to first token for agent traffic, whose requests are short appends to a long conversation.
- **What went wrong:** each prompt chunk of a new length (a new ubatch shape) is a new graph, and the host asked each RPC worker `SUPPORTS_OP` once per node of it, blocking, with the node's whole chain of sources in the request (16 KiB to 1 MiB). On Qwen4 35B-A3B over three consoles that was about 450 round trips per new shape, median 4.65 ms each: about 2 s. A "Say hi" request spent 5.9 s of its 8.2 s prompt time on it. Context checkpoints split prompts into extra odd-sized chunks, so a 15-token append paid it three times. Upstream's batched request (#32532, one request per graph, answers cached by exact layout) existed, but `llama_context` called it only from `graph_reserve`; `process_ubatch` rebuilt the graph and went straight to the scheduler, whose per-node queries then missed the cache one by one.
- **What the fork changed:** `process_ubatch` calls the same device preprocess hook (`ggml_backend_dev_graph_preprocess`) after building a graph, before the scheduler splits it, as `graph_reserve` does. A new shape now costs one batched request per RPC worker (about 20 ms on a console for the whole graph at load); a shape seen before costs none, because every node's answer is cached and the hook sends nothing. The cache key is unchanged (exact layout, including the batch dimension), so no answer is reused across shapes on which a backend could decide differently. One code file, `src/llama-context.cpp`.
- **How Potluck uses it:** nothing to set; it is in the host `llama-server`.
- **Compatibility:** no wire change; the RPC protocol stays 11.0.0 and the worker (`rpc-server`) is unchanged. Potluck still requires host and workers of one load from the same build, so a release ships both as usual.
- **Not changed:** a few queries made while the graph is being built (the MoE cache's support checks, about 5 per worker per new shape) still go one at a time, with the node's whole chain of sources in the request.
- **Checked:** on 2026-12-10, `.github/potluck/test.sh --potluck-only` at `8925e84a1`: 18 of 18 passed. `rpc-supports-op-batched` (new): 2 `SUPPORTS_OP` requests for each of five new prompt lengths, 0 for the two repeated lengths, output identical. The same tree with `src/llama-context.cpp` from `cd0148a68` (no change 10) fails it: 19 requests for the first new length. From the T1 trace the expected saving was about 2 s per new shape (450 round trips of median 4.65 ms replaced by 3 batched requests of about 20-30 ms each, plus the remaining build-time queries, about 0.1-0.15 s).
- **Release:** in `potluck-llama-v0.4.1` (`128216897`), merged by `128216897`.
- **Measured effect:** on 2026-12-10, the same cluster, a hand-started host `llama-server` at `e4f28225a` against the live `cd0148a68`, same workers: time to first token of "Say hi" (first request after load) 8.17 to 2.30 s, a 24-token chat 4.12 to 2.20 s, a 15-token append to a cached 1.1k prompt 4.28 to 2.36 s, a 1.1k prompt 10.07 to 8.04 s; long prefill and decode unchanged; load 96 to 62 s. Output byte-identical to live in every case, tool-call arguments included.

## 11. Graph inputs sent as deltas against the previous upload (2026-12-10, `6dbd12f17`, `ab75396e6`, `c961d0e7d`, release `potluck-llama-v0.4.2`)

- **What Potluck needed:** less wire time per decoded token at long contexts. On 2026-12-10, Qwen4 35B-A3B on three PS5 workers and a CUDA host sent each worker about 13 input tensors per token. Three of them grow with the context: the QSA pool member lists `pool_idxs` (I32 `[4, n_pool]`), the pool rows `pool_cells` (I32 `[n_pool]`) and the pool mask `pool_mask` (F16 `[n_pool, n_tokens]`), `n_pool` being about `n_kv/4`. At 29.6k tokens that was 229 KiB per worker per token instead of about 70 KiB, about 1.3 ms of 1 GbE per PS5 (about 4 ms per token at 30k, 7 ms at 52k, for three workers).
- **What stock llama.cpp did:** the scheduler copies every graph input in full to every device that reads it, every token. For one sequence decoding, these inputs change in a few bytes per token: a pool completes every 4 tokens (one new entry), the padded tail moves, the mask gains one `0` every 4 tokens.
- **What the fork changed:** `ggml/src/ggml-rpc/ggml-rpc.cpp` only. For tensors flagged as graph inputs, 4 KiB to 1 MiB, the client compares the new bytes with what it last sent to the same region (remote buffer, address, size) and sends `RPC_CMD_SET_TENSOR_DELTA` with only the changed 64-byte blocks (at most 64 runs and half the region, else the whole region). The worker keeps its own copy of each region's last payload, patches it and writes the whole region to the device. The device memory is never trusted to still hold the previous upload, so memory that other tensors or graphs used in between does not matter. A new region, or more than 32 MiB of kept regions (then both sides drop all regions at once), sends the whole region. Regions of a freed buffer are dropped on both sides.
- **Exactness:** the device receives the same bytes as before; only the wire carries less. No compute change.
- **How Potluck uses it:** nothing to set. `GGML_RPC_NO_DELTA=1` on the host turns it off (for an A/B); `GGML_RPC_DELTA_MIN_SIZE=<bytes>` moves the 4 KiB threshold; `GGML_RPC_DELTA_MAX_BYTES=<bytes>` lowers the host's 32 MiB cap (for tests).
- **Compatibility:** a new fork command (26, after `RPC_CMD_FILE_IDENTITY`) and HELLO bit `1 << 4`, which every worker of this build advertises. The protocol stays 11.0.0. A host of this build sends deltas only to workers that advertise the bit; a worker of this build serves older hosts as before. Potluck still requires host and workers of one load from the same build, so both ship together; the worker (`rpc-server`) changes.
- **Memory:** each side keeps at most 32 MiB of regions per connection; for Qwen4 decode about 230 KiB per worker. The worker enforces it on its own: it refuses a region over 1 MiB, a new region past 32 MiB in all, and a patch for a region it does not hold, by closing the connection (the host then aborts on its next send), never by crashing.
- **Ordering:** the host holds its region lock until the request is queued, and over `FREE_BUFFER`, so the worker sees the requests in the order of the host's copies even with several host threads on one endpoint.
- **Review:** an independent review (2026-12-10) found no blocker; its three should-fixes (worker caps, queue under the lock, a test of the drop path) and the layout `static_assert`s are in. Measured on the cluster with the prototype: byte-identical output; decode -4.4 ms per token at 27.6k and -7.7 ms at 52k.
- **Tests:** `set-tensor-delta` (new): two workers behind proxies, `GGML_RPC_DELTA_MIN_SIZE=0` so every input of the test model goes as a delta, prompts of other lengths in between (graphs move their inputs), patches are sent and the output is identical; with `GGML_RPC_DELTA_MAX_BYTES=64` both sides drop all regions again and again (`BASE_DROP`, seen by the proxy) and the output is identical; with `GGML_RPC_NO_DELTA=1` no delta is sent and one request carries more tensor data bytes. `rpc-hello-flags` checks bit `1 << 4`.
- **Commits:** `6dbd12f17` (the change), `69e4d63b3` (this entry), `8629b8473` and `debaef1f7` (test), `ab75396e6` (review fixes: worker caps, queue under the lock, tiny-cap test), `c961d0e7d` (test parser).
- **Release:** `potluck-llama-v0.4.2` (`c961d0e7d`), on top of `potluck-llama-v0.4.1`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `c961d0e7d`: 19 of 19 passed (`set-tensor-delta`: patches in 46 of 84 requests, `BASE_DROP` in 147 of 193 with the 64-byte cap, output identical; one request 64,444 bytes against 121,032 without deltas).
- **Measured effect:** on 2026-12-10, Qwen4 35B-A3B on three PS5 workers and the CUDA host (q8_0, host last), v0.4.2 host and workers against v0.4.1, one load per arm: decode at 27.6k 33.39 to 29.05 ms per token (-4.3 ms), at 51.9k 38.66 to 30.88 ms (-7.8 ms); 24-token chat 24.27 to 24.20 ms and 1.1k 25.95 to 25.34 ms (no change); prefill unchanged (250 tokens/s at 27.6k, 233 at 51.9k). Traced at 27.6k, the host sent 93 KiB per decoded token instead of 538 KiB (-83 %); each worker's input payload fell from 165-181 KiB to about 20-36 KiB. With `GGML_RPC_NO_DELTA=1` the prototype decoded as v0.4.1 (33.21 and 38.28 ms). Output byte-identical to v0.4.1 on all five cases and the tool-call arguments; no cap, refusal or drop line in the worker logs.

## 12. `llama-fit-params --fit-print json`, with the host's lazily read tensors counted apart (2026-12-10, `602c4ba02`, release `potluck-llama-v0.4.3` as of `ecd9fb3b9`; the draft/MTP parts `743dfe82f`, `81cf731b5` on branch `feat/fit-scratch`, for v0.4.4)

- **What Potluck needed:** the placer rewrite asks llama.cpp for each load's memory need instead of estimating it. It already runs `llama-fit-params --fit off --fit-print on`, whose text lines give only model, context and compute per device and for the host. Two gaps: the text has no context sizes, build or device kind, so the scheduler cannot check what was measured; and the `Host` model figure counts tensors that the loader reads lazily from the mapped file as if they were resident. For Qwen4 35B-A3B that is `per_layer_token_embd` (10,987 MiB, read on demand, `llama-model-loader.cpp` `lazy_read`), while the resident part on a host is 0.2-1.1 GB. Potluck charged a fixed allowance for it, from its own reading of the GGUF tensors.
- **What stock llama.cpp did:** the memory breakdown (`llama_get_memory_breakdown`) sums every model context per buffer type. The lazy tensors sit in their own context, but with the plain CPU buffer type, so the breakdown cannot tell them apart. The graph output buffer (logits) is not in the breakdown at all.
- **What the fork changed:** `llama_memory_breakdown_data` gains `model_lazy` (the part of `model` in lazily read contexts, which `llama_model` now records) and `output` (the context's output buffer). Neither is part of `total()`, so `--fit` and the text output are unchanged. `--fit-print json` prints one line with one JSON object, schema `potluck-fit/1`: `build` (`commit`, `number`), `n_ctx`, `n_ctx_train`, `n_batch`, `n_ubatch`, `n_seq_max`, `type_k`, `type_v`, `flash_attn` (as requested), `devices[]` in the model's device order with `index`, `name`, `description`, `kind` (cpu, gpu, igpu, accel, meta), `backend` (RPC, CUDA, Vulkan, ...), `model`, `context`, `compute`, `output` and `self`, and `host` with `model`, `model_resident`, `model_mapped_lazy`, `context`, `compute`, `output` and `self`. Values are MiB, each rounded up. `self` is what stays resident: for the host `model_resident + context + compute + output`. Files: `src/llama-ext.h`, `src/llama-model.*`, `src/llama-context.cpp`, `common/fit.*`, `common/arg.cpp`, `common/common.*`, `tools/fit-params/fit-params.cpp`.
- **Draft and MTP contexts (`743dfe82f`):** `llama-fit-params` now takes the speculative arguments (`--spec-type`, `-md`, `-ngld`, `-devd`, `-ctkd`, `-ctvd`, ...). Before, it refused them, and with `--spec-type draft-mtp` passed to a tool that took it, only the MTP weights (loaded with the main model) were counted, not the draft context. With a draft model or `draft-mtp`, `--fit-print json` measures the draft context as `--fit` does (`common_fit_extra_from_params`, now shared with `common_fit_apply`) and adds `draft: {model, context, compute, output, self}` to every device row and to the host, folded into that row's `self`. An MTP context runs on the main model's weights, so its `draft.model` is 0 and the MTP weights are in the row's `model`. Without speculative arguments there is no `draft` key.
- **How Potluck uses it:** the scheduler's projection pass runs `llama-fit-params ... --fit off --fit-print json` and reads the object instead of the text lines; the host charge uses `model_resident` plus its own allowance for what the lazy tensor touches, and stops reading GGUF tensors for it (placer rewrite, slice B).
- **Compatibility:** no RPC change (protocol 11.0.0, 101 operations); `rpc-server` behaves as before. `--fit-print on` prints the same lines as before.
- **MTP `h_nextn` rows (`81cf731b5`):** an MTP draft makes its target keep the `h_nextn` rows on the output device (`llama_set_embeddings_nextn_dev`, `n_embd_out` x (`n_batch` + `n_seq_max`) f32: 64 MiB for Qwen4 at `n_batch` 2048). That buffer is made after both contexts exist, so no fit pass saw it. `llama_mtp_h_nextn_dev_size()` (`llama-ext.h`) gives its size and device with the speculative code's rule (0 when the MTP heads are chained and the rows stay on the host); the MTP measurement adds it as `draft.output` of that device, `--fit` counts it with the draft's context, and the real context's memory breakdown counts it as output. Checked like-for-like on the OMEN's RTX 5060 (Potluck's CUDA recipe, Qwen4, `-ngl 99 --n-cpu-moe 99`, 32768 context, q8_0, one request each): a real llama-server shows draft KV 43 MiB and compute 261.01 MiB, fit gives 44 and 262, and the MTP weights and target context match; the only miss was `h_nextn` (64.03 MiB). With it, fit says +412 MiB over the load without MTP and nvidia-smi after load says +414. At the first request the GPU use grows by another 106 MiB per context: the backend's run-time scratch (memory pool and cuBLAS workspace, which change 14 now estimates) plus the cuBLAS handle itself (about 66 MiB on the 5060, made at the first matmul, not a ggml buffer and not counted by any fit pass); the target's context does the same without MTP, so a load with MTP needs that much more margin than one without. The same load on the desktop's RTX 2070 SUPER (fork CUDA build `0d6f3e0b3`, the server's own `--fit` projection): projected +412 MiB, nvidia-smi +402 after load and +434 after the first request (the pool grows by about 30 MiB per context there).
- **Tests:** `fit-print-json` (new): a small gemma4 model generated by `test-llama-archs`, whose `per_layer_token_embd` is read lazily with `--lazy-mode on`: `model_mapped_lazy` equals that tensor's size, 0 with `--lazy-mode off`, the host model total is the same both ways; then the test model on one RPC worker: one device row with backend `RPC` and kind `gpu`, and every figure within one MiB above the text form. With a draft model (`-md`, the same file) every row has a `draft` object and its `self` grows by the draft's `self`; without one there is no `draft` key. The `--potluck-only` build now also builds `llama-fit-params` and `test-llama-archs`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `602c4ba02` on the OMEN: 20 of 20 passed. Qwen4 35B-A3B (`Qwen4-35B-A3B-UD-Q4_K_XL`, 131072 context, q8_0 K and V, flash attention on, CPU-only build, no devices): host `model` 27,072 MiB = `model_resident` 16,086 + `model_mapped_lazy` 10,987 (lazy mode auto); with `--lazy-mode off` 27,072 resident and 0 lazy; `context` 1,769, `compute` 549, `output` 1; the text form gives `Host 27071 1768 548`. At `5355c7b33` (with the draft test): 20 of 20 passed. Potluck's own recipe (`deploy/rpc-build.Dockerfile`, CUDA) at `743dfe82f` on the OMEN's RTX 5060, Qwen4 at 131072, q8_0, `-ngl 99`: CUDA0 `model` 22,725, `context` 1,769, `compute` 572; host `model_resident` 273, `model_mapped_lazy` 10,987. With `--spec-type draft-mtp --spec-draft-n-max 2 -ctkd q8_0 -ctvd q8_0`: CUDA0 `model` 23,291 (+566 MTP weights), `context` 1,774, `draft` context 171 and compute 559 (`self` 730); host `draft` compute 54. That is +1,301 MiB on the GPU. A real load on the desktop measured about +1,540 MiB, but that load was split over the desktop and three PS5s, so the two numbers are not for the same load; see the `h_nextn` bullet below for the like-for-like check.

## 13. Five more fused Vulkan ops for Qwen4 decode (2026-12-10, `52b53ffb0` to `c1c2ab7bb`, release `potluck-llama-v0.4.3`)

- **What Potluck needed:** less GPU time per decoded token on the PS5 Vulkan workers. On 2026-12-10 at the production GPU clock (2230 MHz), one PS5 stage of Qwen4 35B-A3B (12 layers) took 4.28 ms of GPU time per token in 609 dispatches (`GGML_VK_PERF_LOGGER=1`). The large mat-vecs already run at memory bandwidth (about 385 GB/s); about 400 of the dispatches are small ops at 2 to 3 µs each.
- **What stock llama.cpp did:** the Vulkan backend already fuses rms_norm+mul, the MoE router top-k, mat-vec-by-id+mul, sigmoid/softplus+mul, ssm_conv+silu, multi-add and the hyper-connection gates for this graph. Left as separate dispatches per layer: the scale and silu after the hyper-connection down mat-vec, the swiglu after each gate/up mat-vec pair (experts and shared expert), the shared expert's sigmoid gate and residual add, the sum over the 8 expert outputs, and the scale after the two delta-net l2 norms.
- **What the fork changed:** `ggml/src/ggml-vulkan` only. Mat-vec results get optional post ops where the shaders store a finished row (`mmv_post` in `mul_mat_vec_base.glsl`), for one token:
  - `MUL_MAT_SCALE_SILU`: mat-vec + scale + view + silu; the scaled vector and the silu of its leading rows are both stored.
  - `MUL_MAT_GLU`, `MUL_MAT_ID_GLU`: the second mat-vec of a gate/up pair reads the other half at its own index and stores the split swiglu.
  - `MUL_MAT_GATE_ADD`: mat-vec, scalar gate mat-vec, sigmoid, mul, add; the gate is dispatched first, then the mat-vec stores `residual + result * sigmoid(gate)`.
  - `MUL_MAT_ID_MUL_SUM`: expert down mat-vec + router weights + 8 views + 7 adds; one workgroup per row loops over the expert slots and stores the weighted sum. It falls back to the old two dispatches where the allocator put the result over the mat-vec's input (5 of 12 layers on the measured stage).
  - `RMS_NORM_SCALE`: the scale factor goes in the unused `param2` of the rms_norm push constants.
  - `GGML_VK_PERF_LOGGER_SEQ=<n>` (`f82d459cb`): the perf logger also prints every nth graph dispatch by dispatch with the node list.
- **Exactness:** the same arithmetic, in one shader instead of several; only the rounding order changes (the expert sum is taken per invocation before the reduction). `test-backend-ops` compares each fused chain with the CPU: quantized weights within the usual 5e-4 NMSE, f32 weights within 1e-10.
- **How Potluck uses it:** nothing to set. Each fusion has an off switch for A/B on the same program: `GGML_VK_DISABLE_FUSION_MAT_VEC_POST`, `_MAT_VEC_GLU`, `_MAT_VEC_GATE_ADD`, `_MOE_SUM`, `_RMS_NORM_SCALE`.
- **Compatibility:** Vulkan backend only; no RPC change. Workers of this build serve a `potluck-llama-v0.4.2` host. The Vulkan `rpc-server` grows from 45.6 to 52.5 MB (more shader variants).
- **Tests:** new `test-backend-ops` cases `MUL_MAT_SCALE_SILU`, `MUL_MAT_GLU`, `MUL_MAT_ID_GLU`, `MUL_MAT_GATE_ADD`, `MOE_DOWN_SUM`, `RMS_NORM_SCALE` (fused and fallback shapes, skipped expert ids, both operand orders). They pass on a PS5 (RADV) and on lavapipe; the mat-vec regression set on the PS5 (`MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_ID_FUSION`, `MUL_MAT_FUSION`, `MOE_REDUCE`, `TOPK_MOE`, `MUL_MAT_ID_SHARED`, `FFN_RESIDUAL_FUSION`) passed 7144 of 7144 at `1ae77b35f`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `c1c2ab7bb`: 19 of 19 passed.
- **Measured effect:** on 2026-12-10, Qwen4 35B-A3B on three PS5 workers at 2230 MHz and the CUDA host (host last, 28/28/28/16, q8_0), workers of `c1c2ab7bb` against the same program with the five fusions switched off and against `potluck-llama-v0.4.2`, host v0.4.2 in every arm. GPU time per decode graph on one 12-layer stage: 4.28 to 4.00 ms (-6.5 %), 609 to 488 dispatches. Decode on short prompts, median gap between tokens, 4 loads fused and 5 unfused: 19.05 to 18.31 ms per token (-0.74 ms, -3.9 %; loads differ by about 0.15 ms). One load per arm at depth: 21.04 to 20.27 ms at 27.6k, 21.99 to 21.64 ms at 51.9k. Prefill unchanged (261 tokens/s at 27.6k). With the fusions off the greedy text is byte-identical to v0.4.2; with them on it differs from the first tokens on (coherent, the tool call parses), as after change 9.
- **Release:** `potluck-llama-v0.4.3` (`a335cea85`), together with change 12 as of `ecd9fb3b9`; live in Potluck v114 since 2026-12-10 20:49 UTC. Before it: a quality check on a cached 26.7k-token document (20 of 20 answers and 10 of 10 tool calls; v0.4.2 workers 20 of 20 and 9 of 10) and a hand run of the release programs. Through Potluck after the switch: Qwen4 50.8 tokens/s on 1.1k prompts (48.0 on v0.4.2), 44.5 at 27.6k (43.8), 41.2 at 51.9k (39.7).
- **Open:** the expert sum falls back on 5 of 12 layers of the measured stage; a second round (delta-net state stored in place and two smaller items) is on branch `perf/vk-moe-fusion-2`.

## 14. Run-time scratch per backend: reported by the real context, estimated by the fit pass (2026-12-10, `df4dbb522`, `fd4990884`, `f35417c92`, `d6e51c20a`, branch `feat/fit-scratch`, release `potluck-llama-v0.4.4`)

- **What Potluck needed:** fit's projection left out the memory a backend takes while it runs, outside every ggml buffer: the CUDA memory pool and cuBLAS workspace, and Vulkan's `prealloc_x`/`prealloc_y`/`prealloc_split_k`/`prealloc_add_rms_partials` and sync staging buffers. On a PS5 the Vulkan part grows with the context (flash attention dequantizes the whole K and V into `prealloc_x`: 4 KiB per KV cell for qwen3.8 q8_0, 256 MiB at 64k), per backend that runs attention.
- **What the fork changed:** both backends export `ggml_backend_get_scratch_size` (what the backend holds now) and `ggml_backend_graph_scratch_estimate` (what it will hold after running the given nodes). `llama_memory_breakdown_data` gains `scratch`, not part of `total()`: a real context reports the backend's held scratch, a fit pass (no-alloc model) reports the estimate, taken from the final pp reserve graph split by backend (`llama_context::scratch_estimate`). The text breakdown prints `scratch <buft> = X MiB` lines after the table, which is unchanged. `--fit-print json` adds `scratch` to each device row and its `draft` object (not folded into `self`). Vulkan: the estimate runs each flash-attention node through `ggml_vk_flash_attn` in a probe mode that stops before recording and keeps the largest K/V dequant size. CUDA: the cuBLAS workspace (32 MiB from Hopper on, 4 below) plus the pool's high-water mark, which is the largest single matmul's need following `ggml_cuda_mul_mat`'s kernel choice (cuBLAS converts src0/src1, and an f16/bf16 dst, to its compute type; MMQ quantizes src1 to q8_1; MMVQ, MMVF and MMF take nothing), rounded to VMM granules. With `GGML_SCRATCH_LOG=1` both backends log each op that grows their scratch.
- **`llama-fit-params` output limits (`d6e51c20a`):** it left `n_outputs_max` at `n_batch`, so its pp graph kept logits for the whole ubatch, while llama-server sizes outputs with `server_output_limits` (the sampled positions plus the draft's). Qwen4 at `-ub 512`: fit-params said CUDA0 compute 520 MiB, the server 285. fit-params now applies the server's limits (not for embedding or pooling runs) and resolves `-np -1` to 4 slots with a unified KV as the server does. The server's own `--fit` was already right.
- **Not estimated, and why:** the cuBLAS handle (about 66 MiB per context on the 5060; it is library state made by `cublasCreate`, its size is not exposed); RPC workers' scratch (a worker's Vulkan backend grows the same way as the host's, 60.85 MiB at 15.3k cells on .103, but the client has no estimate call for a remote backend; a new RPC command would do it); process memory of llama-server on a PS5 (RSS 217 -> 759 MiB base, 237 -> 897 MiB MTP over one 15k request: mapped program, lazily touched CPU buffers).
- **Checked:** OMEN RTX 5060, Potluck's CUDA recipe, Qwen4 35B-A3B `-ngl 99 --n-cpu-moe 99 -c 16384` q8_0, one 15.2k-token request: real scratch held after the run 72.00 MiB on the target (workspace 32 + pool 40, from an f16 4 x 1 x 8192 matmul on the cuBLAS path) and 42 on the MTP draft context; the estimate is 72 and 42. fit-params compute 285 and draft compute 262 against the server's 284.90 and 261.01. PS5s, fork Vulkan build `fd4990884`, qwen3.8-27B Q4_K_M `-c 16384` q8_0, host .122 plus one RPC worker .103, the same request: estimate 64 MiB on Vulkan0 for the target and for the MTP draft; real 60.85 at exit for each (60 MiB dequant at 15,360 cells + 0.85 split_k; at the full 16,384 cells it would be 64.85). The host's MemAvailable drop after the request against the server's own projection plus scratch: base 8,931 MiB real vs 8,948 projected; MTP 9,733 vs 9,711.

## 15. Vulkan fusion round 2: delta-net state stored in place (2026-12-10, `ddcaf8c7c`, `ca79a0834`, branch `perf/vk-moe-fusion-2`, release `potluck-llama-v0.4.4`)

- **What Potluck needed:** more of the same as change 13. After it, one PS5 stage of Qwen4 (12 layers) took 4.00 ms of GPU time per token; the delta net and the 2 MB copy of its new state into the recurrent cache were 227 µs of that.
- **What the fork changed:** `ggml/src/ggml-vulkan` only.
  - `GATED_DELTA_NET_STATE_CPY`: the delta net writes its new state into the recurrent cache itself (a second output binding; in place when the cache is also the state input). Plain shader, up to 63 tokens, one state slot, no replay.
  - `RMS_NORM_MUL` is kept when `RMS_NORM_MUL_ROPE` fails the overlap check (before, both fusions were lost).
  - The expert sum of change 13 stages its input when the allocator put the result over the mat-vec's input: 8 of 12 layers fuse instead of 7.
- **Exactness:** the delta-net change stores the same values. The other two change the rounding order only.
- **How Potluck uses it:** nothing to set. Off switch: `GGML_VK_DISABLE_FUSION_GDN_STATE_CPY`.
- **Compatibility:** Vulkan backend only; no RPC change. Workers of this build serve a `potluck-llama-v0.4.3` host.
- **Tests:** on a PS5 (RADV) and lavapipe: `GATED_DELTA_NET_CACHE_FUSION` 12 of 12 with four new in-place cases, `GATED_DELTA_NET` 98 of 98, `MOE_DOWN_SUM` 35 of 35 also with `GGML_VK_TEST_MOE_SUM_STAGE_INPUT=1`, `RMS_NORM_MUL_ROPE` 478 of 478 also with `GGML_VK_TEST_ROPE_FUSION_OVERLAP=1`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `ca79a0834`: 19 of 19 passed.
- **Measured effect:** GPU time per decode graph on the stage 4.00 to 3.87 ms (-3.3 %), 488 to 472 dispatches. End to end on Qwen4 (three PS5 workers at 2230 MHz, CUDA host last, host and baseline workers v0.4.3), four loads per arm: 18.34 to 18.13 ms per token (-0.20 ms, -1.1 %). Quality check on a cached 26.7k-token document: 20 of 20 answers and 10 of 10 tool calls.
- **Open:** four q6_K layers of the stage still take the two-dispatch expert sum, for a reason not found.

## 16. `--checkpoint-near-min-step N`: one context checkpoint per short append instead of three (2026-12-10, `950f263de`, release `potluck-llama-v0.4.4`)

- **What Potluck needed:** a shorter time to first token for agent traffic. In 2,134 agent-style Qwen3.6 requests from production host logs, context checkpoints were 37 % of the prompt time: for a recurrent model each one copies the recurrent state (63 MiB for Qwen4 and Qwen3.6, 150 MiB for Qwen3.8) from the devices to the host, 0.46 to 0.58 s over 1 GbE for the RPC share.
- **What stock llama.cpp did:** a request that appends a few tokens to a cached prompt makes three checkpoints: where the new tokens start, one batch later, and 4 tokens before the end. `--ctx-checkpoints` only caps how many are kept; `--checkpoint-min-step` only spaces the ones inside a long prompt.
- **What the fork changed:** `tools/server/server-context.cpp`, `common/`. With `--checkpoint-near-min-step N` (env `LLAMA_ARG_CHECKPOINT_NEAR_MIN_STEP`, default 0 = off), a checkpoint before the final batch is skipped while the previous checkpoint is at most N tokens back. The checkpoint at the end of the prompt is always made.
- **How Potluck uses it:** `--checkpoint-near-min-step 2048` for every profile.
- **Compatibility:** host only; no RPC or worker change. Off by default.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `950f263de`: 20 of 20 passed. A five-turn conversation with two forced divergences on the CPU: creates per request 3, 3, 3, 3, 3 without the flag and 2, 1, 1, 1, 1 with it; the same tokens evaluated, the same restore targets, identical text.
- **Measured effect:** see change 17 (the middle column of its table).

## 17. Context checkpoints kept on the devices: `--ctx-checkpoints-device N` (2026-12-10, `bf9798162` to `117cc2915`, branch `perf/ckpt-on-device`, release `potluck-llama-v0.4.4`)

- **What Potluck needed:** the rest of the checkpoint cost of change 16 gone: the one checkpoint left per request still crossed the network, and so did every restore.
- **What stock llama.cpp did:** it has a device path for sequence state (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`: the tensors are copied into device buffers, the host keeps the metadata), but it holds one copy per sequence and the server does not use it. Its writer did not check the buffer allocation.
- **What the fork changed:**
  - `llama_state_seq_get_data_dev(ctx, dst, size, seq_id, flags, key)` stores the device copy under a caller-chosen key, so several states of one sequence exist side by side; `llama_state_seq_free_dev(ctx, key)` frees one. A failed device allocation now fails the save instead of going unnoticed.
  - The server keeps the newest N checkpoints of a slot on the devices (`--ctx-checkpoints-device N`, env `LLAMA_ARG_CTX_CHECKPOINTS_DEVICE`, default 0 = all on the host). When a new one needs room, the oldest device-held one is dropped. A checkpoint more than `--checkpoint-min-step` tokens past the last host-held one (or the prompt start) is still copied to the host, so a restore that reaches past the device-held ones re-reads at most that much.
  - Device buffers are reused: device memory is N x slots copies after warm-up. If the device save fails, the checkpoint is made on the host and a warning is logged. Device-held checkpoints are left out of slot save files and of the host prompt cache (`--cache-ram`).
- **Why no RPC change:** two tensors on the same endpoint are copied with `RPC_CMD_COPY_TENSOR` inside the worker, also for ranges (views); Vulkan copies buffer to buffer. Workers of `potluck-llama-v0.4.3` already do it.
- **Memory on a device, per checkpoint:** the model's checkpoint size times the share of its recurrent layers on that device. Qwen4 35B-A3B with 28/28/28/16: 18.8 to 19.1 MiB on each PS5, 6.3 MiB on the host GPU. A consumer has to count N x slots of these per device.
- **How Potluck uses it:** `--ctx-checkpoints-device 2` as one fleet-wide setting, together with change 16. In 130 production host logs, none of 520 restores reached past the newest request-end checkpoint except 66 to a checkpoint at the very start of the prompt.
- **Compatibility:** host only. With a worker that refuses the copy, the host copies through itself (as slow as before). Off by default.
- **Tests:** `test-llama-context` case `dev_keys` (two keys, restore in both orders, key reuse, a freed key is refused): 152 of the 156 generated models pass, 4 are skipped (diffusion models), on the CPU and on lavapipe; also through a lavapipe `rpc-server`. Server conversation tests on the CPU and with a loopback `rpc-server`, text compared with the unflagged build: divergences, a slot saved to the prompt cache and restored, a worker that refuses every copy, a worker that refuses allocations. The two failing workers use `rpc-server` test hooks that exist only in a build with `-DGGML_RPC_TEST_HOOKS=ON` (off in release builds).
- **Checked:** `.github/potluck/test.sh --potluck-only` at `c00fd3daf`: 20 of 20 passed.
- **Measured effect:** on 2026-12-10, PS5 GPUs at 2230 MHz, a 15.7k-token cached prefix, one load per arm, one host program for all arms, `potluck-llama-v0.4.3` workers. Text identical in every turn.

  | time to first token | without the flags | change 16 | changes 16 and 17, N = 2 |
  |---|---|---|---|
  | Qwen4, three PS5 workers and the CUDA host: short append, median of 6 | 2.25 s | 1.13 s | 0.60 s |
  | Qwen4: 1.5k-token append | 7.93 s | 6.78 s | 6.24 s |
  | Qwen4: edited reply (a restore) | 2.77 s | 1.62 s | 0.63 s |
  | Qwen3.6, PS5 host and two PS5 workers: short append, median of 6 | 1.78 s | 0.85 s | 0.39 s |
  | Qwen3.6: 1.5k-token append | 5.86 s | 4.71 s | 4.26 s |
  | Qwen3.6: edited reply (a restore) | 2.38 s | 1.42 s | 0.55 s |

  One checkpoint: 553 ms over the network, 22 ms on the devices (Qwen4). Five loads and unloads against workers that stayed up: no growth in worker memory.
- **Release:** `potluck-llama-v0.4.4` (`db83191c4`), with changes 14 to 16 and the draft/MTP parts of change 12; live in Potluck v115 since 2026-12-11 01:51 UTC. Potluck passes `--checkpoint-near-min-step 2048 --ctx-checkpoints-device 2` for every profile; five profiles whose tightest device has no room for the two copies keep `--ctx-checkpoints-device 0`. Through Potluck after the switch: Qwen4 decode 50.8 tokens/s on 1.1k prompts and 45.1 at 27.6k (50.8 and 44.5 on v0.4.3), the server's prefill figure on 1.1k prompts 286 tokens/s (188, because the prompt time no longer holds three state copies); Qwen3.6 on a console host 70.8 and 57.3 (69.8 and 56.5), prefill 521 (373); Qwen3.8 27B 18.2 (18.0), prefill 142 (114). Measured per checkpoint on a device: 53 MiB per worker for Qwen3.8 27B on three consoles, 320 MiB for gemma-4-12b at 16k on one (the whole window).
- **Open:** a conversation that returns from the host prompt cache has no device-held checkpoints, so an edit right after the return re-reads the prompt. A worker keeps about 65 MB after its first load and unload, with or without this change.

## 18. Faster MoE expert mat-vecs on AMD RDNA (Vulkan) (2026-12-11, `4fd24aebd`, `0296cbc60`, `91f8a6a8e`, release `potluck-llama-v0.4.5`)

- **What Potluck needed:** faster decode of the MoE models on the consoles. Profiles of Qwen4 and Qwen3.6 workers showed the experts' down projection (2048 rows of 512 weights, 8 of 256 experts per token) well below the PS5's memory bandwidth: q6_K at 210 GB/s, iq4_xs at 184.
- **What stock llama.cpp did:**
  - The q6_K mat-vec copies each super-block's 16 scales into shared memory with two barriers per row.
  - On AMD RDNA a K-quant or iq4_xs mat-vec workgroup (one subgroup of 32) takes 2 (K-quants) or 4 (iq4_xs) rows. A down row of 512 weights is two super-blocks, so one workgroup reads only about 0.8 KB before its reduction, and launch and reduction dominate.
- **What the fork changed:**
  - The q6_K mat-vec reads its 4 scales per thread directly from the block (4 16-bit loads) and drops the shared memory and barriers. All q6_K mat-vecs use it (dense and MUL_MAT_ID).
  - MUL_MAT_ID mat-vecs of q4_K, q5_K, q6_K and iq4_xs with rows of at most 2 super-blocks (k <= 512) use a second pipeline with twice the rows per workgroup. Chosen by shape. Created only on AMD devices other than GCN (GCN already uses 4 rows). A sweep of 1, 2, 4 and 8 rows (q4_K/q5_K/q6_K; iq types twice that) found 2x best at k = 512 and the default best at k = 2048.
- **How Potluck uses it:** always on the consoles, once a release carries it; no setting.
- **Compatibility:** Vulkan backend only. No wire or file format change; a worker with this change works with any host of the same protocol.
- **Tests:** `test-backend-ops` eval cases for the short-row path: the production down shape (256 experts, 8 used, one token), a row count that is not a multiple of the rows per workgroup, 1 super-block rows, 2 tokens, the weighted expert sum (`MOE_DOWN_SUM`) and gate+up+swiglu at the same width, for each of the four types. Perf cases at the Qwen4/Qwen3.6 decode shapes. On a PS5 (RADV GFX1013) against the CPU: `MUL_MAT_ID` 1530 of 1530, `MOE_DOWN_SUM` 39 of 39, `MUL_MAT_FUSION` 1958 of 1958, `MUL_MAT` q6_K 63 of 63 (base `32f125c7b`: the same suites pass). The short-row pipeline is only created on AMD RDNA, so lavapipe and the CPU-only `test.sh` do not run it; the check is a run of `test-backend-ops test -b Vulkan0 -o MUL_MAT_ID` (and the other three) on a console.
- **Measured effect:** 2026-12-11, PS5 GPU clock pinned at 2230 MHz.

  | `test-backend-ops perf`, one PS5 | base | this change |
  |---|---|---|
  | q6_K down 2048x512, 8 of 256 experts | 32.74 us (210 GB/s) | 24.53 us (281 GB/s) |
  | q5_K down | 22.33 us | 20.92 us |
  | iq4_xs down | 24.27 us | 20.90 us |
  | q4_K / q5_K / iq3_s gate 512x2048 | 15.7 / 18.1 / 18.2 us | unchanged |

  Qwen4 decode, PS5 host and two PS5 workers (host and workers on the same build), two pairs in reversed order, text byte-identical in all 4 prompts: decode gap median after a 1.1k prompt 18.90 / 18.92 ms to 18.62 / 18.60 ms (52.9 to 53.7 tok/s), after a 27.6k prompt 21.51 / 21.57 ms to 20.35 / 20.36 ms (46.4 to 49.1 tok/s). Prefill unchanged. The gain at 27.6k is larger than in production because on a PS5 host the host's q6_K output layer also runs on Vulkan and takes the q6_K change; a CUDA host does not.
- **Not taken:** the fused weighted expert sum (`MOE_DOWN_SUM`) keeps the default rows per workgroup (`91f8a6a8e`): there the fewer workgroups cost more than they save.
- **Production shape and QA:** see the release `potluck-llama-v0.4.5` results under Measured results.
- **Open:** the expert gate+up pair still takes two dispatches (about 30 us per stage left by microbenchmark).

## 19. KV cells padded to 1024 instead of 256 (2026-12-11, `48b8a076d`, `78c84760c`, release `potluck-llama-v0.4.5`)

- **What Potluck needed:** fewer graph rebuilds during decode. A rebuilt graph is sent whole to every RPC worker (77 to 143 ms per rebuild seen on Qwen4); with a reused graph the host sends only `GRAPH_RECOMPUTE` and the changed inputs.
- **What stock llama.cpp did:** the cells a graph attends to (`n_kv`) are the used cells rounded up to a multiple of 256, so the graph changes shape, and is rebuilt, every 256 tokens of a conversation.
- **What the fork changed:** the multiple is 1024 (`LLAMA_KV_N_PAD` in `src/llama-kv-cache.h`, used by `get_n_kv` and `get_n_kv_slices`). The k-pool indexer of the hybrid indexer cache (Qwen4's QSA layers, glm5-next) pads its pool count to the same number of cells (at least 64 pools); it padded to 64 pools, which with Qwen4's 4-cell pools changed the graph every 256 tokens on its own (seen on the PS5s: with only `n_kv` padded, one rebuild of about 120 ms was left at every 256 tokens instead of two). The extra cells are masked with `-inf` as before, so the output is unchanged; on a top-k sparse layer the top-k mask is added to the cache mask, so a padded cell stays masked even if picked. Cost: each extra cell is read once per token per attention layer, at most 768 more cells (Qwen4: about 10.6 KiB per cell over its 10 attention layers, so at most about 8 MB per token across all devices, and nothing from 4096 cells on where the sparse gather takes over). Compute buffers are sized for the full context already, so memory does not change.
- **How Potluck uses it:** always; no setting.
- **Compatibility:** host only; no RPC change.
- **Tests:** potluck case `kv-pad-graph-reuse`: one worker behind the counting proxy, `-c 2048`; a 700-token decode sends no more `GRAPH_COMPUTE` than a 200-token one (with 256 it sends at least 2 more), and at least 690 `GRAPH_RECOMPUTE`.
- **Checked:** `.github/potluck/test.sh --potluck-only` at `48b8a076d`: 21 of 21 passed; the same with the padding set back to 256: `kv-pad-graph-reuse` fails (4 whole graphs for 700 tokens against 2 for 200).
- **Measured effect (n_kv padding alone, `48b8a076d`, before the k-pool part):** 2026-12-11, Qwen4 on a PS5 host and two PS5 workers, clocks pinned at 2230 MHz, 4 loads per arm, 600-token outputs. Mean decode time per token after a 31-token prompt 19.93 to 19.56 ms, after a 1.1k prompt 19.85 to 19.38 ms; medians unchanged. Rebuilds of about 120 ms each: 2 at every 256 tokens before, 1 after (the k-pool one, fixed in `78c84760c`).
- **Measured effect (with the k-pool part, `f67a1e028`, which also carries change 20):** same setup, 4 loads per arm against `48b8a076d`: mean decode time per token after a 31-token prompt 19.60 to 19.00 ms, after a 1.1k prompt 19.43 to 18.81 ms. The rebuild stalls at tokens 211 and 467 (31-token prompt) and 167 and 423 (1.1k prompt) are gone.

## 20. Devices asked about a new graph at the same time (2026-12-11, `f67a1e028`, release `potluck-llama-v0.4.5`)

- **What Potluck needed:** shorter graph rebuilds. A Qwen4 rebuild on a PS5 host with two PS5 workers took about 130 ms, of it 49 ms for the two workers' `SUPPORTS_OP` answers (2.31 MiB request and about 22 ms of checking on each worker), asked one after the other.
- **What the fork changed:** `llama_graph_preprocess` (the fork's per-device preprocessing of a freshly built graph, change 11's batched `SUPPORTS_OP`) calls every device on its own thread and waits for all. The RPC client already queues each endpoint's requests through its own dispatcher, and the answers go into per-device caches under their own locks.
- **Expected effect:** about -25 ms per new graph shape with two RPC workers (the slower worker's time instead of the sum); new shapes come at the start of each request (prompt length) and, before change 19, every 256 tokens.
- **Tests:** the potluck case `rpc-supports-op-batched` (unchanged) covers the batched answers.
- **Checked:** `.github/potluck/test.sh` and the fork CI pass at `f67a1e028`. Measured only together with change 19's k-pool part (see there); no separate trace of a rebuild.

## 21. Legacy-quant mat-vecs on AMD without integer dot: B loaded once, q8_0 two rows per workgroup from 2 columns (2026-12-11, `ee2039030`, `916b176ed`, release `potluck-llama-v0.4.6`)

- **What Potluck needed:** a faster MTP verify step on the consoles. With MTP (one draft token) every decode step multiplies the weights by 2 columns, and the Qwen4 workers' q8_0 dense mat-vecs at 2 columns took 3.01 ms per verify graph per PS5 (perf logger), against 1.5x the 1-column time expected from the extra arithmetic alone.
- **What stock llama.cpp did:** without integer dot products (the PS5's RDNA GPU has none) B stays f32, and the `K_PER_ITER` 8 path of the legacy-quant mat-vec fetched each column's B values again for every row of the workgroup. At 2 columns or more the kernel is bound by these B loads, not by the weights.
- **What the fork changed:**
  - The mat-vec of legacy quants loads B once per workgroup row block and reuses it for every row (`ee2039030`), so more rows per workgroup cut B traffic instead of repeating it.
  - q8_0 takes 2 rows per workgroup from 2 columns on, on AMD devices other than GCN (`916b176ed`); 1 column keeps 1 row (2 rows cost 1-2% there). A choice by device capability; no setting.
- **How Potluck uses it:** always on the consoles, once a release carries it; no setting. The gain is on the MTP verify path; without MTP the change is neutral to slightly positive.
- **Compatibility:** Vulkan backend only. No wire or file format change.
- **Tests:** `test-backend-ops` perf cases for q8_0/bf16/f32 dense decode shapes at 1, 2 and 4 columns and MUL_MAT_ID at 2 and 4. On a PS5 (RADV GFX1013) the `MUL_MAT` eval suite passes 502 of 502 at 1, 2 and 4 rows per workgroup.
- **Measured effect:** 2026-12-11, PS5 GPU clock pinned at 2230 MHz, `test-backend-ops perf`, q8_0, us per op at 1 / 2 / 4 columns, 1 row to 2 rows per workgroup:

  | Shape | 1 row | 2 rows |
  |---|---|---|
  | 12288x2048 | 70.2 / 85.8 / 147.0 | 71.1 / 75.1 / 99.1 |
  | 8192x2048 | 47.3 / 56.7 / 98.1 | 48.3 / 50.8 / 66.5 |
  | 2048x4096 | 27.5 / 31.1 / 50.7 | 27.3 / 29.3 / 34.7 |

  Production shape: see the release `potluck-llama-v0.4.6` results under Measured results.

## 22. Fused mat-vec chains for a few result vectors (MTP verify batch) (2026-12-11, `49df9964a`, release `potluck-llama-v0.4.6`)

- **What Potluck needed:** the same fused decode ops at 2 columns as at 1. The fused chains of change 13 (scale+silu, gate+add, dense GLU, MUL_MAT_ID with its weight multiply, and the MoE weighted sum) only fused for one token, so a 2-token MTP verify step ran them as separate SCALE, SILU, SIGMOID, MUL, ADD and GLU dispatches (about +0.38 ms per step on a PS5 worker).
- **What the fork changed:** the chains fuse up to `mul_mat_vec_max_cols` columns. The post-op takes the result column (one gate per column; the silu output is `[post_rows, n]`); the MUL_MAT_ID scale and sum weights are indexed by slot + token * n_used; `ggml_vk_mul_mat_is_plain_mat_vec` accepts several columns and the MoE sum views may be `[rows, n_tokens]`. The perf logger names the MUL_MAT_ID vec path correctly at 2 to 8 tokens.
- **How Potluck uses it:** always on the consoles with MTP; no setting.
- **Compatibility:** Vulkan backend only. No wire or file format change.
- **Tests:** eval cases at 2 tokens for each chain. On a PS5: GLU 70, ID_GLU 56, GATE_ADD 70, SCALE_SILU 42, MOE_DOWN_SUM 60, ID_FUSION 14, FUSION 1958, MUL_MAT_ID 1530, MUL_MAT 2934, all passing. Perf cases for the chains at 1 and 2 tokens at the production shapes (`e8274659b`).
- **Measured effect:** 2026-12-11, one PS5, clock pinned, fused against `GGML_VK_DISABLE_FUSION`, perf logger average per 1000 graphs, 3 rounds: at 2 tokens the MoE weighted sum saves 2.8 us (q5_K) / 2.5 us (q6_K), gate+add 2.5 us, scale+silu 4.9 us; dense and expert GLU within noise. End to end it was checked only as "not slower" (see Measured results); the expected gain is about 0.15 ms per token.

## 24. Recurrent rollback window sized from every drafter, drafts cut to it (ngram-mod without checkpoints) (2026-12-14, `37b26d157`, release `potluck-llama-v0.4.7`)

Number 23 is taken by the unreleased branch `perf/mtp-dft-graph-resplit`.

- **What Potluck needed:** ngram-mod drafts on Qwen4 without the 63 MiB recurrent-state checkpoint per verify step. `common_params_speculative::need_n_rs_seq()` returned a window only for model drafters, so with `--spec-type ngram-mod` the target had `n_rs_seq = 0` and every draft took a host checkpoint (`RPC_CMD_GET_TENSOR` of the PS5s' recurrent state, about 48-51 MiB over the host's 1 GbE, 0.46-0.58 s per verify step, plus a `SET_TENSOR` restore and an extra forward pass per rejection); stacked as `ngram-mod,draft-mtp` the window was MTP's 1, so every ngram draft of 2 or more tokens did the same. Measured in `potluck-notes/ngram-mod-test.md`: 2.9 to 9.6 times slower on the repetition prompts at 90-99 % acceptance. Design: `potluck-notes/draft-checkpoint-fix-design.md`, option (c-replay).
- **What the fork changed:**
  - `need_n_rs_seq()` is out of line (`common/common.cpp`) and returns `common_speculative_n_max(params)` (the longest draft over every configured type: model drafters, ngram-simple/map/mod, ngram-cache) whenever any type is set, clamped to `LLAMA_SPEC_RS_SEQ_MAX` = 32 (one info line when the clamp bites; ngram-mod's default n_max is 64). MTP's own `draft.n_max` is untouched; only the window grows. Architectures without rollback support are still clamped to 0 by `llama_context`.
  - `common_context_cap_draft()`: on a context of type `RS` the server cuts `n_draft_max` to `llama_n_rs_seq` (target, and draft context when it is `RS`) before drafting, so a draft never overruns the window; the checkpoint code stays for `FULL` contexts.
  - ngram-mod looks up no further than the cut (but still asks for `n_min` matching tokens) and records the cut length as drafted, so its low-acceptance reset is not fooled by tokens that were never verified.
  - Counters in the slot timings when anything was drafted: `draft_ckpt_n`, `draft_ckpt_restore`, `draft_ckpt_bytes` (checkpoint bytes saved plus restored); also in the slot's end-of-task log line, with the window. Start-up logs `speculative drafts are rolled back in place, up to N tokens per draft`.
- **How Potluck uses it:** through a profile's `--spec-type ngram-mod[,draft-mtp] --spec-ngram-mod-n-max N --spec-ngram-mod-n-min M`; no new flag. The fit pass reads the same context parameters, so its projection includes the larger pending-input buffers (Qwen4 at window 16: about +11 MiB per PS5, +5.7 MiB on the host GPU, estimated).
- **Compatibility:** host-only. No RPC wire, file or kernel change; v0.4.6 workers serve it, though the same-build rule still means a matching worker build. The timings JSON gains three keys. For architectures that roll back with snapshot planes instead of replay (DEEPSEEK4, NEMOTRON_H, LFM2/LFM3, INKLING2) an n-gram drafter now also allocates `1 + window` recurrent planes (up to 33 with the default ngram-mod n_max); MTP on them was already sized this way. Context checkpoints carry the pending rows, so they grow with the window (Qwen4 at 16: about 66 to 92 MiB, estimated).
- **Lossless:** the replay runs the same per-token arithmetic on the same stored inputs as the verify pass; the rollback itself is host bookkeeping (`rs_pend -= n`). On CPU the output at temperature 0 is identical with and without ngram-mod (test below). On GPUs the usual caveat of any batched verify applies (n > 1 rows go through other mat-mul paths), so the cluster QA gate stays.
- **Tests:** `test-spec-rs-window` (label `potluck`, no model): window sizing per drafter mix, the clamp, the cap per seq-rm type, ngram-mod's cut. `test-llama-archs` `check_draft_rollback` now runs at windows 2, 8 and 16 with partial acceptance (k random in [0, d]; accepted drafts are true tokens, their logits checked too), for `qwen35moe` as well as `qwen4exp` and `glm5_next`; plus `check_draft_accept_exact` on CPU: accept all 8 drafts, decode one more token, logits `memcmp`-equal between `n_rs_seq = 8` and `0`. Potluck case `spec-ngram-replay`: a generated qwen35moe model through one loopback RPC worker, ngram-mod 8/2 against no speculation at temperature 0: identical tokens, drafts accepted, `draft_ckpt_n = 0`, fewer graphs, bytes back from the worker within the plain decode's level.
- **Measured effect:** measured after the release, in production shape; see `potluck-notes/v047-ngram-release.md`. Expected (design, estimated): edit 76 to about 120 tok/s, docstring 74 to about 100, others unchanged.

## Measured results

These are measurements on the fork's authors' own cluster and network, not general benchmarks. Other hardware or networks will give different numbers.

### Release `potluck-llama-v0.4.6` (changes 21 and 22) in production shape

Test setup: 2026-12-11, Qwen4 at 128k split over a desktop host with a CUDA GPU (`f67a1e028`, CUDA code identical to v0.4.6) and two PS5 workers (layer shares 0.40 / 0.40 / 0.20), temperature 1.0, top-k 20, MTP with 1 draft token. Only the workers' build changes.

| Decode ms per token (median) | v0.4.5 workers | change 21 workers | v0.4.6 workers |
|---|---|---|---|
| chat, 128 tokens | 15.56 | 15.29 | 15.36 |
| code, 1k prompt | 15.68 | 15.36 | 15.07 |
| chat, 24 tokens | 15.48 | 15.44 | 15.32 |
| edit | 14.01 | 13.65 | 13.35 |
| tool call | 15.14 | 14.87 | 14.48 |
| after a 27.6k prompt | 18.88 | 18.82 | 16.84 |

- The first two columns are one session, medians of 4 loads each. The v0.4.6 column is a later session, medians of loads 2-4, after the consoles had been restarted onto `kho=off`; a v0.4.5 load in that later session measured equal or slower than in the first, so the later session was not a faster cluster. Most of the 27.6k gain in the v0.4.6 column is one KV-padding pause fewer in that run, not the chains.
- Without MTP (1 load each): change 21 decode equal or 1 to 4% faster than v0.4.5; prefill equal at 1.1k, 0.7k and 27.6k.
- Perf logger, change 21: q8_0 `MUL_MAT_VEC` at 2 columns 3.01 to 2.80 ms per verify graph (-7%) on each PS5. Draft acceptance identical in all arms.

QA on v0.4.6 workers (`e8274659b`, v0.4.5 CUDA host, same split): without MTP 20 of 20 and 10 of 10; with MTP 20 of 20 and 10 of 10; tool calls identical between the two, one answer worded differently (both correct); no error or fallback lines in either host log.

### Release `potluck-llama-v0.4.5` (changes 18 to 20) in production shape

Test setup: 2026-12-11, Qwen4 split over a desktop host with a CUDA GPU and two PS5 workers (layer shares 0.40 / 0.40 / 0.20), host and workers on `f67a1e028`, 4 loads per arm, against the build Potluck served that day (the live column).

| Decode tok/s | live | v0.4.5 |
|---|---|---|
| short prompts, no MTP | 50.8 | 57.9 to 58.5 |
| after a 27.6k prompt, no MTP | 45.1 | 48.9 |
| MTP (1 draft token), chat and code | | 62.9 to 63.6 |
| MTP, tool calls and edits | | 70 to 72 |
| MTP, after a 27.6k prompt | | 57.4 |

QA on the same shape (20 questions over an 87 kB document, 10 tool calls): without MTP 20 of 20 and 10 of 10; with MTP (`--spec-type draft-mtp --spec-draft-n-max 1`) 20 of 20 and 10 of 10, every answer and tool call identical to the run without MTP, draft acceptance 1.00; no error or fallback lines in either host log.

### Parallel upload (change 1)

Test setup: one server with a 2.5 GbE wired link to a switch and up to three game consoles as GPU workers with 1 GbE each; stock upstream `0a76757` (the fork's base at that time) against the same commit with change 1 only; validated on 2026-11-19.

| Profile | Stock | Patched | Speed-up |
|---|---|---|---|
| tinyllama (1 worker) | 6.9 s | 6.1 s | noise |
| qwen4b (1 worker) | 27.2 s | 27.3 s | 1.00x |
| gemma12b (1 worker) | 62.3 s | 62.4 s | 1.00x |
| qwen4b (2 workers) | 26.2 s | 15.0 s | 1.75x |
| gemma12b (2 workers) | 62.6 s | 33.6 s | 1.86x |
| devstral24b (2 workers) | 130.7 s | 70.9 s | 1.84x |
| qwen27b (2 workers) | 159.9 s | 87.7 s | 1.82x |
| qwen4b (3 workers) | 28.0 s | 15.5 s | 1.81x |
| gemma12b (3 workers) | 62.4-66.4 s | 28.3-32.2 s | ~2.1x |
| devstral24b (3 workers) | 129.7 s | 57.2 s | 2.27x |
| deepseek-v2-lite (3 workers) | 96.5 s | 41.1 s | 2.35x |
| qwen30b-a3b (3 workers) | 178.6 s | 82.7 s | 2.16x |
| qwen27b (3 workers) | 157.7 s | 71.9 s | 2.19x |
| llama33-70b-q2 (3 workers) | 244.8 s | 114.6 s | 2.14x |
| kimi-dev-72b-iq2s (3 workers) | 252.8 s | 115.3 s | 2.19x |
| qwen25-72b-q2 (3 workers) | 273.2 s | 128.9 s | 2.12x |

How to read it: with one worker there is nothing to parallelise, so there is no gain. With two and three workers every worker receives at the same time, so the upload part of the load shrinks roughly by the number of workers until the server's network link is the limit; the whole load also includes steps that do not shrink. The original measurement notes (not part of this table) record about 97 MB/s per worker and about 290 MB/s in total with three workers on the 2.5 GbE link. Generation speed was the same within noise (1-3%). At temperature 0, fixed seed 42, prompt caching off and the same prompt, the sha256 of the whole response matched stock on all 16 profiles.

### Direct file load (change 3)

Test setup: 2026-11-22, Potluck with `worker_model_dir` on, six game consoles as GPU workers with 1 GbE each, the host program on the server's CPU with no GPU layers, the server on a 5 GbE wired link, a wired switch. The server's link was upgraded from 2.5 GbE between the two tests, so the two tables are not a like-for-like comparison. The model file is stored once on the server and shared read-only to the workers over NFS, by choice, so that no worker has to own a copy. Cold: the model file had been dropped from the page cache before the load; the 3 GB row is Potluck's own verified cold load, which drops it on every worker and on the server. Results on other hardware, networks or with local copies will differ.

| Model | Workers | Cold load | Reload |
|---|---|---|---|
| 3 GB model | 1 | 26.6 s | 1.8 s |
| 26.5 GB model | 6 | 62.5 s | 5.0 s |
| 30B-class model | 2 | about 85 s (cache state not recorded) | - |

Model sizes are approximate; the result files do not record them. The 30B-class figure comes from a later run of the same day that loaded the model and then held a long conversation.

How to read it: on a cold load each worker reads its share from the file server over the network, all at the same time. 26.5 GB in 62.5 s is about 424 MB/s on average across the six workers, counted over the whole load; which link or disk limited it was not measured. A reload is served from each worker's page cache while its share stays cached beside the loaded model; in the same test series, on placements tight enough that part of the cached file was pushed out, reloads took 10 to 40 s.

No same-day comparison against the socket-upload path exists yet, so no speed-up factor is claimed for direct load. The reasoning that needs no measurement: with socket upload the host program sends every byte of the workers' shares on every load (unless the workers keep upstream's `-c` cache); with direct load it sends none of them.

# Part 2: Technical reference

## Upstream base and commits

The fork is merged with upstream commit [`f7c9e791ea1695e3c3ae5912e387d707d37284d3`](https://github.com/ggml-org/llama.cpp/commit/f7c9e791ea1695e3c3ae5912e387d707d37284d3) (2026-12-09), by the merge commits `1493b6c36` (upstream `5e01c729d`) and `3e914fdc2` (upstream `f7c9e791e`), both change 7. The RPC protocol version of this build is 11.0.0, the same as upstream's at that commit. Everything the fork adds to upstream is the difference to that commit:

```sh
git diff f7c9e791ea16..potluck --stat
```

Before change 7 the fork's commits sat on upstream commit [`9a278b02b83d476d7c9758c8c91e32392f896e66`](https://github.com/ggml-org/llama.cpp/commit/9a278b02b83d476d7c9758c8c91e32392f896e66) (2026-11-30), whose protocol version is 10; the carried pull request #32532 raised it to 11.0.0. The fork's commits on that base:

```sh
git log --first-parent 9a278b02b83d..744e2a0ed
```

`potluck` was moved onto that base with a merge commit (`72a990300`) whose first parent is the new line and whose second parent is the previous `potluck` history (the same changes on upstream `0a76757`, protocol 10.0.0), so nothing was force-pushed and the old commits stay reachable. The commit ids in Part 1 for changes 1 to 4 are the original ones from that history. On base `9a278b02b`:

| Original commits | On base `9a278b02b` | What |
|---|---|---|
| `6cff7a968` | `a890dd6e8` | Change 1, parallel upload |
| `74ab8e0d0`, `a01665d30` | `0dbe1ac06`, `9ff6d8b9c` | Change 2, the two loader fixes |
| `4b46c3c8c`, `cb26f3b4d`, `4c2f23594`, `fb295a157`, `03c9c2820` | `ee54d8c49` (one commit) | Changes 3 and 4, direct file load, ported to upstream's reworked RPC request handling |
| (upstream pull request #32532) | `5a6cc43a6` | Carried: `rpc : add SUPPORTS_OP command`; replaced by upstream's `cdaf1d9e8` in change 7 |
| (upstream pull request #29791) | `c9c02787e` | Carried: `vulkan: add fp8 and scaled matmul support`, the pull request's five commits as one; replaced by upstream's `779b413a6` in change 7 |
| (upstream `7dca4a8da`, `74e7f4465`) | `56ebb614b`, `de949da2f` | Change 6, Qwen4, cherry-picked; upstream's own commits since change 7 |

Besides these, the list contains only commits that change CI and documentation: they replace upstream's CI workflows with this fork's release workflow, add [docs/potluck-builds.md](docs/potluck-builds.md), and add and update the README notice, [FORK_CHANGES.md](FORK_CHANGES.md) and this file.

The original eight commits, for reference:

| Commit | Date | Purpose |
|---|---|---|
| `6cff7a968` | 2026-11-18 | Parallel tensor upload to RPC workers (asynchronous sends on the mmap path) |
| `74ab8e0d0` | 2026-11-20 | Loader fix: every non-mmap read is positioned under a mutex (shared file handle race) |
| `a01665d30` | 2026-11-20 | Loader fix: async upload map lookup under the load mutex (mmap path race) |
| `4b46c3c8c` | 2026-11-20 | RPC workers load tensor data from the model file themselves (first version: size check only) |
| `cb26f3b4d` | 2026-11-20 | Direct file load: file identity check, stricter path rules, bounded waits, progress log |
| `4c2f23594` | 2026-11-20 | `llama-server` logs model load progress; greppable file-load timeout token |
| `fb295a157` | 2026-11-20 | Direct file load: required mode, announced load totals, finer progress |
| `03c9c2820` | 2026-11-20 | Optional load digest for direct file load; sanitised client strings in worker logs |

Together the fork's own changes touch seven files: `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama-model.cpp`, `ggml/include/ggml-rpc.h`, `ggml/src/ggml-rpc/ggml-rpc.cpp`, `tools/rpc/rpc-server.cpp` and `tools/server/server-context.cpp`.

Changes 8 to 10 (2026-12-10, release `potluck-llama-v0.4.1`) add one file each and no RPC change: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (change 8), `src/models/qwen4exp.cpp` (change 9) and `src/llama-context.cpp` (change 10, tested by `rpc-supports-op-batched`). Change 11 (release `potluck-llama-v0.4.2`) is in `ggml/src/ggml-rpc/ggml-rpc.cpp`, one of the seven, and adds command 26 and HELLO bit `1 << 4` (tested by `set-tensor-delta` and `rpc-hello-flags`). Change 12 is in `common/fit.*` and the memory breakdown (`src/llama-ext.h`, `src/llama-model.*`, `src/llama-context.cpp`), tested by `fit-print-json`.

## Parallel upload

- **Mechanism.** The model loader starts one thread per context (one context per buffer type: one per worker device and one per local device), joins them all, then synchronises each asynchronous upload backend once. On the mmap path, a tensor in a non-host buffer whose device supports asynchronous sets and events is sent with an asynchronous set on a backend created for that device; this covers RPC workers, and also local GPUs that report these capabilities. Shared loader state is updated under one load lock. If the progress callback cancels the load, or a worker refuses a read in required mode, a flag stops the other threads at their next tensor; an exception from any thread is rethrown after all threads have finished.
- **Files.** `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama-model.cpp`.
- **Does not touch.** Anything under `ggml/src/ggml-rpc/`, `ggml-rpc.h`, the RPC messages, commands or protocol version, or `--tensor-split`.
- **Limits.** The asynchronous set is used only on the mmap path and not with `check_tensors`. Without mmap the threads still run at the same time, but each tensor is read under the file lock and sent with a blocking set; upstream's pinned-memory staging for devices that offer host buffers is unchanged. Only the mmap path with RPC workers was measured.
- **Compatibility.** The change itself works with a stock `rpc-server` of the same protocol version. This build as a whole is protocol 11.0.0 (see change 5), so in practice host and workers both come from it. No flags or environment variables.
- **History.** A first version against upstream `330f0189c` (protocol 8) is kept on the `ps5-parallel-upload` branch. Rebased onto `0a76757` the patch became smaller, because upstream had added a server-advertised hash-cache flag ([`cf92c132`](https://github.com/ggml-org/llama.cpp/commit/cf92c132)), so the first version's changes to `ggml-rpc.cpp` were no longer needed.

## Loader fixes

- **Non-mmap race (`74ab8e0d0`).** Every read (host buffer, async chunk, staging buffer, range load) seeks to its own absolute offset and reads while holding a file mutex. mmap is off when the load mode turns it off, or in the default mode whenever a local device does not support it, which the Vulkan backend reports for integrated GPUs.
- **mmap race (`a01665d30`).** The lookup in the shared async upload map takes the load mutex and copies out only the backend pointer; the send itself runs without the lock. This is the path of a host that loads with mmap, such as a CPU-only host with RPC workers.
- **Files.** `src/llama-model-loader.cpp`, `src/llama-model-loader.h`. No flags, no protocol change.

## Direct file load

**Worker (`rpc-server`).**

- `--model-dir DIR` (short `-m`) turns the feature on; `rpc-server` refuses to start if DIR is not an existing directory. Without it the worker advertises nothing new and refuses the new commands.
- Path confinement: the requested path is never opened as given. Only its trailing components are looked up below `--model-dir`, longest first. Empty paths, NUL bytes and empty, `.` or `..` components are refused. The folder and every candidate are resolved to canonical paths (symlinks followed) and the candidate must be a regular file inside the folder. A refusal keeps the connection, so the host can fall back.
- File identity: host and worker both compute a 64-bit FNV-1a hash (not cryptographic) over the file size, the region from the start of the file to the start of tensor data (GGUF header, metadata and tensor infos, at most 256 MiB), and 64 blocks of 64 KiB at offsets spread evenly over the file, derived from its size only: the head plus 4 MiB, not the whole file. Sizes must match too. The worker serves tensor data only from files that passed this check on the same connection, through the same open stream that was hashed. Corruption outside the hashed ranges is not detected.
- Reads: ordinary buffered file reads in chunks of up to 16 MiB, through the operating system's page cache, staged through a buffer for non-CPU devices.
- Progress: `[file_load] progress bytes=N total=M tensors=N tensors_total=K elapsed_ms=N`, written when 64 MiB more have been read or 250 ms have passed since the previous line (checked after each chunk), and one `[file_load] done ...` line with the same fields on the first graph computation after loading or on disconnect. The total fields are left out when the host announced none.
- `GGML_RPC_FILE_LOAD_DIGEST=1` in the worker's environment hashes exactly the bytes handed to the backend and appends `digest=<16 hex>` to the `done` line. The digest does not depend on tensor arrival order but does depend on every byte read. The host neither computes nor checks it; it is for comparing loads and workers.
- Client-supplied request paths in the file-load log lines, and the tensor name in the out-of-bounds error, are logged as bounded, printable ASCII (other bytes become `?`).

**Host (`llama-server` and the model loader).**

- `LLAMA_RPC_FILE_LOAD`, read by the model loader: `0` disables the feature; `required` makes every worker that receives tensors read its share itself, or the load fails; any other value, including unset and `1`, tries direct load and falls back to socket upload for a worker and file that fail the check, and for all of a worker's remaining tensors after it refuses a read.
- Required mode fails the load cleanly (`llama-server` exits 1) without sending any tensor data over the socket. Up-front failures log one line per worker and file starting with `rpc_file_load_required: endpoint=H:P file=PATH reason=R`; a read refused during the load logs one such line with `reason=refused`. `R` is `no_capability` (stock or first-version worker, or no `--model-dir`), `refused` (file not found inside the worker's `--model-dir`, unreadable, or a read failed during the load) or `identity_mismatch` (different size or sampled content). Capability is checked before any buffer is allocated, identity before any tensor data is sent. Required mode cannot be combined with `--check-tensors` and needs a model loaded from a file path; both fail the load with their own message.
- The host computes how many tensors and bytes each worker will read from each file and announces them, which gives the worker's progress lines their totals.
- `GGML_RPC_FILE_LOAD_TIMEOUT` (whole seconds; unset, zero, negative or unparsable means 60): the identity check and each file-load request must be answered within this time plus 1 s per 8 MiB requested, counted from when the request went out. Otherwise the host process aborts (`GGML_ABORT`) with a message containing `rpc_file_load_timeout: endpoint=... command=... timeout_s=...`, prefixed by the source file and line. There is no fallback after a timeout because the connection is out of step. Other RPC calls have no new timeout.
- When any worker advertises direct file load, the host skips its whole-file mmap prefetch, so the workers' shares are not read through the host; it still reads its own share and the ranges hashed for the identity check.
- `llama-server` logs `srv  load_progress: fraction=0.42` at most every 250 ms during a model load, with the final `1.00` exactly once. Its return value and state reporting are unchanged.

**Wire format.** Two new commands, `RPC_CMD_SET_TENSOR_FILE` and `RPC_CMD_FILE_IDENTITY`, and new bits in the existing HELLO response flags:

| Bit | Meaning |
|---|---|
| `1 << 7` | First version of the extension (`4b46c3c8c`, size check only). No longer advertised or recognised. |
| `1 << 6` | Current extension: file identity check plus file load. Set by workers started with `--model-dir`. |
| `1 << 5` | `RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS`: the worker accepts announced totals and returns a reason code. Advertised together with `1 << 6`. |

The two commands are numbered right after `RPC_CMD_SUPPORTS_OP`, upstream's last command, and the protocol version is 11.0.0, upstream's. Builds of this fork on the previous base (protocol 10.0.0) numbered the two commands differently and do not interoperate with this one; the version check at connect refuses the pair.

**Compatibility with stock peers.** These rules apply between peers of the same protocol version. Stock upstream builds of protocol 11.0.0 (from `cdaf1d9e8`, 2026-12-02, until upstream changes the version) qualify; older stock builds are protocol 10 and are refused at connect. A stock worker never sets these bits, so a fork host sends it the weights over the socket, in parallel with the other workers (in required mode the load fails with `no_capability`). A stock host ignores the bits and never sends the new commands, so a fork worker serves it as stock. First-version peers never use file load with current peers; second-version peers (`1 << 6` only, `cb26f3b4d` to `4c2f23594`) interoperate with current ones without totals.

**Files.** `ggml/include/ggml-rpc.h`, `ggml/src/ggml-rpc/ggml-rpc.cpp`, `tools/rpc/rpc-server.cpp`, `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama-model.cpp`, `tools/server/server-context.cpp` (load progress line only).

**Does not touch.** Tensor allocation, `--tensor-split`, compute and inference, and upstream's existing RPC commands. (The protocol version changes with the carried pull request, not with direct file load.)

## Tests

Regression tests for the fork's own changes, so that an upstream sync that breaks them fails loudly. The workflow `potluck tests` runs them on every push to `potluck` and `sync/**` and on pull requests into `potluck`, and every release runs them first (see [docs/potluck-builds.md](docs/potluck-builds.md), "Tests").

**At build time.** `ggml/src/ggml-rpc/ggml-rpc.cpp` fails to compile when the wire layout moves: protocol version other than 11.0; `RPC_CMD_SUPPORTS_OP` other than 23; the fork commands not at 24, 25 and 26 directly after it, or any command between them and `RPC_CMD_NONE`; sizes of the HELLO response and of the fork's requests and answers; the reason codes and file load status values; the fork's HELLO bits (`1 << 7`, retired, is kept reserved). Every HELLO flag must be listed in one switch, compiled with `-Wswitch` as an error: a flag that upstream adds fails the build until it is listed, and one that takes a fork bit fails as a duplicate case. After such a failure, check the change against upstream and this file, then update the numbers.

**At run time.** `tests/potluck/`, ctest label `potluck`: real `ggml-rpc-server` workers and a `llama-server` host on 127.0.0.1, CPU only, with a random 6-layer F32 llama model (98 MiB) generated by `make_model.py`. Outputs are compared at temperature 0 against the same model run without RPC (tokens and top-4 probabilities, exactly). A Python proxy in front of a worker parses the RPC requests, to see which commands and which tensors (by name) go over the socket, to hold a connection, or to stop the worker.

| Case | Guards |
|---|---|
| `rpc-hello-flags` | HELLO: protocol 11.0; bits `1 << 6` and `1 << 5` only with `--model-dir`; `1 << 4` (`SET_TENSOR_DELTA`, change 11) with and without it; `1 << 7` never |
| `rpc-path-confinement` | Raw `FILE_IDENTITY` requests (command 25, with the digest computed independently in Python): trailing components looked up inside `--model-dir`; `..`, `.`, empty components, NUL bytes, symlinks leading out, files outside, directories refused; refusals keep the connection; reason codes 1, 2, 3; plain (second-version) form; a malformed request closes the connection |
| `parallel-upload-output` | Change 1: three workers, socket upload, output identical to the local run on three loads |
| `parallel-upload-concurrent-mmap`, `-no-mmap` | Change 1: each worker's connection is held after 1 MiB of tensor data; the test passes only when all three workers have received data while the others are held, which a host that loads one worker after another cannot do. A deterministic check, no timing ratio |
| `loader-race-no-mmap` | Change 2: `--load-mode none`, with `libpotluck-seek-stall.so` preloaded into the host to sleep 2 ms after every seek; without one lock around seek and read the threads read each other's tensors. Three loads, output identical |
| `loader-race-mmap` | Change 2: five loads with mmap (the asynchronous upload path), output identical. It does not catch a missing lock around the lookup in the table of asynchronous upload backends: that race corrupts nothing visible here, and a ThreadSanitizer build did not report it either (see Not covered) |
| `file-load-required` | Required mode: every worker logs `[file_load] done` with `bytes` = `total` and `tensors` = `tensors_total`; one `FILE_IDENTITY` and one `SET_TENSOR_FILE` per tensor per worker; no weight sent over a socket; `load_progress: fraction=1.00` exactly once; output identical |
| `file-load-no-capability`, `-refused`, `-identity-mismatch` | Required mode with a worker without `--model-dir`, with the file missing from its folder, with a same-name, same-size file with one changed byte in a sampled block: exactly one `rpc_file_load_required: endpoint=... file=... reason=...` line naming that worker, the model file and the reason; `llama-server` exits 1; no tensor data sent (for `no_capability` not even a buffer allocated) |
| `file-load-fallback` | Default mode with a matching, a mismatching and a plain worker: the first reads its share, the other two get theirs over the socket, output identical |
| `file-load-timeout` | `GGML_RPC_FILE_LOAD_TIMEOUT=2`, a worker stopped with `SIGSTOP` when the identity check reaches it, then when its first file read does: the host aborts (`SIGABRT`) with `rpc_file_load_timeout: endpoint=... command=FILE_IDENTITY` (then `SET_TENSOR_FILE`) `timeout_s=2`, within the timeout plus 30 s |
| `file-load-digest` | `GGML_RPC_FILE_LOAD_DIGEST=1`: the same digests on a second load; when two workers swap shares their digests swap; three shares give three digests |
| `set-tensor-delta` | Change 11: with `GGML_RPC_DELTA_MIN_SIZE=0`, every graph input goes as `SET_TENSOR_DELTA`, across prompts of other lengths; patches sent, output identical; with a 64-byte cap (`GGML_RPC_DELTA_MAX_BYTES`) `BASE_DROP` is sent and the output is identical; one request sends fewer tensor data bytes than with `GGML_RPC_NO_DELTA=1`, which sends no delta |
| `rpc-supports-op-batched` | Change 10: through the proxy, prompts of five new lengths each send at most 2 `SUPPORTS_OP` requests (one batched request per new graph), a length seen before sends none; output identical afterwards. Without the change the same prompts send one request per queried node |
| `fit-print-json` | Change 12: `llama-fit-params --fit-print json` prints one JSON object (schema `potluck-fit/1`); on a generated gemma4 model `model_mapped_lazy` equals its `per_layer_token_embd` with `--lazy-mode on` and is 0 with `off`, same host total; with one RPC worker one device row (`RPC`, `gpu`) that matches the text form within one MiB |
| `spec-ngram-replay`, `spec-rs-window` | Change 24: ngram-mod on a generated qwen35moe through an RPC worker rolls back in place (no speculative checkpoint, timings `draft_ckpt_n` 0), output identical to no speculation at temperature 0; the window sizing per drafter, the 32 clamp, the draft cap and ngram-mod's cut (unit test, no model) |
| `known-gap-unreachable-worker-loads-locally` | Records the known gap below |

How to run, after every upstream sync: `.github/potluck/test.sh --potluck-only <out-dir>` (Docker, no GPU; builds only `llama-server`, `ggml-rpc-server` and the test library, then runs these cases), or in an existing build with `-DGGML_RPC=ON`, tests, tools and the server (Linux) `ctest -L potluck` (about 15 s; needs `python3` with `numpy`). The whole suite: `.github/potluck/test.sh <out-dir>`. `POTLUCK_TEST_MODEL=/path/model.gguf` runs the cases with a real model instead of the generated one, slower and with more memory.

**Known gap, recorded, not changed.** In required mode an unreachable worker endpoint does not fail the load: `llama-server` logs `Failed to connect to H:P`, drops that endpoint (upstream `6122b566b`) and places the model on what is left, on the host alone when no worker answers. `known-gap-unreachable-worker-loads-locally` pins this; it fails when the behaviour changes, which is then a decision to make.

**Not covered.** The lock around the lookup in `mmap_async_by_buf` (change 2): with it removed, every case still passes, and so does `loader-race-mmap` in a ThreadSanitizer build (`-DLLAMA_SANITIZE_THREAD=ON -DGGML_SANITIZE_THREAD=ON -DGGML_OPENMP=OFF`, run under `setarch -R`), probably because the threads also meet in other locks (the log) between the inserts and the lookups. A worker that refuses a read in the middle of a load (the per-tensor `reason=refused` path); the progress lines' rate limits, and the final `fraction=1.00` line when the loader reports completion more than once (it reports it once for these models); Vulkan and CUDA workers (the tests are CPU only); corruption outside the sampled ranges, which the identity check cannot see by design.

## Branches

| Branch | What it is |
|---|---|
| `potluck` | Default branch and production line: all the fork's changes merged with current upstream, the release workflow and this documentation. Build from this. Called `ps5-direct-pull` until 23 November 2026 (UTC). |
| `master` | An older upstream commit plus four older documentation-only commits. No code changes; not used for builds. |
| `ps5-parallel-upload` | The original single patch for change 1 (`27a46715d`) on the older upstream base `330f0189c` (protocol 8). Kept for reference. |

The former branches `ps5-parallel-upload-head` (`6cff7a968`), `ps5-loader-fixes` (`6cff7a968`, `74ab8e0d0`, `a01665d30`) and `ci/release-builds` (the eight commits above plus `a757db077`, `cc81d31a0`, `8ffb6b6d0`) are not kept: every commit on them is in `potluck`'s history.

## Builds and releases

Release builds of `llama-server` and `rpc-server` are made by this repository's release workflow from `potluck-llama-v*` tags. `potluck-llama-v0.3.3` rebuilds the source of `potluck-llama-v0.3.0` (`81fc5e87f`, same llama build) with the CUDA programs also compiled for compute capability 7.5 (RTX 20 series); no code change. Change 6 is the source of `de949da2f` (Qwen4) with the same recipe; change 7 is the source of the merge commit `1493b6c36`, with the same recipe. The regression tests (see Tests) and the merge of upstream `f7c9e791e` (`3e914fdc2`) changed the source after it, so that recipe-only release was never cut: `potluck-llama-v0.4.0` builds its tagged commit, the fork on upstream `f7c9e791e` with the regression tests. `potluck-llama-v0.4.1` (`128216897`) adds changes 8, 9 and 10; `potluck-llama-v0.4.2` (`c961d0e7d`) adds change 11. `potluck-llama-v0.4.5` adds changes 18, 19 and 20 (code at `f67a1e028`). `potluck-llama-v0.4.6` adds changes 21 and 22 (code at `e8274659b`). `potluck-llama-v0.4.7` adds change 24 (code at `37b26d157`) on top of v0.4.6; change 23 (`perf/mtp-dft-graph-resplit`) is not in it. Both tags were pushed on 2026-12-10 while snapshot.ubuntu.com was down: the v0.4.1 release run passed its tests and CUDA build, but its Vulkan build failed on the snapshot (HTTP 503), so no GitHub release was published for it. The programs Potluck runs were built on the OMEN from the same commits, with packages from the live Ubuntu archive. See [docs/potluck-builds.md](docs/potluck-builds.md) for what a release contains, how to cut one, how to verify a download and how Potluck consumes it.

## Licence

MIT, unchanged from upstream. The [LICENSE](LICENSE) file is kept as upstream ships it.

## Known open questions

- Only one model on two Vulkan workers has been run on the fork's newer bases (change 5, with the carried copy of #29791). Upstream's merged version of #29791 (change 7) has been compiled but not yet run on a GPU. The CUDA build, other models, larger contexts and load times are not yet measured on these bases.
- Change 5's speed (20.7 tokens/s) has not been profiled: whether any operation still runs on the host, and how much the settings used leave unused, is not known.

- The file identity check samples the model file and does not prove that every tensor arrived intact on every device. Verifying loaded weights (per-tensor digests) is an open research question, tracked in [issue 1](https://github.com/Jtonna/llama.cpp-for-datacenter-gpu-orchestrator/issues/1).
- One real direct load produced wrong model output although the byte counts were identical (`03c9c2820`). Its cause was not established: the sampled identity check cannot tell a wrong read from a fault after loading. The optional load digest was added so that the bytes a worker loaded can be compared across loads and workers.
