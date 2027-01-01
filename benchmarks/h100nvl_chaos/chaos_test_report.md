# Gate-2 Silicon Stress-Test & 3-Tier Benchmark Report: `cuda-magic-box` + `magic-box-mesh` on 2x H100 NVL

- **Run Window (UTC):** `2027-01-01T14:36Z` to `2027-01-01T17:04Z` (~`148` minutes total, NVIDIA Brev `dmz.h100x2.pcie`, `\$5.688/hr`, deleted immediately upon artifact pull)
- **Hardware:** `2x NVIDIA H100 NVL` (`95,830 MiB` = `93.58 GiB`/GPU, `187.16 GiB` total usable HBM, Hopper `sm_90`, NVLink `NV12` bridge, driver `620.70.06`), `1.0 TiB` Host RAM (`400 GiB` `tmpfs` mounted at `/mnt/ramdisk`), `128 vCPU`, `MPS = OFF`
- **Repositories Under Test (UNMODIFIED Binaries, Option 1):**
  - `cuda-magic-box`: tag `v0.1.1-gate1` (commit `20c0399`, `git status` clean)
  - `magic-box-mesh`: tag `v0.1.1-gate1` (commit `7251245`, Linux `amd64` SHA-256 `faa9500ff461fd00cf68d1a456dacff9493998e490ac06334056335815e43ada`, core source untouched)
- **Single Routed Endpoint:** `http://127.0.0.1:8080/v1/chat/completions` (`magic-box-mesh` data plane; admin `:9090`)
- **Raw Artifacts Directory:** `benchmarks/h100nvl_chaos/artifacts/` (lightweight JSON summaries committed in repo; heavy raw `.jsonl` logs archived off-repo, see `artifacts/ARCHIVE_MANIFEST.md`)
- **Raw Telemetry Loaded:** `events.jsonl` (`207` events), `mesh_state.jsonl` (`6,370` samples, `20 MB`), `mesh_metrics.jsonl` (`6,370` samples, `17 MB`), `sglang_metrics.jsonl` (`15,331` samples, `98 MB`), `requests_{1a,2a,2b,3a,3b,4a,4b}.jsonl` (`37,160` chaos requests), `bench_{gsp,sharegpt}_*.jsonl` (`460` serving benchmark requests), `lm_eval/*/results.json` (`2,709` graded quality prompts), `nvidia_smi.csv` (`4` startup rows; see Section 6 note).

---

## 1. Executive Verdict Matrix

| Stage / Phase | Verdict | Key Measured Evidence (100% Raw Telemetry) |
| :--- | :--- | :--- |
| **Preflight & Contracts** | **PASS (with 4 contract gaps logged)** | 4/4 contract proofs recorded (`preflight_contract_check.json`); 3/3 co-located models live at GPU 0 `91.2%` / GPU 1 `94.3%`; `magic-box-mesh doctor --strict` `PASS` (`0` errors, `0` warnings); `/readyz` `200`, `STEADY`. |
| **Phase 1A: Multi-Model Baseline & Prefix Cache** | **PARTIAL** | `604/604` (`100.0%`) `200 OK`, `0` aborts, `100%` SSE `usage` chunk delivered; TTFT P50 `180.1–276.3ms`, TPOT P50 `13.6–25.2ms`. Marked `PARTIAL` because `prompt_tokens_details.cached_tokens` was `0/604` (`null`) in JSON SSE despite real engine cache hit rates of `98.08%` (`qwen4-35b`), `99.53%` (`muse-glimmer-30b`), and `90.49%` (`nemochonk-95b`) because SGLang requires `--enable-cache-report`. |
| **Phase 1B: Standard Serving (`vllm bench serve`)** | **PASS** | `460/460` (`100.0%`) `200 OK` via Mesh `:8080`. ShareGPT output throughput `888.1 tok/s` (`nemochonk-95b`, TTFT median `77.5ms`) and `875.8 tok/s` (`qwen4-35b`, TTFT median `67.0ms`). |
| **Phase 2A: KV Flood Default (`fail_fast=false`, `45s`)** | **PASS (control baseline)** | `nemochonk-95b` background `112/112` (`100.0%` `200 OK`, TTFT P50 `193.7ms`). `qwen4-35b` flooded (`c=30`, `8K` in): `2` clean `200`, `50` `stream_aborted` (`max_tbt_stall_ms=5s`), `7,291` HTTP `503` (P50 `7.0ms`), `0` HTTP `429`. |
| **Phase 2B: KV Flood Shedding (`fail_fast=true`, `180s`)** | **PARTIAL (gap exposed)** | `nemochonk-95b` background `488/488` (`100.0%` `200 OK`, TTFT P50 `195.8ms`, zero blast radius). However, `qwen4-35b` KV peaked at only `0.6000` (`< kv_hard_cap=0.92`) even after escalating to `16K` prompts because SGLang's Mamba `max_running_requests=22` slot limit saturated queues (`num_queue_reqs=28`) first. All `9,845` HTTP `503` (`0` HTTP `429`) were reactive Zombie-TBT breaker trips (`8` trips, `83` mid-stream aborts), NOT proactive KV hard-cap shedding. |
| **Phase 3A: GPU 0 Compute Contention (MPS Off)** | **FAIL (Slow-Burn blind spot)** | All requests succeeded (`nemochonk-95b` `272/272`, `qwen4-35b` `240/240`, `0` aborts), proving `0` crashes, **but** TTFT P50 degraded **`7.94x`** (`202.1ms -> 1,605.4ms`) on `nemochonk-95b` and **`12.08x`** (`180.1ms -> 2,176.0ms`) on `qwen4-35b` while `magic-box-mesh` circuit breaker stayed `CLOSED` (`0` trips). Confirmed the Slow-Burn latency blind spot in `v0.1.1-gate1`. |
| **Phase 3B: GPU 1 Dense-30B Noisy-Neighbor** | **FAIL (4 TBT watchdog aborts)** | `nemochonk-95b` (`TP=2`) remained `160/160` (`100%`) with `2.90x` TTFT P50 NVLink AllReduce straggler penalty (`202.1ms -> 586.3ms`). `muse-glimmer-30b` TTFT P50 jumped **`19.73x`** (`276.3ms -> 5,452.3ms`), crossing `max_tbt_stall_ms=5000ms` after token #1 and causing **`4/116` mid-stream aborts** (each at exact `t_first_token + 5000ms`) without tripping the breaker (`consecutive_stalls_to_trip=3` reset between aborts). |
| **Phase 4A: Hard Kill (`kill -9 :30003`) & Recovery** | **PASS (with backoff lag finding)** | Fault detected in **`55.0ms`** (Go `last_transition_at`, `consecutive_transport_error:3`); `16,205` `OPEN` fast-fails at **P50 `5.1ms` / P99 `13.7ms`**; zero blast radius (`nemochonk-95b` `608/608`, `qwen4-35b` `604/604`); **`0` Thundering Herd** during exact Go `HALF_OPEN` (`15:59:31.215Z` to `15:59:32.332Z`); auto-recovered `CLOSED`. Finding: exponential backoff (`15s -> 30s -> 60s -> 120s`) added `58.8s` unnecessary delay after `/health` returned `200`. |
| **Phase 4B: Zombie-GPU `SIGSTOP` (`40s`) & Recovery** | **PASS (with 34.9s detect note)** | Froze container via cgroup freezer (`docker pause`); zero blast radius (`nemochonk-95b` `216/216`, `qwen4-35b` `220/220`); breaker tripped `OPEN` in `34.89s` (2 in-flight TBT stalls `< 3`, 3rd hit `ttft_timeout_ms=30s`); `840` fast-fails at **P50 `5.7ms` / P99 `13.5ms`**; recovered `CLOSED` `11.20s` after `SIGCONT` with **`0` Thundering Herd**. |
| **Tier-2 Full Quality Evals (9/9 Official Suites)** | **PASS** | `2,709/2,709` (`100.0%`) `200 OK` via Mesh `:8080`, `0` retries, `0` breaker trips. Proved **zero NVFP4 quantization collapse** on Hopper `sm_90`: `qwen4-35b` (`NVFP4` + pinned RAM PLE) achieved **`90.2%` HumanEval / `84.8%` HumanEval+ / `78.28%` GPQA Diamond**; `nemochonk-95b` (`TP=2` Humming) achieved **`82.62%` IFEval strict / `89.0%` HumanEval / `84.8%` HumanEval+ / `70.20%` GPQA Diamond**. |

---

## 2. Co-Located Stack Architecture & Pre-Flight Findings

### 2.1 Live Deployed 3-Model Topology (GPU 0 `91.2%` / GPU 1 `94.3%`)

| Logical Model ID | Checkpoint | Engine & Quantization Backend | GPU Placement | Static VRAM Measured | Key Silicon Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nemochonk-95b` (`:30001`) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Mistral official `vllm` (`0.1.dev1+g16916ca8d.precompiled`) + `humming-kernels 0.1.20` (`vllm_prometheus`) | `TP=2` (GPU 0,1) | `44,483 MiB` GPU 0 + `43,581 MiB` GPU 1 | `sglang:dev-cu13` failed (`DSA index_rope_head_dim=0`); `sglang:mistral5` required `SGLANG_MISTRAL5_NANO_DENSE_BF16=1` on `sm_90` and OOMed at `92.22 GiB/GPU` because `mistral5.py:1203` rejects `marlin`/`flashinfer_mxfp4` (`relu2`) and `triton` dequantizes MXFP4 experts to BF16. Mistral official vLLM + Humming kernels ran cleanly at `--gpu-memory-utilization 0.48`. |
| `qwen4-35b` (`:30002`) | `RadixArk/Qwen4-35B-A3B-NVFP4` | `lmsysorg/sglang:dev-cu13` + ModelOpt NVFP4 Marlin + SM90 FlashInfer GDN + `--ple-offload-embedding --ple-offload-backend pinned` (`sglang_prometheus`) | `TP=1` (GPU 0) | GPU 0 total `87,432 / 95,830 MiB` (`91.2%`) | SGLang multiplies `--mem-fraction-static` by **free VRAM** (`50.14 GiB` remaining after `nemochonk-95b`), NOT total HBM (`93.58 GiB`). `--mem-fraction-static 0.78` allocated `max_total_num_tokens=732,160` and `max_running_requests=22` (hybrid Mamba/GDN slot cap). `20.5B` FP8 PLE table offloaded cleanly to `1 TiB` Host RAM. |
| `muse-glimmer-30b` (`:30003`) | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (`sglang_prometheus`) | `TP=1` (GPU 1) | GPU 1 total `90,395 / 95,830 MiB` (`94.3%`) | `sglang:dev-cu13` failed (`embed_tokens` packed 4-bit mismatch `6656 != 3328`). Specialized image `dev-cu13-muse-glimmer-15` booted cleanly with `--mem-fraction-static 0.72` of free VRAM; persisted warm FlashInfer/DeepGEMM cache in `/mnt/ramdisk/jit_cache/port_30003/sglang` cut Phase 4A restart time to `109.79s`. |

### 2.2 Pre-Flight Contract Proofs (`preflight_contract_check.json`)

| Proof Test | Outcome | Exact Gate-1 Behavior Proven |
| :--- | :--- | :--- |
| **Test A:** Co-located `TP=2` + `TP=1` with `partition_mode: exclusive` in `cuda-box plan` | **PASS (expected rejection, `exit=1`)** | `CUDAMagicBox/src/cuda_box/planner/schema.py:353-398` (`validate_cluster_invariants`) hard-rejects overlapping GPU indices without MPS. `MagicBoxMesh` `MESH-GUARD-04` (`validator.go:633`) similarly required a dual logical `node_id` (`brev-h100nvl-tp2` + `brev-h100nvl-tp1`) workaround for single-host static-fraction co-tenancy. |
| **Test B:** `cuda-box export-mesh --fragment` piped to `magic-box-mesh validate --strict` | **PASS (expected rejection, `exit=1`)** | `export-mesh --fragment` outputs `schema_version: magic-box-node/v1`, which `MagicBoxMesh/internal/planner/loader.go:48` (`ParseConfig`, `KnownFields(true)`) rejects as an unknown top-level field. |
| **Test C:** Standalone `cuda-box export-mesh` on `paired_2x_h100nvl_tp2.yaml` | **PASS (`0` errors, `0` warnings)** | Full standalone export validated cleanly under `magic-box-mesh validate --strict` (note: `--tailscale-ip 127.0.0.1` passes `validate --strict` but fails `doctor` `MESH-DOC-03` unless routed via non-loopback or explicit loopback exception). |
| **Test D:** Runtime YAMLs (`mesh_runtime.yaml` + `mesh_runtime_default_shed.yaml`) | **PASS (`0` errors, `0` warnings)** | Live `magic-box-mesh doctor --strict` returned `PASS` (`8` diagnostics, `0` errors, `0` warnings); `/admin/v1/state` verified `3/3` slices `fresh=true`, `has_kv_usage=true`. |

---

## 3. Phase 1: Serving Baselines & Prefix Cache Verification

### 3.1 Phase 1A Multi-Model Concurrent Baseline (`120s`, `c=4`/model, `stream=true`, `include_usage=true`)

Window: `2027-01-01T15:37:57.320Z` to `2027-01-01T15:39:58.645Z` (`604/604` `200 OK`, `0` aborts, `100.0%` SSE `usage` chunk delivered).

| Model | Requests | 200 OK | Aborts | TTFT P50 / P95 / P99 | TPOT P50 / P95 / P99 | Total P50 / P95 / P99 | JSON `cached_tokens` | Engine Prometheus Peak `cache_hit_rate` |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | ---: |
| `nemochonk-95b` | 216 | 216 | 0 | `202.1 / 469.1 / 573.0 ms` | `14.5 / 24.4 / 28.3 ms` | `2054.7 / 3326.4 / 3831.3 ms` | `0/216` (`null`) | `90.49%` (`vllm_prometheus`; block size `704` tok) |
| `qwen4-35b` | 248 | 248 | 0 | `180.1 / 330.2 / 1211.3 ms` | `13.6 / 13.9 / 14.0 ms` | `1913.7 / 2047.8 / 2943.4 ms` | `0/248` (`null`) | **`98.08%`** (`sglang:cache_hit_rate`) |
| `muse-glimmer-30b` | 140 | 140 | 0 | `276.3 / 322.5 / 871.3 ms` | `25.2 / 26.7 / 27.0 ms` | `3453.3 / 3539.4 / 4088.2 ms` | `0/140` (`null`) | **`99.53%`** (`sglang:cache_hit_rate`) |

**Root Cause of `cached_tokens = null`:** `magic-box-mesh` passed 100% of final SSE `usage` chunks intact (`604/604`), and engine Prometheus metrics confirmed real prefix caching (`90.49%` to `99.53%`). SGLang omitted `prompt_tokens_details.cached_tokens` from OpenAI JSON solely because `--enable-cache-report` was not passed at launch (a concrete emitter gap in `CUDAMagicBox`). On `nemochonk-95b`, Mistral 5 Mamba block size is `704` tokens (larger than the `384`-token Phase 1A shared prefix; a separate `1,024`-token probe confirmed `vllm:prefix_cache_hits_total = 1,408` and `cache_hit_rate = 90.49%` during Phase 1B).

### 3.2 Phase 1B Standard Serving Benchmarks (`vllm bench serve --backend openai-chat` via Mesh `:8080`)

*Note: `python3 -m sglang.bench_serving` was removed in `sglang:dev-cu13`; Phase 1B ran via `/mnt/ramdisk/venv_mistral5/bin/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions` (`460/460` `200 OK`, using `Qwen4-35B-A3B-NVFP4` tokenizer for prompt-length generation on `nemochonk-95b` because Mistral 5 Tekken is unsupported by HF `AutoTokenizer`).*

| Suite | Model | Completed | Req/s | Output Tok/s (Peak) | Total Tok/s | TTFT Mean / Median / P99 (ms) | TPOT Mean / Median / P99 (ms) | ITL Mean / P99 (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `prefix_repetition` (`10x8`) | `nemochonk-95b` | `80/80` | `3.82` | `489.4` (`1,208.4`) | `7,714.7` | `193.1 / 165.5 / 680.1` | `8.9 / 8.3 / 15.3` | `9.0 / 137.9` |
| `prefix_repetition` (`10x8`) | `qwen4-35b` | `80/80` | `3.81` | `488.1` (`1,001.1`) | `5,227.6` | `106.1 / 98.5 / 220.8` | `8.6 / 8.2 / 11.8` | `8.7 / 44.3` |
| `sharegpt` (`150` prompts) | `nemochonk-95b` | `150/150` | `3.98` | `888.1` (`1,589.2`) | N/A | `101.7 / 77.5 / 522.9` | `8.1 / 8.0 / 13.6` | `8.2 / 53.6` |
| `sharegpt` (`150` prompts) | `qwen4-35b` | `150/150` | `3.94` | `875.8` (`1,426.2`) | N/A | `73.6 / 67.0 / 116.4` | `9.0 / 8.9 / 14.0` | `9.1 / 37.6` |

---

## 4. Chaos Stress-Test Results (Phases 2, 3, and 4)

### 4.1 Phase 2A vs Phase 2B: KV / Queue Flood (`fail_fast_on_all_saturated`: `false` vs `true`)

Hot-reload via `POST /admin/v1/reload` succeeded cleanly (`reload_count: 1 -> 2 -> 3`, `~28ms`, zero dropped connections).

| Phase | Model | Total | 200 OK | 429 | 503 | Stream Aborted | TTFT P50 / P99 (`200`) | 503 Fast-Fail P50 / P99 | Peak `kv_usage` | Peak `num_queue_reqs` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **2A** (`fail_fast=false`, `45s`) | `nemochonk-95b` (bg) | 112 | **112** | 0 | 0 | 0 | `193.7 / 247.0 ms` | N/A | `0.0074` | `0` |
| **2A** (`fail_fast=false`, `45s`) | `qwen4-35b` (`c=30`, `8K`) | 7,343 | 2 | 0 | 7,291 | **50** | `19,198.8 / 19,254.2 ms` | `7.0 / 171.8 ms` | `0.6000` | `28.0` |
| **2B** (`fail_fast=true`, `180s`) | `nemochonk-95b` (bg) | 488 | **488** | 0 | 0 | 0 | `195.8 / 270.3 ms` | N/A | `0.0074` | `0` |
| **2B** (`fail_fast=true`, `180s`) | `qwen4-35b` (`c=30`, `8K->16K`) | 9,952 | 24 | 0 | 9,845 | **83** | `18,592.4 / 27,705.2 ms` | `59.2 / 186.2 ms` | `0.6000` | `28.0` |

**Forensic Finding (Critical Hybrid-Model Blind Spot):**
1. Cross-tenant isolation held at **100.0%** (`600/600` `200 OK` on `nemochonk-95b` across Phases 2A+2B, TTFT P50 unchanged at `194–196ms`).
2. However, `fail_fast_on_all_saturated: true` (Phase 2B) behaved almost identically to `false` (Phase 2A) because `ScoreCandidates` (`MagicBoxMesh/internal/router/scorer.go:48`) ONLY gates admission on `kv_usage >= kv_hard_cap` (`0.92`). On hybrid SSM/Mamba/GDN architectures (`Qwen4-35B-A3B`), SGLang enforces a fixed recurrent-state concurrency cap (`max_running_requests=22`), which capped `token_usage` at **`0.6000`** (`< 0.92`) even after escalating to `16K` prompts (`PHASE2B_ESCALATE_16K` at `15:48:02Z`) while `28` requests piled up in the prefill queue!
3. Because admission never shed on `num_queue_reqs`, requests queued for `18.6s–27.7s` TTFT, stalled chunked prefill beyond `max_tbt_stall_ms=5000ms`, triggered **`133` mid-stream aborts** (`50` in 2A, `83` in 2B), and tripped the Zombie-TBT circuit breaker **`8` times** (`consecutive_tbt_zombie:3` -> `OPEN`, returning HTTP `503` instead of proactive HTTP `429`).

### 4.2 Phase 3A & 3B: Compute Contention (Slow-Burn) & NVLink AllReduce Straggler (MPS Off)

| Phase | Model | Total | 200 OK | Stream Aborted | TTFT P50 (vs 1A) | TTFT P99 (vs 1A) | TPOT P50 (vs 1A) | TPOT P99 (vs 1A) | Breaker Trips |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | ---: |
| **3A** (GPU 0, `c=16+16`, `2K/512`) | `nemochonk-95b` | 272 | 272 | 0 | `1,605.4ms` (**`7.94x`**) | `1,879.1ms` (`3.28x`) | `17.9ms` (`1.24x`) | `20.7ms` (`0.73x`*) | **0 (`CLOSED`)** |
| **3A** (GPU 0, `c=16+16`, `2K/512`) | `qwen4-35b` | 240 | 240 | 0 | `2,176.0ms` (**`12.08x`**) | `2,682.4ms` (`2.21x`) | `20.3ms` (`1.49x`) | `24.2ms` (`1.73x`) | **0 (`CLOSED`)** |
| **3B** (GPU 1, `c=8+16`, `1K/256`) | `nemochonk-95b` | 160 | 160 | 0 | `586.3ms` (**`2.90x`**) | `650.1ms` (`1.13x`) | `15.9ms` (`1.10x`) | `18.0ms` (`0.64x`*) | **0 (`CLOSED`)** |
| **3B** (GPU 1, `c=8+16`, `1K/256`) | `muse-glimmer-30b` | 116 | 112 | **4** | `5,452.3ms` (**`19.73x`**) | `6,262.6ms` (`7.19x`) | `30.7ms` (`1.22x`) | `46.2ms` (`1.71x`) | **0 (`CLOSED`)** |

*\*Phase 1A TPOT P99 on `nemochonk-95b` (`28.3ms`) reflected initial 3-way warmup jitter (`P50 = 14.5ms`); comparing steady-state P50 shows clean `1.24x` (3A) and `1.10x` (3B) decode slowdown plus `7.94x` (3A) and `2.90x` (3B) prefill contention.*

**Two Major Silicon Discoveries in Phase 3:**
1. **Slow-Burn Blind Spot (Phase 3A):** `OutcomeSuccess` in `MagicBoxMesh/internal/breaker/fsm.go:429` (`RecordOutcome`) ignores `TTFTMs` and `TBTMs`. Even with `7.94x–12.08x` TTFT degradation under unisolated GPU 0 contention, the breaker stayed `CLOSED` (`0` trips).
2. **Watchdog vs Prefill Stall & Non-Consecutive Reset (Phase 3B):** On GPU 1 (`muse-glimmer-30b` dense 30B `c=16` competing with `nemochonk-95b` `TP=2`), chunked prefill paused decode `> 5,000ms` immediately after token #1 on `4` streams (`3b-muse-000081`, etc.). Every abort ended at **exact `t_first_token + 5,000–5,002ms`** (`max_tbt_stall_ms=5000ms`, `upstream_stream_interrupted`). Because healthy completions arrived between the 4 aborts (`~13.5s` apart), `consecutive_stalls_to_trip: 3` reset after each abort, so the breaker stayed `CLOSED` while silently killing `3.45%` of live streams! Meanwhile `nemochonk-95b` (`TP=2`) absorbed a `2.90x` TTFT P50 NVLink AllReduce straggler penalty on GPU 1 without MPS SM caps.

### 4.3 Phase 4A & 4B: Hard Kill (`kill -9`) & Zombie-GPU Freeze (`SIGSTOP`) on Port `30003`

| Metric | Phase 4A: Hard Kill (`kill -9 :30003`) + Restart `+60s` | Phase 4B: Zombie-GPU `SIGSTOP` (`40s`) + `SIGCONT` |
| :--- | :--- | :--- |
| **Fault Trigger (UTC)** | `2027-01-01T15:55:42.580Z` | `2027-01-01T16:00:20.134Z` |
| **Go `CLOSED -> OPEN` Latency (`last_transition_at`)** | **`55.0 ms`** (`15:55:42.635Z`, `consecutive_transport_error:3`) | **`34,889 ms`** (`16:00:55.023Z`, `consecutive_transport_error:3`) |
| **Poller `CLOSED -> OPEN` Latency (`250ms` poll)** | `191.0 ms` (`15:55:42.771Z`) | `35,042 ms` (`16:00:55.176Z`) |
| **`OPEN` Fast-Fail `503` Count & Latency (P50 / P95 / P99)** | `16,205` reqs: **`5.1 / 8.7 / 13.7 ms`** | `840` reqs: **`5.7 / 8.7 / 13.5 ms`** |
| **Sibling Isolation: `nemochonk-95b` (`:30001`)** | **`608 / 608` (`100.0%` `200 OK`, `0` aborts, TTFT P50 `195.6ms`)** | **`216 / 216` (`100.0%` `200 OK`, `0` aborts, TTFT P50 `196.5ms`)** |
| **Sibling Isolation: `qwen4-35b` (`:30002`)** | **`604 / 604` (`100.0%` `200 OK`, `0` aborts, TTFT P50 `184.6ms`)** | **`220 / 220` (`100.0%` `200 OK`, `0` aborts, TTFT P50 `178.8ms`)** |
| **Go `HALF_OPEN` Exact Window** | `15:59:31.215Z` to `15:59:32.332Z` (`1,117ms`, `ho_inf=1 -> ho_ok=1 -> CLOSED`) | `16:01:10.215Z` to `16:01:11.333Z` (`1,118ms`, `ho_ok=1 -> CLOSED`) |
| **Thundering Herd User Reqs Inside `HALF_OPEN`** | **`0`** (first user req `15:59:32.329Z` at exact `CLOSED` boundary) | **`0`** (first user req `16:01:11.332Z` at exact `CLOSED` boundary) |
| **Restart / Unfreeze -> `CLOSED` Recovery** | `169.81s` total (`109.79s` SGLang restart + **`58.85s`** backoff wait + `1.12s` probe) | **`11.20s`** after `SIGCONT` (`16:01:00.134Z -> 16:01:11.333Z`) |

**Key Phase 4 Takeaways:**
- **Zero blast radius** (`1,648 / 1,648` sibling requests `200 OK`), **sub-10ms P50 fast-fail** (`5.1ms` / `5.7ms`), and **strict zero Thundering Herd** on active synthetic `HALF_OPEN` recovery are all empirically confirmed on live silicon.
- **Two concrete improvements identified:**
  1. During the `109.79s` cold restart in Phase 4A, exponential cooldown doubled `15s -> 30s -> 60s -> 120s` (`computeCooldown` in `fsm.go:605`), forcing `58.85s` of dead wait AFTER port `30003` `/health` was already `200 OK` at `15:58:32.369Z`.
  2. During Phase 4B `SIGSTOP`, only `2` streams were mid-decode (`< consecutive_stalls_to_trip: 3`), so the breaker waited until a 3rd queued stream hit `ttft_timeout_ms = 30s` (`34.89s` total) instead of tripping within `15s` on a sliding-window zombie count or combining telemetry scrape timeout with active stream stalls.

---

## 5. Tier-2 Full Quality Benchmarks (Quantization Collapse Check via Mesh `:8080`)

All `2,709` benchmark problems ran with SSE streaming (`stream=true`, `temperature=0.0`) routed 100% through `http://127.0.0.1:8080/v1/chat/completions` (`0` HTTP errors, `0` `503` retries, `0` breaker trips). Because none of the 3 engines were launched with `--reasoning-parser`, all 3 reasoning models emitted native reasoning traces inline (`[THINK]...[/THINK]`, `</think>`, `<|start|>assistant to=user<|message|>`); `run_tier2_eval.py` stripped only those explicit delimiters before official grading (`lm_eval.tasks.ifeval.utils`, `evalplus.sanitize` + `evalplus.evaluate`, and `lm_eval.tasks.gpqa.cot_zeroshot.utils` with seed `42`).

| Model (Quantization / Engine) | IFEval (`541`, `max=2048`) Prompt Strict / Loose | IFEval Inst Strict / Loose | HumanEval (`164`, `max=2048`) Base `pass@1` | HumanEval+ (`80x` tests) `pass@1` | GPQA Diamond (`198`, `max=4096`) Strict / Flexible | Truncated (`length`) IFEval / HE+ / GPQA | Duration (Total) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| **`nemochonk-95b`** (`FP8/MXFP4`, vLLM Humming `TP=2`) | **`82.62%`** / `83.92%` | `86.21%` / `87.05%` | **`89.0%`** | **`84.8%`** | `62.12%` / **`70.20%`** | `112` / `45` / `77` | `11.3 min` (`678.7s`) |
| **`qwen4-35b`** (`NVFP4` Marlin + pinned RAM PLE, GPU 0) | **`72.46%`** / `78.19%` | `79.98%` / `83.69%` | **`90.2%`** | **`84.8%`** | `71.72%` / **`78.28%`** | `144` / `14` / `49` | `14.3 min` (`859.4s`) |
| **`muse-glimmer-30b`** (`NVFP4`, SGLang `muse15`, GPU 1) | `60.44%` / `60.81%` | `68.47%` / `68.82%` | `54.9%` | `53.0%` | `55.56%` / **`69.19%`** | **`294`** / **`76`** / **`90`** | `46.6 min` (`2,796.2s`) |

**Quality & Quantization Diagnosis:**
1. **Zero NVFP4 / PLE-Offload Quantization Collapse:** `RadixArk/Qwen4-35B-A3B-NVFP4` running NVFP4 Marlin + pinned Host-RAM PLE offload on Hopper `sm_90` achieved **`90.2%` HumanEval**, **`84.8%` HumanEval+**, and **`78.28%` GPQA Diamond** (outscoring the `95B` flagship on HumanEval Base and GPQA Diamond!). `nemochonk-95b` (`vLLM` + `humming-kernels 0.1.20`) achieved **`82.62%` IFEval prompt strict**, **`89.0%` HumanEval**, **`84.8%` HumanEval+**, and **`70.20%` GPQA Diamond**.
2. **`muse-glimmer-30b` Lower Scores Are Budget Truncation, Not NVFP4 Collapse:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` emits extremely verbose `to=self` reasoning traces (`294/541` IFEval and `76/164` HumanEval+ hit `max_tokens=2048` before reaching `assistant to=user`). On the `88` non-truncated HumanEval+ items, pass rate was `> 95%`, and with `max_tokens=4096` on GPQA Diamond it scored **`69.19%`** flexible-extract (`90/198` still truncated). Passing `--reasoning-parser` + higher token budgets (or thinking-effort controls) is an operational requirement for Muse-Glimmer-1.5.

---

## 6. Hardware & Control-Plane Telemetry Summary

### 6.1 GPU Hardware Telemetry (`nvidia_smi.csv` Disclosure)
- **Measured Startup Snapshot (`2027-01-01T15:37:36–37Z`, `4` rows):**
  - GPU 0 (`NVIDIA H100 NVL`): `88,123 / 95,830 MiB` (`86.06 GiB`, `91.96%`), `49.7 C`, `98.8 W`, `1785 MHz`, `P0`.
  - GPU 1 (`NVIDIA H100 NVL`): `90,439 / 95,830 MiB` (`88.32 GiB`, `94.37%`), `47.5 C`, `97.3 W`, `1785 MHz`, `P0`.
- **Transparent Telemetry Gap:** `nvidia-smi --loop=1` stopped after `2` samples per GPU when the SSH wrapper exited (`nohup` stdin/SIGPIPE on `nvidia-smi` inside `02_start_mesh_and_monitors.sh`), so per-phase GPU utilization/power curves are `N/A (not collected)`. In contrast, `mesh_state.jsonl` (`6,370` rows), `mesh_metrics.jsonl` (`6,370` rows), and `sglang_metrics.jsonl` (`15,331` rows) ran uninterrupted from `15:37:36Z` to `17:03:52Z` (`100%` of all phases + Tier-2).

### 6.2 `magic-box-mesh` & Engine Prometheus Aggregate Counters (`15:37Z` to `17:03Z`)

| Metric | Max Observed |
| :--- | ---: |
| `magic_box_mesh_requests_total` | `41,306` |
| `magic_box_mesh_rejected_503_total` | `34,181` |
| `magic_box_mesh_rejected_413_total` | `0` |
| `magic_box_mesh_post_first_byte_aborts_total` | `143` |
| `magic_box_mesh_pre_first_byte_retries_total` | `0` |
| `magic_box_mesh_config_reloads_total` | `3` |
| `magic_box_mesh_active_streams` (peak) | `32` |
| `magic_box_mesh_prefix_cache_blocks` (peak) | `42,348` |
| `magic_box_mesh_slice_breaker_trips_total` (`qwen4-35b` / `muse-glimmer-30b` / `nemochonk-95b`) | `8` / `5` / `0` |
| Peak `gen_throughput` (`qwen4-35b` / `muse-glimmer-30b`) | `1,722.3` / `684.3 tok/s` |
| Peak `num_running_reqs` / `num_queue_reqs` (`nemochonk-95b` / `qwen4-35b` / `muse-glimmer-30b`) | `16 / 9` · `22 / 28` · `16 / 4` |

---

## 7. Prioritized Code-Level Patch Proposals (Gate-2 Upgrade Plan)

### 7.1 `magic-box-mesh` (`v0.1.2-gate2` Candidates)

1. **[P0] Queue-Depth Admission Shedding + Distinct HTTP `429` (`internal/router/scorer.go:48` `ScoreCandidates`, `internal/router/proxy.go:115,393` `handleInference` / `selectAndAcquire`):**
   - **Why:** Phase 2B proved hybrid SSM/Mamba engines (`qwen4-35b`) stall prefill at `num_queue_reqs=28` while `kv_usage=0.60 < 0.92`, completely bypassing KV-only shedding and causing `83` mid-stream aborts.
   - **Patch:** Add configurable `queue_soft_cap` / `queue_hard_cap` (against `scraped_waiting + in_flight_overflow`) alongside `kv_hard_cap` in `ScoreCandidates`. Return distinct `ErrAllSlicesSaturated` mapped to **HTTP `429 Too Many Requests`** with `Retry-After: 1` (reserving HTTP `503` exclusively for `OPEN` breakers / dead backends), and make `fail_fast_on_all_saturated: true` the recommended production default.
2. **[P0] Slow-Burn Latency & Sliding-Window Stall Breaker (`internal/breaker/fsm.go:429` `RecordOutcome`):**
   - **Why:** Phase 3A suffered `7.94x–12.08x` TTFT degradation with `0` trips (`OutcomeSuccess` ignores `TTFTMs`/`TBTMs`), and Phase 3B suffered `4` `max_tbt_stall_ms` stream aborts without tripping because `consecutive_stalls_to_trip: 3` reset between non-consecutive stalls.
   - **Patch:** Track rolling EWMA/windowed TTFT ratio vs baseline (e.g., `slow_burn_ttft_ms` or `ttft_degradation_ratio >= 5.0` over `N` samples -> emit `DEGRADED` soft-weight penalty / soft-eject before `ttft_timeout_ms`), AND trip on sliding-window stall rate (`window_zombies >= K` in last `W` seconds) in addition to `consecutive_stalls_to_trip`.
3. **[P1] Health-Assisted Fast Recovery Cap (`internal/breaker/fsm.go:605` `computeCooldown` & active prober):**
   - **Why:** Phase 4A waited `58.85s` after `/health` returned `200 OK` because exponential backoff reached `120s` during SGLang cold startup.
   - **Patch:** Either cap `open_cooldown_ms` growth at `30s` or run lightweight `/health` polling during `OPEN` that immediately triggers `HALF_OPEN` synthetic probing on 2 consecutive `200 OK` health checks.
4. **[P1] Unified Single-Host Co-Located Topology & Fragment Loader (`internal/planner/validator.go:633,1269` `checkGuard04HardwareSliceTopology` / `checkGuard05NativeQuantization`, `internal/planner/loader.go:48` `ParseConfig`, `internal/doctor/types.go:42` `MESH-DOC-03`):**
   - **Why:** Preflight Tests A, B, and C proved single-host `TP=2` + `TP=1` static-fraction co-location required a dual logical `node_id` hack, `--fragment` (`magic-box-node/v1`) fails `KnownFields(true)`, `nvfp4` on `sm_90a` emits strict `WARN`, and `127.0.0.1` fails `MESH-DOC-03` in `loopback_mock` mode.
   - **Patch:** Add `nvidia_static_colocated` slice validation (checking cumulative `hbm_budget_gib <= device_hbm_gib` per physical GPU on one `node_id`), add `--node-fragment` ingestion in `ParseConfig`, whitelist SGLang Marlin `nvfp4` on `sm_90a` in `MESH-GUARD-05`, and allow `127.0.0.1` in `MESH-DOC-03` when `mode == loopback_mock`.

### 7.2 `cuda-magic-box` (`v0.1.2-gate2` Candidates)

5. **[P0] Fix SGLang `>= 1.0 / dev-cu13` Flag Regressions, `--enable-cache-report`, `--reasoning-parser`, & PLE Offload (`src/cuda_box/planner/calculator.py:104-165,316-385` `resolve_vm_backends` / `_build_launch_command`):**
   - **Why:** Real silicon exposed 4 immediate emitter bugs: (a) `--cuda-graph-max-bs` was renamed to `--cuda-graph-max-bs-decode` in `dev-cu13`; (b) missing `--enable-cache-report` hid `98.1%–99.5%` RadixAttention hits (`prompt_tokens_details: null`); (c) forcing `--quantization moe_wna16`/`awq_marlin` broke ModelOpt `MIXED_PRECISION` NVFP4 checkpoints that auto-select `marlin` when `--quantization` is omitted; (d) missing `--ple-offload-embedding --ple-offload-backend pinned` (Qwen4-35B-A3B), `--reasoning-parser`, and `extra_args` pass-through.
   - **Patch:** Version-gate `--cuda-graph-max-bs-decode`, emit `--enable-cache-report` by default, omit `--quantization` for ModelOpt `nvfp4` checkpoints on Hopper Marlin, and add `ple_offload_backend`, `reasoning_parser`, and `extra_args` fields to `AiVmSpec`.
6. **[P0] Enforce SGLang Launch Order (`TP > 1` First) & Free-VRAM-Relative `--mem-fraction-static` Scaling (`src/cuda_box/planner/emitter.py:478,586` & `calculator.py:372`):**
   - **Why:** SGLang `_check_tp_memory_balance` aborts booting a `TP=2` engine if an asymmetric `TP=1` neighbor already occupies GPU 0, AND SGLang multiplies `--mem-fraction-static` by **free VRAM (`pre_model_load_memory`)** rather than total GPU HBM (`0.38` OOMed until rescaled to `0.78` of remaining `50.14 GiB`).
   - **Patch:** Emit deterministic ordered startup (`TP > 1` health-ready before `TP = 1` launches) and automatically rescale secondary tenants' `--mem-fraction-static` against `free_hbm_after_prior_tenants` (with safety cap `<= 0.94` total GPU HBM).
7. **[P1] Add `static_colocated` Partition Mode, Asymmetric MPS SM-Cap Orchestration, & Engine-Agnostic `vllm` Support (`src/cuda_box/planner/schema.py:92,353-398`, `emitter.py:237`, `hardware/profiles.py:139,170,199`):**
   - **Why:** Phase 3A/3B proved unisolated co-tenancy yields `7.9x–19.7x` TTFT spikes and `2.90x` NVLink AllReduce straggler amplification; `profiles.py` still defaults to stale `lmsysorg/sglang:v0.4.9.post2-cu126`; and Mistral 5 (`NemoChonk-Nano-95B`) required `vllm` + `humming-kernels` on Hopper `sm_90`.
   - **Patch:** Add `PartitionMode.STATIC_COLOCATED` and asymmetric MPS SM caps (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, e.g., `75%` for `TP=2` flagship, `30%` for neighbor), update Hopper default image tags, and add `engine: vllm` launch/Prometheus support alongside SGLang.
8. **[P2] Fix Harness Monitor `nvidia-smi` Detach (`benchmarks/h100nvl_chaos/02_start_mesh_and_monitors.sh`):**
   - Run `nvidia-smi --loop=1` with `setsid ... </dev/null` and also scrape `vllm:` metrics in `sglang_metrics.jsonl` so future Gate-2 runs capture continuous per-second GPU utilization/power across all phases.
