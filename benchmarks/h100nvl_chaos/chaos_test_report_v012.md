# Gate-2 Live Silicon Verification Report: `v0.1.1-gate1` vs `v0.1.2-gate2` on 2x NVIDIA H100 NVL

- **Run Window (`v0.1.2-gate2`, UTC):** `2027-01-01T19:23Z` to `2027-01-01T20:43Z` (`~80` min total, NVIDIA Brev `dmz.h100x2.pcie`, `$5.688/hr`, deleted immediately via `brev delete magic-box-h100nvl-v012`)
- **Hardware:** `2x NVIDIA H100 NVL` (`95,830 MiB` = `93.58 GiB`/GPU, `187.16 GiB` total usable HBM, Hopper `sm_90`, NVLink `NV12` bridge, driver `620.70.06`), `1.0 TiB` Host RAM (`400 GiB` `tmpfs` mounted at `/mnt/ramdisk`), `128 vCPU`, `MPS = OFF`
- **Verified Unmodified Release Binaries (`v0.1.2-gate2`):**
  - `cuda-magic-box`: tag `v0.1.2-gate2` (commit `0038365`)
  - `magic-box-mesh`: tag `v0.1.2-gate2` (commit `ac519d4`, static `linux/amd64` SHA-256 `6d6e50ff5a201215457dec944b7d797c1d069f152c260d8074ae0489d4655e6b`)
- **Archived Raw Evidence:** Off-repo cold archive (`54 MB`, `54` raw files verified with off-repo `SHA256SUMS.txt`)
- **Raw Telemetry Collected (`v0.1.2-gate2`):** `events.jsonl` (`38`), `mesh_state.jsonl` (`2,276` samples, `8.1 MB`), `mesh_metrics.jsonl` (`2,276` samples, `6.2 MB`), `sglang_metrics.jsonl` (`3,460` samples, `23 MB`, including `11` live `vllm:` series on `:30001`), `nvidia_smi.csv` (`2,444` continuous per-second rows, `233 KB`), `requests_{1a..4b}.jsonl` (`26,959` chaos requests), `bench_{gsp,sharegpt}_*.jsonl` (`460` serving benchmark requests), `g8_security_proof.json` (`3/3` PASS).
- **Note on Tier-2 Quality Evals:** Not re-run in this session because model weights and quantization kernels are identical to the `v0.1.1-gate1` run (`2,709/2,709` `200 OK`, `9/9` official `IFEval` + `HumanEval/HumanEval+` + `GPQA Diamond` suites already verified in [chaos_test_report.md](chaos_test_report.md)); all 3 models passed live functional smoke checks (`17 * 23 = 391`) through `magic-box-mesh :8080`.

---

## 1. Before vs After Scoreboard: Every `v0.1.2-gate2` Fix (G1–G8) Proven on Real Silicon

| Goal | Metric / Behavior Verified on Live `2x H100 NVL` | `v0.1.1-gate1` (Before) | `v0.1.2-gate2` (After) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **G4 / G6 / G7** Single-Host Co-Tenancy & `--node-fragment` | `cuda-box plan` + `export-mesh --fragment` -> `magic-box-mesh validate/doctor --node-fragment --strict` on 3 co-located models | Failed `cuda-box plan` (`exit 1`); `--fragment` rejected by `KnownFields(true)`; required 2 fake `node_id`s | **`exit 0`, `errors=0`, `warnings=0`, `8/8` LIVE `MESH-DOC-01..08` PASS** on **1 single `node_id` (`brev-h100nvl-01`)**; Stage 0 `TP=2` booted cleanly before Stage 1 `TP=1` | **PASS** |
| **G8** OSS Safe-by-Default Security | Default `expose_debug_headers: false` & `trust_internal_routing_headers: false` under spoofed `X-MagicBox-Vendor: amd`, `Canary: force`, `Shadow: 1`, `SLA-Tier: batch` | Always leaked 6 `X-MagicBox-*` topology headers and honored untrusted routing headers | **3/3 PASS (`g8_security_proof.json`)**: `0` `X-MagicBox-*` headers leaked in HTTP responses; spoofed control headers ignored (`200 OK`, `391` on all 3 models) | **PASS** |
| **G5** SGLang `--enable-cache-report` & `--cuda-graph-max-bs-decode` | Phase 1A (`120s`, `604` reqs) OpenAI JSON `usage.prompt_tokens_details.cached_tokens` preservation & hits | `0/248` (`0.0%`) on `qwen4-35b`, `0/140` (`0.0%`) on `muse-glimmer-30b` (`null`) | **`248/248` (`100.0%`)** on `qwen4-35b` (`243/248` = `98.0%` > 0, `63.7%` tokens cached); **`140/140` (`100.0%`)** on `muse-glimmer-30b` (`140/140` = `100.0%` > 0, `75.7%` tokens cached) | **PASS** |
| **G1** Hybrid Mamba Queue Hard-Cap `HTTP 429` Shedding | Phase 2B (`180s`, `qwen4-35b` flooded `c=30`, `8K->16K`, `fail_fast=true`, `queue_hard_cap=18`) | **`0` HTTP `429`**, `9,845` HTTP `503` (reactive breaker), `24` `200 OK`, `83` aborts, TTFT P50 `18,592ms` | **`304` HTTP `429`** (P50 **`26.0ms`**, P99 `102.9ms`), **`0` HTTP `503`**, **`50` `200 OK` (`2.08x`)**, TTFT P50 **`11,675ms` (`-37.2%`)**, `nemochonk-95b` bg **`408/408` (`100%`)** | **PASS** |
| **G2** Slow-Burn TTFT EWMA Detector (Phase 3A) | GPU 0 contention (`c=16+16`, MPS off, `7.9x–12.1x` TTFT surge) | Completely blind (`0` detection, no degraded state, `0` shedding) | **Detected `degraded=True` on BOTH slices** (`nemochonk` EWMA `1,746.1ms` vs `76.1ms` baseline; `qwen4` EWMA `1,913.7ms` vs `86.3ms`), shed `131` excess reqs via `429` (`3.1–5.4ms`), **`0` aborts**, auto-cleared `degraded=False` post-load | **PASS** |
| **G2** Sliding-Window Stall Breaker (Phase 3B) | GPU 1 Dense-30B noisy neighbor (`muse-glimmer-30b` `c=16`, non-consecutive `5s` TBT stalls) | `4` TBT aborts, **`0` breaker trips** (`consecutive_stalls_to_trip=3` reset between stalls) | Flipped `degraded=True` + **tripped `OPEN` `2` times via `window_tbt_zombie:3`** (`100` fast-fail `503` at `4.2ms`), self-recovered `CLOSED` in `2.73s–2.88s`; `nemochonk-95b` `160/160` (`100%`) | **PASS** |
| **G3** Health-Assisted Fast Re-Probe (Phase 4A) | `kill -9 :30003` + restart `+60s`: recovery delay after engine comes healthy (`OPEN -> HALF_OPEN -> CLOSED`) | **`60.02s`** (`58.85s` dead wait inside `120s` exponential backoff) | **`0.00s` dead wait** (`CLOSED` at `20:40:13.873Z`, `0.98s` BEFORE `chaos_loadgen.py`'s `1s` `/health` poll at `20:40:14.856Z`), enforced `5.0s` anti-flap floor (`20:40:05.6Z -> 20:40:11.1Z`), **`47.0ms`** `CLOSED->OPEN`, **`0` Thundering Herd**, siblings `1,028/1,028` (`100%`) | **PASS** |
| **G3** `SIGSTOP` Zombie-GPU Fast-Detect & Recovery (Phase 4B) | `docker pause :30003` (`40s`) + `docker unpause`: detection latency & recovery latency | Detect **`34.89s`** (`34,889ms`); Recover **`11.30s`** (`840` fast-fails) | Detect **`1.07s`** (`1,069ms` wall-clock via **`scrape_and_stream_stall`**, **`32.6x` faster**!); Recover **`2.80s`** (`2,840ms` poll, **`4.0x` faster**!); `2,224` fast-fails (P50 **`5.4ms`**); **`0` Thundering Herd**; siblings `428/428` (`100%`) | **PASS** |
| **Wave 0** Telemetry Monitors | `nvidia_smi.csv` & port `30001` (`vllm:`) scraping | `nvidia_smi.csv` stopped at `4` rows; port `30001` had `0` scraped series | `nvidia_smi.csv` captured **`2,444` continuous rows** (`1,222`/GPU, peak `100%` util, `396.9 W`, `73.3 C`); port `30001` scraped `11` live `vllm:` series | **PASS** |

---

## 2. Detailed Per-Phase Telemetry (`v0.1.2-gate2`)

### 2.1 Phase 1A Baseline (`120s`, `c=4`/model) & Phase 1B (`vllm bench serve` via Mesh `:8080`)

| Phase / Suite | Model | 200 OK / Total | TTFT P50 / P99 (ms) | TPOT P50 / P99 (ms) | Output Tok/s | JSON `cached_tokens` Preserved | JSON `cached_tokens > 0` |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| Phase 1A (`120s`) | `nemochonk-95b` | `216 / 216` | `199.5 / 496.5` | `14.7 / 23.7` | N/A | `0.0%` (`0/216`)* | N/A (`vllm` preview fork)* |
| Phase 1A (`120s`) | `qwen4-35b` | `248 / 248` | `208.8 / 1235.5` | `13.6 / 14.1` | N/A | **`100.0%` (`248/248`)** | **`98.0%` (`243/248`, `63.7%` tok)** |
| Phase 1A (`120s`) | `muse-glimmer-30b` | `140 / 140` | `277.6 / 870.4` | `25.1 / 27.1` | N/A | **`100.0%` (`140/140`)** | **`100.0%` (`140/140`, `75.7%` tok)** |
| Phase 1B `prefix_repetition` | `nemochonk-95b` | `80 / 80` | `88.8 / 557.6` | `7.2 / 11.0` | `490.6` | N/A | N/A (`vllm` prom `76.5%` hit) |
| Phase 1B `prefix_repetition` | `qwen4-35b` | `80 / 80` | `111.0 / 1891.0` | `8.6 / 11.8` | `487.9` | N/A | N/A |
| Phase 1B `sharegpt` | `nemochonk-95b` | `150 / 150` | `68.7 / 531.7` | `7.6 / 12.5` | `887.0` | N/A | N/A |
| Phase 1B `sharegpt` | `qwen4-35b` | `150 / 150` | `66.2 / 120.5` | `8.8 / 13.3` | `875.8` | N/A | N/A |

*\*Mistral 5 `vllm` preview fork (`0.1.dev1+g16916ca8d.precompiled`) omits `prompt_tokens_details` in JSON even with `--enable-prefix-caching` on `1,323`-token repeated prompts (`nemochonk_prefix_1024_probe.json`), though prefix caching is active inside vLLM (`76.48%` `vllm_prometheus` hit rate; Phase 1B `prefix_repetition` TTFT median improved from `165.5ms` to `88.8ms`).*

### 2.2 Phases 2A, 2B, 3A, 3B, 4A, 4B Request & Isolation Telemetry

| Phase | Model | Total | 200 OK | 429 | 503 | Aborts | TTFT P50 / P99 (`200`) | 429 / 503 Fast-Fail P50 / P99 | Peak KV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| **2A** (`fail_fast=false`) | `nemochonk-95b` (bg) | 113 | **113** | 0 | 0 | 0 | `186.2 / 303.6 ms` | N/A | `0.0074` |
| **2A** (`fail_fast=false`) | `qwen4-35b` | 7,515 | 2 | 0 | 7,463 | 50 | `19,131.5 / 19,159.6 ms` | `503: 6.1 / 143.3 ms` | `0.5800` |
| **2B** (`fail_fast=true`) | `nemochonk-95b` (bg) | 408 | **408** | 0 | 0 | 0 | `199.8 / 245.6 ms` | N/A | `0.0074` |
| **2B** (`fail_fast=true`) | `qwen4-35b` (`q_cap=18`) | 420 | **50** | **304** | **0** | 66 | `11,674.6 / 29,324.9 ms` | **`429: 26.0 / 102.9 ms`** | `0.5000` |
| **3A** (GPU 0 contention) | `nemochonk-95b` | 289 | 272 | 17 | 0 | **0** | `1,589.1 / 1,940.4 ms` | `429: 5.4 ms` | `0.0710` |
| **3A** (GPU 0 contention) | `qwen4-35b` | 354 | 240 | 114 | 0 | **0** | `2,078.3 / 2,666.7 ms` | `429: 3.1 ms` | `0.4200` |
| **3B** (GPU 1 neighbor) | `nemochonk-95b` | 160 | **160** | 0 | 0 | 0 | `597.1 / 679.3 ms` | N/A | `0.0177` |
| **3B** (GPU 1 neighbor) | `muse-glimmer-30b` | 217 | 110 | 0 | 100 | 7 | `5,322.0 / 6,204.3 ms` | `503: 4.2 ms` (`window_tbt_zombie:3`) | `0.0300` |
| **4A** (`kill -9 :30003`) | `nemochonk-95b` | 512 | **512** | 0 | 0 | 0 | `196.9 / 499.0 ms` | N/A | `0.0074` |
| **4A** (`kill -9 :30003`) | `qwen4-35b` | 516 | **516** | 0 | 0 | 0 | `192.8 / 297.5 ms` | N/A | `0.1200` |
| **4A** (`kill -9 :30003`) | `muse-glimmer-30b` | 13,167 | 64 | 0 | 13,099 | 4 | `271.8 / 957.5 ms` | `503: 5.6 / 14.6 ms` (`herd=0`) | `0.0000` |
| **4B** (`SIGSTOP :30003`) | `nemochonk-95b` | 204 | **204** | 0 | 0 | 0 | `167.5 / 528.5 ms` | N/A | `0.0074` |
| **4B** (`SIGSTOP :30003`) | `qwen4-35b` | 224 | **224** | 0 | 0 | 0 | `177.1 / 190.5 ms` | N/A | `0.1200` |
| **4B** (`SIGSTOP :30003`) | `muse-glimmer-30b` | 2,299 | 72 | 0 | 2,224 | 3 | `266.2 / 544.0 ms` | `503: 5.4 / 15.5 ms` (`herd=0`) | `0.0000` |

### 2.3 Continuous GPU Hardware Profile (`nvidia_smi.csv`, `2,444` rows, `1,222` per GPU)

| Scope / Phase | GPU 0 Peak VRAM | GPU 0 Mean / Peak Util | GPU 0 Peak Temp / Power | GPU 1 Peak VRAM | GPU 1 Mean / Peak Util | GPU 1 Peak Temp / Power |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Overall (`1,222` s)** | `92,675 MiB` (`90.50 GiB`) | `88.8%` / `100.0%` | `72.9 C` / `395.2 W` | `93,645 MiB` (`91.45 GiB`) | `83.9%` / `100.0%` | `73.3 C` / `396.9 W` |
| Phase 1A (`122` s) | `88,743 MiB` (`86.66 GiB`) | `99.6%` / `100.0%` | `63.6 C` / `280.3 W` | `90,891 MiB` (`88.76 GiB`) | `100.0%` / `100.0%` | `70.2 C` / `340.3 W` |
| Phase 2B (`197` s) | `91,947 MiB` (`89.79 GiB`) | `92.2%` / `100.0%` | `72.1 C` / `370.6 W` | `91,253 MiB` (`89.11 GiB`) | `90.7%` / `100.0%` | `56.1 C` / `276.4 W` |
| Phase 3A (`185` s) | `92,675 MiB` (`90.50 GiB`) | `100.0%` / `100.0%` | `72.9 C` / `395.2 W` | `91,939 MiB` (`89.78 GiB`) | `98.6%` / `100.0%` | `60.5 C` / `366.3 W` |
| Phase 3B (`94` s) | `92,675 MiB` (`90.50 GiB`) | `98.4%` / `100.0%` | `71.2 C` / `301.4 W` | `93,645 MiB` (`91.45 GiB`) | `100.0%` / `100.0%` | `73.3 C` / `396.9 W` |
| Phase 4A (`245` s) | `92,675 MiB` (`90.50 GiB`) | `99.8%` / `100.0%` | `68.3 C` / `285.2 W` | `93,645 MiB` (`91.45 GiB`) | `99.7%` / `100.0%` | `70.5 C` / `358.8 W` |
| Phase 4B (`105` s) | `92,675 MiB` (`90.50 GiB`) | `99.8%` / `100.0%` | `68.1 C` / `286.6 W` | `91,057 MiB` (`88.92 GiB`) | `99.6%` / `100.0%` | `68.8 C` / `328.9 W` |

---

## 3. Minor Observations Logged for Future `v0.1.3` Polish (Non-Blocking)

1. **`ObserveTelemetry` `last_transition_at` Timestamp (`internal/breaker/fsm.go`):** During Phase 4B `scrape_and_stream_stall` (`20:40:57.993Z`), `tripOpenLocked` recorded `sample.ObservedAt` (`20:40:56.666Z`, timestamp of last successful scrape) instead of wall-clock `now` (`20:40:57.99Z`). Passing `m.now()` on scrape-failure trips will make `last_transition_at` match wall-clock trip time identically.
2. **Phase 2B `qwen4-35b` Prefill-Token Admission Cap (`66` aborts):** Although `v0.1.2-gate2` already accounts atomically for `localInFlight` in `effectiveQueue >= queue_hard_cap` (`internal/router/scorer.go:156,203`, `internal/router/proxy.go:455-507`), `queue_hard_cap: 18` caps concurrency strictly by **request count** rather than prefill token volume. Up to `18` concurrent `8K-16K` prompts (`144K-295K` prefill tokens) can still enter GPU 0 simultaneously, pushing chunked-prefill latency past the `5s` TBT watchdog (`max_tbt_stall_ms = 5000ms`) even while excess concurrency is shed cleanly (`304` HTTP `429` at `26.0ms` P50, `0` HTTP `503`). Adding token-weighted `max_prefill_tokens_in_flight` admission control in `v0.1.3` addresses this long-context prefill-volume gap directly.
3. **`nemochonk-95b` `vllm` Preview Fork JSON `cached_tokens`:** Upstream Mistral 5 preview vLLM does not yet populate OpenAI JSON `prompt_tokens_details.cached_tokens` even with `--enable-prefix-caching`; SGLang engines (`qwen4-35b`, `muse-glimmer-30b`) report `100.0%` of `cached_tokens` cleanly via `--enable-cache-report`.
