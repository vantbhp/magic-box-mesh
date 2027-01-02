# Serving 3 Models (~160B Total, 2 Engines, 3 Architectures) on 2x H100 NVL Without Kubernetes: How Real-Silicon Chaos Testing Exposed a Hybrid-Mamba Admission Blind Spot and Cut Zombie-GPU Detection by 32.6x

*Author: Le Thanh Van (`vantbhp`, CTO and Co-Founder, WINNIELAB Company Limited)*  
*Repositories (Apache-2.0): [`vantbhp/magic-box-mesh`](https://github.com/vantbhp/magic-box-mesh) (`v0.1.2-gate2`) · [`vantbhp/cuda-magic-box`](https://github.com/vantbhp/cuda-magic-box) (`v0.1.2-gate2`)*  
*Hardware: `2x NVIDIA H100 NVL` (`187.16 GiB` HBM, Hopper `sm_90`, NVLink `NV12`, `1.0 TiB` Host RAM, `128 vCPU`, `MPS = OFF`)*

Between `2027-01-01T14:36Z` and `2027-01-01T20:43Z`, we ran two full chaos stress-test rounds on a bare-metal `2x NVIDIA H100 NVL` host (`dmz.h100x2.pcie`, `$5.688/hr`) comparing unmodified release binaries of `v0.1.1-gate1` (`37,160` chaos requests, `460` serving benchmarks, `2,709` graded quality prompts) against `v0.1.2-gate2` (`26,959` chaos requests, `460` serving benchmarks, `2,444` continuous per-second `nvidia-smi` rows). All figures below come verbatim from [`chaos_test_report.md`](https://github.com/vantbhp/magic-box-mesh/blob/main/benchmarks/h100nvl_chaos/chaos_test_report.md) and [`chaos_test_report_v012.md`](https://github.com/vantbhp/magic-box-mesh/blob/main/benchmarks/h100nvl_chaos/chaos_test_report_v012.md).

| Gate (`2x H100 NVL`, `9/9 PASS`) | `v0.1.1-gate1` (Before) | `v0.1.2-gate2` (After) | Delta |
| :--- | :--- | :--- | :--- |
| Single-host 3-model co-tenancy | `cuda-box plan` `exit 1`; 2 fake `node_id`s | `exit 0`, `0` errors/warnings, `8/8` `MESH-DOC-01..08` on 1 `node_id` (`brev-h100nvl-01`) | Unified contract |
| Safe-by-default OSS security | Leaked 6 `X-MagicBox-*` headers; honored spoofed control headers | `3/3 PASS` (`g8_security_proof.json`): `0` leaked headers; spoofed headers ignored | Hardened default |
| SGLang JSON `cached_tokens` (1A) | `0/248` Qwen4 · `0/140` Muse (`0.0%`, `null`) | `248/248` Qwen4 (`63.7%` cached) · `140/140` Muse (`75.7%` cached) | `0%` -> `100%` |
| Phase 2B Mamba flood (`qwen4-35b`) | `0` `429`, `9,845` `503`, `24` `200 OK`, `83` aborts, TTFT P50 `18,592ms` | `304` `429` (`26.0ms` P50), `0` `503`, `50` `200 OK`, TTFT P50 `11,675ms` | `2.08x` `200 OK`, `-37.2%` TTFT |
| Phase 3A GPU 0 Slow-Burn (`MPS=OFF`) | Blind (`0` detection under `7.94x-12.08x` TTFT spike) | `degraded=True` on both slices, `131` `429` (`3.1-5.4ms`), `0` aborts, auto-cleared | Active EWMA guard |
| Phase 3B GPU 1 TBT stalls (`muse`) | `4` aborts, `0` breaker trips (`consecutive=3` reset) | `2` `OPEN` trips (`window_tbt_zombie:3`), `100` `503` (`4.2ms`), `2.73-2.88s` recovery | Windowed isolation |
| Phase 4A Hard Kill (`kill -9 :30003`) | Detect `55.0ms`; `60.02s` recovery (`58.85s` dead-wait) | Detect `47.0ms`; `0.00s` dead-wait (`5.0s` anti-flap floor), `0` Herd, `1,028/1,028` siblings | `-58.85s` dead-wait |
| Phase 4B `SIGSTOP` (`docker pause`) | Detect `34.89s`; recover `11.30s` (`840` fast-fails) | Detect `1.07s` (`1,069ms`, `scrape_and_stream_stall`); recover `2.80s`, `0` Herd, `428/428` siblings | `32.6x` detect, `4.0x` recover |
| Tier-2 quality (`9/9` suites, `:8080`) | `2,709/2,709` `200 OK`, `0` retries, `0` trips | Identical weights/kernels; live smoke (`17 * 23 = 391`) PASS on 3/3 models | Zero NVFP4 collapse |

## 1. Why Bare-Metal Co-Tenancy Without Kubernetes?

Control planes like `llm-d`, NVIDIA Dynamo, and AIBrix were built for large Kubernetes clusters backed by Envoy sidecars, CRDs, and brokers (`etcd`, `NATS`, `ZMQ`, or `Redis`). On a rented bare-metal pair of H100 NVL cards, maintaining Kubernetes solely to route OpenAI HTTP/SSE requests between three local processes adds operational drag without fixing real silicon failure modes.

`magic-box-mesh` compiles to a single static pure-Go binary (`CGO_ENABLED=0`, sole external dependency `go.yaml.in/yaml/v3`) that exposes `/v1/*` and `/v1/messages`, scrapes engine `/metrics` directly without sidecars, runs an in-memory 64-shard prefix index, and enforces a 3-phase streaming circuit breaker over Tailscale, WireGuard, or a bare-metal LAN. Beneath it, `cuda-magic-box` validates VRAM budgets and emits deterministic launch scripts plus `--node-fragment` descriptors.

To validate co-tenancy on real hardware, we packed **3 models (~160B parameters)** across **2 engines (`vLLM` + `SGLang`)** and **3 architectures** onto a single `2x H100 NVL` node (`95,830 MiB` = `93.58 GiB`/GPU, `187.16 GiB` total HBM) with **zero OOM**:

1. **`nemochonk-95b` (`:30001`, `TP=2` across GPU 0 and GPU 1):** `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Mistral official `vllm` (`0.1.dev1+g16916ca8d.precompiled`) + `humming-kernels 0.1.20` (`--gpu-memory-utilization 0.48`), using `44,483 MiB` on GPU 0 and `43,581 MiB` on GPU 1. Both `sglang:dev-cu13` (`DSA index_rope_head_dim=0`) and `sglang:mistral5` (OOM at `92.22 GiB/GPU` due to BF16 Triton expert dequantization) failed on Hopper `sm_90`, forcing mixed-engine routing.
2. **`qwen4-35b` (`:30002`, `TP=1` GPU 0):** `RadixArk/Qwen4-35B-A3B-NVFP4` on `lmsysorg/sglang:dev-cu13` (NVFP4 Marlin + SM90 FlashInfer GDN + `--ple-offload-embedding --ple-offload-backend pinned`), offloading its `20.5B` FP8 PLE table to `1.0 TiB` Host RAM. GPU 0 static VRAM reached `87,432 / 95,830 MiB` (`91.2%`) with `max_total_num_tokens=732,160` and `max_running_requests=22`.
3. **`muse-glimmer-30b` (`:30003`, `TP=1` GPU 1):** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` on `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (`dev-cu13` failed on packed 4-bit `embed_tokens` mismatch `6656 != 3328`), bringing GPU 1 static VRAM to `90,395 / 95,830 MiB` (`94.3%`). Warm JIT caches in `/mnt/ramdisk` kept Phase 4A cold restarts at `109.79s`.

![Co-Located 3-Model HBM Map](assets/fig1_colocated_hbm_map.png)

Three bare-metal co-tenancy constraints shaped `cuda-magic-box v0.1.2-gate2`:

- **Staged boot (`TP=2` before `TP=1`):** SGLang's `_check_tp_memory_balance` aborts `TP=2` startup if an asymmetric `TP=1` neighbor already sits on GPU 0. Stage 0 (`TP=2`) now passes health checks before Stage 1 (`TP=1`) launches.
- **Free-VRAM-relative `--mem-fraction-static` scaling:** SGLang multiplies `--mem-fraction-static` by *free VRAM at startup* (`50.14 GiB` left on GPU 0), not total HBM (`93.58 GiB`). Passing `0.38` OOMed until rescaled to `0.78` of free VRAM (and `0.72` on GPU 1).
- **Single `node_id` via `--node-fragment`:** In `v0.1.1-gate1`, static co-location failed `cuda-box plan` (`exit 1`) and `--fragment` failed `KnownFields(true)`, requiring two fake `node_id`s. `v0.1.2-gate2` adds `nvidia_static_colocated` HBM conservation and repeatable `--node-fragment` ingestion, passing `magic-box-mesh doctor --strict` (`exit 0`, `0` errors, `0` warnings, `8/8` live `MESH-DOC-01..08` checks) on one `node_id` (`brev-h100nvl-01`).

## 2. Live Chaos Methodology & Before/After Scoreboard

Every request entered via `http://127.0.0.1:8080/v1/chat/completions` (`magic-box-mesh` data plane; admin isolated on `127.0.0.1:9090`) across seven sequential phases:

- **Phase 1A & 1B (Baseline & Serving):** `120s` concurrent streaming (`c=4`/model, `604/604` `200 OK`) plus `460/460` `200 OK` via `vllm bench serve --backend openai-chat`. Under `v0.1.2-gate2`, `sharegpt` sustained `887.0 tok/s` on `nemochonk-95b` (TTFT P50 `68.7ms`, TPOT P50 `7.6ms`) and `875.8 tok/s` on `qwen4-35b` (TTFT P50 `66.2ms`, TPOT P50 `8.8ms`).
- **Phase 2A & 2B (Overload):** `45s` baseline (`fail_fast=false`), hot reload (`POST /admin/v1/reload`, `~28ms`, `0` drops), then `180s` flood (`fail_fast=true`, `c=30`, `8K->16K` prompts on `qwen4-35b`) alongside `nemochonk-95b` background traffic.
- **Phase 3A & 3B (Contention, `MPS = OFF`):** GPU 0 saturation (`c=16+16` on `nemochonk-95b` + `qwen4-35b`) and GPU 1 dense-30B noisy neighbor (`c=8+16` on `nemochonk-95b` + `muse-glimmer-30b`).
- **Phase 4A & 4B (Hard Kill & Zombie Freeze):** `kill -9 :30003` with restart at `+60s`, followed by a `40s` cgroup freeze (`docker pause` / `SIGSTOP`) and `docker unpause` (`SIGCONT`).

![Before vs After v0.1.1 vs v0.1.2](assets/fig2_before_after_v011_vs_v012.png)

Detaching `nvidia-smi --loop=1` via `setsid ... </dev/null` in `v0.1.2-gate2` captured `2,444` continuous per-second GPU rows (`1,222`/GPU; GPU 0 peak `92,675 MiB` / `100.0%` util / `72.9 C` / `395.2 W`; GPU 1 peak `93,645 MiB` / `100.0%` util / `73.3 C` / `396.9 W`) plus `3,460` engine telemetry samples (`11` live `vllm:` series on `:30001`).

Phase 1A also surfaced a silent telemetry bug: `v0.1.1-gate1` engines hit `98.08%` (`qwen4-35b`) and `99.53%` (`muse-glimmer-30b`) RadixAttention cache rates in Prometheus, yet returned `prompt_tokens_details.cached_tokens: null` (`0/248` and `0/140`) in OpenAI JSON because SGLang requires `--enable-cache-report`. Emitting `--enable-cache-report` in `v0.1.2-gate2` restored `100.0%` JSON preservation (`248/248` Qwen4, `63.7%` tokens cached; `140/140` Muse-Glimmer, `75.7%` cached). Mistral's preview `vllm` fork on `nemochonk-95b` still omits JSON `cached_tokens` despite `76.48%` `vllm_prometheus` caching (cutting Phase 1B `prefix_repetition` median TTFT from `165.5ms` to `88.8ms`).

## 3. Deep Dive 1: The Hybrid SSM/Mamba Admission Blind Spot

Standard LLM routers shed overload when `kv_usage >= kv_hard_cap` (e.g., `0.92`). That works on pure-Attention Transformers where long prompts exhaust KV blocks first. On hybrid SSM/Mamba/GDN models like `Qwen4-35B-A3B`, recurrent state tensors impose a fixed concurrency limit (`max_running_requests = 22`).

In Phase 2B on `v0.1.1-gate1` (`fail_fast=true`, `c=30`, `8K` escalating to `16K`), `sglang:token_usage` plateaued at **`0.6000`** (`< 0.92`) even on `16K` prompts while `sglang:num_queue_reqs` piled up to **`28.0`**. Because KV-only admission never tripped (`0` HTTP `429`), prompts queued for `18.6s-27.7s` TTFT, chunked prefill starved decode beyond `max_tbt_stall_ms=5000ms`, and the slice suffered **`83` mid-stream aborts**, **`8` reactive Zombie-TBT breaker trips**, and **`9,845` HTTP `503`** responses with only **`24` `200 OK`** completions.

In `v0.1.2-gate2`, `ScoreCandidates` checks `queue_hard_cap` alongside `kv_hard_cap`, emitting distinct **HTTP `429 Too Many Requests`** (`Retry-After: 1`) on overload while reserving HTTP `503` for `OPEN` breakers or dead backends. With `queue_hard_cap = 18`:

- **Completed `200 OK`:** `24 -> 50` (**`2.08x`**).
- **Reactive `503`s:** `9,845 -> 0`.
- **Proactive `429`s:** `0 -> 304` (P50 `26.0ms`, P99 `102.9ms`).
- **TTFT P50 (`200 OK`):** `18,592.4ms -> 11,674.6ms` (**`-37.2%`**).
- **Sibling isolation:** `nemochonk-95b` background held `408/408` (`100.0%` `200 OK`, TTFT P50 `199.8ms`).

**Remaining token-volume gap (`66` aborts):** Although `v0.1.2-gate2` already accounts atomically for `localInFlight` against `queue_hard_cap` (`scorer.go:156,203`, `proxy.go:455-507`), `queue_hard_cap = 18` caps concurrency by **request count only**, not prefill token volume. Up to `18` concurrent `8K-16K`-token prompts (`144K-295K` prefill tokens) can still enter GPU 0 simultaneously, pushing chunked-prefill stalls past the `5s` TBT watchdog (`max_tbt_stall_ms = 5000ms`). Adding token-weighted prefill admission (`max_prefill_tokens_in_flight`) is the exact `v0.1.3` follow-up.

## 4. Deep Dive 2: Sub-Second Zombie-GPU Isolation & Zero Thundering Herd

1. **Hard Kill (`kill -9 :30003`, Phase 4A):** Tripped `CLOSED -> OPEN` in **`47.0ms`** (`55.0ms` in `v0.1.1`), fast-failing `13,099` requests (`5.6ms` P50 / `14.6ms` P99). In `v0.1.1`, exponential cooldown (`15s -> 120s`) wasted **`58.85s`** (`60.02s` total) after port `30003` returned `/health 200 OK` following its `109.79s` restart. In `v0.1.2`, health-assisted fast re-probe monitors healthy scrapes during `OPEN`, enforces a `5.0s` anti-flap floor (`20:40:05.6Z -> 20:40:11.1Z`), and fires a single-flight `HALF_OPEN` `max_tokens: 4` decode probe. The slice returned `CLOSED` at `20:40:13.873Z` (**`0.00s` dead-wait**, `0.98s` ahead of the harness `1s` health poll), with **`0` Thundering Herd** and **`1,028/1,028` (`100%`)** sibling isolation (`512/512` `nemochonk-95b`, `516/516` `qwen4-35b`).
2. **Zombie-GPU `SIGSTOP` (`docker pause :30003`, Phase 4B):** Freezing a slice with only 2 active decode streams took **`34.89s`** (`34,889ms`) in `v0.1.1` waiting for a 3rd stream to hit `ttft_timeout_ms=30s`. Pairing consecutive scrape timeouts with active streams (`scrape_and_stream_stall`) cut detection to **`1.07s`** (`1,069ms`, **`32.6x` faster**), fast-failing `2,224` requests at `5.4ms` P50 (`15.5ms` P99). Post-`SIGCONT` recovery dropped `4.0x` (`11.30s -> 2.80s`), with **`0` Thundering Herd** and **`428/428` (`100%`)** sibling isolation (`204/204` + `224/224`).
3. **Slow-Burn & Non-Consecutive Stalls (Phases 3A & 3B):** In Phase 3A (`MPS = OFF`, `7.94x-12.08x` TTFT surge), `v0.1.2` EWMA tracking flagged `degraded=True` on both GPU 0 slices (`nemochonk` `1,746.1ms` vs `76.1ms` baseline; `qwen4` `1,913.7ms` vs `86.3ms`), shed **`131` excess requests via `429`** (`3.1-5.4ms`) with **`0` aborts**, and auto-cleared `degraded=False`. In Phase 3B, `window_tbt_zombie:3` tripped `OPEN` **`2` times** despite interleaved healthy completions (`100` `503`s at `4.2ms`), recovered in `2.73-2.88s`, and kept `nemochonk-95b` at `160/160` (`100%`).

## 5. Quality Verification: Zero Quantization Collapse Under Co-Tenancy

We graded **`9/9` official suites** (`IFEval`, `HumanEval`, `HumanEval+` `80x` tests, `GPQA Diamond` zero-shot CoT, seed `42`, `temperature=0.0`, `stream=true`) across all **`2,709` prompts** routed through Mesh `:8080`: **`2,709/2,709` (`100.0%`) `200 OK`**, `0` retries, `0` breaker trips.

| Model (Backend) | IFEval Prompt (Strict/Loose) | IFEval Inst (Strict/Loose) | HumanEval Base | HumanEval+ | GPQA (Strict/Flex) | Truncated (IF/HE+/GPQA) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **`nemochonk-95b`** (vLLM `TP=2`) | `82.62%` / `83.92%` | `86.21%` / `87.05%` | `89.0%` | `84.8%` | `62.12%` / `70.20%` | `112` / `45` / `77` |
| **`qwen4-35b`** (NVFP4 + PLE, GPU 0) | `72.46%` / `78.19%` | `79.98%` / `83.69%` | `90.2%` | `84.8%` | `71.72%` / `78.28%` | `144` / `14` / `49` |
| **`muse-glimmer-30b`** (NVFP4, GPU 1) | `60.44%` / `60.81%` | `68.47%` / `68.82%` | `54.9%` | `53.0%` | `55.56%` / `69.19%` | `294` / `76` / `90` |

![Tier-2 Quality Benchmarks](assets/fig3_tier2_quality_evals.png)

- **Zero NVFP4 / PLE collapse on Hopper `sm_90`:** `qwen4-35b` with NVFP4 Marlin and its `20.5B` FP8 PLE table pinned in Host RAM hit **`90.2%` HumanEval**, **`84.8%` HumanEval+**, and **`78.28%` GPQA Diamond** (ahead of the `95B` flagship on HumanEval Base and GPQA Diamond). `nemochonk-95b` reached **`82.62%` IFEval**, **`89.0%` HumanEval**, **`84.8%` HumanEval+**, and **`70.20%` GPQA Diamond**.
- **Honest diagnosis of `muse-glimmer-30b`:** Lower IFEval (`60.44%`) and HumanEval+ (`53.0%`) came from **token-budget truncation, not NVFP4 collapse**. Without `--reasoning-parser`, `Muse-Glimmer-1.5` wrote verbose `to=self` traces that hit `max_tokens=2048` before `assistant to=user` on `294/541` IFEval and `76/164` HumanEval+ runs. On the `88` non-truncated HumanEval+ items, pass rate exceeded `95%`, and at `max_tokens=4096` on GPQA Diamond it scored **`69.19%`** flexible-extract (`90/198` still truncated).

## 6. Open-Core Trust Boundary, Limitations & What Comes Next

Every component above is Apache-2.0: [`magic-box-mesh`](https://github.com/vantbhp/magic-box-mesh), [`cuda-magic-box`](https://github.com/vantbhp/cuda-magic-box), [`rocm-magic-box`](https://github.com/vantbhp/rocm-magic-box) (`v0.1.2-gate1`), [`nki-magic-box`](https://github.com/vantbhp/nki-magic-box) (`v0.1.2-gate1`), and [`vaegis-sec`](https://github.com/vantbhp/vaegis-sec) (`v1.1.7`, `brew tap vantbhp/vaegis-sec`).

Per [`SECURITY.md`](https://github.com/vantbhp/magic-box-mesh/blob/main/SECURITY.md), we enforce a strict **Open-Core trust boundary**:
- **Open-Source Internal Stack (`Safe-by-Default`):** Runs inside trusted private networks (Tailscale `100.64.0.0/10`, WireGuard, VPC, LAN) with `require_private_bind: true`, `expose_debug_headers: false`, `trust_internal_routing_headers: false`, loopback admin auth, and SSRF guards (`3/3 PASS` in `g8_security_proof.json`).
- **Commercial External Edge (`VAegis`):** Public Internet API gateway requirements sit outside internal routing inside **VAegis Gateway** under **WINNIELAB Company Limited** at [v-aegis.com](https://v-aegis.com).

![Open-Core Architecture Stack](assets/fig4_vaegis_opencore_stack.png)

### Limitations & Roadmap
- **`MPS = OFF`:** Both runs disabled NVIDIA MPS; Phase 3A (`7.94x-12.08x` TTFT) and Phase 3B (`2.90x` NVLink AllReduce straggler hit) prove unisolated SM contention persists until asymmetric MPS SM caps are tested.
- **Single-Vendor Live Silicon:** Gate-2 silicon evidence so far covers `2x NVIDIA H100 NVL` only; AMD Instinct MI300X (`rocm-magic-box`) and cross-vendor NVIDIA+AMD L7 routing are next.
- **`v0.1.3` Polish:** Close the `66`-abort Phase 2B prefill-token window via token-weighted `max_prefill_tokens_in_flight` admission control (complementing request-count `queue_hard_cap`), and stamp wall-clock `m.now()` on `ObserveTelemetry` scrape-failure trips.

Artifacts and scripts: [`vantbhp/magic-box-mesh`](https://github.com/vantbhp/magic-box-mesh) · [`vantbhp/cuda-magic-box`](https://github.com/vantbhp/cuda-magic-box) · [Hugging Face (`vantbhp`)](https://huggingface.co/vantbhp) · [v-aegis.com](https://v-aegis.com).
