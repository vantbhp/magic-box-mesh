# magic-box-mesh

[![Gate-1 Pure-Go CI](https://github.com/vantbhp/magic-box-mesh/actions/workflows/gate1.yml/badge.svg)](https://github.com/vantbhp/magic-box-mesh/actions/workflows/gate1.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Go 1.24+ (CGO_ENABLED=0)](https://img.shields.io/badge/Go-1.24%2B%20(CGO__ENABLED%3D0)-00ADD8.svg)](go.mod)
[![Stage: v0.1.2-gate2](https://img.shields.io/badge/Stage-v0.1.2--gate2-2E7D32.svg)](docs/GATE2_RUNBOOK.md)
[![Security Policy](https://img.shields.io/badge/Security-SECURITY.md-1565C0.svg)](SECURITY.md)

**Lightweight Bare-Metal AI Mesh & GPU Hypervisor Control Plane: Zero-Kubernetes Static Pure-Go L7 Router, KV-Cache Prefix Scorer, Zombie-GPU TBT Circuit Breaker & Surgical Kernel Canary Engine for Heterogeneous Accelerator Fleets.**

`magic-box-mesh` compiles to a single static pure-Go binary (`CGO_ENABLED=0`, sole external dependency [`go.yaml.in/yaml/v3`](go.mod)) sitting directly above bare-metal GPU and ASIC hypervisors ([`cuda-magic-box`](https://github.com/vantbhp/cuda-magic-box), [`rocm-magic-box`](https://github.com/vantbhp/rocm-magic-box), [`nki-magic-box`](https://github.com/vantbhp/nki-magic-box), and [`tpu-magic-box`](https://github.com/vantbhp/tpu-magic-box)). It unites NVIDIA Hopper/Blackwell, AMD Instinct CDNA 3/4, AWS Trainium2, and extensible Google Cloud TPU slices behind a single OpenAI (`/v1/*`) and Anthropic (`/v1/messages`) HTTP/SSE control plane over a private Tailscale Tailnet (`100.64.0.0/10`), WireGuard mesh, or bare-metal LAN, with **zero Kubernetes**, **zero Envoy/sidecar chain**, and **zero distributed brokers** (`etcd`, `NATS`, `ZMQ`, or `Redis`).

---

## `v0.1.2-gate2` Live Silicon Proof (`2x NVIDIA H100 NVL`, `9/9 PASS`)

Measured end-to-end on bare-metal `2x NVIDIA H100 NVL` (`187.16 GiB` total HBM, Hopper `sm_90`, `1.0 TiB` Host RAM, `MPS = OFF`) with unmodified `v0.1.2-gate2` release binaries against the `v0.1.1-gate1` baseline. Full technical deep-dive with charts: **[Serving 3 Models (~160B) on 2x H100 NVL Without Kubernetes](benchmarks/h100nvl_chaos/article_h100nvl_colocated_chaos.md)**; raw telemetry and methodology: [`chaos_test_report_v012.md`](benchmarks/h100nvl_chaos/chaos_test_report_v012.md) (`v0.1.2-gate2` A/B chaos proof) and [`chaos_test_report.md`](benchmarks/h100nvl_chaos/chaos_test_report.md) (`v0.1.1-gate1` baseline & `9/9` Tier-2 quality suites).

| Dimension | `v0.1.1-gate1` (Before) | `v0.1.2-gate2` (Live Silicon Proof) |
| :--- | :--- | :--- |
| **3-Model Co-Located Stack (~160B)** | Dual fake `node_id` workaround; `--fragment` rejected | **1 single `node_id` (`brev-h100nvl-01`)**: `nemochonk-95b` (`TP=2` vLLM Humming) + `qwen4-35b` (`TP=1` SGLang NVFP4 Marlin + `20.5B` PLE RAM offload) + `muse-glimmer-30b` (`TP=1` SGLang NVFP4); GPU 0 `91.2%` / GPU 1 `94.3%`, `0` OOM, `MPS = OFF`, `8/8` live `MESH-DOC-01..08` PASS |
| **`SIGSTOP` Zombie-GPU Detection (Phase 4B)** | `34.89s` detection | **`1.07s`** detection (**`32.6x`** faster via `scrape_and_stream_stall`), `0` Thundering Herd, `428/428` sibling `200 OK` |
| **Hard Kill (`kill -9`) Recovery (Phase 4A)** | `60.02s` dead-wait after `/health 200` | **`0.00s`** dead-wait after `/health 200` (`47.0ms` trip), `0` Thundering Herd, `1,028/1,028` sibling `200 OK` |
| **Hybrid Mamba Flood (Phase 2B, `qwen4-35b`, `queue_hard_cap=18`)** | `24` `200 OK`, `9,845` `503`, `0` `429`, TTFT P50 `18,592ms` | **`50`** `200 OK` (`2.08x`), **`0`** `503`, **`304`** proactive HTTP `429` (`26.0ms` P50), TTFT P50 **`-37.2%`** (`18,592ms` -> `11,675ms`), `408/408` sibling `200 OK` |
| **SGLang `cached_tokens` & OSS Security** | `0.0%` JSON `cached_tokens`; `6` `X-MagicBox-*` headers leaked | **`100.0%`** JSON `cached_tokens` (`248/248` Qwen4, `140/140` Muse-Glimmer); Safe-by-Default OSS security **`3/3 PASS`** (`0` leaked `X-MagicBox-*` headers) |
| **Tier-2 Quality (`9/9` Official Suites via Mesh `:8080`)** | Identical weights and quantization kernels | **`2,709/2,709`** `200 OK`, `0` retries (`IFEval`, `HumanEval`, `HumanEval+`, `GPQA Diamond`): `qwen4-35b` **`90.2%`** HumanEval / **`84.8%`** HumanEval+ / **`78.28%`** GPQA Diamond |

**Quick Try (Zero GPU, Zero Kubernetes):**

```bash
CGO_ENABLED=0 go build -trimpath -buildvcs=false -o build/magic-box-mesh ./cmd/magic-box-mesh
./build/magic-box-mesh plan --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --strict
./build/magic-box-mesh doctor --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --mock-env mixed_3vendor_healthy --json
```

---

## What's New in `v0.1.2-gate2`

Driven by live 2x NVIDIA H100 NVL chaos stress testing ([`v0.1.2-gate2` Silicon Proof](benchmarks/h100nvl_chaos/chaos_test_report_v012.md) and [`v0.1.1-gate1` Baseline Report](benchmarks/h100nvl_chaos/chaos_test_report.md)) and open-source security hardening ([`SECURITY.md`](SECURITY.md)):

- **Queue-Depth Admission Control & Distinct HTTP `429`:** Optional `queue_soft_cap` and `queue_hard_cap` (global and per-slice) complement KV hard-cap shedding for hybrid SSM/Mamba engines, returning HTTP `429 Too Many Requests` (`Retry-After: 1`, `rate_limit_error` / `slice_overloaded`, `magic_box_mesh_rejected_429_total`) while keeping HTTP `503` exclusively for `OPEN` breakers or zero healthy backends.
- **Slow-Burn Latency Routing & Sliding-Window Stall Breaker:** Composite scoring adds optional `w_latency` with `latency_ref_ttft_ms`/`latency_ref_tbt_ms`, per-pool and per-slice `ttft_timeout_ms`/`max_tbt_stall_ms` overrides, rolling TTFT EWMA slow-burn degradation tracking (`degraded` soft routing penalty and optional trip), and `window_zombie_count_to_trip` sliding-window stall detection immune to interleaved successes.
- **Health-Assisted Fast Re-Probe & `SIGSTOP` Fast-Detect:** Consecutive healthy scrapes during `OPEN` accelerate transition into single-flight `HALF_OPEN` synthetic probing (with a `5s` anti-flap floor and zero thundering herd), while consecutive scrape failures coinciding with active streams or recent stalls trip `CLOSED -> OPEN` (`scrape_and_stream_stall`) without waiting for a full TTFT timeout.
- **Single-Host Static Co-Location & `--node-fragment`:** Adds `nvidia_static_colocated` per-GPU HBM conservation in `MESH-GUARD-04`, Hopper `sm_90a` 4-bit Marlin/Humming `INFO` diagnostics in `MESH-GUARD-05`, repeatable `--node-fragment` (`magic-box-node/v1`) ingestion on `validate`, `plan`, `serve`, and `doctor`, and loopback `tailscale_ip` acceptance in `MESH-DOC-03` under `loopback_mock`.
- **Safe-by-Default OSS Security Posture:** Defaults `network.expose_debug_headers: false`, `routing.trust_internal_routing_headers: false`, `network.require_private_bind: true`, and fail-closed non-loopback admin auth enforcement. See [`SECURITY.md`](SECURITY.md) for the trust boundary and vulnerability disclosure policy.

---

## Competitive Differentiation

Incumbent open-source inference control planes were designed primarily for hyperscale Kubernetes fleets running multi-component proxy and broker topologies. `magic-box-mesh` targets teams operating heterogeneous bare-metal accelerators across NVIDIA Brev, AMD Developer Cloud, AWS EC2, and colocation racks who need deterministic single-binary simplicity and hypervisor slice awareness.

| Dimension | `llm-d` (`v1.0`/`v1.1` + GAIE EPP) | NVIDIA Dynamo (`ai-dynamo/dynamo`) | AIBrix (`vllm-project/aibrix`) | **`magic-box-mesh`** (`v0.1.0-gate1`) |
| :--- | :--- | :--- | :--- | :--- |
| **Verified Sources** | [llm-d/llm-d](https://github.com/llm-d/llm-d), [llm-d.ai](https://llm-d.ai/), [gateway-api-inference-extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo), [docs.nvidia.com/dynamo](https://docs.nvidia.com/dynamo/) | [vllm-project/aibrix](https://github.com/vllm-project/aibrix), [aibrix.readthedocs.io](https://aibrix.readthedocs.io/), [arXiv:2504.03648](https://arxiv.org/abs/2504.03648) | Clean-room pure Go (`CGO_ENABLED=0`) uniting `cuda-magic-box`, `rocm-magic-box`, `nki-magic-box`, and `tpu-magic-box` |
| **Control-Plane Stack** | Envoy / Istio Gateway + Go EPP (`ext-proc`) + global KV indexer + ZMQ `kv-events` + `InferencePool` CRDs | Rust distributed runtime (`lib/runtime`) + Python workers + NATS/etcd (or K8s Operator/Grove) + KVBM + NIXL | K8s API + Envoy Gateway + `ext_proc` router + CRD controllers + Unified AI Runtime sidecar + Redis / InfiniStore / PrisKV | **1 static Go binary**, in-memory 64-shard prefix index, agentless HTTP `/metrics` scraper, physically isolated Data & Admin servers |
| **Kubernetes Dependency** | K8s-primary (`InferencePool` CRDs); `nok8s`/`file-discovery` still runs Envoy + EPP containers | K8s-primary (Operator/Grove); bare-metal requires self-hosting NATS + etcd + worker wrappers | **Hard K8s dependency** (requires K8s / Kind / K3s) | **Zero-Kubernetes native** (bare-metal Linux/macOS binary + Tailscale `100.64.0.0/10`, Docker Compose, `systemd` & SSH emitter) |
| **Multi-Vendor Accelerators** | Engine-delegated via upstream vLLM / SGLang plugins (pod-opaque) | NVIDIA-primary (CUDA/NIXL); ROCm experimental; Trainium/TPU not primary targets | NVIDIA-primary; other accelerators only via opaque K8s pods | **First-class 3+ vendor bare-metal mesh** (NVIDIA + AMD + AWS Trainium2 + extensible TPU) with static cross-vendor collective isolation guards |
| **Slice-Level Awareness** | Pod-level opaque | NVIDIA MIG/MPS via KAI-Scheduler; no AMD XCD or Trainium2 LNC/Torus | Pod/MIG indirect; no AMD XCD or Trainium2 LNC/Torus | **Native hypervisor slice model**: NVIDIA MIG / MPS / MPS-on-MIG / `H100_NVL` bridge pairs, AMD `SPX`/`DPX`/`QPX`/`CPX` + `NPS1`/`NPS2`/`NPS4`, Trainium2 `LNC=2` 2D Torus |
| **Zombie-GPU Stall Detection** | Endpoint health polling + admitter | Active canary health checks + RPC circuit breaker + CUDA XID fault tests | Proactive GPU failure diagnostics + P/D watchdogs | **Streaming 3-phase TTFT/TBT circuit breaker** (immune to `: keep-alive` spoofing & slow-client stalls), slice-level quarantine + `max_tokens: 4` real decode probe |
| **Surgical Kernel Canary** | `DisaggregatedSet` / `InferenceModelRewrite` splits (not kernel-patch coupled) | P/D pool splits; no `USE_PATCH=1/0` shadow + sticky auto-rollback gate | Header/marker routing; no native shadow + auto-rollback | **Built-in `USE_PATCH=1` vs `0` Canary Engine** (`split`, `shadow`, `split_and_shadow`) with sticky latched auto-rollback to `0%` |

---

## Five Core Pillars (`v0.1.0-gate1`)

### 1. Multi-Vendor Mesh Schema & Physical Cross-Vendor Guards (`MESH-GUARD-01..10`)

Every deployment is declared in a strict `apiVersion: magic-box-mesh/v1` YAML file decoded with `KnownFields(true)`, single-document enforcement, and a `2 MiB` config cap. Ten static invariants (`MESH-GUARD-01` through `MESH-GUARD-10`) reject physically impossible or insecure topologies before any socket binds:

- **Cross-Vendor Fabric & KV Isolation (`MESH-GUARD-01`, `MESH-GUARD-02`):** Guarantees single-vendor `fabric_domains[]`, matching `collective_stack` (`nccl` / `rccl` / `ncc_neuronlink` / `xla_ici`), and zero cross-vendor KV/RDMA domains. Cross-vendor serving is strictly HTTP/SSE L7 across distinct pools.
- **Silicon, Slice & Quantization Conservation (`MESH-GUARD-03`, `MESH-GUARD-04`, `MESH-GUARD-05`):** Enforces exact sibling hardware profiles, NVIDIA `H100_NVL` NVLink bridge pairs `(0,1)/(2,3)/(4,5)/(6,7)`, 8-slot MIG and `mps_on_mig` HBM limits, AMD `CPX` disjoint XCD slices & `NPS2` CDNA-4 rules, Trainium2 logical core math (`tp * pp <= chips * (physical_cores_per_chip / lnc_config)`), and native FP4/FP8 silicon support.
- **Spillover, Canary & Bind Safety (`MESH-GUARD-06..10`):** Verifies scoring weight conservation and `w_queue > w_cache`, paired `USE_PATCH=0` (`vanilla`) fallbacks for every surgical canary experiment, zero inline URL credentials or raw secret tokens in `*_env` fields, and `ip.Unmap()` private-network / Tailscale `100.64.0.0/10` bind isolation.

### 2. Composite-Scoring KV-Cache-Aware L7 Proxy

The data plane serves OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and Anthropic (`/v1/messages`) streaming SSE and non-streaming requests over a strict two-phase pre-commit / post-commit proxy pipeline:

- **Zero-Token-Splice Streaming & Bounded Memory:** Uses fixed `32 KiB` `sync.Pool` buffers with strict capacity guards, bounds request bodies via `http.MaxBytesReader` (default `16 MiB`, HTTP `413` on overflow), replaces `bufio.Scanner` with an incremental `2 MiB`-capped SSE parser, and performs per-attempt immutable JSON `"model"` rewriting when `pool.upstream_model_id` differs from the logical mesh `model_id`.
- **Tokenizer-Free 64-Shard Prefix Index:** Hashes canonicalized `(endpoint, model, sorted tools, messages)` byte streams with chained 128-bit truncated SHA-256 (`128 B` blocks, up to `256` blocks / `32 KiB`, `sha256(image_url)` substitution for inline vision payloads) into 64 bounded LRU-TTL shards (`65,536` blocks default) with O(1) `BumpSliceGeneration` invalidation on circuit trip, drain, or rollback.
- **Spillover Theorem Anti-Thundering-Herd Scoring:** Scores eligible slices with `Score(r, n) = w_cache * PrefixMatch(r, n) - w_queue * NormQueueDepth(n) - w_cost * NormCostTier(n)` enforcing `w_cache + w_queue + w_cost == 1.0` and **`w_queue > w_cache`** (default `0.35 / 0.55 / 0.10`, spillover threshold `w_cache / w_queue = 0.636`), paired with header-time `BaselineInFlight` delta reconciliation, KV soft ramp `[0.80, 0.95]` + hard-cap admission shedding, atomic `SelectAndAcquire`, and Power-of-Two Choices (P2C) tie-breaking within an epsilon band (`0.02`).

### 3. Agentless Prometheus `/metrics` Scraper

A pure-Go single-pass `bufio.Reader` parser (`4 MiB` response cap, `64 KiB` line cap, `CheckRedirect: http.ErrUseLastResponse`, `NaN`/`±Inf`/negative rejection) polls inference engines directly without sidecars or brokers:

- **SGLang (`sglang_prometheus`):** Normalizes both `sglang:` and `sglang_` prefixes (`num_running_reqs`, `num_queue_reqs`, `num_prefill_prealloc_queue_reqs`, `token_usage` in `[0.0, 1.0]`, and `cached_tokens_total` / `prompt_tokens_total` deltas), taking `max` across `tp_rank`/`pp_rank` per `dp_rank` and `sum` across `dp_rank`.
- **vLLM V0 & V1 (`vllm_prometheus`):** Reads `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_requests_swapped`, and `vllm:kv_cache_usage_perc` / `vllm:gpu_cache_usage_perc` natively as `[0.0, 1.0]` ratios (never dividing by 100), with counter-reset protection.
- **AWS Trainium2 (`vllm_neuron_prometheus`, `nki_gateway_prometheus`, `generic_prometheus`, `passive_only`):** Supports upstream `vllm-neuron` Prometheus series and `nki-magic-box` gateway gauges, degrading transparently to `localInFlight` when metrics are unavailable or stale.

### 4. "GPU Zombie" 3-Phase TTFT/TBT Circuit Breaker

Bare-metal accelerators can wedge inside a CUDA, HIP, or Neuron kernel while their HTTP `/health` endpoint continues returning `200 OK`. `internal/breaker` tracks live streaming progress across three watchdog phases: upstream response headers (`upstream_response_header_timeout_ms`), first semantic token (`ttft_timeout_ms`), and inter-token decode intervals (`max_tbt_stall_ms`):

- **Immune to `: keep-alive` Spoofing & Slow Clients:** The remaining-budget accumulator measures **only** time spent inside upstream `resp.Body.Read` and resets **only** when `ClassifySSELine` observes a genuine semantic token (`content`, `reasoning_content`, `reasoning`, `thinking`, `tool_calls`, `text`, `content_block_delta`, or `finish_reason`). SSE `: keep-alive` comments, empty deltas, slow downstream client `w.Write` stalls, and client cancellations (`r.Context().Canceled`) never cause false-positive trips.
- **Single-Flight Silicon Recovery:** Trips quarantine at slice granularity (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`), recovering through a single-flight `max_tokens: 4` real decode probe (default `half_open_max_probes: 1`) with idempotent lease release so a wedged GPU never suffers a recovery stampede.

### 5. Surgical Kernel Canary (`USE_PATCH=1` vs `0`) & Zero-K8s Bare-Metal Emitter

- **Sticky Auto-Rollback Canary Engine:** Pairs matched `vanilla` (`USE_PATCH=0`) and `surgical` (`USE_PATCH=1`) pools (`CUDA_BOX_USE_PATCH`, `ROCM_BOX_USE_PATCH`, `NKI_KERNEL_POLICY`) in `split`, `shadow`, or `split_and_shadow` mode with deterministic session stickiness. Any breach of error-rate, relative latency-ratio, or zombie-trip thresholds latches **`ROLLED_BACK` (`0%` split, `0%` shadow)** permanently, ignoring `X-MagicBox-Canary: force` and rolling window expiry until an authenticated operator calls `POST /admin/v1/canary/{id}/resume`. Async shadow requests are bounded by a `16`-slot semaphore, `256 KiB` body cap, `X-MagicBox-Shadow: 1` anti-loop header, and strict header sanitization stripping `Authorization`, `Cookie`, and `X-Api-Key`.
- **Zero-K8s Emitter & Isolated Admin Auth:** Emits deterministic Apache-2.0 artifacts (`docker-compose.mesh.yml` using exec-form `["CMD", "/usr/local/bin/magic-box-mesh", "healthcheck", ...]` for `gcr.io/distroless/static-debian12:nonroot`, `.env.mesh.example`, `mesh.yaml`, `deploy_ssh.sh` with `StrictHostKeyChecking=accept-new`, `verify_mesh.sh`, `magic-box-mesh.service`, `tailscale_acl_snippet.json`, `tailscale_up.sh`, and `emit_manifest.json`). All mutating `POST /admin/v1/*` routes run on a physically separate loopback `http.Server` guarded by constant-time SHA-256 + `crypto/subtle` verification of `admin_api_key_env` (`X-Admin-API-Key` or `Authorization: Bearer`).

---

## Flagship Mesh Presets

All three flagship presets under `configs/meshes/` are validated with `magic-box-mesh plan --strict` (Exit `0`, zero errors, zero warnings) on every Gate-1 CI run:

| Preset | Topology & Hypervisors United | Scoring Weights `(w_cache, w_queue, w_cost)` | Key Demonstrations |
| :--- | :--- | :---: | :--- |
| [`configs/meshes/flamo_heterogeneous_3vendor.yaml`](configs/meshes/flamo_heterogeneous_3vendor.yaml) | 6 nodes, 6 isolated fabric domains, 11 pools/slices: NVIDIA Brev (`8× B300_SXM` + `4× H100_NVL`), AMD Instinct (`8× MI355X` SPX + `1× MI355X` CPX 8-XCD), AWS Trainium2 (`2× trn2.48xlarge` `8+8` & `10+4+2` Torus) | `(0.35, 0.55, 0.10)` | Cross-vendor L7 federation (`flamo-deepseek-v4-750b`, `flamo-glm-5.4-750b`, `bge-m3-bf16`) with strict intra-vendor collective isolation & `upstream_model_id` rewriting |
| [`configs/meshes/brev_b300_h100nvl_tiered.yaml`](configs/meshes/brev_b300_h100nvl_tiered.yaml) | 3 NVIDIA Brev nodes (`8× B300_SXM`, `1× B300_SXM` MIG `4g.135gb` + `mps_on_mig` `3g.135gb`, `4× H100_NVL` bridge pair `[0,1]` + MIG + MPS), 8 pools, 9 slices | `(0.30, 0.50, 0.20)` | Multi-tier SLA weight overrides (`realtime` / `standard` / `batch`), ordinal `cost_tier_scores` (`hourly_usd: null`), and dense MIG/MPS-on-MIG packing |
| [`configs/meshes/canary_surgical_patch.yaml`](configs/meshes/canary_surgical_patch.yaml) | 2 matched 8-GPU nodes: `B300_SXM` (`CUDA_BOX_USE_PATCH=1` vs `0` in `split_and_shadow` `10%`/`25%`) + `MI355X` (`ROCM_BOX_USE_PATCH=1` vs `0` in pure `shadow` `0%`/`50%`) | `(0.40, 0.55, 0.05)` | Live A/B surgical kernel validation across matched 4+4 NUMA islands with sticky `ROLLED_BACK` (`0%`) killswitch protection |

---

## Verification Boundary

We enforce strict empirical separation between offline CPU-only pure-Go verification and live physical multi-vendor silicon telemetry. Every metric reported above is measured directly from live `2x NVIDIA H100 NVL` Gate-2 telemetry; **zero unmeasured metrics are claimed for pending AMD Instinct or AWS Trainium2 silicon runs.**

| Verification Gate | Environment | Status | What Is Verified |
| :--- | :--- | :--- | :--- |
| **Gate 1: Pure-Go Offline CI** | CPU-only Linux / macOS (`go 1.24+`, CI pinned `1.27.5`, zero `/dev/nvidia*`, `/dev/kfd`, `/dev/neuron*`, or `/dev/accel*`) | **Verified (`v0.1.2-gate2`)** | Acyclic 4-layer package DAG check; `gofmt`, `go vet`, `golangci-lint` v2; `CGO_ENABLED=1 go test -race -count=1 ./...` across all unit suites and 6 loopback HTTP/SSE E2E scenarios (`TestE2E_KVPrefixAffinity`, `TestE2E_AntiThunderingHerd`, `TestE2E_100StreamSSEIntegrity`, `TestE2E_ZombieGPUTBTCircuitBreaker`, `TestE2E_CanaryAutoRollback`, `TestE2E_CrossVendorPhysicalGuards`) with `0` skipped tests; `CGO_ENABLED=0` static ELF64 cross-compiles (`linux/amd64`, `linux/arm64`) audited for `PT_INTERP == 0` & `PT_DYNAMIC == 0` + `build/SHA256SUMS`; compiled-binary CLI E2E across all 3 flagship presets + 2 negative fixtures; `anti_mockup_check.py`, `check_spdx.py`, `check_clean_room.py`; distroless Docker build & `version` smoke check |
| **Gate 2: Multi-Vendor Bare-Metal Silicon** | Live NVIDIA Brev (`cuda-magic-box`) + AMD Developer Cloud (`rocm-magic-box`) + AWS EC2 `trn2.48xlarge` (`nki-magic-box`) over Tailscale `100.64.0.0/10` | **NVIDIA `2x H100 NVL` Verified (`v0.1.2-gate2`, `9/9 PASS`); AMD & Trainium2 Pending** ([Runbook](docs/GATE2_RUNBOOK.md), [`v0.1.2` Proof](benchmarks/h100nvl_chaos/chaos_test_report_v012.md), [`v0.1.1` Baseline & Tier-2 Quality](benchmarks/h100nvl_chaos/chaos_test_report.md)) | **Verified (`2x NVIDIA H100 NVL`, `v0.1.2-gate2`):** 3-model (~160B) co-location on `1` single `node_id` (`brev-h100nvl-01`, `MPS = OFF`), `8/8` live `MESH-DOC-01..08`, `9/9` chaos/telemetry/security goals PASS (`1.07s` `SIGSTOP` detect, `0.00s` Hard Kill recovery dead-wait, `0` Thundering Herd, Phase 2B Mamba HTTP `429` shedding, `100.0%` SGLang `cached_tokens`, `3/3` Safe-by-Default security proof), plus `9/9` official Tier-2 quality suites (`2,709/2,709` `200 OK`, `0` retries). **Pending:** AMD Instinct (`rocm-magic-box`) and AWS Trainium2 (`nki-magic-box`) cross-vendor Tailnet Gate-2 drills |

For full system internals, state machines, mathematical proofs, and security controls, see [`docs/architecture.md`](docs/architecture.md).

---

## Quick Start

### 1. Build the Static Binary (`CGO_ENABLED=0`)

Requires Go `1.24+` (or `make build`):

```bash
CGO_ENABLED=0 go build -trimpath -buildvcs=false \
  -o build/magic-box-mesh ./cmd/magic-box-mesh
```

Cross-compile static Linux binaries (`linux/amd64` and `linux/arm64`):

```bash
make build-all
```

### 2. Core Control-Plane Workflows

```bash
# 1. Validate schema & all 10 physical/security guards (MESH-GUARD-01..10)
./build/magic-box-mesh validate --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --strict

# 2. Compute deterministic topology, HBM utilization & routing plan
./build/magic-box-mesh plan --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --strict
./build/magic-box-mesh plan --mesh configs/meshes/brev_b300_h100nvl_tiered.yaml --strict --json
./build/magic-box-mesh plan --mesh configs/meshes/canary_surgical_patch.yaml --strict

# 3. Emit Zero-K8s Compose, SSH/systemd, and Tailscale ACL deployment artifacts
./build/magic-box-mesh emit \
  --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml \
  --out-dir ./deploy_mesh \
  --format all

# 4. Run offline pre-flight host & mesh doctor (5 deterministic mock profiles)
./build/magic-box-mesh doctor \
  --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml \
  --mock-env mixed_3vendor_healthy \
  --json

# 5. Start the live Data Plane + isolated loopback Admin Plane
export MESH_API_KEY="replace-with-runtime-secret"
export MAGIC_BOX_ADMIN_API_KEY="replace-with-admin-secret"
./build/magic-box-mesh serve --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml

# 6. Probe liveness inside distroless containers (zero curl/wget/sh required)
./build/magic-box-mesh healthcheck --url http://127.0.0.1:9090/healthz --timeout 3s
```

### 3. Run the Full Gate-1 Offline Verification Suite

Reproduce the exact GitHub Actions Gate-1 pipeline locally (CPU-only, zero GPU hardware required):

```bash
bash ./scripts/run_gate1.sh
```

The runner emits deterministic verification artifacts under `reports/` (`gate1_report.json`, `gate1_summary.md`, `provenance.json`, `go_test.jsonl`, `binary_audit.json`, `cli_e2e_results.json`) and static cross-compiled binaries plus `SHA256SUMS` under `build/`.

Build and smoke-test the distroless container image:

```bash
docker build -f docker/Dockerfile -t magic-box-mesh:v0.1.0-gate1 .
docker run --rm magic-box-mesh:v0.1.0-gate1 version
```

---

## Magic Box GPU Hypervisor Ecosystem

`magic-box-mesh` is the cross-vendor bare-metal control plane uniting the **Magic Box** clean-room inference hypervisor family under shared Gate-1 offline verification discipline:

| Repository | Layer / Target Accelerator | Core Stack |
| :--- | :--- | :--- |
| [**`magic-box-mesh`**](https://github.com/vantbhp/magic-box-mesh) *(this repo)* | **Multi-Vendor Bare-Metal Control Plane** | Static Go (`CGO_ENABLED=0`) L7 OpenAI/Anthropic Proxy + KV Prefix Scorer + Zombie-GPU TBT Breaker + Surgical Canary + Tailscale/SSH/Compose Emitter |
| [**`cuda-magic-box`**](https://github.com/vantbhp/cuda-magic-box) | NVIDIA Hopper (`H100` / `H100 NVL` / `H200`, `sm_90a`) & Blackwell (`B200` `sm_100a` / `B300` `sm_103a`) | SGLang + FlashInfer + TRT-LLM + DeepGEMM + MIG / MPS / MPS-on-MIG |
| [**`rocm-magic-box`**](https://github.com/vantbhp/rocm-magic-box) | AMD Instinct `MI300X` / `MI325X` (`gfx942`) & `MI350X` / `MI355X` (`gfx950`) | SGLang + AITER + HIP + XCD (`SPX`/`DPX`/`QPX`/`CPX`) |
| [**`nki-magic-box`**](https://github.com/vantbhp/nki-magic-box) | AWS Trainium (`trn1` / `trn2` / `trn3`) | NKI + 2D Torus Planner + `neuronx-cc` `.neff` CI |
| [**`tpu-magic-box`**](https://github.com/vantbhp/tpu-magic-box) | Google Cloud TPU | JAX / Pallas Backend |

---

## Security & Open-Core Trust Boundary

- **Apache-2.0 Open-Source Internal Control Plane:** `magic-box-mesh` is designed for trusted private networks (Tailscale Tailnet `100.64.0.0/10`, WireGuard mesh, or bare-metal VPC/LAN). It ships Safe-by-Default (`network.expose_debug_headers: false`, `routing.trust_internal_routing_headers: false`, `network.require_private_bind: true`, and fail-closed non-loopback admin authentication). See [`SECURITY.md`](SECURITY.md) for deployment controls and vulnerability disclosure.
- **Commercial Enterprise Edge Boundary:** For internet-facing commercial deployments requiring an external enterprise edge gateway and perimeter controls in front of private bare-metal meshes, see the commercial **VAegis** ecosystem at [https://v-aegis.com](https://v-aegis.com).

---

## License, Trademark & Independent Project Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).

- **Trademark Notice:** NVIDIA, CUDA, Hopper, Blackwell, NVLink, NVSwitch, Nsight, NCCL, TensorRT, Brev, and NVIDIA Dynamo are trademarks and/or registered trademarks of NVIDIA Corporation. AMD, Instinct, ROCm, CDNA, Infinity Fabric, and RCCL are trademarks of Advanced Micro Devices, Inc. Amazon Web Services, AWS, AWS Trainium, AWS Neuron, NeuronCore, NeuronLink, and Elastic Fabric Adapter (EFA) are trademarks of Amazon.com, Inc. or its affiliates. Google, Google Cloud, Cloud TPU, and JAX are trademarks of Google LLC. Tailscale, Tailnet, and MagicDNS are trademarks of Tailscale Inc. WireGuard is a registered trademark of Jason A. Donenfeld. Docker is a trademark of Docker, Inc. Kubernetes, Envoy, and Prometheus are trademarks of The Linux Foundation / CNCF. VMware is a registered trademark of Broadcom Inc. / VMware LLC, referenced solely as a descriptive architectural analogy for GPU virtualization. OpenAI and Anthropic are trademarks of their respective owners, referenced solely to identify public HTTP inference API wire compatibility. vLLM, SGLang, llm-d, and AIBrix are open-source projects of their respective contributors, cited strictly for interoperability and comparison.
- **Independent Project Disclaimer:** `magic-box-mesh` is an independent, clean-room open-source project maintained by the Flamo / `magic-box-mesh` contributors and is **not affiliated with, endorsed by, sponsored by, or certified by NVIDIA Corporation, Advanced Micro Devices, Inc., Amazon.com, Inc. / AWS, Google LLC, Tailscale Inc., Docker, Inc., The Linux Foundation / CNCF, or Broadcom Inc. / VMware LLC.**
