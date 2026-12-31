# `magic-box-mesh` Architecture & Engineering Reference (`v0.1.1-gate1`)

This document specifies the internal package architecture, runtime state machines, mathematical routing invariants, streaming circuit-breaker semantics, surgical canary isolation controls, security boundaries, and the 15 locked P0/P1 engineering traps enforced by `vantbhp/magic-box-mesh` (`v0.1.1-gate1`, pure Go `CGO_ENABLED=0`).

---

## 1. Acyclic 4-Layer Go Package DAG

`magic-box-mesh` enforces a strict 4-layer acyclic import graph verified automatically during Stage 0 of [`scripts/run_gate1.sh`](../scripts/run_gate1.sh) via `go list`.

```mermaid
flowchart TD
    CMD["cmd/magic-box-mesh (Layer 3: CLI & Composition Root)"]
    E2E["tests/e2e (Layer 3: 6-Scenario Loopback SSE Harness)"]
    RTR["internal/router (Layer 2: Prefix Index, Scorer, SSE Proxy, Admin)"]
    TEL["internal/telemetry (Layer 1: Agentless Prometheus Scraper)"]
    BRK["internal/breaker (Layer 1: Zombie TTFT/TBT FSM & Watchdog)"]
    CNY["internal/canary (Layer 1: Split/Shadow & Sticky Auto-Rollback)"]
    EMT["internal/emitter (Layer 1: Compose, SSH/systemd & Tailscale Emitter)"]
    DOC["internal/doctor (Layer 2: Pre-Flight Security, Prometheus Parse & Mock/Live Auditor)"]
    PLN["internal/planner (Layer 0: Schema, Hardware, Guards MESH-GUARD-01..10)"]
    VER["internal/version (Layer 0: ldflags Build Metadata)"]
    TST["internal/testutil (Layer 0: Loopback HTTP/SSE SimBackend)"]

    CMD --> RTR
    CMD --> TEL
    CMD --> BRK
    CMD --> CNY
    CMD --> EMT
    CMD --> DOC
    CMD --> PLN
    CMD --> VER

    E2E --> RTR
    E2E --> TEL
    E2E --> BRK
    E2E --> CNY
    E2E --> PLN
    E2E --> TST

    RTR --> TEL
    RTR --> BRK
    RTR --> CNY
    RTR --> PLN

    TEL --> PLN
    BRK --> PLN
    CNY --> PLN
    EMT --> PLN
    EMT --> VER
    DOC --> PLN
    DOC --> TEL
```

### Layer Boundary Invariants

- **Layer 0 (`planner`, `version`, `testutil`):** Zero imports of other `internal/*` packages. `go.yaml.in/yaml/v3` (`v3.0.6`, 0 transitive dependencies) is the sole third-party module in `go.mod`.
- **Layer 1 (`telemetry`, `breaker`, `canary`, `emitter`):** May import Layer 0 only — **zero horizontal imports** among Layer-1 packages. Cross-cutting runtime reactions (`telemetry -> breaker` feed, `breaker -> prefix invalidation`, `canary rollback -> prefix invalidation`) are wired exclusively via callback hooks (`WithOnSnapshot`, `SetOnTrip`, `SetOnRollback`) in Layer 2/3.
- **Layer 2 (`router`, `doctor`):** Coordinates Layer 0 and Layer 1 (`telemetry`, `breaker`, `canary`, `planner`); `router` owns the physically isolated `DataHandler()` and `AdminHandler()` trees, and `doctor` runs pre-flight config guards and live Prometheus `/metrics` stream parsing via `telemetry.ParsePrometheusStream`. Neither imports the other.
- **Layer 3 (`cmd/magic-box-mesh`, `tests/e2e`):** Composition roots only; all business logic remains testable in Layer 0–2 without process-global state.

---

## 2. Physical Plane Separation & Operational States

`magic-box-mesh serve` instantiates **two distinct `http.Server` listeners** so administrative controls and cluster telemetry can never leak onto the inference data plane:

| Plane | Default Listener | Exposed Routes | Security Posture |
| :--- | :--- | :--- | :--- |
| **Data Plane** | `network.listen_data_plane` (default `127.0.0.1:8080`, Tailnet `100.64.x.y:8080` in prod) | `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `GET /healthz`, `GET /readyz` | Returns HTTP `404` on `/metrics` and `/admin/*`; optional constant-time auth via `data_plane_bearer_env` (`Authorization: Bearer` + Anthropic `x-api-key` on `/v1/messages*`); `http.MaxBytesReader` body cap (`16 MiB` default) + body read deadline |
| **Admin Plane** | `network.listen_admin` (default `127.0.0.1:9090`) | `GET /healthz`, `GET /readyz`, `GET /metrics`, `GET /admin/v1/state`, `POST /admin/v1/drain`, `POST /admin/v1/reload`, `POST /admin/v1/breaker/{id}/{open,drain,reset}`, `POST /admin/v1/canary/{id}/{rollback,resume}` | Loopback-bound by default; `/metrics`, `/admin/v1/state`, and all mutating `POST /admin/v1/*` routes enforce constant-time SHA-256 + `crypto/subtle` auth via `admin_api_key_env` (or `admin_bearer_env`), failing closed if non-loopback without auth |

Every data-plane response emits non-sensitive routing observability headers: `X-MagicBox-Mesh-State`, `X-MagicBox-Node`, `X-MagicBox-Pool`, `X-MagicBox-Slice`, `X-MagicBox-Vendor`, and `X-MagicBox-Canary-Role` (`baseline` | `canary` | `none`).

### Five Runtime Operational States

1. **`LOADING`:** Process bound sockets and initial telemetry scrape/warmup pass is underway (`/healthz` = `200`, `/readyz` = `503`, `/v1/*` = `503 Retry-After: 2`).
2. **`EMPTY_NO_HEALTHY_BACKENDS`:** Zero slices across the mesh (or requested model) are eligible — fail-closed `/v1/*` = `503`, `/readyz` = `503`. Never forwards into a tripped zombie GPU.
3. **`DEGRADED`:** At least one slice is healthy, while one or more slices are `OPEN`/`HALF_OPEN`/`STALE` or a canary is `ROLLED_BACK` (`/readyz` = `200`, header `X-MagicBox-Mesh-State: degraded`).
4. **`STEADY`:** All configured pools have healthy slices with fresh telemetry and active canary experiments within rollback budgets (`/readyz` = `200`, header `X-MagicBox-Mesh-State: steady`).
5. **`DRAINING`:** Triggered by `SIGINT`/`SIGTERM` or `POST /admin/v1/drain` (`/readyz` flips immediately to `503` while active SSE streams finish within `shutdown_drain_timeout_ms`).

---

## 3. Two-Phase Pre-Commit / Post-Commit SSE Proxy State Machine

To make mid-stream token splicing structurally impossible (`TRAP-01`), `internal/router/proxy.go` splits request execution into two distinct functions with no shared retry loop:

```mermaid
stateDiagram-v2
    [*] --> BodyBounded: "MaxBytesReader (16 MiB default)"
    BodyBounded --> Reject413: "Exceeds max_request_body_bytes"
    BodyBounded --> CandidateSelect: "JSON parse + Canary Decide + Prefix Lookup"

    CandidateSelect --> FailClosed503: "0 eligible slices (EMPTY / saturated)"
    CandidateSelect --> PreCommitAttempt: "SelectAndAcquire (atomic InFlight++)"

    state PreCommitAttempt {
        [*] --> DialUpstream: "Immutable upstream_model_id rewrite + CheckRedirect blocked"
        DialUpstream --> WaitHeaders: "upstream_response_header_timeout_ms watchdog"
        WaitHeaders --> BufferPreToken: "HTTP 200 SSE -> buffer up to 4 MiB; zero bytes written to client"
        WaitHeaders --> PreCommitFail: "TCP error / 5xx / header timeout"
        BufferPreToken --> PreCommitFail: "ttft_timeout_ms expired (keepalive-only stall) / EOF before token"
        BufferPreToken --> FirstSemanticToken: "ClassifySSELine == SSEFrameSemanticToken or non-SSE 200"
    }

    PreCommitAttempt --> RetryNextSlice: "Retryable failure & attempts < max_pre_first_byte_retries"
    RetryNextSlice --> CandidateSelect: "Exclude failed slice; record breaker outcome"
    PreCommitAttempt --> Error502or504: "Retries exhausted or client canceled (0 breaker penalty)"

    PreCommitAttempt --> CommitAndStream: "COMMIT POINT: flush headers + preCommitBuf once"

    state CommitAndStream {
        [*] --> StreamLoop: "No retry loop exists in this function"
        StreamLoop --> ReadChunk: "Fixed 32 KiB sync.Pool buffer + 2 MiB incremental SSEParser"
        ReadChunk --> WatchdogReset: "Semantic token observed -> reset TBT budget"
        ReadChunk --> WatchdogAdvance: "Keepalive / empty delta -> TBT budget NOT reset"
        WatchdogAdvance --> PostCommitAbort: "Remaining upstream read budget >= max_tbt_stall_ms"
        WatchdogReset --> WriteClient: "Write to w + Flusher (excluded from TBT timer)"
        WriteClient --> StreamLoop: "More frames"
        WriteClient --> CleanDone: "data: [DONE] or Anthropic message_stop"
        PostCommitAbort --> TerminalEvent: "Emit single event: error + trip breaker"
    }

    CommitAndStream --> RecordWarmPrefix: "Record prefix only after >= 1 healthy semantic token"
    RecordWarmPrefix --> [*]
    TerminalEvent --> [*]
    Reject413 --> [*]
    FailClosed503 --> [*]
    Error502or504 --> [*]
```

### Structural Proxy Guarantees

- **Pre-Commit Isolation:** `attemptPreCommit` never writes a single byte or header to the client `http.ResponseWriter`. Upstream `: keep-alive` comments received before the first semantic token are held in a `4 MiB`-capped `preCommitBuf`; if the backend stalls before emitting a real token, `magic-box-mesh` cleanly retries a healthy sibling slice without leaking corrupted SSE framing.
- **No Post-Commit Retry:** Once `commitAndStream` writes response headers and `preCommitBuf`, retries are impossible by construction. An upstream stall mid-stream trips the slice breaker and emits a single deterministic terminal frame (`event: error`) before closing.
- **Zero `bufio.Scanner` & Zero Pool Aliasing:** `internal/router/sse_parser.go` implements a custom incremental byte parser handling `\r\n`, 1-byte TCP splits across multi-byte UTF-8 sequences, and tool-call JSON payloads up to `2 MiB` (`MaxSSELineBytes`). Network reads borrow fixed `32 KiB` buffers from `sync.Pool` guarded by `cap(*p) == 32*1024` on both `Get` and `Put`, copying partial SSE lines into non-aliased per-stream storage before release.
- **Immutable Request & Per-Attempt Model Rewriting:** When `pool.upstream_model_id` differs from the logical request `model` (e.g., routing logical `flamo-deepseek-v4-750b` across `flamo-deepseek-engram-750b` on Brev B300 and `deepseek-v4.1-flash-1214` on AMD MI355X), each upstream attempt rewrites only the top-level `"model"` JSON key into a fresh byte slice, preserving the original immutable `reqBody` for retries and shadow dispatch.

---

## 4. 64-Shard SHA-256 Prefix Index & Spillover Theorem

### 4.1 Tokenizer-Free Cryptographic Prefix Index (`internal/router/prefix.go`)

1. **Canonical Serialization:** Builds a deterministic byte stream prefixed with `v1\x00<endpoint>\x00<poolScope>\x00<model>\x00`. Sorted `tools` schemas are serialized **before** `messages[]` so any tool-definition change invalidates KV prefix affinity at block 0. Vision `image_url` payloads exceeding `256` bytes (such as inline base64 data URIs) are replaced with their SHA-256 hex digest so large images neither DoS the hasher nor evict system prompts. Canonicalization caps at `prefix_max_blocks * prefix_block_bytes` (`256 × 128 B = 32 KiB`).
2. **Chained 128-Bit SHA-256 Blocks:** For each block $k \in [0, K-1]$:
   $$H_k = \text{SHA256}\!\left(H_{k-1} \parallel \text{uint32\_be}(k) \parallel \text{block}_k\right)_{0..15}$$
   where $H_{-1}$ is initialized from a per-process 128-bit `crypto/rand` seed (preventing offline hash-flooding attacks; injectable deterministic seed in unit tests).
3. **64 Bounded LRU-TTL Shards & O(1) Invalidation:** Entries are partitioned across 64 independent single-mutex shards (`prefix_cache_capacity = 65,536` default, `1,024`/shard, inline fixed `[8]nodeSlot` array, `prefix_cache_ttl_sec = 300`). Each `nodeSlot` records `(sliceID, gen, lastSeen)`. When a slice trips `OPEN`, enters drain, or rolls back in a canary experiment, `BumpSliceGeneration(sliceID)` increments a single `atomic.Uint64` counter — instantly invalidating every stale prefix entry for that slice in O(1) time without scanning shards.
4. **Post-Token Warm Recording:** `Record(sliceID, keys)` is invoked **only** after the backend produces at least one healthy semantic token (or HTTP `200` non-streaming completion), preventing zombie GPUs from acquiring prefix affinity.

### 4.2 Composite Scoring & The Spillover Theorem (`internal/router/scorer.go`)

For request $r$ and eligible slice $n$:

$$\text{Score}(r, n) = w_{\text{cache}} \cdot \text{PrefixMatch}(r, n) - w_{\text{queue}} \cdot \text{NormQueueDepth}(n) - w_{\text{cost}} \cdot \text{NormCostTier}(n)$$

Subject to the hard static guards (`MESH-GUARD-07`):

$$w_{\text{cache}} + w_{\text{queue}} + w_{\text{cost}} = 1.0 \quad (\pm 10^{-6}), \qquad w_{\text{queue}} > w_{\text{cache}}$$

**Spillover Theorem:** Consider two slices of equal cost tier: a warm slice $n_{\text{warm}}$ with full prefix hit ($\text{PrefixMatch} = 1.0$) under load $q = \text{NormQueueDepth}(n_{\text{warm}})$, and a cold idle sibling $n_{\text{cold}}$ ($\text{PrefixMatch} = 0.0, \text{NormQueueDepth} = 0.0$). Spillover occurs when $\text{Score}(r, n_{\text{cold}}) > \text{Score}(r, n_{\text{warm}})$:

$$0 > w_{\text{cache}} \cdot 1.0 - w_{\text{queue}} \cdot q \iff q > \frac{w_{\text{cache}}}{w_{\text{queue}}} = \theta_{\text{spill}}$$

- If $w_{\text{cache}} \ge w_{\text{queue}}$, then $\theta_{\text{spill}} \ge 1.0$: because $q \in [0, 1]$, a saturated warm slice can **never** lose to an idle sibling, causing unbounded thundering-herd collapse.
- Locking $w_{\text{queue}} > w_{\text{cache}}$ guarantees $\theta_{\text{spill}} < 1.0$ (e.g., default `(0.35, 0.55, 0.10)` yields $\theta_{\text{spill}} \approx 0.636$; Brev tiered `(0.30, 0.50, 0.20)` yields `0.600`; Canary `(0.40, 0.55, 0.05)` yields `0.727`).

### 4.3 Delta-Reconciled Queue, KV Ramp & Atomic P2C Acquisition

- **Header-Time Delta Reconciliation:** When the telemetry scraper receives `/metrics` HTTP headers, it captures `BaselineInFlight = LocalInFlight(n)`. While the scrape snapshot is fresh (`age <= stale_after_ms`):
  $$\text{EffectiveQueue}(n) = \max\!\Bigl(\text{local}(n),\; \text{scraped\_running} + \text{scraped\_waiting} + \bigl(\text{local}(n) - \text{baseline}\bigr)\Bigr)$$
  When telemetry is stale, `EffectiveQueue(n)` falls back cleanly to `local(n)`. This prevents both scrape-lag burst blindness and `scraped + local` double-counting.
- **KV Soft Ramp & Hard-Cap Admission Shedding:**
  $$\text{NormQueueDepth}(n) = \max\!\left(\min\!\left(1.0, \frac{\text{EffectiveQueue}(n)}{\text{MaxQueueRef}(n)}\right),\; \text{clamp}_{[0,1]}\!\left(\frac{\text{KVUsage}(n) - \text{kv\_soft\_cap}}{\text{kv\_hard\_cap} - \text{kv\_soft\_cap}}\right)\right)$$
  with default `kv_soft_cap = 0.80` and `kv_hard_cap = 0.95`. Slices at `KVUsage >= kv_hard_cap` are shed before scoring (with graceful least-saturated fallback if every slice in a pool reaches hard cap, unless `fail_fast_on_all_saturated: true`).
- **Pool-Relative Cost Normalization:** `NormCostTier(n)` normalizes candidate costs relative to the active candidate pool (`0.0` when all eligible candidates share the same cost tier, preventing single-tier pools from incurring spurious score penalties).
- **Atomic `SelectAndAcquire` & P2C Tie-Breaking:** Scoring, epsilon near-tie Power-of-Two Choices ($\varepsilon = 0.02$), circuit-breaker `Allow`, and `IncInFlight` execute under a sub-microsecond per-pool mutex so simultaneous barrier-released requests never pile onto one slice.

---

## 5. Agentless Prometheus Scraper (`internal/telemetry`)

`internal/telemetry` parses Prometheus text exposition in a single streaming pass via `bufio.Reader.ReadSlice('\n')` (`4 MiB` max response body, `64 KiB` max line length, zero regexes, family-name pre-filtering before label allocation, and strict rejection of `NaN`, `±Inf`, or negative counts):

| Adapter | Upstream Metrics Parsed | Aggregation & Unit Semantics |
| :--- | :--- | :--- |
| **`sglang_prometheus`** | `sglang:num_running_reqs`, `sglang:num_queue_reqs`, `sglang:num_prefill_prealloc_queue_reqs`, `sglang:token_usage`, `sglang:cached_tokens_total`, `sglang:prompt_tokens_total`, `sglang:cache_hit_rate` (normalizes both `sglang:` and `sglang_` prefixes) | `max` across `tp_rank`/`pp_rank` per `dp_rank`, then `sum` across `dp_rank` for queue/running counts; `max` across ranks for `token_usage` (`[0.0, 1.0]`); prefers counter delta over idle-prone hit-rate gauge |
| **`vllm_prometheus`** | `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_requests_swapped`, `vllm:kv_cache_usage_perc` (V1), `vllm:gpu_cache_usage_perc` (V0), `vllm:prefix_cache_hits(_total)`, `vllm:prefix_cache_queries(_total)` | Preserves `*_usage_perc` natively in `[0.0, 1.0]` (never divides by 100); sums across engine instances; counter-reset safe (`if curr < prev { delta = curr }`) |
| **`vllm_neuron_prometheus`** | Standard `vllm:*` series plus `vllm_neuron:neff_execution_count`, `vllm_neuron:num_seqs_padding`, `vllm_neuron:num_batched_tokens_padding` | Matches upstream `vllm-neuron` multiprocess `/metrics` output |
| **`nki_gateway_prometheus`** | `nki_box_inflight_requests`, `nki_box_queue_depth`, `nki_box_kv_cache_utilization`, `nki_box_cache_hit_rate` | Direct gauge mapping for `nki-magic-box` Trainium2 gateway endpoints |
| **`generic_prometheus` / `passive_only`** | Configurable generic gauge names or zero-scrape passive mode | Seamless fallback to `localInFlight` on `404` or stale snapshots |

---

## 6. Remaining-Budget Zombie-GPU Watchdog & Breaker FSM (`internal/breaker`)

### Remaining-Budget Upstream Read Accumulator (`watchdog.go`)

A naive per-read deadline breaks in two ways: (1) a wedged GPU emitting `: keep-alive\n\n` every few milliseconds repeatedly resets the read timer and never trips; (2) a slow downstream client pausing `w.Write` stalls the proxy loop and falsely blames a healthy GPU.

`StreamBudgetWatchdog` solves both failure modes:

- **Phase 1 — Response Header Watchdog:** Enforced by `http.Transport.ResponseHeaderTimeout` (`upstream_response_header_timeout_ms`, default `15000 ms`).
- **Phase 2 — TTFT Watchdog (`ttft_timeout_ms`):** Starts with remaining upstream-read budget equal to `ttft_timeout_ms` (watchdog default `15000 ms` in presets / `30000 ms` package fallback). Before each `resp.Body.Read`, the deadline is set to `now + remainingBudget`. After `Read` returns, `elapsed` is subtracted from `remainingBudget`. Downstream `w.Write` time is **never subtracted**.
- **Phase 3 — TBT Watchdog (`max_tbt_stall_ms`):** Activated only when `ClassifySSELine` observes a real semantic token (`SSEFrameSemanticToken`). Every subsequent semantic token replenishes `remainingBudget` to `max_tbt_stall_ms` (watchdog default `4000`–`5000 ms`). Keepalive comments (`:...`), blank lines, role-only deltas, and empty content frames (`SSEFrameIgnore`) do **not** replenish the budget, so continuous `: keep-alive` spamming still exhausts `max_tbt_stall_ms` cleanly.
- **Supported Semantic Frames:** OpenAI `delta.content`, `delta.reasoning_content`, `delta.reasoning`, `delta.thinking`, `delta.tool_calls`, legacy completion `choices[].text`, non-null `finish_reason`, and Anthropic `content_block_delta` (`text`, `thinking`, `partial_json`) + `message_stop` / `data: [DONE]`.
- **Cancel-First Zero-Penalty Rule:** If `r.Context().Err() != nil` when an upstream read fails, the outcome is classified as client cancellation and applies **zero** penalty to the slice breaker.

### Per-Slice Breaker State Machine (`fsm.go`)

- **`CLOSED -> OPEN`:** Trips on `consecutive_stalls_to_trip`, `consecutive_5xx_to_trip`, or sliding-window `zombie_rate_threshold` (with `min_window_samples`). Applies exponential backoff bounded by `[open_cooldown_ms, max_cooldown_ms]`, invokes `OnTrip(sliceID)` to bump prefix cache generation, and quarantines only the affected slice (`eject_scope: slice`) so healthy sibling MIG/CPX/LNC slices remain online.
- **`OPEN -> HALF_OPEN`:** After `open_cooldown_ms` elapses, grants single-flight probe leases (`half_open_max_probes: 1`) guarded by a `sync.Once`-idempotent `release()` callback and `probeLeaseTTL` expiry. When `half_open_probe.enabled: true`, background active probes send a minimal real decode request (`max_tokens: 4` to `endpoint_path`) verifying actual accelerator execution rather than HTTP `/health` alone.
- **`HALF_OPEN -> CLOSED`:** Requires `success_threshold` (default `2`) consecutive healthy decodes; any failure immediately returns the slice to `OPEN` with backed-off cooldown.

---

## 7. Sticky Surgical Kernel Canary & Bounded Shadow Engine (`internal/canary`)

`internal/canary` manages A/B rollouts comparing `vanilla` (`USE_PATCH=0`) baseline pools against `surgical` (`USE_PATCH=1`) canary pools:

- **Routing Modes:** `split` (live percentage split, `shadow_sample_pct == 0`), `shadow` (`0%` live risk, async mirrored percentage only), and `split_and_shadow` (both active). Session stickiness hashes `(experiment_id, session_key)` deterministically into `[0, 100)`.
- **Sticky Latched `ROLLED_BACK` (Zero Oscillation):** Rolling windows evaluate `max_error_rate_pct`, `max_ttft_ratio_vs_baseline`, `max_tbt_ratio_vs_baseline` (after `min_requests_window`), and `max_zombie_trips_in_window` (immediate trip on any zombie stall). Once triggered, the experiment transitions to `ROLLED_BACK` (`effective_split_pct = 0`, `effective_shadow_pct = 0`), fires `OnRollback` to invalidate canary prefix affinity, and **stays latched** — rejecting `X-MagicBox-Canary: force` and ignoring window expiry until an authenticated operator calls `POST /admin/v1/canary/{id}/resume`.
- **Bounded & Sanitized Shadow Isolation (`shadow.go`):**
  - Concurrency capped by a fixed channel semaphore (`max_concurrent_shadow = 16`); overflow drops cleanly (`shadow_dropped++`) with zero blocking on the client response path.
  - Payload memory capped at `DefaultMaxShadowBodyBytes` (`256 KiB`).
  - Sets `X-MagicBox-Shadow: 1` and drops any inbound request already carrying that header (anti-loop).
  - Restricts forwarded headers to a strict non-sensitive allow-list (`Content-Type`, `Accept`, `Traceparent`, `X-Request-Id`, `X-MagicBox-*`, etc.), stripping `Authorization`, `Cookie`, `X-Api-Key`, and `X-Admin-Api-Key`.
  - Runs inside `defer recover()`, mutex-guards `wg.Add(1)` against `Close()`, enforces `CheckRedirect: http.ErrUseLastResponse`, and drains at most `64 KiB` of the shadow response body.

---

## 8. Security Model & Defense-in-Depth

| Security Control | Implementation Location | Guarantee |
| :--- | :--- | :--- |
| **Bounded Input Limits** | `internal/planner/loader.go`, `internal/router/proxy.go`, `internal/router/admin.go`, `internal/telemetry/promparse.go`, `internal/canary/shadow.go` | YAML config `2 MiB`; data-plane request body `16 MiB` (`http.MaxBytesReader`, HTTP `413`); SSE line `2 MiB`; pre-commit SSE buffer `4 MiB`; Prometheus scrape body `4 MiB` (`64 KiB`/line); admin POST body `64 KiB`; shadow body `256 KiB` |
| **Constant-Time Admin & Data-Plane Auth** | `internal/router/admin.go` | SHA-256 pre-digest + `crypto/subtle.ConstantTimeCompare` eliminates length and byte-prefix timing leaks on `admin_api_key_env` / `admin_bearer_env` (`X-Admin-API-Key` or `Authorization: Bearer`) and `data_plane_bearer_env`. Fails closed (`401`) if configured env var is unset or empty |
| **Tailnet / RFC 1918 Bind Isolation (`MESH-GUARD-10`)** | `internal/planner/network.go`, `internal/planner/validator.go`, `internal/doctor/network.go` | Calls `ip.Unmap()` before classification, blocking IPv4-mapped IPv6 bypasses (`[::ffff:0.0.0.0]`), `0.0.0.0`, `::`, public routable IPs, literal hostnames, and link-local `169.254.0.0/16` / `fe80::/10` unless double-locked (`require_private_bind: false` + `allow_public_bind: true` + CLI `--allow-public-bind`). In `tailscale` mode, all `tailscale_ip` and endpoints must lie inside `100.64.0.0/10` and `allowed_cidrs` |
| **Zero-Redirect SSRF Prevention** | `proxy.go`, `scraper.go`, `fsm.go`, `shadow.go`, `doctor/checks.go`, `cmd_healthcheck.go` | Every outbound `http.Client` sets `CheckRedirect: func(...) error { return http.ErrUseLastResponse }`, blocking HTTP `302` redirects toward cloud metadata endpoints (e.g., `169.254.169.254`) |
| **Secret & Emit Hygiene (`MESH-GUARD-09`)** | `internal/planner/validator.go`, `internal/emitter/*.go` | Rejects inline URL `userinfo` and raw credential prefixes (`sk-`, `tskey-`, `ghp_`, `AKIA`, PEM private-key blocks) in YAML; emitted scripts never hardcode secrets, never use `StrictHostKeyChecking=no` (default `accept-new`), and never bind wildcard Docker ports |
| **Distroless Non-Root Container** | `docker/Dockerfile`, `internal/emitter/compose.go` | Static `CGO_ENABLED=0` binary on `gcr.io/distroless/static-debian12:nonroot` (`USER 65532:65532`), exec-form `["CMD", "/usr/local/bin/magic-box-mesh", "healthcheck", ...]` with zero shell, `curl`, or `wget` |

---

## 9. Summary of the 15 Locked P0/P1 Engineering Traps

Every high-risk distributed proxy, streaming, and bare-metal failure mode identified during Red-Blue adversarial review carries a permanent architectural lock and deterministic Gate-1 verification test:

| Trap ID | Sev | Failure Mode / Exploit | Architectural Lock | Gate-1 Verification Anchor |
| :---: | :-: | :--- | :--- | :--- |
| **TRAP-01** | **P0** | Post-flush SSE retry splicing or pre-commit `: keep-alive` premature `200 OK` | Split `attemptPreCommit` (never writes to `w`) from `commitAndStream` (structurally has no retry loop); terminal `event: error` on post-commit abort | `TestRouter_NoRetryAfterCommit`, `TestRouter_SafePreCommitRetryOnKeepaliveOnlyStall` |
| **TRAP-02** | **P0** | Data races, `sync.Pool` slice aliasing, buffer bloat, or `r.Header` mutation panics | Fixed `32 KiB` `*[]byte` pool with capacity guard on `Get`/`Put`; copy partial SSE lines before `Put`; immutable `reqBody`; deep-copied snapshots | `TestE2E_100StreamSSEIntegrity` under `CGO_ENABLED=1 go test -race` |
| **TRAP-03** | **P0** | `bufio.Scanner` `64 KiB` tool-call truncation & 1-byte UTF-8 / `\r\n` splits | Ban `bufio.Scanner` on SSE & Prometheus; custom `2 MiB`-capped incremental `SSEParser` + `bufio.Reader.ReadSlice('\n')` | `TestSSEParser_LargeToolCallAndByteByByteFragmentation` |
| **TRAP-04** | **P0** | Thundering herd (`w_cache >= w_queue`), scrape-lag stampede & queue double-counting | Enforce `w_queue > w_cache`; atomic per-pool `SelectAndAcquire`; header-time `BaselineInFlight` delta reconciliation; KV `[0.80, 0.95]` ramp; P2C $\varepsilon = 0.02$ | `TestE2E_AntiThunderingHerd`, `TestScorer_DeltaReconciliationAll5EdgeCases` |
| **TRAP-05** | **P0** | `: keep-alive` spoofing hiding wedged GPUs; slow-client `w.Write` or `reasoning_content` false trips | Remaining-budget upstream `resp.Body.Read` accumulator; reset only on semantic tokens; exclude `w.Write`; cancel-first `0` penalty | `TestE2E_ZombieGPUTBTCircuitBreaker` (keepalive spoof + 5 negative checks) |
| **TRAP-06** | **P0** | Canary rollback oscillation, unbounded shadow OOM, recursive shadow loops & auth leaks | Sticky latched `ROLLED_BACK` until admin `resume`; `16`-slot semaphore + `256 KiB` cap; `X-MagicBox-Shadow: 1`; allow-listed header clone; `defer recover()` | `TestE2E_CanaryAutoRollback`, `TestCanary_StickyRollbackNoOscillation`, `TestCanary_ShadowIsolationBoundsAndHeaderSanitization` |
| **TRAP-07** | **P0** | Unbounded prefix map leak, hash-flooding DoS, base64 image DoS & zombie affinity poisoning | Per-process random-seeded chained SHA-256; `image_url` hashing + `32 KiB` cap; 64-shard LRU-TTL (`65,536`); O(1) `BumpSliceGeneration`; post-token record | `TestPrefixIndex_BoundedCapDoSAndInvalidation`, `TestE2E_KVPrefixAffinity` |
| **TRAP-08** | **P0** | `[::ffff:0.0.0.0]` bind bypass, admin/data co-location & `/metrics` `302` IMDS SSRF | `ip.Unmap()` + double-lock bind check; two physically separate `http.Server`s; `CheckRedirect: http.ErrUseLastResponse` globally; `4 MiB` scrape cap | `TestSecurity_ListenAddrAndIPv4MappedBypass`, `TestRouter_DataPlaneIsolatesAdminRoutes`, `TestScraper_Blocks302RedirectSSRF` |
| **TRAP-09** | **P0** | Cross-vendor collective/KV leaks, wrong LNC/NVL/FP4 math & silent YAML typo fields | `KnownFields(true)` + single-doc + `2 MiB` YAML cap + `MESH-GUARD-01..10` | `TestLoader_StrictKnownFieldsRejectsTyposAndMultiDoc`, `TestValidator_ExhaustivePhysicalGuardMatrix`, `TestE2E_CrossVendorPhysicalGuards` |
| **TRAP-10** | **P1** | Goroutine/FD leaks & `wg.Add(1)` vs `Close()` race panic | Mutex-guarded `closed` check around `wg.Add(1)`; ordered `BeginDrain -> Shutdown -> Close`; `defer resp.Body.Close()` + `CloseIdleConnections()` | `TestLifecycle_ZeroGoroutineAndFDLeak` |
| **TRAP-11** | **P1** | Dividing `kv_cache_usage_perc` by 100, `tp_rank` double-summing & `NaN` score lockup | Preserve `[0.0, 1.0]` ratios; `max` across `tp_rank`, `sum` across `dp_rank`; two-layer `NaN`/`±Inf` shield (`promparse.go` + `scorer.go`); counter-reset guard | `TestTelemetry_MultiEngineAggregationAndPoisonImmunity` |
| **TRAP-12** | **P1** | CI false-pass from skipped tests, `CGO_ENABLED=0` with `-race` crash, or flaky tight sleeps | Separate `CGO_ENABLED=1` Stage 2 from `CGO_ENABLED=0` Stage 3; fail on any skipped test or missing `TestE2E_*`; barrier-synchronized runner-safe E2E timeouts | `bash ./scripts/run_gate1.sh` (Stages 0–6) |
| **TRAP-13** | **P0** | Logical `model_id` rejected with upstream `404` or retry mutating shared request buffer | Immutable `reqBody` + per-attempt top-level JSON `"model"` rewrite (`map[string]json.RawMessage`) with recomputed `Content-Length` | `TestRouter_UpstreamModelRewriteAcrossRetries` |
| **TRAP-14** | **P1** | Distroless container `CMD-SHELL` `curl`/`wget` healthcheck deadlock | Built-in `magic-box-mesh healthcheck` subcommand + exec-form `HEALTHCHECK` in Dockerfile & `docker-compose.mesh.yml` | `TestEmitter_ComposeUsesDistrolessHealthcheck`, `TestCLI_HealthcheckSubcommand` |
| **TRAP-15** | **P1** | `HALF_OPEN` recovery stampede & leaked/double-released probe slots | Single-flight `HalfOpenMaxProbes = 1` with `sync.Once`-idempotent `release()` + `probeLeaseTTL` expiry + `max_tokens: 4` real decode probe | `TestBreaker_HalfOpenSingleFlightAndIdempotentRelease` |
