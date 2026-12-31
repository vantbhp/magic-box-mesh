# Changelog

All notable changes to **`magic-box-mesh`** are documented in this file.

## [v0.1.1-gate1] - 2026-12-31

### Added
- **Cross-Hypervisor Wire Contract (`contracts/magic-box-node.v1.schema.json`):** Canonical JSON Schema uniting `cuda-magic-box`, `rocm-magic-box`, `nki-magic-box`, and `magic-box-mesh` with automated Go enum parity tests.
- **Zero-Downtime Hot-Reload (`SIGHUP` + `POST /admin/v1/reload`):** Atomic `atomic.Pointer[routingSnapshot]` swap validated through `planner.Validate` before publication, keeping in-flight SSE streams intact with zero dropped bytes and zero data races (`TestHotReloadDuringActiveSSEStream`).
- **OpenAI & Anthropic Parity Routes:** Added `GET /v1/models/{id}`, `POST /v1/messages/count_tokens`, `aliases` and slice health/status annotations in `GET /v1/models`, and bidirectional Anthropic `x-api-key` + `anthropic-version` support (inbound `/v1/messages*` + outbound proxy/shadow/active probes).
- **Automated Release & Secret Scanning CI:** Added `.gitleaks.toml`, full-history `gitleaks` CI job, 90-day SHA-256 Gate-1 attestation artifact, and `.github/workflows/release.yml` for automated multi-arch `linux/amd64` + `linux/arm64` static releases.

### Changed
- **Scorer & Explicit-Zero Semantics:** Fixed P2C tie-band filtering for `lowest_cost_first` (ties on `NormCostTier`) and `strict_priority` (ties on `Pool.Priority`); wired `SliceConfig.Weight` and `NormalizationConfig.CostUSDHrBounds`; changed `MaxPreFirstByteRetries` and `EpsilonTieBand` to pointer fields so explicit `0` disables retries / tie-band instead of falling back to defaults.
- **Activated Runtime Config Fields:** Enforced `ModelConfig.APIProtocols` (HTTP 400 on protocol mismatch), `Routing.AllowCrossVendorL7Fallback`, `CircuitBreaker.EjectScope` (`slice` / `gpu` / `node` cascades), `SliceConfig.ServingRole`, `SliceConfig.MaxContextTokens`, and `Canary.AutoRollback.RollbackAction`.
- **Breaker, Watchdog & Prometheus Contract:** Guarded `Watchdog.OnFrame()` against overwriting `timedOut`; prevented premature disarm on multi-choice (`n > 1`) OpenAI streams; closed the Half-Open active probe release race by keeping `defer release()` after `RecordOutcome`; added protocol-aware active probes for embedding-only (`/v1/embeddings`) and Anthropic-only (`/v1/messages`) slices; preserved monotonic `magic_box_mesh_slice_breaker_trips_total` without mutable `state` labels and emitted dedicated `magic_box_mesh_slice_breaker_state` and `magic_box_mesh_canary_state` gauges.
- **Proxy, Telemetry & Canary Hardening:** Added HTTP `500` to pre-commit retryable status codes; added read-deadline guard around `io.ReadAll(r.Body)` cleared before SSE streaming; prevented canary metric attribution corruption when `X-MagicBox-Vendor` pins outside canary pool; upgraded canary auto-rollback latency gates from mean to nearest-rank `p95`; added real SSE TTFT/TBT/zombie parsing, panic logging + `magic_box_mesh_canary_shadow_panics_total`, and round-robin shadow slice rotation; fixed `prefix.go` monotonic `Lookup()` LRU+TTL ordering and UTF-8 rune-boundary truncation; fixed `scraper.go` `isFreshEntry()` to require `ScrapeOK == true`; set `Proxy: nil` on internal transports.
- **Security, Doctor & Emitter Hardening:** Enforced Admin API fail-closed when non-loopback or elevated admin flags lack auth env vars; guarded `GET /admin/v1/state` and `GET /metrics` with `requireAdminAuth` when admin auth is configured; added `ReadTimeout`/`WriteTimeout`/`MaxHeaderBytes` on `adminSrv` and warmup readiness gating; blocked cloud metadata/link-local IPs (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `100.100.100.200`) and enforced `AllowedCIDRs` across all network modes + `MetricsPath`/`HealthPath` validation; upgraded `MESH-DOC-07` to run `telemetry.ParsePrometheusStream`; emitted `network_mode: host` in `docker-compose.mesh.yml` to eliminate impossible Tailscale container binds; aligned `ssh.go` with `NKI_KERNEL_POLICY` and authenticated `verify_mesh.sh` probes (`healthcheck --bearer-env`); pinned `docker/Dockerfile` base images by exact SHA-256 digest; aligned preset paths (`rocm-magic-box/configs/stacks/...`), B300 `dp: 4`, and `docs/GATE2_RUNBOOK.md`.

## [v0.1.0-gate1] - 2026-12-31

### Added
- Initial pure-Go (`CGO_ENABLED=0`) bare-metal multi-vendor AI inference mesh control plane (`internal/planner`, `internal/telemetry`, `internal/breaker`, `internal/canary`, `internal/router`, `internal/emitter`, `internal/doctor`, `cmd/magic-box-mesh`).
- 6-scenario loopback SSE E2E harness (`tests/e2e`), 3 flagship multi-vendor mesh presets (`configs/meshes/*.yaml`), Gate-1 CPU-only CI pipeline (`scripts/run_gate1.sh`, `.github/workflows/gate1.yml`), and multi-stage distroless container image (`docker/Dockerfile`).
