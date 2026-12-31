# Gate-2 Multi-Vendor Bare-Metal Silicon Validation Runbook

This runbook governs the staged transition of **`magic-box-mesh`** (`v0.1.1-gate1`) from **Gate 1 (CPU-only offline pure-Go CI)** to **Gate 2 (live multi-vendor bare-metal silicon)** uniting **NVIDIA Brev (`cuda-magic-box`)**, **AMD Developer Cloud (`rocm-magic-box`)**, and **AWS EC2 `trn2.48xlarge` (`nki-magic-box`)** over a private **Tailscale Tailnet (`100.64.0.0/10`)** with zero Kubernetes.

> **Fail-Fast Spend & Empirical Honesty Discipline:** Complete all Phase 0 offline validation, static binary compilation, and deployment emission locally at `$0` accelerator spend before provisioning any billed GPU or Trainium instance. Always validate control-plane wiring with `--load-format dummy` or compact smoke weights before downloading multi-hundred-GB checkpoints. Archive every machine-readable JSON/CSV log off-instance and terminate cloud nodes immediately after each phase. Never hand-transcribe or extrapolate unmeasured `tok/s`, TTFT, TPOT, or ITL values.

---

## Phase 0 — `$0` Pre-Flight Verification & Artifact Emission (Local CPU-Only)

Execute every offline Gate-1 check and generate reproducible deployment bundles before booking bare-metal instances:

1. **Confirm Gate-1 Pure-Go CI Passes Cleanly:**
   ```bash
   bash ./scripts/run_gate1.sh
   ```
   Verify `reports/gate1_report.json` reports `"overall_status": "PASS"`, all 6 `TestE2E_*` scenarios passed with `0` skipped tests, and `build/SHA256SUMS` covers both static ELF64 binaries (`build/magic-box-mesh-linux-amd64` and `build/magic-box-mesh-linux-arm64`).

2. **Validate, Plan & Emit Deployment Bundles for All Target Topologies:**
   ```bash
   mkdir -p reports/gate2 deploy_gate2

   # Preset 1: Full 3-Vendor Bare-Metal Mesh (NVIDIA Brev + AMD MI355X + AWS Trainium2)
   ./build/magic-box-mesh-host validate --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --strict
   ./build/magic-box-mesh-host plan --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml --strict --json \
     > reports/gate2/phase0_plan_3vendor.json
   ./build/magic-box-mesh-host emit \
     --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml \
     --out-dir ./deploy_gate2/3vendor \
     --format all

   # Preset 2: Tiered NVIDIA Brev (B300 SXM + H100 NVL Bridge/MIG/MPS)
   ./build/magic-box-mesh-host plan --mesh configs/meshes/brev_b300_h100nvl_tiered.yaml --strict
   ./build/magic-box-mesh-host emit \
     --mesh configs/meshes/brev_b300_h100nvl_tiered.yaml \
     --out-dir ./deploy_gate2/brev_tiered \
     --format all

   # Preset 3: Surgical Kernel Canary (USE_PATCH=1 vs USE_PATCH=0)
   ./build/magic-box-mesh-host plan --mesh configs/meshes/canary_surgical_patch.yaml --strict
   ./build/magic-box-mesh-host emit \
     --mesh configs/meshes/canary_surgical_patch.yaml \
     --out-dir ./deploy_gate2/canary \
     --format all
   ```

3. **Run Offline Mock Doctor Baseline:**
   ```bash
   ./build/magic-box-mesh-host doctor \
     --mesh configs/meshes/flamo_heterogeneous_3vendor.yaml \
     --mock-env mixed_3vendor_healthy \
     --strict --json > reports/gate2/phase0_doctor_mock.json
   ```

4. **Inspect Emitted Bundle Contents (`deploy_gate2/3vendor/`):**
   Confirm `emit_manifest.json` lists SHA-256 checksums for all 8 generated files:
   - Compose & config: `docker-compose.mesh.yml`, `.env.mesh.example`, `mesh.yaml`
   - Bare-metal SSH & systemd: `deploy_ssh.sh`, `verify_mesh.sh`, `magic-box-mesh.service`
   - Private WireGuard Tailnet: `tailscale_acl_snippet.json`, `tailscale_up.sh`

---

## Phase 1 — Private Tailscale Tailnet (`100.64.0.0/10`) Provisioning

1. **Apply Least-Privilege Tailscale ACL Policy:**
   Review and merge `deploy_gate2/3vendor/tailscale_acl_snippet.json` into your Tailnet policy file. Confirm:
   - `tag:magic-box-mesh` (the router host) may reach `tag:magic-box-worker` **only** on the exact declared inference slice ports (`8000`, `8001`, `8002`, `30000`, `30001`, `30002`).
   - Direct lateral L7 traffic between worker nodes across vendors is blocked by default.
   - Public internet ingress to inference slice ports (`8000–8004`, `30000–30002`) is closed at cloud security groups / host firewalls (`ufw` / AWS SG / Brev firewall).

2. **Join Router & Bare-Metal Worker Nodes Without Embedding Secrets:**
   Inject a short-lived, tagged ephemeral Tailscale auth key via environment variable (never commit keys into scripts or YAML):
   ```bash
   export TS_AUTHKEY="<ephemeral-tailscale-auth-key-from-secret-manager>"

   # On the router host (tag:magic-box-mesh):
   bash ./deploy_gate2/3vendor/tailscale_up.sh router
   tailscale ip -4

   # On each bare-metal worker host (tag:magic-box-worker), pass its exact node_id:
   # e.g. brev-b300-01, brev-h100nvl-01, amd-mi355x-01, amd-mi355x-cpx-01, aws-trn2-01, aws-trn2-02
   bash ./deploy_gate2/3vendor/tailscale_up.sh worker <node_id>
   tailscale ip -4
   ```

3. **Reconcile Assigned `100.64.0.0/10` Addresses:**
   Update the `tailscale_ip` and slice `endpoint` values in your working copy of `deploy_gate2/3vendor/mesh.yaml` to match the live CGNAT IPs returned by `tailscale ip -4` on each host, then re-run `validate --strict` to confirm `MESH-GUARD-10` passes:
   - Router host: `listen_data_plane: "<router-tailscale-ip>:8080"`, `listen_admin: "127.0.0.1:9090"`
   - NVIDIA Brev workers: `brev-b300-01` (`100.64.10.1` slot), `brev-h100nvl-01` (`100.64.10.2` slot)
   - AMD Developer Cloud workers: `amd-mi355x-01` (`100.64.20.1` slot), `amd-mi355x-cpx-01` (`100.64.20.2` slot)
   - AWS EC2 Trainium2 workers: `aws-trn2-01` (`100.64.30.1` slot), `aws-trn2-02` (`100.64.30.2` slot)

---

## Phase 2 — Multi-Vendor Bare-Metal Hypervisor Bring-Up

Each vendor's collective domain (`NCCL`, `RCCL`, `NeuronLink v3`) stays strictly intra-vendor inside its native Magic Box hypervisor. Bring up each vendor tier using its sibling repository's Gate-2 procedure, starting with `--load-format dummy` / smoke models before pulling full checkpoints:

| Vendor & Cloud | Hypervisor Repo & Reference Stack | Target Slices & Endpoints | Pre-Mesh Endpoint Verification |
| :--- | :--- | :--- | :--- |
| **NVIDIA Brev** (`8× B300_SXM` `sm_103a`, `4× H100_NVL` `sm_90a`) | `cuda-magic-box`: `dual_750b_8x_b300.yaml`, `hybrid_4x_h100nvl_pair_mig_mps.yaml` | Island 0 (`:8000`), Island 1 (`:8001`), H100 NVL MIG 4g (`:8001`) | `curl -fsS http://<brev-ip>:8000/health` and confirm SGLang `sglang:num_queue_reqs` & `sglang:token_usage` on `/metrics` |
| **AMD Developer Cloud** (`8× MI355X` SPX+NPS1 & `1× MI355X` CPX+NPS4 `gfx950`) | `rocm-magic-box`: `dual_750b_mi355x.yaml`, `single_mi355x_cpx_multitenant.yaml` | Island A (`:30000`), Island B (`:30001`), CPX Embed (`:30001`), CPX Guard (`:30002`) | `curl -fsS http://<amd-ip>:30000/health` and confirm SGLang `/metrics` exposition over Tailnet |
| **AWS EC2 `trn2.48xlarge`** (`16× Trainium2`, `LNC=2` `64` logical cores) | `nki-magic-box`: `multi_8_8_deepseek_glm54.yaml`, `canonical_10_4_2.yaml` | 8+8 Pools (`:8000`, `:8001`), 10+4+2 Pools (`:8000`, `:8002`) | `curl -fsS http://<trn2-ip>:8000/readyz` and confirm `nki_box_*` or `vllm_neuron:*` gauges on `/metrics` |

> **Fail-Fast Check:** Do not start `magic-box-mesh` until `verify_mesh.sh` confirms every target slice answers `/health` (or `/readyz`) and `/metrics` over the Tailscale interface with zero public-IP exposure.

---

## Phase 3 — Control-Plane Bring-Up & Live `doctor` Audit

### 3.1 Configure Runtime Secrets & File Descriptor Floor

On the router host (Linux `amd64` or `arm64`):

```bash
# Ensure process FD limit meets MESH-DOC-05 floor (recommended >= 4096, production 65536)
ulimit -n 65536

# Populate runtime auth secrets from your secret manager (chmod 600, never commit)
export MESH_API_KEY="<runtime-data-plane-bearer-secret>"
export MAGIC_BOX_ADMIN_API_KEY="<runtime-admin-api-key-secret>"
export MAGIC_BOX_SSH_KEY="${HOME}/.ssh/id_ed25519"
```

### 3.2 Run Live Pre-Flight `doctor` (`MESH-DOC-01..08`)

```bash
./magic-box-mesh doctor \
  --mesh ./deploy_gate2/3vendor/mesh.yaml \
  --strict --json > reports/gate2/phase3_live_doctor.json
```

Confirm all 8 checks pass (`status == "PASS"`):
- `MESH-DOC-01` (Config Guards `MESH-GUARD-01..10`)
- `MESH-DOC-02` (Bind Isolation — private Tailnet data plane + loopback admin)
- `MESH-DOC-03` (Tailscale `100.64.0.0/10` Network Posture)
- `MESH-DOC-04` (Auth Environment Variables `SET`, zero leaked values)
- `MESH-DOC-05` (File Descriptor `RLIMIT_NOFILE >= 4096`)
- `MESH-DOC-06` (Live Zero-Redirect Upstream `/health` / `/readyz` Probes)
- `MESH-DOC-07` (Live Zero-Redirect Upstream Prometheus `/metrics` Scrape & Parse)
- `MESH-DOC-08` (Canary Pool Pairing & `USE_PATCH` Parity)

### 3.3 Start `magic-box-mesh` (Option A: `systemd` Static Binary, Option B: Distroless Compose)

**Option A — Bare-Metal Static Binary (`systemd`):**
```bash
sudo install -m 0755 build/magic-box-mesh-linux-amd64 /usr/local/bin/magic-box-mesh
sudo install -d -m 0750 /etc/magic-box-mesh
sudo install -m 0640 deploy_gate2/3vendor/mesh.yaml /etc/magic-box-mesh/mesh.yaml
# Copy .env.mesh.example -> .env.mesh, fill runtime secrets, and install mode 0600:
sudo install -m 0600 deploy_gate2/3vendor/.env.mesh /etc/magic-box-mesh/.env.mesh
sudo install -m 0644 deploy_gate2/3vendor/magic-box-mesh.service /etc/systemd/system/magic-box-mesh.service
sudo systemctl daemon-reload
sudo systemctl enable --now magic-box-mesh.service
```

**Option B — Distroless Docker Compose:**
```bash
cp deploy_gate2/3vendor/.env.mesh.example deploy_gate2/3vendor/.env.mesh
chmod 600 deploy_gate2/3vendor/.env.mesh
# Populate runtime secrets inside deploy_gate2/3vendor/.env.mesh (never commit)
docker compose -f deploy_gate2/3vendor/docker-compose.mesh.yml \
  --env-file deploy_gate2/3vendor/.env.mesh up -d
```

### 3.4 Verify Live Operational State & Plane Isolation

```bash
# 1. Built-in distroless liveness check
/usr/local/bin/magic-box-mesh healthcheck --url http://127.0.0.1:9090/healthz --timeout 3s

# 2. Confirm transition LOADING -> STEADY on Admin Plane (authenticated when admin_api_key_env is set)
curl -fsS http://127.0.0.1:9090/readyz
curl -fsS -H "X-Admin-API-Key: ${MAGIC_BOX_ADMIN_API_KEY}" \
  http://127.0.0.1:9090/admin/v1/state > reports/gate2/phase3_steady_state.json

# 3. Verify Data Plane serves /v1/models and strictly returns HTTP 404 on /metrics and /admin/*
curl -fsS -H "Authorization: Bearer ${MESH_API_KEY}" \
  "http://<router-tailscale-ip>:8080/v1/models" > reports/gate2/phase3_models.json
curl -s -o /dev/null -w "%{http_code}\n" "http://<router-tailscale-ip>:8080/metrics"        # Expect 404
curl -s -o /dev/null -w "%{http_code}\n" "http://<router-tailscale-ip>:8080/admin/v1/state" # Expect 404

# 4. Verify admin endpoints reject unauthenticated requests (Expect 401)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:9090/admin/v1/state              # Expect 401
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:9090/admin/v1/drain       # Expect 401
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:9090/admin/v1/reload      # Expect 401
```

---

## Phase 4 — Live Failover, Zombie-GPU & Surgical Canary Drills

Archive the raw JSON/SSE outputs of every drill under `reports/gate2/phase4/`.

### Drill 4A — Cross-Vendor Prefix Affinity, Model Rewrite & Controlled Slice Drain

1. Send 10 sequential multi-turn OpenAI `/v1/chat/completions` (`stream: true`) and Anthropic `/v1/messages` (`stream: true`) requests carrying a shared system prompt + `tools` schema targeting logical model `flamo-deepseek-v4-750b`.
2. Record `X-MagicBox-Node`, `X-MagicBox-Pool`, `X-MagicBox-Slice`, and `X-MagicBox-Vendor` response headers and verify prefix affinity holds across turns while each backend receives its rewritten `upstream_model_id`.
3. Drain the winning slice cleanly via the authenticated Admin Plane and verify live traffic shifts automatically across vendors (NVIDIA -> AMD -> Trainium2) with zero failed requests:
   ```bash
   curl -fsS -X POST \
     -H "X-Admin-API-Key: ${MAGIC_BOX_ADMIN_API_KEY}" \
     -H "Content-Type: application/json" \
     -d '{"reason":"gate2_drain_drill"}' \
     http://127.0.0.1:9090/admin/v1/breaker/brev-b300-01-deepseek/drain

   # Reset slice after verifying spillover
   curl -fsS -X POST \
     -H "X-Admin-API-Key: ${MAGIC_BOX_ADMIN_API_KEY}" \
     http://127.0.0.1:9090/admin/v1/breaker/brev-b300-01-deepseek/reset
   ```

### Drill 4B — Live "GPU Zombie" TBT Circuit-Breaker Trip & Recovery

**Objective:** Validate real-world detection of a wedged decode kernel whose `/health` endpoint remains reachable, followed by automatic `OPEN -> HALF_OPEN -> CLOSED` recovery.

1. Target a staging slice that has at least one healthy sibling slice serving the same `model_id`.
2. Induce a controlled decode stall on the target backend worker (e.g., suspend the decode engine worker process with `kill -STOP <worker_pid>` while the health listener remains bound, or route a staging slice through a fault proxy injecting `: keep-alive\n\n` after token 2).
3. Send streaming requests until `consecutive_stalls_to_trip` triggers:
   - Confirm `GET http://127.0.0.1:9090/admin/v1/state` reports the stalled slice in state `"OPEN"`, `operational_state: "DEGRADED"`, and `magic_box_mesh_slice_breaker_trips_total` incremented on `/metrics`.
   - Confirm subsequent requests return HTTP `200` on surviving healthy slices with header `X-MagicBox-Mesh-State: degraded` and `0` requests routed to the quarantined slice.
4. Resume the backend worker (`kill -CONT <worker_pid>`). Wait for `open_cooldown_ms` and confirm the single-flight `max_tokens: 4` real decode probe transitions the slice `OPEN -> HALF_OPEN -> CLOSED`, returning `operational_state` to `"STEADY"`.

### Drill 4C — Surgical Kernel Canary (`USE_PATCH=1` vs `0`) & Sticky Auto-Rollback

Deploy `deploy_gate2/canary/mesh.yaml` (`configs/meshes/canary_surgical_patch.yaml`) against matched 4+4 NUMA islands:
- `brev-b300-canary-01`: Island 0 (`CUDA_BOX_USE_PATCH=0`, `:8000`) vs Island 1 (`CUDA_BOX_USE_PATCH=1`, `:8001`) in `split_and_shadow` (`10%` split, `25%` shadow).
- `amd-mi355x-canary-01`: Island A (`ROCM_BOX_USE_PATCH=0`, `:30000`) vs Island B (`ROCM_BOX_USE_PATCH=1`, `:30001`) in `shadow` (`0%` live split, `50%` shadow).

1. **Steady Split & Shadow Check:** Issue 100 requests with distinct `X-MagicBox-Session-ID` headers; confirm `X-MagicBox-Canary-Role` distributes baseline/canary sessions deterministically and `GET /admin/v1/state` shows non-zero `shadow_dispatched` with `shadow_dropped == 0`.
2. **Fault Injection & Sticky Latch Verification:** Induce HTTP `500` errors or a TBT stall on the `USE_PATCH=1` surgical island (`b300-canary-01-surgical`).
   - Confirm `exp-cuda-b300-engram-patch` transitions to `state: "ROLLED_BACK"` with `effective_split_pct: 0` and `effective_shadow_pct: 0`.
   - Send requests with `-H "X-MagicBox-Canary: force"` and confirm **`0`** requests touch the surgical pool while latched.
   - Wait past `window_sec` (`60s`) and confirm the experiment stays latched (`ROLLED_BACK`) with zero oscillation.
3. **Explicit Operator Resume (Only After Kernel Fix Verified):**
   ```bash
   curl -fsS -X POST \
     -H "X-Admin-API-Key: ${MAGIC_BOX_ADMIN_API_KEY}" \
     -H "Content-Type: application/json" \
     -d '{"reason":"gate2_canary_resume_verified"}' \
     http://127.0.0.1:9090/admin/v1/canary/exp-cuda-b300-engram-patch/resume
   ```

### Drill 4D — Graceful `SIGTERM` SSE Stream Drain

1. Start long-running streaming requests (`max_tokens: 512`).
2. Send `SIGTERM` to `magic-box-mesh` (or `POST /admin/v1/drain`).
3. Confirm `/readyz` flips immediately to HTTP `503` (`"operational_state": "DRAINING"`), new `/v1/*` requests receive `503 Retry-After: 2`, and in-flight SSE streams finish cleanly through `data: [DONE]` within `shutdown_drain_timeout_ms` before process exit code `0`.

---

## Phase 5 — Honest Gate-2 Telemetry Recording & Teardown

### 5.1 Mandatory Evidence Bundle (`reports/gate2/`)

Before publishing any Gate-2 performance result in `README.md` or release notes, archive raw machine-readable artifacts containing:

1. **Exact Hardware & Software Provenance (`reports/gate2/provenance_gate2.json`):**
   - `magic-box-mesh version` output + `build/SHA256SUMS`
   - Sibling hypervisor git SHAs (`cuda-magic-box`, `rocm-magic-box`, `nki-magic-box`), driver / ROCm / Neuron SDK versions, `nvidia-smi` / `amd-smi` / `neuron-ls` outputs
   - Exact Hugging Face model revisions, quantization formats (`nvfp4`, `mxfp4`, `fp8_e4m3`, `awq_int4`, `bf16`), and `USE_PATCH` settings (`0` vs `1`)
   - Measured Tailnet ping RTT (`tailscale ping`) between router and every worker node
2. **Raw Control-Plane & Load Telemetry (`reports/gate2/telemetry/`):**
   - Pre-load, peak-load, and post-load snapshots of `GET /metrics` and `GET /admin/v1/state`
   - Raw per-request JSONL client traces capturing: timestamp, `model_id`, `X-MagicBox-Node`, `X-MagicBox-Vendor`, `X-MagicBox-Slice`, `X-MagicBox-Canary-Role`, HTTP status, observed client-side latency percentiles (TTFT, TPOT, ITL p50/p95/p99), and observed output token rates
   - Raw drill transcripts for Drills 4A–4D (`phase4_drain.json`, `phase4_zombie_trip_recovery.json`, `phase4_canary_sticky_rollback.json`, `phase4_graceful_drain.log`)
3. **Integrity Manifest:**
   ```bash
   (cd reports/gate2 && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
   ```

> **Publication Rule:** Every numeric throughput or latency metric added to public documentation after Gate 2 MUST cite the exact archived `reports/gate2/` artifact filename, workload profile, concurrency level, and hardware SKU that produced it.

### 5.2 Immediate Cloud Instance Teardown Checklist

1. Copy `reports/gate2/` off the router and worker hosts to durable off-cluster storage and verify `sha256sum -c SHA256SUMS`.
2. Stop `magic-box-mesh` (`systemctl stop magic-box-mesh` or `docker compose down`) and deregister ephemeral Tailscale nodes (`sudo tailscale logout`).
3. Terminate all billed bare-metal instances across **NVIDIA Brev**, **AMD Developer Cloud**, and **AWS EC2 (`trn2.48xlarge`)**, confirming zero orphaned GPU/ASIC reservations or unattached volumes remain active.
