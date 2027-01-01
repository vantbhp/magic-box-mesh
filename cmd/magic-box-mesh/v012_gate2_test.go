// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestGate2_CLINodeFragmentFlagAcrossCommands(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			_, _ = w.Write([]byte("sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\nsglang:token_usage 0.10\n"))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base_mesh.yaml")
	baseYAML := `apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: cli-fragment-mesh
  cluster_id: cli-frag-01
  environment: dev
network:
  mode: loopback_mock
  listen_data_plane: "127.0.0.1:18080"
  listen_admin: "127.0.0.1:19090"
  require_private_bind: true
  allowed_cidrs: ["127.0.0.0/8"]
routing:
  algorithm: composite_kv_queue_cost
  weights: { w_cache: 0.30, w_queue: 0.50, w_cost: 0.10, w_latency: 0.10 }
  normalization:
    queue_soft_cap: 8
    queue_hard_cap: 16
    fail_fast_on_all_saturated: true
telemetry:
  enabled: true
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
circuit_breaker:
  enabled: true
  window_zombie_count_to_trip: 3
  slow_burn_ttft_ratio: 4.0
  half_open_probe:
    enabled: false
canary:
  enabled: false
  experiments: []
fabric_domains: []
nodes: []
pools: []
models: []
`
	if err := os.WriteFile(basePath, []byte(baseYAML), 0o600); err != nil {
		t.Fatalf("write base_mesh.yaml: %v", err)
	}

	fragPath := filepath.Join(dir, "h100nvl_colocated_frag.yaml")
	fragYAML := `schema_version: magic-box-node/v1
fabric_domains:
  - domain_id: fabric-h100nvl-01
    vendor: nvidia
    interconnect_kind: nvlink_bridge_pair
    collective_stack: nccl
    scope: intra_node
    node_ids: [brev-h100nvl-01]
nodes:
  - node_id: brev-h100nvl-01
    display_name: "Brev 2x H100 NVL"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: H100_NVL
    arch: sm_90a
    device_count: 2
    hbm_gib_per_device: 93.58
    fabric_domain_id: fabric-h100nvl-01
    tailscale_ip: "127.0.0.1"
    hypervisor: { kind: cuda-magic-box }
    cost: { cost_tier: workhorse }
pools:
  - pool_id: pool-nemo-tp2
    model_id: nemo-95b
    upstream_model_id: nemo-95b
    role: flagship
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-h100nvl-01
    weight_dtype: fp8_e4m3
    require_native_quant: true
    engine: vllm
    patch_mode: vanilla
    cost_tier: workhorse
    priority: 10
    slices:
      - slice_id: sl-nemo
        node_id: brev-h100nvl-01
        endpoint: "` + backend.URL + `"
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 89.84
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 2, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_static_colocated, gpu_indices: [0, 1] }
  - pool_id: pool-qwen-tp1
    model_id: qwen4-35b
    upstream_model_id: qwen4-35b
    role: workhorse
    sla_tier: standard
    vendor: nvidia
    fabric_domain_id: fabric-h100nvl-01
    weight_dtype: nvfp4
    require_native_quant: false
    engine: sglang
    patch_mode: vanilla
    cost_tier: economy
    priority: 20
    slices:
      - slice_id: sl-qwen
        node_id: brev-h100nvl-01
        endpoint: "http://127.0.0.1:39992"
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: passive_only
        hbm_budget_gib: 35.56
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_static_colocated, gpu_indices: [0] }
models:
  - model_id: nemo-95b
    default_sla_tier: realtime
    pool_ids: [pool-nemo-tp2]
  - model_id: qwen4-35b
    default_sla_tier: standard
    pool_ids: [pool-qwen-tp1]
`
	if err := os.WriteFile(fragPath, []byte(fragYAML), 0o600); err != nil {
		t.Fatalf("write h100nvl_colocated_frag.yaml: %v", err)
	}

	// 1. validate --strict --json with --node-fragment -> exit 0!
	codeVal, outVal, errVal := runCLI(t.Context(), "validate", "--mesh", basePath, "--node-fragment", fragPath, "--strict", "--json")
	if codeVal != exitOK {
		t.Fatalf("validate --node-fragment --strict exit=%d want 0 (stdout=%s stderr=%s)", codeVal, outVal, errVal)
	}

	// 2. plan --strict --json with --node-fragment -> exit 0!
	codePlan, outPlan, errPlan := runCLI(t.Context(), "plan", basePath, "--node-fragment", fragPath, "--strict", "--json")
	if codePlan != exitOK {
		t.Fatalf("plan --node-fragment --strict exit=%d want 0 (stdout=%s stderr=%s)", codePlan, outPlan, errPlan)
	}

	// 3. doctor --mock-env tailscale_healthy --json with --node-fragment -> PASS on MESH-DOC-03!
	codeDoc, outDoc, errDoc := runCLI(t.Context(), "doctor", "--mesh", basePath, "--node-fragment", fragPath, "--mock-env", "tailscale_healthy", "--json")
	if codeDoc != exitOK {
		t.Fatalf("doctor --node-fragment exit=%d want 0 (stdout=%s stderr=%s)", codeDoc, outDoc, errDoc)
	}
	if !strings.Contains(outDoc, `"MESH-DOC-03"`) {
		t.Fatalf("doctor JSON missing MESH-DOC-03: %s", outDoc)
	}

	// 4. serve with --node-fragment binds and exposes both merged models on /v1/models.
	serveCtx, cancelServe := context.WithCancel(t.Context())
	defer cancelServe()
	type boundAddrs struct {
		dataAddr  string
		adminAddr string
	}
	readyCh := make(chan boundAddrs, 1)
	doneCh := make(chan int, 1)
	var stdout, stderr bytes.Buffer
	go func() {
		code := runServe(
			serveCtx,
			[]string{
				"--mesh", basePath,
				"--node-fragment", fragPath,
				"--listen", "127.0.0.1:0",
				"--admin-listen", "127.0.0.1:0",
			},
			&stdout,
			&stderr,
			&serveHooks{
				onReady: func(dataAddr, adminAddr string) {
					readyCh <- boundAddrs{dataAddr: dataAddr, adminAddr: adminAddr}
				},
			},
		)
		doneCh <- code
	}()

	var addrs boundAddrs
	select {
	case addrs = <-readyCh:
	case code := <-doneCh:
		t.Fatalf("serve exited early with code %d (stderr=%s)", code, stderr.String())
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for serve ready")
	}

	client := &http.Client{Timeout: 2 * time.Second}
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, "http://"+addrs.dataAddr+"/v1/models", nil)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("GET /v1/models failed: %v", err)
	}
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models status=%d body=%s", resp.StatusCode, string(raw))
	}
	var modelsResp struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &modelsResp); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	if len(modelsResp.Data) != 2 {
		t.Fatalf("expected 2 merged models from --node-fragment, got %+v", modelsResp.Data)
	}

	cancelServe()
	select {
	case code := <-doneCh:
		if code != exitOK {
			t.Fatalf("serve shutdown exit=%d want 0", code)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for serve shutdown")
	}
}
