// SPDX-License-Identifier: Apache-2.0

package doctor_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/doctor"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func validTailscaleConfig(t *testing.T) *planner.MeshConfig {
	t.Helper()
	const raw = `
apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: doctor-test-mesh
  cluster_id: doctor-cluster-01
  environment: production
network:
  mode: tailscale
  listen_data_plane: "100.64.0.10:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  allowed_cidrs:
    - "100.64.0.0/10"
    - "127.0.0.0/8"
  tailscale:
    tailnet_cidr: "100.64.0.0/10"
    router_acl_tag: "tag:magic-box-mesh"
    worker_acl_tag: "tag:magic-box-worker"
    enforce_acl_tags: true
  auth:
    data_plane_bearer_env: MESH_API_KEY
    admin_bearer_env: MESH_ADMIN_TOKEN
    admin_api_key_env: MESH_ADMIN_API_KEY
routing:
  algorithm: composite_kv_queue_cost
  weights:
    w_cache: 0.35
    w_queue: 0.55
    w_cost: 0.10
  normalization:
    prefix_block_bytes: 128
    prefix_max_blocks: 256
    prefix_min_blocks: 1
    prefix_cache_capacity: 65536
    prefix_cache_ttl_sec: 300
    max_queue_ref: 16
    kv_soft_cap: 0.80
    kv_hard_cap: 0.95
    epsilon_tie_band: 0.02
telemetry:
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
  concurrency_limit: 16
fabric_domains:
  - domain_id: fabric-b300-01
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [brev-b300-01]
nodes:
  - node_id: brev-b300-01
    display_name: "Brev 8x B300"
    provider: nvidia_brev
    region: brev-us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-b300-01
    tailscale_ip: "100.64.10.1"
    hypervisor:
      kind: cuda-magic-box
    cost:
      cost_tier: flagship
pools:
  - pool_id: pool-b300-deepseek
    model_id: flamo-deepseek-750b
    upstream_model_id: flamo-deepseek-engram-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-b300-01
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: surgical
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: brev-b300-01-deepseek
        node_id: brev-b300-01
        endpoint: "http://100.64.10.1:8000"
        telemetry_adapter: sglang_prometheus
        api_key_env: UPSTREAM_SLICE_TOKEN
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0, 1, 2, 3]
models:
  - model_id: flamo-deepseek-750b
    default_sla_tier: realtime
    pool_ids: [pool-b300-deepseek]
    api_protocols: [openai_chat, openai_completions, anthropic_messages]
`
	cfg, err := planner.ParseConfig([]byte(raw))
	if err != nil {
		t.Fatalf("ParseConfig failed: %v", err)
	}
	return cfg
}

func validLoopbackConfig(t *testing.T, endpoint string, adapter planner.TelemetryAdapter) *planner.MeshConfig {
	t.Helper()
	raw := fmt.Sprintf(`
apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: doctor-loopback-mesh
  cluster_id: doctor-loopback-01
  environment: gate1_mock
network:
  mode: loopback_mock
  listen_data_plane: "127.0.0.1:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  allowed_cidrs:
    - "127.0.0.0/8"
  auth:
    data_plane_bearer_env: MESH_API_KEY
    admin_bearer_env: MESH_ADMIN_TOKEN
    admin_api_key_env: MESH_ADMIN_API_KEY
routing:
  algorithm: composite_kv_queue_cost
  weights:
    w_cache: 0.35
    w_queue: 0.55
    w_cost: 0.10
  normalization:
    prefix_block_bytes: 128
    prefix_max_blocks: 256
    prefix_min_blocks: 1
    prefix_cache_capacity: 65536
    prefix_cache_ttl_sec: 300
    max_queue_ref: 16
    kv_soft_cap: 0.80
    kv_hard_cap: 0.95
    epsilon_tie_band: 0.02
telemetry:
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
  concurrency_limit: 8
fabric_domains:
  - domain_id: fabric-loopback-01
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [node-b300-01]
nodes:
  - node_id: node-b300-01
    display_name: "Loopback Sim Node"
    provider: local_sim
    region: local
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-loopback-01
    hypervisor:
      kind: cuda-magic-box
    cost:
      cost_tier: flagship
pools:
  - pool_id: pool-b300-vanilla
    model_id: flamo-deepseek-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-loopback-01
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: slice-loopback-01
        node_id: node-b300-01
        endpoint: %q
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: %q
        api_key_env: UPSTREAM_SLICE_TOKEN
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: false
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0, 1, 2, 3]
models:
  - model_id: flamo-deepseek-750b
    default_sla_tier: realtime
    pool_ids: [pool-b300-vanilla]
    api_protocols: [openai_chat]
`, endpoint, adapter)

	cfg, err := planner.ParseConfig([]byte(raw))
	if err != nil {
		t.Fatalf("ParseConfig failed: %v", err)
	}
	return cfg
}

func checkByID(t *testing.T, report *doctor.DoctorReport, id string) doctor.DoctorCheck {
	t.Helper()
	for _, c := range report.Checks {
		if c.CheckID == id {
			return c
		}
	}
	t.Fatalf("check %s not found in report", id)
	return doctor.DoctorCheck{}
}

func TestNormalizeMockProfile(t *testing.T) {
	cases := []struct {
		name    string
		raw     string
		want    doctor.MockProfile
		wantErr bool
	}{
		{name: "empty", raw: "", want: doctor.MockNone},
		{name: "whitespace_empty", raw: "   ", want: doctor.MockNone},
		{name: "canonical_tailscale_healthy", raw: "tailscale_healthy", want: doctor.MockTailscaleHealthy},
		{name: "canonical_tailscale_down", raw: "tailscale_down", want: doctor.MockTailscaleDown},
		{name: "canonical_public_bind_violation", raw: "public_bind_violation", want: doctor.MockPublicBindViolation},
		{name: "canonical_zombie_slice_degraded", raw: "zombie_slice_degraded", want: doctor.MockZombieSliceDegraded},
		{name: "canonical_mixed_3vendor_healthy", raw: "mixed_3vendor_healthy", want: doctor.MockMixed3VendorHealthy},
		{name: "alias_tailnet_healthy", raw: "tailnet-healthy", want: doctor.MockTailscaleHealthy},
		{name: "alias_tailscale_healthy_kebab", raw: "Tailscale-Healthy", want: doctor.MockTailscaleHealthy},
		{name: "alias_tailnet_down", raw: "tailnet-down", want: doctor.MockTailscaleDown},
		{name: "alias_tailscale_down_kebab", raw: "tailscale-down", want: doctor.MockTailscaleDown},
		{name: "alias_public_bind_unsafe", raw: "public-bind-unsafe", want: doctor.MockPublicBindViolation},
		{name: "alias_public_bind_violation_kebab", raw: "public-bind-violation", want: doctor.MockPublicBindViolation},
		{name: "alias_zombie_endpoint", raw: "zombie-endpoint", want: doctor.MockZombieSliceDegraded},
		{name: "alias_zombie_slice_degraded_kebab", raw: "zombie-slice-degraded", want: doctor.MockZombieSliceDegraded},
		{name: "alias_mixed_vendor_lab", raw: "mixed-vendor-lab", want: doctor.MockMixed3VendorHealthy},
		{name: "alias_mixed_3vendor_healthy_kebab", raw: "mixed-3vendor-healthy", want: doctor.MockMixed3VendorHealthy},
		{name: "invalid_profile", raw: "unknown-lab-profile", wantErr: true},
		{name: "invalid_flag_consumed", raw: "--json", wantErr: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := doctor.NormalizeMockProfile(tc.raw)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("NormalizeMockProfile(%q) expected error, got %q", tc.raw, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("NormalizeMockProfile(%q) unexpected error: %v", tc.raw, err)
			}
			if got != tc.want {
				t.Fatalf("NormalizeMockProfile(%q) = %q, want %q", tc.raw, got, tc.want)
			}
		})
	}
}

func TestDoctor_MockProfilesAndPublicBindBlocking(t *testing.T) {
	ctx := t.Context()

	t.Run("all_5_mock_profiles_on_valid_config", func(t *testing.T) {
		profileCases := []struct {
			inputProfile  doctor.MockProfile
			wantCanonical doctor.MockProfile
			wantOverall   doctor.CheckStatus
			wantChecks    map[string]doctor.CheckStatus
		}{
			{
				inputProfile:  doctor.MockTailscaleHealthy,
				wantCanonical: doctor.MockTailscaleHealthy,
				wantOverall:   doctor.StatusPass,
				wantChecks: map[string]doctor.CheckStatus{
					doctor.CheckIDConfigGuards: doctor.StatusPass,
					doctor.CheckIDBindSecurity: doctor.StatusPass,
					doctor.CheckIDNetworkPost:  doctor.StatusPass,
					doctor.CheckIDAuthSecrets:  doctor.StatusPass,
					doctor.CheckIDFileDescr:    doctor.StatusPass,
					doctor.CheckIDSliceHealth:  doctor.StatusPass,
					doctor.CheckIDSliceMetrics: doctor.StatusPass,
					doctor.CheckIDCanaryPatch:  doctor.StatusPass,
				},
			},
			{
				inputProfile:  doctor.MockProfile("mixed-vendor-lab"),
				wantCanonical: doctor.MockMixed3VendorHealthy,
				wantOverall:   doctor.StatusPass,
				wantChecks: map[string]doctor.CheckStatus{
					doctor.CheckIDConfigGuards: doctor.StatusPass,
					doctor.CheckIDBindSecurity: doctor.StatusPass,
					doctor.CheckIDNetworkPost:  doctor.StatusPass,
					doctor.CheckIDAuthSecrets:  doctor.StatusPass,
					doctor.CheckIDFileDescr:    doctor.StatusPass,
					doctor.CheckIDSliceHealth:  doctor.StatusPass,
					doctor.CheckIDSliceMetrics: doctor.StatusPass,
					doctor.CheckIDCanaryPatch:  doctor.StatusPass,
				},
			},
			{
				inputProfile:  doctor.MockTailscaleDown,
				wantCanonical: doctor.MockTailscaleDown,
				wantOverall:   doctor.StatusFail,
				wantChecks: map[string]doctor.CheckStatus{
					doctor.CheckIDNetworkPost:  doctor.StatusFail,
					doctor.CheckIDSliceHealth:  doctor.StatusFail,
					doctor.CheckIDSliceMetrics: doctor.StatusFail,
				},
			},
			{
				inputProfile:  doctor.MockPublicBindViolation,
				wantCanonical: doctor.MockPublicBindViolation,
				wantOverall:   doctor.StatusFail,
				wantChecks: map[string]doctor.CheckStatus{
					doctor.CheckIDBindSecurity: doctor.StatusFail,
				},
			},
			{
				inputProfile:  doctor.MockZombieSliceDegraded,
				wantCanonical: doctor.MockZombieSliceDegraded,
				wantOverall:   doctor.StatusWarn,
				wantChecks: map[string]doctor.CheckStatus{
					doctor.CheckIDSliceHealth:  doctor.StatusWarn,
					doctor.CheckIDSliceMetrics: doctor.StatusWarn,
					doctor.CheckIDCanaryPatch:  doctor.StatusWarn,
				},
			},
		}

		for _, tc := range profileCases {
			t.Run(string(tc.inputProfile), func(t *testing.T) {
				cfg := validTailscaleConfig(t)
				report, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: tc.inputProfile})
				if err != nil {
					t.Fatalf("doctor.Run(%q) unexpected error: %v", tc.inputProfile, err)
				}
				if report.Mode != "mock" {
					t.Fatalf("Mode = %q, want %q", report.Mode, "mock")
				}
				if report.MockProfile != tc.wantCanonical {
					t.Fatalf("MockProfile = %q, want %q", report.MockProfile, tc.wantCanonical)
				}
				if report.MeshName != cfg.Metadata.Name {
					t.Fatalf("MeshName = %q, want %q", report.MeshName, cfg.Metadata.Name)
				}
				if len(report.Checks) != 8 {
					t.Fatalf("len(Checks) = %d, want 8", len(report.Checks))
				}
				if report.OverallStatus != tc.wantOverall {
					t.Fatalf("OverallStatus = %s, want %s (checks=%+v)", report.OverallStatus, tc.wantOverall, report.Checks)
				}
				for id, wantStatus := range tc.wantChecks {
					got := checkByID(t, report, id)
					if got.Status != wantStatus {
						t.Errorf("check %s status = %s, want %s (detail=%q)", id, got.Status, wantStatus, got.Detail)
					}
				}
			})
		}
	})

	t.Run("rejects_unknown_mock_profile_in_run", func(t *testing.T) {
		cfg := validTailscaleConfig(t)
		if _, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: doctor.MockProfile("invalid-profile")}); err == nil {
			t.Fatal("expected error for unknown mock profile, got nil")
		}
	})

	t.Run("explicit_public_and_ipv4_mapped_bind_rejection_without_double_lock", func(t *testing.T) {
		unsafeAddrs := []struct {
			name string
			addr string
		}{
			{name: "wildcard_ipv4", addr: "0.0.0.0:8080"},
			{name: "ipv4_mapped_ipv6_wildcard", addr: "[::ffff:0.0.0.0]:8080"},
			{name: "wildcard_ipv6", addr: "[::]:8080"},
			{name: "empty_host_wildcard", addr: ":8080"},
			{name: "public_routable_ip", addr: "8.8.8.8:8080"},
			{name: "imds_link_local", addr: "169.254.169.254:8080"},
		}

		for _, tc := range unsafeAddrs {
			t.Run(tc.name, func(t *testing.T) {
				cfg := validTailscaleConfig(t)
				cfg.Network.ListenDataPlane = tc.addr

				report, err := doctor.Run(ctx, cfg, doctor.Options{
					MockEnv:         doctor.MockTailscaleHealthy,
					AllowPublicFlag: false,
				})
				if err != nil {
					t.Fatalf("doctor.Run failed: %v", err)
				}
				if report.OverallStatus != doctor.StatusFail {
					t.Fatalf("expected OverallStatus=FAIL for %s, got %s", tc.addr, report.OverallStatus)
				}
				bindCheck := checkByID(t, report, doctor.CheckIDBindSecurity)
				if bindCheck.Status != doctor.StatusFail {
					t.Fatalf("expected MESH-DOC-02=FAIL for %s, got %s (%s)", tc.addr, bindCheck.Status, bindCheck.Detail)
				}
			})
		}
	})

	t.Run("double_lock_requires_both_yaml_and_cli_flag", func(t *testing.T) {
		cfg := validTailscaleConfig(t)
		cfg.Network.ListenDataPlane = "[::ffff:0.0.0.0]:8080"
		cfg.Network.RequirePrivateBind = planner.BoolPtr(false)
		cfg.Network.AllowPublicBind = true

		// YAML unlocked alone WITHOUT --allow-public-bind flag MUST still FAIL.
		reportLocked, err := doctor.Run(ctx, cfg, doctor.Options{
			MockEnv:         doctor.MockTailscaleHealthy,
			AllowPublicFlag: false,
		})
		if err != nil {
			t.Fatalf("doctor.Run failed: %v", err)
		}
		if got := checkByID(t, reportLocked, doctor.CheckIDBindSecurity); got.Status != doctor.StatusFail {
			t.Fatalf("expected MESH-DOC-02=FAIL when CLI flag missing, got %s (%s)", got.Status, got.Detail)
		}

		// Both YAML and CLI flag unlocked transitions MESH-DOC-02 from FAIL to WARN.
		reportUnlocked, err := doctor.Run(ctx, cfg, doctor.Options{
			MockEnv:         doctor.MockTailscaleHealthy,
			AllowPublicFlag: true,
		})
		if err != nil {
			t.Fatalf("doctor.Run failed: %v", err)
		}
		if got := checkByID(t, reportUnlocked, doctor.CheckIDBindSecurity); got.Status != doctor.StatusWarn {
			t.Fatalf("expected MESH-DOC-02=WARN when full double-lock satisfied, got %s (%s)", got.Status, got.Detail)
		}

		// Link-local IMDS remains unconditionally FAIL even with full double-lock.
		cfg.Network.ListenDataPlane = "169.254.169.254:8080"
		reportIMDS, err := doctor.Run(ctx, cfg, doctor.Options{
			MockEnv:         doctor.MockTailscaleHealthy,
			AllowPublicFlag: true,
		})
		if err != nil {
			t.Fatalf("doctor.Run failed: %v", err)
		}
		if got := checkByID(t, reportIMDS, doctor.CheckIDBindSecurity); got.Status != doctor.StatusFail {
			t.Fatalf("expected MESH-DOC-02=FAIL for link-local even with double-lock, got %s", got.Status)
		}
	})

	t.Run("nil_config_supported_across_mock_profiles", func(t *testing.T) {
		healthyRep, err := doctor.Run(ctx, nil, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run(nil, tailscale_healthy) error: %v", err)
		}
		if healthyRep.OverallStatus != doctor.StatusPass {
			t.Fatalf("expected PASS for nil cfg + tailscale_healthy, got %s", healthyRep.OverallStatus)
		}

		degradedRep, err := doctor.Run(ctx, nil, doctor.Options{MockEnv: doctor.MockZombieSliceDegraded})
		if err != nil {
			t.Fatalf("doctor.Run(nil, zombie_slice_degraded) error: %v", err)
		}
		if degradedRep.OverallStatus != doctor.StatusWarn {
			t.Fatalf("expected WARN for nil cfg + zombie_slice_degraded, got %s", degradedRep.OverallStatus)
		}
	})
}

func TestDoctor_LiveLoopbackProbeAnd302RedirectGuard(t *testing.T) {
	ctx := t.Context()

	fullEnv := func(key string) (string, bool) {
		switch key {
		case "MESH_API_KEY", "MESH_ADMIN_TOKEN", "MESH_ADMIN_API_KEY", "UPSTREAM_SLICE_TOKEN":
			return "test-runtime-value", true
		default:
			return "", false
		}
	}

	t.Run("healthy_live_loopback_probe", func(t *testing.T) {
		var healthHits atomic.Int64
		var metricsHits atomic.Int64

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				healthHits.Add(1)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"status":"ok"}`))
			case "/metrics":
				metricsHits.Add(1)
				w.Header().Set("Content-Type", "text/plain; version=0.0.4")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("sglang:num_running_reqs 1\nsglang:num_queue_reqs 0\nsglang:token_usage 0.25\n"))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		cfg := validLoopbackConfig(t, srv.URL, planner.AdapterSGLang)
		report, err := doctor.Run(ctx, cfg, doctor.Options{
			ProbeTimeout: 2 * time.Second,
			EnvLookup:    fullEnv,
		})
		if err != nil {
			t.Fatalf("doctor.Run live error: %v", err)
		}
		if report.Mode != "live" {
			t.Fatalf("Mode = %q, want %q", report.Mode, "live")
		}
		if healthHits.Load() != 1 {
			t.Fatalf("healthHits = %d, want 1", healthHits.Load())
		}
		if metricsHits.Load() != 1 {
			t.Fatalf("metricsHits = %d, want 1", metricsHits.Load())
		}

		for _, id := range []string{
			doctor.CheckIDConfigGuards,
			doctor.CheckIDBindSecurity,
			doctor.CheckIDNetworkPost,
			doctor.CheckIDAuthSecrets,
			doctor.CheckIDSliceHealth,
			doctor.CheckIDSliceMetrics,
			doctor.CheckIDCanaryPatch,
		} {
			got := checkByID(t, report, id)
			if got.Status != doctor.StatusPass {
				t.Errorf("check %s = %s, want PASS (detail=%q)", id, got.Status, got.Detail)
			}
		}

		fdCheck := checkByID(t, report, doctor.CheckIDFileDescr)
		if fdCheck.Status == doctor.StatusFail {
			t.Errorf("MESH-DOC-05 unexpectedly failed: %s", fdCheck.Detail)
		}
	})

	t.Run("302_redirect_trap_never_followed", func(t *testing.T) {
		var trapHits atomic.Int64
		trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			trapHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("IMDS-TRAP-SENSITIVE"))
		}))
		defer trapSrv.Close()

		redirectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, trapSrv.URL+"/latest/meta-data", http.StatusFound)
		}))
		defer redirectSrv.Close()

		cfg := validLoopbackConfig(t, redirectSrv.URL, planner.AdapterSGLang)

		// Inject a caller http.Client WITHOUT CheckRedirect to verify doctor enforces
		// http.ErrUseLastResponse unconditionally (TRAP-08).
		report, err := doctor.Run(ctx, cfg, doctor.Options{
			ProbeTimeout: 2 * time.Second,
			HTTPClient:   &http.Client{},
			EnvLookup:    fullEnv,
		})
		if err != nil {
			t.Fatalf("doctor.Run redirect trap error: %v", err)
		}
		if trapHits.Load() != 0 {
			t.Fatalf("SSRF VIOLATION: trap server received %d redirected request(s), want 0", trapHits.Load())
		}
		if report.OverallStatus != doctor.StatusFail {
			t.Fatalf("OverallStatus = %s, want FAIL on 302 redirect trap", report.OverallStatus)
		}

		healthCheck := checkByID(t, report, doctor.CheckIDSliceHealth)
		if healthCheck.Status != doctor.StatusFail || !strings.Contains(healthCheck.Detail, "302") {
			t.Fatalf("MESH-DOC-06 = %s (%q), want FAIL mentioning 302", healthCheck.Status, healthCheck.Detail)
		}

		metricsCheck := checkByID(t, report, doctor.CheckIDSliceMetrics)
		if metricsCheck.Status != doctor.StatusFail || !strings.Contains(metricsCheck.Detail, "302") {
			t.Fatalf("MESH-DOC-07 = %s (%q), want FAIL mentioning 302", metricsCheck.Status, metricsCheck.Detail)
		}
	})

	t.Run("missing_env_vars_and_passive_only_warn_cleanly", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/health" {
				w.WriteHeader(http.StatusOK)
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		cfg := validLoopbackConfig(t, srv.URL, planner.AdapterPassiveOnly)
		report, err := doctor.Run(ctx, cfg, doctor.Options{
			ProbeTimeout: 2 * time.Second,
			EnvLookup:    func(string) (string, bool) { return "", false },
		})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}

		authCheck := checkByID(t, report, doctor.CheckIDAuthSecrets)
		if authCheck.Status != doctor.StatusWarn || !strings.Contains(authCheck.Detail, "MESH_API_KEY") {
			t.Fatalf("MESH-DOC-04 = %s (%q), want WARN listing unset env vars", authCheck.Status, authCheck.Detail)
		}

		metricsCheck := checkByID(t, report, doctor.CheckIDSliceMetrics)
		if metricsCheck.Status != doctor.StatusWarn || !strings.Contains(metricsCheck.Detail, "passive_only") {
			t.Fatalf("MESH-DOC-07 = %s (%q), want WARN for passive_only", metricsCheck.Status, metricsCheck.Detail)
		}
	})

	t.Run("inline_credentials_and_canary_mismatch_fail", func(t *testing.T) {
		cfg := validTailscaleConfig(t)
		cfg.Pools[0].Slices[0].Endpoint = "http://" + "operator" + ":" + "inlinepass" + "@100.64.10.1:8000"
		cfg.Pools[0].Slices[0].UsePatch = false // contradicts pool patch_mode: surgical

		report, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		if got := checkByID(t, report, doctor.CheckIDAuthSecrets); got.Status != doctor.StatusFail {
			t.Fatalf("MESH-DOC-04 = %s, want FAIL for embedded URL credentials", got.Status)
		}
		if got := checkByID(t, report, doctor.CheckIDCanaryPatch); got.Status != doctor.StatusFail {
			t.Fatalf("MESH-DOC-08 = %s, want FAIL for use_patch mismatch", got.Status)
		}
	})

	t.Run("same_socket_and_admin_bind_isolation", func(t *testing.T) {
		cfg := validTailscaleConfig(t)
		cfg.Network.ListenAdmin = cfg.Network.ListenDataPlane

		report, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		if got := checkByID(t, report, doctor.CheckIDBindSecurity); got.Status != doctor.StatusFail {
			t.Fatalf("MESH-DOC-02 = %s, want FAIL when data and admin sockets collide", got.Status)
		}

		// Non-loopback Tailnet admin without allow_private_admin MUST fail; with it MUST pass.
		cfg2 := validTailscaleConfig(t)
		cfg2.Network.ListenAdmin = "100.64.0.10:9090"
		repBlocked, err := doctor.Run(ctx, cfg2, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		if got := checkByID(t, repBlocked, doctor.CheckIDBindSecurity); got.Status != doctor.StatusFail {
			t.Fatalf("MESH-DOC-02 = %s, want FAIL for Tailnet admin without allow_private_admin", got.Status)
		}

		cfg2.Network.AllowPrivateAdmin = true
		repAllowed, err := doctor.Run(ctx, cfg2, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		if got := checkByID(t, repAllowed, doctor.CheckIDBindSecurity); got.Status != doctor.StatusPass {
			t.Fatalf("MESH-DOC-02 = %s (%q), want PASS for Tailnet admin with allow_private_admin=true", got.Status, got.Detail)
		}
	})

	t.Run("canceled_context_returns_error", func(t *testing.T) {
		canceledCtx, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := doctor.Run(canceledCtx, nil, doctor.Options{MockEnv: doctor.MockTailscaleHealthy}); err == nil {
			t.Fatal("expected error for canceled context, got nil")
		}
	})
}
