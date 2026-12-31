// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/testutil"
	"github.com/vantbhp/magic-box-mesh/internal/version"
)

type decodedEnvelope struct {
	SchemaVersion string          `json:"schema_version"`
	Command       string          `json:"command"`
	MeshName      string          `json:"mesh_name"`
	Status        string          `json:"status"`
	ExitCode      int             `json:"exit_code"`
	Strict        bool            `json:"strict"`
	TimestampUTC  string          `json:"timestamp_utc"`
	Summary       cliSummary      `json:"summary"`
	Diagnostics   []cliDiagnostic `json:"diagnostics"`
	Data          json.RawMessage `json:"data"`
}

func runCLI(ctx context.Context, args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := run(ctx, args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func decodeJSONEnvelope(t *testing.T, raw string) decodedEnvelope {
	t.Helper()
	var env decodedEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		t.Fatalf("stdout is not valid JSON envelope: %v\nraw stdout:\n%s", err, raw)
	}
	if env.SchemaVersion != cliSchemaVersion {
		t.Errorf("schema_version = %q, want %q", env.SchemaVersion, cliSchemaVersion)
	}
	if env.TimestampUTC == "" {
		t.Errorf("timestamp_utc must not be empty")
	}
	return env
}

func TestCLI_VersionValidatePlanEmitDoctorOnAllPresets(t *testing.T) {
	ctx := context.Background()

	// 1. version (text + JSON)
	t.Run("version", func(t *testing.T) {
		code, out, errOut := runCLI(ctx, "version")
		if code != exitOK {
			t.Fatalf("version exit = %d, want 0 (stderr=%q)", code, errOut)
		}
		if !strings.Contains(out, version.Version) {
			t.Fatalf("version stdout %q missing %q", out, version.Version)
		}

		jCode, jOut, jErr := runCLI(ctx, "version", "--json")
		if jCode != exitOK {
			t.Fatalf("version --json exit = %d, want 0 (stderr=%q)", jCode, jErr)
		}
		env := decodeJSONEnvelope(t, jOut)
		if env.Command != "version" || env.Status != statusPass || env.ExitCode != exitOK {
			t.Fatalf("unexpected version envelope: %+v", env)
		}
		var vd versionData
		if err := json.Unmarshal(env.Data, &vd); err != nil {
			t.Fatalf("unmarshal version data: %v", err)
		}
		if vd.Version != version.Version || vd.Commit != version.Commit || vd.BuildDate != version.BuildDate {
			t.Fatalf("unexpected version data: %+v", vd)
		}
	})

	// 2. All 3 flagship presets under ../../configs/meshes/*.yaml
	presets, globErr := filepath.Glob(filepath.Join("..", "..", "configs", "meshes", "*.yaml"))
	if globErr != nil {
		t.Fatalf("glob presets: %v", globErr)
	}
	if len(presets) != 3 {
		t.Fatalf("expected 3 flagship presets, found %d: %v", len(presets), presets)
	}

	for _, preset := range presets {
		stem := strings.TrimSuffix(filepath.Base(preset), ".yaml")

		t.Run("preset_"+stem, func(t *testing.T) {
			// validate --strict --json
			code, out, errOut := runCLI(ctx, "validate", "--mesh", preset, "--strict", "--json")
			if code != exitOK {
				t.Fatalf("validate %s exit = %d, want 0 (stdout=%s stderr=%s)", stem, code, out, errOut)
			}
			vEnv := decodeJSONEnvelope(t, out)
			if vEnv.Command != "validate" || vEnv.Status != statusPass || !vEnv.Strict || vEnv.Summary.Errors != 0 || vEnv.Summary.Warnings != 0 {
				t.Fatalf("unexpected validate envelope for %s: %+v", stem, vEnv)
			}

			// plan --strict --json
			code, out, errOut = runCLI(ctx, "plan", "--mesh", preset, "--strict", "--json")
			if code != exitOK {
				t.Fatalf("plan %s exit = %d, want 0 (stdout=%s stderr=%s)", stem, code, out, errOut)
			}
			pEnv := decodeJSONEnvelope(t, out)
			if pEnv.Command != "plan" || pEnv.Status != statusPass || pEnv.ExitCode != exitOK {
				t.Fatalf("unexpected plan envelope for %s: %+v", stem, pEnv)
			}
			var planData map[string]any
			if err := json.Unmarshal(pEnv.Data, &planData); err != nil {
				t.Fatalf("unmarshal plan data for %s: %v", stem, err)
			}
			if feasible, ok := planData["feasible"].(bool); !ok || !feasible {
				t.Fatalf("plan %s expected data.feasible=true, got %v", stem, planData["feasible"])
			}

			// plan human-readable table
			code, textOut, errOut := runCLI(ctx, "plan", preset)
			if code != exitOK {
				t.Fatalf("plan text %s exit = %d, want 0 (stderr=%s)", stem, code, errOut)
			}
			if !strings.Contains(textOut, "NODE_ID") || !strings.Contains(textOut, "MODEL_ID") || !strings.Contains(textOut, "MESH-GUARD-01") {
				t.Fatalf("plan text output for %s missing expected sections:\n%s", stem, textOut)
			}

			// emit --out-dir --format all --json
			emitDir := filepath.Join(t.TempDir(), stem)
			code, out, errOut = runCLI(ctx, "emit", "--mesh", preset, "--out-dir", emitDir, "--format", "all", "--json")
			if code != exitOK {
				t.Fatalf("emit %s exit = %d, want 0 (stdout=%s stderr=%s)", stem, code, out, errOut)
			}
			eEnv := decodeJSONEnvelope(t, out)
			if eEnv.Command != "emit" || eEnv.Status != statusPass {
				t.Fatalf("unexpected emit envelope for %s: %+v", stem, eEnv)
			}
			for _, reqFile := range []string{"emit_manifest.json", "docker-compose.mesh.yml", "deploy_ssh.sh", "verify_mesh.sh"} {
				fi, statErr := os.Stat(filepath.Join(emitDir, reqFile))
				if statErr != nil || fi.Size() == 0 {
					t.Fatalf("emit %s missing or empty %s (err=%v)", stem, reqFile, statErr)
				}
			}

			// doctor --mock-env mixed_3vendor_healthy --json
			code, out, errOut = runCLI(ctx, "doctor", "--mesh", preset, "--mock-env", "mixed_3vendor_healthy", "--json")
			if code != exitOK {
				t.Fatalf("doctor %s exit = %d, want 0 (stdout=%s stderr=%s)", stem, code, out, errOut)
			}
			dEnv := decodeJSONEnvelope(t, out)
			if dEnv.Command != "doctor" || dEnv.Status != statusPass || dEnv.ExitCode != exitOK {
				t.Fatalf("unexpected doctor envelope for %s: %+v", stem, dEnv)
			}
		})
	}

	firstPreset := presets[0]

	// 3. Reorder-tolerant flag parsing: positional before flags, --mesh, --config, -c, -o
	t.Run("reorder_tolerant_flags", func(t *testing.T) {
		combos := [][]string{
			{"plan", firstPreset, "--strict", "--json"},
			{"plan", "--mesh", firstPreset, "--strict", "--json"},
			{"plan", "--config", firstPreset, "--strict", "--json"},
			{"plan", "-c", firstPreset, "--strict", "--json"},
			{"validate", firstPreset, "--strict", "--json"},
			{"validate", "--strict", firstPreset, "--json"},
		}
		for _, argv := range combos {
			code, out, errOut := runCLI(ctx, argv...)
			if code != exitOK {
				t.Fatalf("argv %v exit = %d, want 0 (stdout=%s stderr=%s)", argv, code, out, errOut)
			}
			env := decodeJSONEnvelope(t, out)
			if env.Status != statusPass {
				t.Fatalf("argv %v status = %q, want PASS", argv, env.Status)
			}
		}

		emitDir := filepath.Join(t.TempDir(), "short_flags")
		code, out, errOut := runCLI(ctx, "emit", firstPreset, "-o", emitDir, "--format", "compose", "--json")
		if code != exitOK {
			t.Fatalf("emit positional + -o exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
		}
		decodeJSONEnvelope(t, out)
	})

	// 4. Bare --mock-env --json lookahead (MUST NOT swallow --json) + --mock-env=profile + public_bind_violation + strict WARN exit 2
	t.Run("doctor_mock_profiles_and_lookahead", func(t *testing.T) {
		// Bare --mock-env followed immediately by --json
		code, out, errOut := runCLI(ctx, "doctor", "--mesh", firstPreset, "--mock-env", "--json")
		if code != exitOK {
			t.Fatalf("bare --mock-env --json exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
		}
		env := decodeJSONEnvelope(t, out)
		if env.Status != statusPass {
			t.Fatalf("bare --mock-env --json status = %q, want PASS", env.Status)
		}
		var docData map[string]any
		if err := json.Unmarshal(env.Data, &docData); err != nil {
			t.Fatalf("unmarshal doctor data: %v", err)
		}
		if docData["mock_profile"] != "mixed_3vendor_healthy" {
			t.Fatalf("bare --mock-env mock_profile = %v, want mixed_3vendor_healthy", docData["mock_profile"])
		}

		// Bare --mock-env --json without --mesh
		code, out, errOut = runCLI(ctx, "doctor", "--mock-env", "--json")
		if code != exitOK {
			t.Fatalf("bare --mock-env without mesh exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
		}
		decodeJSONEnvelope(t, out)

		// Equals form --mock-env=mixed_3vendor_healthy --json
		code, out, errOut = runCLI(ctx, "doctor", firstPreset, "--mock-env=mixed_3vendor_healthy", "--json")
		if code != exitOK {
			t.Fatalf("--mock-env=mixed_3vendor_healthy exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
		}
		decodeJSONEnvelope(t, out)

		// public_bind_violation MUST exit 1
		code, out, errOut = runCLI(ctx, "doctor", "--mesh", firstPreset, "--mock-env", "public_bind_violation", "--json")
		if code != exitError {
			t.Fatalf("public_bind_violation exit = %d, want 1 (stdout=%s stderr=%s)", code, out, errOut)
		}
		failEnv := decodeJSONEnvelope(t, out)
		if failEnv.Status != statusFail || failEnv.ExitCode != exitError {
			t.Fatalf("public_bind_violation envelope = %+v", failEnv)
		}

		// zombie_slice_degraded: Exit 0 without --strict, Exit 2 with --strict
		code, out, _ = runCLI(ctx, "doctor", "--mesh", firstPreset, "--mock-env", "zombie_slice_degraded", "--json")
		if code != exitOK {
			t.Fatalf("zombie_slice_degraded non-strict exit = %d, want 0 (stdout=%s)", code, out)
		}
		warnEnv := decodeJSONEnvelope(t, out)
		if warnEnv.Status != statusWarn {
			t.Fatalf("zombie_slice_degraded status = %q, want WARN", warnEnv.Status)
		}

		code, out, _ = runCLI(ctx, "doctor", "--mesh", firstPreset, "--mock-env", "zombie_slice_degraded", "--strict", "--json")
		if code != exitStrictWarn {
			t.Fatalf("zombie_slice_degraded --strict exit = %d, want 2 (stdout=%s)", code, out)
		}
		strictWarnEnv := decodeJSONEnvelope(t, out)
		if strictWarnEnv.Status != statusWarn || strictWarnEnv.ExitCode != exitStrictWarn {
			t.Fatalf("zombie_slice_degraded --strict envelope = %+v", strictWarnEnv)
		}

		// Unknown mock profile -> Exit 1 with valid JSON
		code, out, _ = runCLI(ctx, "doctor", "--mock-env", "nonexistent_profile", "--json")
		if code != exitError {
			t.Fatalf("unknown mock profile exit = %d, want 1", code)
		}
		decodeJSONEnvelope(t, out)
	})

	// 5. Negative fixtures MUST return Exit 1 across validate, plan, emit
	t.Run("negative_fixtures", func(t *testing.T) {
		negFixtures := []string{
			filepath.Join("..", "..", "tests", "fixtures", "negative_cross_vendor_collective.yaml"),
			filepath.Join("..", "..", "tests", "fixtures", "negative_public_bind.yaml"),
		}
		for _, fix := range negFixtures {
			name := filepath.Base(fix)

			code, out, _ := runCLI(ctx, "validate", "--mesh", fix, "--json")
			if code != exitError {
				t.Fatalf("validate %s exit = %d, want 1 (stdout=%s)", name, code, out)
			}
			vEnv := decodeJSONEnvelope(t, out)
			if vEnv.Status != statusFail || vEnv.Summary.Errors == 0 {
				t.Fatalf("validate %s expected FAIL with >0 errors: %+v", name, vEnv)
			}

			code, out, _ = runCLI(ctx, "plan", "--mesh", fix, "--json")
			if code != exitError {
				t.Fatalf("plan %s exit = %d, want 1 (stdout=%s)", name, code, out)
			}
			pEnv := decodeJSONEnvelope(t, out)
			var pData map[string]any
			if err := json.Unmarshal(pEnv.Data, &pData); err != nil {
				t.Fatalf("unmarshal negative plan data %s: %v", name, err)
			}
			if feasible, ok := pData["feasible"].(bool); !ok || feasible {
				t.Fatalf("plan %s expected feasible=false, got %v", name, pData["feasible"])
			}

			emitDir := filepath.Join(t.TempDir(), "should_not_emit_"+name)
			code, out, _ = runCLI(ctx, "emit", "--mesh", fix, "--out-dir", emitDir, "--json")
			if code != exitError {
				t.Fatalf("emit %s exit = %d, want 1 (stdout=%s)", name, code, out)
			}
			decodeJSONEnvelope(t, out)
			if _, statErr := os.Stat(emitDir); !os.IsNotExist(statErr) {
				t.Fatalf("emit %s must not create output directory for infeasible config", name)
			}
		}
	})

	// 6. --strict WARN returns Exit 2 on validate and plan (and Exit 0 without --strict)
	t.Run("strict_warn_exit_2_validate_plan", func(t *testing.T) {
		warnYAML := writeLoopbackTestMeshYAML(t, t.TempDir(), "http://127.0.0.1:18888", "127.0.0.1:18080", "127.0.0.1:19090", true, false)
		rawBytes, readErr := os.ReadFile(warnYAML)
		if readErr != nil {
			t.Fatalf("read warn fixture: %v", readErr)
		}
		// Trigger MESH-GUARD-07 WARN: w_queue <= w_cache with allow_sticky_overload: true
		patched := strings.Replace(
			string(rawBytes),
			"  weights:\n    w_cache: 0.35\n    w_queue: 0.55\n    w_cost: 0.10",
			"  allow_sticky_overload: true\n  weights:\n    w_cache: 0.45\n    w_queue: 0.45\n    w_cost: 0.10",
			1,
		)
		if writeErr := os.WriteFile(warnYAML, []byte(patched), 0o600); writeErr != nil {
			t.Fatalf("write warn fixture: %v", writeErr)
		}

		for _, sub := range []string{"validate", "plan"} {
			code, out, _ := runCLI(ctx, sub, "--mesh", warnYAML, "--json")
			if code != exitOK {
				t.Fatalf("%s non-strict WARN exit = %d, want 0 (stdout=%s)", sub, code, out)
			}
			env := decodeJSONEnvelope(t, out)
			if env.Status != statusWarn || env.Summary.Warnings == 0 {
				t.Fatalf("%s non-strict WARN envelope = %+v", sub, env)
			}

			sCode, sOut, _ := runCLI(ctx, sub, "--mesh", warnYAML, "--strict", "--json")
			if sCode != exitStrictWarn {
				t.Fatalf("%s --strict WARN exit = %d, want 2 (stdout=%s)", sub, sCode, sOut)
			}
			sEnv := decodeJSONEnvelope(t, sOut)
			if sEnv.Status != statusWarn || sEnv.ExitCode != exitStrictWarn {
				t.Fatalf("%s --strict WARN envelope = %+v", sub, sEnv)
			}
		}
	})
}

func TestCLI_HealthcheckSubcommand(t *testing.T) {
	ctx := context.Background()

	mux := http.NewServeMux()
	mux.HandleFunc("/ok", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("/unhealthy", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"draining"}`)
	})
	mux.HandleFunc("/redirect", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/ok", http.StatusFound)
	})
	mux.HandleFunc("/nocontent", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})

	srv := httptest.NewServer(mux)
	defer srv.Close()

	// HTTP 200 -> Exit 0
	code, out, errOut := runCLI(ctx, "healthcheck", "--url", srv.URL+"/ok", "--timeout", "2s")
	if code != exitOK {
		t.Fatalf("healthcheck 200 exit = %d, want 0 (stdout=%q stderr=%q)", code, out, errOut)
	}

	// HTTP 200 with --json -> Exit 0 + valid JSON
	code, out, errOut = runCLI(ctx, "healthcheck", "--url", srv.URL+"/ok", "--json")
	if code != exitOK {
		t.Fatalf("healthcheck 200 --json exit = %d, want 0 (stderr=%q)", code, errOut)
	}
	okEnv := decodeJSONEnvelope(t, out)
	if okEnv.Status != statusPass {
		t.Fatalf("healthcheck 200 --json status = %q, want PASS", okEnv.Status)
	}

	// HTTP 503 -> Exit 1
	code, _, _ = runCLI(ctx, "healthcheck", "--url", srv.URL+"/unhealthy", "--timeout", "2s")
	if code != exitError {
		t.Fatalf("healthcheck 503 exit = %d, want 1", code)
	}

	// HTTP 302 redirect to /ok -> MUST NOT follow redirect, MUST exit 1 (TRAP-14 / TRAP-08)
	code, out, errOut = runCLI(ctx, "healthcheck", "--url", srv.URL+"/redirect", "--timeout", "2s")
	if code != exitError {
		t.Fatalf("healthcheck 302 redirect exit = %d, want 1 (stdout=%q stderr=%q)", code, out, errOut)
	}
	if !strings.Contains(errOut, "redirect") && !strings.Contains(errOut, "302") {
		t.Fatalf("healthcheck 302 expected redirect error detail, got %q", errOut)
	}

	// HTTP 204 -> Exit 1 (only HTTP 200 is healthy)
	code, _, _ = runCLI(ctx, "healthcheck", "--url", srv.URL+"/nocontent", "--timeout", "2s")
	if code != exitError {
		t.Fatalf("healthcheck 204 exit = %d, want 1", code)
	}
}

func writeLoopbackTestMeshYAML(t *testing.T, dir, backendURL, listenData, listenAdmin string, requirePrivate, allowPublic bool) string {
	t.Helper()
	yamlText := fmt.Sprintf(`# SPDX-License-Identifier: Apache-2.0
apiVersion: magic-box-mesh/v1
kind: MeshConfig

metadata:
  name: cli-serve-smoke
  cluster_id: cli-serve-smoke-01
  environment: gate1_mock
  revision: v0.1.0-gate1

network:
  mode: loopback_mock
  listen_data_plane: %q
  listen_admin: %q
  require_private_bind: %t
  allow_public_bind: %t
  allowed_cidrs:
    - "127.0.0.0/8"

routing:
  algorithm: composite_kv_queue_cost
  weights:
    w_cache: 0.35
    w_queue: 0.55
    w_cost: 0.10
  normalization:
    prefix_block_bytes: 128
    prefix_max_blocks: 64
    prefix_min_blocks: 1
    prefix_cache_capacity: 256
    prefix_cache_ttl_sec: 60
    max_queue_ref: 16
    kv_soft_cap: 0.80
    kv_hard_cap: 0.95
    epsilon_tie_band: 0.02
    cost_tier_scores:
      spot_burst: 0.15
      economy: 0.35
      workhorse: 0.65
      flagship: 1.00
  sticky_session_header: "X-MagicBox-Session-ID"
  vendor_pin_header: "X-MagicBox-Vendor"
  allow_cross_vendor_l7_fallback: false
  max_request_body_bytes: 16777216
  max_pre_first_byte_retries: 1
  upstream_connect_timeout_ms: 1000
  upstream_response_header_timeout_ms: 5000
  downstream_write_timeout_ms: 5000
  shutdown_drain_timeout_ms: 3000

telemetry:
  enabled: true
  scrape_interval_ms: 300
  scrape_timeout_ms: 200
  stale_after_ms: 1200
  concurrency_limit: 4
  max_scrape_body_bytes: 1048576

circuit_breaker:
  enabled: true
  ttft_timeout_ms: 5000
  max_tbt_stall_ms: 2000
  consecutive_stalls_to_trip: 3
  consecutive_5xx_to_trip: 3
  window_sec: 30
  min_window_samples: 5
  zombie_rate_threshold: 0.50
  open_cooldown_ms: 5000
  max_cooldown_ms: 30000
  half_open_max_probes: 1
  half_open_probe:
    enabled: true
    endpoint_path: "/v1/chat/completions"
    prompt: "ping"
    max_tokens: 4
    probe_timeout_ms: 2000
    success_threshold: 2
  eject_scope: slice
  no_healthy_backends_mode: fail_closed

canary:
  enabled: false
  header_override: "X-MagicBox-Canary"
  max_concurrent_shadow: 4
  experiments: []

fabric_domains:
  - domain_id: fabric-loopback-nv
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [node-sim-b300]

nodes:
  - node_id: node-sim-b300
    display_name: "Loopback Sim B300"
    provider: bare_metal
    region: local
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-loopback-nv
    hypervisor:
      kind: cuda-magic-box
    cost:
      cost_tier: flagship

pools:
  - pool_id: pool-sim-b300
    model_id: cli-smoke-model
    upstream_model_id: cli-smoke-model
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-loopback-nv
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: slice-sim-0
        node_id: node-sim-b300
        endpoint: %q
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 1074.36
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 4, pp: 1, ep: 1, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0, 1, 2, 3]
          numa_node: 0

models:
  - model_id: cli-smoke-model
    display_name: "CLI Smoke Model"
    capabilities: [chat]
    default_sla_tier: realtime
    pool_ids: [pool-sim-b300]
    api_protocols: [openai_chat]
`, listenData, listenAdmin, requirePrivate, allowPublic, backendURL)

	p := filepath.Join(dir, "mesh.yaml")
	if err := os.WriteFile(p, []byte(yamlText), 0o600); err != nil {
		t.Fatalf("write test mesh.yaml: %v", err)
	}
	return p
}

func TestCLI_ServeDoubleLockPublicBindAndGracefulShutdown(t *testing.T) {
	sim := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:      "node-sim-b300",
		Vendor:      "nvidia",
		ModelName:   "cli-smoke-model",
		MetricsMode: testutil.MetricsSGLang,
	})
	defer sim.Close()

	// 1. TRAP-08 double-lock enforcement: 0.0.0.0 rejected without BOTH YAML + CLI opt-in
	t.Run("double_lock_rejects_public_bind", func(t *testing.T) {
		ctx := context.Background()

		// 1a. Negative public bind fixture (require_private_bind=true, allow_public_bind=false)
		negPublic := filepath.Join("..", "..", "tests", "fixtures", "negative_public_bind.yaml")
		code, _, errOut := runCLI(ctx, "serve", "--mesh", negPublic)
		if code != exitError {
			t.Fatalf("serve negative_public_bind exit = %d, want 1 (stderr=%q)", code, errOut)
		}

		// 1b. YAML unlocks public bind (require_private_bind=false, allow_public_bind=true),
		//     but CLI omits --allow-public-bind -> MUST STILL REJECT!
		yamlUnlocked := writeLoopbackTestMeshYAML(t, t.TempDir(), sim.URL(), "0.0.0.0:18080", "127.0.0.1:19090", false, true)
		code, _, errOut = runCLI(ctx, "serve", "--mesh", yamlUnlocked)
		if code != exitError {
			t.Fatalf("serve 0.0.0.0 without CLI --allow-public-bind exit = %d, want 1 (stderr=%q)", code, errOut)
		}
		if !strings.Contains(errOut, "TRAP-08") {
			t.Fatalf("expected TRAP-08 double-lock error message, got %q", errOut)
		}

		// 1c. CLI passes --allow-public-bind and --listen 0.0.0.0:0, but YAML still requires private bind -> MUST REJECT!
		yamlLocked := writeLoopbackTestMeshYAML(t, t.TempDir(), sim.URL(), "127.0.0.1:18080", "127.0.0.1:19090", true, false)
		code, _, errOut = runCLI(ctx, "serve", "--mesh", yamlLocked, "--listen", "0.0.0.0:0", "--allow-public-bind")
		if code != exitError {
			t.Fatalf("serve --listen 0.0.0.0:0 with YAML require_private_bind=true exit = %d, want 1 (stderr=%q)", code, errOut)
		}

		// 1d. Link-local 169.254.169.254 is unconditionally blocked even with both locks!
		code, _, errOut = runCLI(ctx, "serve", "--mesh", yamlUnlocked, "--listen", "169.254.169.254:18080", "--allow-public-bind")
		if code != exitError {
			t.Fatalf("serve link-local bind exit = %d, want 1 (stderr=%q)", code, errOut)
		}
	})

	// 2. Live loopback boot on 127.0.0.1:0, data/admin plane isolation, and zero-leak shutdown
	t.Run("loopback_boot_isolation_and_graceful_shutdown", func(t *testing.T) {
		cfgPath := writeLoopbackTestMeshYAML(t, t.TempDir(), sim.URL(), "127.0.0.1:18080", "127.0.0.1:19090", true, false)

		// Capture baseline goroutine count before starting serve.
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
		baseGoroutines := runtime.NumGoroutine()

		serveCtx, cancelServe := context.WithCancel(context.Background())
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
					cfgPath,
					"--listen", "127.0.0.1:0",
					"--admin-listen", "127.0.0.1:0",
					"--log-format", "json",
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
			t.Fatalf("serve exited prematurely with code %d (stderr=%s)", code, stderr.String())
		case <-time.After(5 * time.Second):
			cancelServe()
			t.Fatalf("timed out waiting for serve readiness (stderr=%s)", stderr.String())
		}

		tr := &http.Transport{DisableKeepAlives: true}
		client := &http.Client{Transport: tr, Timeout: 3 * time.Second}
		defer tr.CloseIdleConnections()

		doGet := func(target string) (int, string) {
			t.Helper()
			req, reqErr := http.NewRequestWithContext(context.Background(), http.MethodGet, target, nil)
			if reqErr != nil {
				t.Fatalf("build GET %s: %v", target, reqErr)
			}
			resp, doErr := client.Do(req)
			if doErr != nil {
				t.Fatalf("GET %s failed: %v", target, doErr)
			}
			body, readErr := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if readErr != nil {
				t.Fatalf("read %s body: %v", target, readErr)
			}
			return resp.StatusCode, string(body)
		}

		dataBase := "http://" + addrs.dataAddr
		adminBase := "http://" + addrs.adminAddr

		// Data plane checks
		if status, body := doGet(dataBase + "/healthz"); status != http.StatusOK {
			t.Fatalf("data /healthz = %d, want 200 (body=%s)", status, body)
		}
		if status, body := doGet(dataBase + "/readyz"); status != http.StatusOK {
			t.Fatalf("data /readyz = %d, want 200 (body=%s)", status, body)
		}
		if status, body := doGet(dataBase + "/v1/models"); status != http.StatusOK || !strings.Contains(body, "cli-smoke-model") {
			t.Fatalf("data /v1/models = %d body=%s, want 200 containing cli-smoke-model", status, body)
		}

		// TRAP-08 isolation: /metrics and /admin/* MUST return 404 on Data Plane!
		if status, body := doGet(dataBase + "/metrics"); status != http.StatusNotFound {
			t.Fatalf("data /metrics = %d, want 404 (body=%s)", status, body)
		}
		if status, body := doGet(dataBase + "/admin/v1/state"); status != http.StatusNotFound {
			t.Fatalf("data /admin/v1/state = %d, want 404 (body=%s)", status, body)
		}

		// Admin plane checks
		if status, body := doGet(adminBase + "/healthz"); status != http.StatusOK {
			t.Fatalf("admin /healthz = %d, want 200 (body=%s)", status, body)
		}
		if status, body := doGet(adminBase + "/readyz"); status != http.StatusOK {
			t.Fatalf("admin /readyz = %d, want 200 (body=%s)", status, body)
		}
		if status, body := doGet(adminBase + "/metrics"); status != http.StatusOK || !strings.Contains(body, "magic_box_mesh_") {
			t.Fatalf("admin /metrics = %d, want 200 with prometheus metrics (body=%s)", status, body)
		}
		if status, body := doGet(adminBase + "/admin/v1/state"); status != http.StatusOK || !strings.Contains(body, "cli-serve-smoke") {
			t.Fatalf("admin /admin/v1/state = %d, want 200 (body=%s)", status, body)
		}

		// Live healthcheck subcommand against admin /healthz
		hcCode, _, hcErr := runCLI(context.Background(), "healthcheck", "--url", adminBase+"/healthz", "--timeout", "2s")
		if hcCode != exitOK {
			t.Fatalf("live healthcheck against admin /healthz exit = %d, want 0 (stderr=%s)", hcCode, hcErr)
		}

		// Trigger graceful shutdown via context cancellation
		cancelServe()
		select {
		case code := <-doneCh:
			if code != exitOK {
				t.Fatalf("serve shutdown exit = %d, want 0 (stderr=%s)", code, stderr.String())
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for serve graceful shutdown (stderr=%s)", stderr.String())
		}

		tr.CloseIdleConnections()

		// Verify zero goroutine leak (poll briefly for runtime scheduling / netpoll cleanup).
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			runtime.GC()
			if runtime.NumGoroutine() <= baseGoroutines+2 {
				break
			}
			time.Sleep(25 * time.Millisecond)
		}
		if leaked := runtime.NumGoroutine(); leaked > baseGoroutines+2 {
			t.Fatalf("potential goroutine leak after serve shutdown: before=%d after=%d", baseGoroutines, leaked)
		}
	})
}
