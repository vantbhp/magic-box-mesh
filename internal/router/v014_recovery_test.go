// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

func buildV014ThreeTierMeshConfig(primaryURL, standbyURL, edgeURL string, holdSec int, exposeDebug bool) *planner.MeshConfig {
	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata: planner.MetadataConfig{
			Name:        "live-recovery-mesh",
			ClusterID:   "recovery-cluster-01",
			Environment: "gate1_mock",
		},
		Network: planner.NetworkConfig{
			Mode:               planner.NetworkLoopbackMock,
			ListenDataPlane:    "127.0.0.1:8080",
			ListenAdmin:        "127.0.0.1:9090",
			RequirePrivateBind: planner.BoolPtr(true),
			ExposeDebugHeaders: exposeDebug,
			AllowedCIDRs:       []string{"127.0.0.0/8"},
			Auth: &planner.AuthConfig{
				AdminAPIKeyEnv: "TEST_V014_ADMIN_KEY",
			},
		},
		Routing: planner.RoutingConfig{
			Algorithm:               "composite_kv_queue_cost",
			Weights:                 planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			RecoveryFailbackHoldSec: holdSec,
			MaxPreFirstByteRetries:  planner.IntPtr(2),
			Normalization: planner.NormalizationConfig{
				PrefixBlockBytes:    128,
				PrefixMaxBlocks:     64,
				PrefixMinBlocks:     1,
				PrefixCacheCapacity: 256,
				PrefixCacheTTLSec:   60,
				MaxQueueRef:         16,
				KVSoftCap:           0.80,
				KVHardCap:           0.95,
			},
		},
		Telemetry: planner.TelemetryConfig{
			Enabled: planner.BoolPtr(false),
		},
		CircuitBreaker: planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			TTFTTimeoutMs:           5000,
			MaxTBTStallMs:           2000,
			ConsecutiveStallsToTrip: 2,
			Consecutive5xxToTrip:    1,
			OpenCooldownMs:          30000,
			MaxCooldownMs:           60000,
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			EjectScope:              "slice",
			NoHealthyBackendsMode:   "fail_closed",
		},
		FabricDomains: []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-dc-nv",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvlink_bridge_pair",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-dc-h100"},
			},
			{
				DomainID:         "fabric-dr-l4",
				Vendor:           planner.VendorEdgeGeneric,
				InterconnectKind: "local_pcie",
				CollectiveStack:  "none_single_slice",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-dr-l4"},
			},
			{
				DomainID:         "fabric-edge-m4",
				Vendor:           planner.VendorAppleSilicon,
				InterconnectKind: "apple_unified_fabric",
				CollectiveStack:  "metal",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-edge-m4"},
			},
		},
		Nodes: []planner.NodeConfig{
			{
				NodeID:          "node-dc-h100",
				DisplayName:     "DC H100 Primary",
				Provider:        "bare_metal",
				Region:          "us-west",
				Vendor:          planner.VendorNVIDIA,
				SKU:             "H100_NVL",
				Arch:            "sm_90a",
				DeviceCount:     2,
				HBMGiBPerDevice: 93.58,
				FabricDomainID:  "fabric-dc-nv",
				Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorCUDA},
				Cost:            planner.NodeCostConfig{CostTier: planner.CostFlagship},
			},
			{
				NodeID:          "node-dr-l4",
				DisplayName:     "Standby DR L4",
				Provider:        "cloud",
				Region:          "us-east",
				Vendor:          planner.VendorEdgeGeneric,
				SKU:             "NVIDIA_L4_24G",
				Arch:            "sm_89",
				DeviceCount:     1,
				HBMGiBPerDevice: 24.0,
				FabricDomainID:  "fabric-dr-l4",
				Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorEdge},
				Cost:            planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
			},
			{
				NodeID:          "node-edge-m4",
				DisplayName:     "Apple M4 Edge",
				Provider:        "local",
				Region:          "edge",
				Vendor:          planner.VendorAppleSilicon,
				SKU:             "APPLE_M4_16G",
				Arch:            "apple_m4",
				DeviceCount:     1,
				HBMGiBPerDevice: 16.0,
				FabricDomainID:  "fabric-edge-m4",
				Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorEdge},
				Cost:            planner.NodeCostConfig{CostTier: planner.CostSpotBurst},
			},
		},
		Pools: []planner.PoolConfig{
			{
				PoolID:             "pool-primary",
				ModelID:            "vaegis-4b",
				UpstreamModelID:    "vaegis-4b",
				Role:               "primary_dc",
				SLATier:            planner.SLARealtime,
				Vendor:             planner.VendorNVIDIA,
				FabricDomainID:     "fabric-dc-nv",
				WeightDType:        planner.QuantFP8E4M3,
				RequireNativeQuant: true,
				Engine:             "sglang",
				RecoveryRole:       planner.RecoveryRolePrimary,
				PatchMode:          planner.PatchVanilla,
				PatchEnvVar:        "CUDA_BOX_USE_PATCH",
				CostTier:           planner.CostFlagship,
				Priority:           30,
				Slices: []planner.SliceConfig{{
					SliceID:          "sl-primary",
					NodeID:           "node-dc-h100",
					Endpoint:         primaryURL,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					HBMBudgetGiB:     80.0,
					MaxContextTokens: 32768,
					Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
					HardwareSlice:    planner.HardwareSliceConfig{Kind: "nvidia_exclusive", GPUIndices: []int{0}},
				}},
			},
			{
				PoolID:             "pool-standby-dr",
				ModelID:            "vaegis-4b",
				UpstreamModelID:    "vaegis-4b",
				Role:               "standby_dr",
				SLATier:            planner.SLAStandard,
				Vendor:             planner.VendorEdgeGeneric,
				FabricDomainID:     "fabric-dr-l4",
				WeightDType:        planner.QuantFP8E4M3,
				RequireNativeQuant: false,
				Engine:             "vllm",
				RecoveryRole:       planner.RecoveryRoleStandbyDR,
				PatchMode:          planner.PatchVanilla,
				PatchEnvVar:        "EDGE_BOX_USE_PATCH",
				CostTier:           planner.CostWorkhorse,
				Priority:           20,
				Slices: []planner.SliceConfig{{
					SliceID:          "sl-standby",
					NodeID:           "node-dr-l4",
					Endpoint:         standbyURL,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					HBMBudgetGiB:     18.0,
					MaxContextTokens: 32768,
					Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
					HardwareSlice:    planner.HardwareSliceConfig{Kind: "edge_single_gpu"},
				}},
			},
			{
				PoolID:             "pool-edge-auto",
				ModelID:            "vaegis-4b",
				UpstreamModelID:    "vaegis-4b",
				Role:               "edge_failover",
				SLATier:            planner.SLABatch,
				Vendor:             planner.VendorAppleSilicon,
				FabricDomainID:     "fabric-edge-m4",
				WeightDType:        planner.QuantGGUFQ4KM,
				RequireNativeQuant: false,
				Engine:             "llama_cpp",
				RecoveryRole:       planner.RecoveryRoleEdgeAutonomous,
				PatchMode:          planner.PatchVanilla,
				PatchEnvVar:        "EDGE_BOX_USE_PATCH",
				CostTier:           planner.CostSpotBurst,
				Priority:           10,
				Slices: []planner.SliceConfig{{
					SliceID:          "sl-edge",
					NodeID:           "node-edge-m4",
					Endpoint:         edgeURL,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					HBMBudgetGiB:     10.0,
					MaxContextTokens: 32768,
					Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
					HardwareSlice:    planner.HardwareSliceConfig{Kind: "apple_unified_metal"},
				}},
			},
		},
		Models: []planner.ModelConfig{{
			ModelID:        "vaegis-4b",
			DefaultSLATier: planner.SLARealtime,
			PoolIDs:        []string{"pool-primary", "pool-standby-dr", "pool-edge-auto"},
			APIProtocols:   []string{"openai_chat"},
		}},
	}
	planner.ApplyDefaults(cfg)
	return cfg
}

func TestV014_LiveRecoveryFailoverAntiFlapDrillRollbackAndMetrics(t *testing.T) {
	const adminSecret = "v014-recovery-admin-secret"

	var primaryHits, standbyHits, edgeHits atomic.Int32
	var primaryFail500 atomic.Bool
	streamHoldCh := make(chan struct{})
	streamCommittedCh := make(chan struct{}, 1)
	var holdNextPrimaryStream atomic.Bool

	makeBackend := func(tag string, hits *atomic.Int32, failFlag *atomic.Bool, allowHold bool) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			if failFlag != nil && failFlag.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte(`{"error":"primary crashed"}`))
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl, _ := w.(http.Flusher)

			_, _ = fmt.Fprintf(w, "data: {\"id\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":%q},\"finish_reason\":null}]}\n\n", tag, tag)
			if fl != nil {
				fl.Flush()
			}
			if allowHold && holdNextPrimaryStream.Swap(false) {
				select {
				case streamCommittedCh <- struct{}{}:
				default:
				}
				select {
				case <-streamHoldCh:
				case <-r.Context().Done():
					return
				}
			}
			_, _ = fmt.Fprintf(w, "data: {\"id\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"_end\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", tag)
			if fl != nil {
				fl.Flush()
			}
		}))
	}

	primarySrv := makeBackend("primary", &primaryHits, &primaryFail500, true)
	defer primarySrv.Close()
	standbySrv := makeBackend("standby", &standbyHits, nil, false)
	defer standbySrv.Close()
	edgeSrv := makeBackend("edge", &edgeHits, nil, false)
	defer edgeSrv.Close()

	var clkMu sync.Mutex
	now := time.Date(2027, 1, 2, 19, 0, 0, 0, time.UTC)
	clock := func() time.Time {
		clkMu.Lock()
		defer clkMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clkMu.Lock()
		now = now.Add(d)
		clkMu.Unlock()
	}

	cfg := buildV014ThreeTierMeshConfig(primarySrv.URL, standbySrv.URL, edgeSrv.URL, 30, true)
	if vs := planner.Validate(cfg); len(vs) > 0 {
		for _, v := range vs {
			if v.Severity == planner.SeverityError {
				t.Fatalf("test config has validation error: %+v", v)
			}
		}
	}

	ms := newFakeMetricsStore()
	for _, sid := range []string{"sl-primary", "sl-standby", "sl-edge"} {
		ms.Set(sid, telemetry.SliceMetricsSnapshot{SliceID: sid, Fresh: true, ScrapeOK: true}, 0, true)
	}
	bm := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-primary", "sl-standby", "sl-edge"}, breaker.WithClock(clock))
	defer func() { _ = bm.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:   cfg,
		Metrics:  ms,
		Breakers: bm,
		Clock:    clock,
		EnvLookup: func(k string) (string, bool) {
			if k == "TEST_V014_ADMIN_KEY" {
				return adminSecret, true
			}
			return "", false
		},
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()
	adminSrv := httptest.NewServer(rt.AdminHandler())
	defer adminSrv.Close()

	sendInfer := func() (int, string, http.Header) {
		t.Helper()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"vaegis-4b","stream":true,"messages":[{"role":"user","content":"hello"}]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, reqErr := dataSrv.Client().Do(req)
		if reqErr != nil {
			t.Fatalf("inference POST failed: %v", reqErr)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode, string(body), resp.Header
	}

	adminReq := func(method, path string, body []byte, withAuth bool) (int, []byte) {
		t.Helper()
		var rdr io.Reader
		if body != nil {
			rdr = bytes.NewReader(body)
		}
		req, _ := http.NewRequestWithContext(t.Context(), method, adminSrv.URL+path, rdr)
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		if withAuth {
			req.Header.Set(HeaderAdminAPIKey, adminSecret)
		}
		resp, reqErr := adminSrv.Client().Do(req)
		if reqErr != nil {
			t.Fatalf("admin %s %s failed: %v", method, path, reqErr)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode, raw
	}

	// 1. Auth guard on all /admin/v1/recovery/* routes.
	for _, ep := range []struct{ method, path string }{
		{http.MethodGet, "/admin/v1/recovery/status"},
		{http.MethodPost, "/admin/v1/recovery/failover"},
		{http.MethodPost, "/admin/v1/recovery/failback"},
		{http.MethodPost, "/admin/v1/recovery/rollback"},
	} {
		if code, _ := adminReq(ep.method, ep.path, []byte(`{}`), false); code != http.StatusUnauthorized {
			t.Fatalf("%s %s without admin key = %d, want 401", ep.method, ep.path, code)
		}
	}

	// 2. GET /admin/v1/state exposes canonical mesh_config_sha256 and expose_debug_headers.
	wantSHA := recovery.ComputeMeshConfigSHA256(cfg)
	stateCode, stateBody := adminReq(http.MethodGet, "/admin/v1/state", nil, true)
	if stateCode != http.StatusOK {
		t.Fatalf("GET /admin/v1/state = %d, want 200", stateCode)
	}
	var statePayload struct {
		MeshConfigSHA256   string `json:"mesh_config_sha256"`
		ExposeDebugHeaders bool   `json:"expose_debug_headers"`
	}
	if err := json.Unmarshal(stateBody, &statePayload); err != nil {
		t.Fatalf("decode state: %v", err)
	}
	if statePayload.MeshConfigSHA256 != wantSHA || !statePayload.ExposeDebugHeaders {
		t.Fatalf("unexpected state digest/debug_headers: got=%+v wantSHA=%s", statePayload, wantSHA)
	}

	// 3. STEADY: 100% of traffic routes strictly to primary (even though edge/standby have lower cost & priority number!).
	for range 3 {
		code, body, hdr := sendInfer()
		if code != http.StatusOK || !strings.Contains(body, `"primary"`) || hdr.Get(HeaderRecoveryRole) != "primary" {
			t.Fatalf("steady request: code=%d role=%q body=%s", code, hdr.Get(HeaderRecoveryRole), body)
		}
	}
	if primaryHits.Load() != 3 || standbyHits.Load() != 0 || edgeHits.Load() != 0 {
		t.Fatalf("steady hits = primary:%d standby:%d edge:%d, want 3/0/0",
			primaryHits.Load(), standbyHits.Load(), edgeHits.Load())
	}

	// 4. Primary crashes (HTTP 500 trips breaker OPEN on 1st failure) -> mid-request retry promotes to standby_dr!
	primaryFail500.Store(true)
	code, body, hdr := sendInfer()
	if code != http.StatusOK || !strings.Contains(body, `"standby"`) || hdr.Get(HeaderRecoveryRole) != "standby_dr" {
		t.Fatalf("mid-request primary outage failover: code=%d role=%q body=%s", code, hdr.Get(HeaderRecoveryRole), body)
	}

	// 5. Standby DR also forced OPEN -> automatic failover to edge_autonomous!
	if err := bm.ForceOpen("sl-standby", "dr_site_outage"); err != nil {
		t.Fatalf("ForceOpen sl-standby: %v", err)
	}
	code, body, hdr = sendInfer()
	if code != http.StatusOK || !strings.Contains(body, `"edge"`) || hdr.Get(HeaderRecoveryRole) != "edge_autonomous" {
		t.Fatalf("edge failover: code=%d role=%q body=%s", code, hdr.Get(HeaderRecoveryRole), body)
	}

	// 6. Primary recovers (breaker reset + healthy backend) -> Anti-Flap Hold Timer holds traffic on edge for 30s!
	primaryFail500.Store(false)
	if err := bm.Reset("sl-primary"); err != nil {
		t.Fatalf("Reset sl-primary: %v", err)
	}
	code, body, hdr = sendInfer()
	if code != http.StatusOK || hdr.Get(HeaderRecoveryRole) != "edge_autonomous" {
		t.Fatalf("initial primary recovery must hold on edge_autonomous: code=%d role=%q body=%s", code, hdr.Get(HeaderRecoveryRole), body)
	}

	advance(15 * time.Second)
	code, _, hdr = sendInfer()
	if code != http.StatusOK || hdr.Get(HeaderRecoveryRole) != "edge_autonomous" {
		t.Fatalf("at 15s (<30s hold) must remain on edge_autonomous, got role=%q", hdr.Get(HeaderRecoveryRole))
	}

	// Advance past 30s continuous healthy hold -> automatic failback to primary!
	advance(16 * time.Second)
	code, body, hdr = sendInfer()
	if code != http.StatusOK || !strings.Contains(body, `"primary"`) || hdr.Get(HeaderRecoveryRole) != "primary" {
		t.Fatalf("after 30s hold expected automatic failback to primary: code=%d role=%q body=%s", code, hdr.Get(HeaderRecoveryRole), body)
	}

	// 7. Manual DR drill via POST /admin/v1/recovery/failover & POST /admin/v1/recovery/failback.
	drillCode, drillBody := adminReq(http.MethodPost, "/admin/v1/recovery/failover",
		[]byte(`{"model_id":"vaegis-4b","target_role":"edge_autonomous","reason":"dr_game_day"}`), true)
	if drillCode != http.StatusOK {
		t.Fatalf("POST /admin/v1/recovery/failover = %d (%s), want 200", drillCode, string(drillBody))
	}
	code, _, hdr = sendInfer()
	if code != http.StatusOK || hdr.Get(HeaderRecoveryRole) != "edge_autonomous" {
		t.Fatalf("manual DR drill request expected edge_autonomous, got code=%d role=%q", code, hdr.Get(HeaderRecoveryRole))
	}

	fbCode, fbBody := adminReq(http.MethodPost, "/admin/v1/recovery/failback",
		[]byte(`{"model_id":"vaegis-4b","reason":"dr_drill_done"}`), true)
	if fbCode != http.StatusOK {
		t.Fatalf("POST /admin/v1/recovery/failback = %d (%s), want 200", fbCode, string(fbBody))
	}
	code, _, hdr = sendInfer()
	if code != http.StatusOK || hdr.Get(HeaderRecoveryRole) != "primary" {
		t.Fatalf("after manual failback expected primary, got code=%d role=%q", code, hdr.Get(HeaderRecoveryRole))
	}

	// 8. Golden Vault Rollback: reject tampered vault fail-closed (400), accept valid vault with zero dropped SSE!
	goldenCfg := buildV014ThreeTierMeshConfig(primarySrv.URL, standbySrv.URL, edgeSrv.URL, 45, false)
	goldenYAML, err := recovery.CanonicalMeshYAML(goldenCfg)
	if err != nil {
		t.Fatalf("CanonicalMeshYAML: %v", err)
	}
	validVault, err := recovery.CreateGoldenVault(goldenYAML, nil, clock())
	if err != nil {
		t.Fatalf("CreateGoldenVault: %v", err)
	}

	tamperedVault := *validVault
	tamperedVault.ClusterID = "tampered-cluster"
	tamperedJSON, _ := json.Marshal(tamperedVault)
	tamperCode, tamperResp := adminReq(http.MethodPost, "/admin/v1/recovery/rollback", tamperedJSON, true)
	if tamperCode != http.StatusBadRequest || !strings.Contains(string(tamperResp), "vault_tampered") {
		t.Fatalf("tampered rollback = %d (%s), want 400 vault_tampered", tamperCode, string(tamperResp))
	}

	// Start an active SSE stream on primary and apply valid Golden Vault rollback mid-stream.
	holdNextPrimaryStream.Store(true)
	streamDone := make(chan string, 1)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		stCode, stBody, _ := sendInfer()
		if stCode != http.StatusOK {
			streamDone <- fmt.Sprintf("FAIL:%d", stCode)
			return
		}
		streamDone <- stBody
	}()

	select {
	case <-streamCommittedCh:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for active SSE stream commit")
	}

	validVaultJSON, _ := json.Marshal(validVault)
	rbCode, rbResp := adminReq(http.MethodPost, "/admin/v1/recovery/rollback", validVaultJSON, true)
	if rbCode != http.StatusOK {
		close(streamHoldCh)
		t.Fatalf("valid rollback = %d (%s), want 200", rbCode, string(rbResp))
	}

	close(streamHoldCh)
	streamBody := <-streamDone
	wg.Wait()
	if !strings.Contains(streamBody, `"primary"`) || !strings.Contains(streamBody, `"_end"`) || !strings.Contains(streamBody, "[DONE]") {
		t.Fatalf("active SSE stream dropped chunks during rollback: %q", streamBody)
	}

	// Verify /admin/v1/state reflects the rolled-back Golden Vault SHA-256, active_vault_sha256, and expose_debug_headers=false.
	stateCode2, stateBody2 := adminReq(http.MethodGet, "/admin/v1/state", nil, true)
	if stateCode2 != http.StatusOK {
		t.Fatalf("GET /admin/v1/state post-rollback = %d, want 200", stateCode2)
	}
	var stateAfter struct {
		MeshConfigSHA256   string                           `json:"mesh_config_sha256"`
		ExposeDebugHeaders bool                             `json:"expose_debug_headers"`
		Recovery           *recovery.RecoveryStatusSnapshot `json:"recovery"`
	}
	if err := json.Unmarshal(stateBody2, &stateAfter); err != nil {
		t.Fatalf("decode post-rollback state: %v", err)
	}
	if stateAfter.MeshConfigSHA256 != validVault.MeshConfigSHA256 || stateAfter.ExposeDebugHeaders {
		t.Fatalf("post-rollback state = %+v, want sha=%s expose_debug_headers=false", stateAfter, validVault.MeshConfigSHA256)
	}
	if stateAfter.Recovery == nil || stateAfter.Recovery.ActiveVaultSHA256 != validVault.VaultSHA256 {
		t.Fatalf("post-rollback state.recovery.active_vault_sha256 = %+v, want %s", stateAfter.Recovery, validVault.VaultSHA256)
	}

	// 9. Verify GET /admin/v1/recovery/status and Prometheus metrics in GET /metrics.
	recCode, recBody := adminReq(http.MethodGet, "/admin/v1/recovery/status", nil, true)
	if recCode != http.StatusOK {
		t.Fatalf("GET /admin/v1/recovery/status = %d (%s)", recCode, string(recBody))
	}
	var recSnap recovery.RecoveryStatusSnapshot
	if err := json.Unmarshal(recBody, &recSnap); err != nil {
		t.Fatalf("decode recovery status: %v", err)
	}
	if recSnap.RollbackCount != 1 || recSnap.MeshConfigSHA256 != validVault.MeshConfigSHA256 ||
		recSnap.ActiveVaultSHA256 != validVault.VaultSHA256 || recSnap.FailbackHoldSec != 45 {
		t.Fatalf("unexpected recovery status snapshot: %+v", recSnap)
	}

	metCode, metBody := adminReq(http.MethodGet, "/metrics", nil, true)
	if metCode != http.StatusOK {
		t.Fatalf("GET /metrics = %d, want 200", metCode)
	}
	metText := string(metBody)
	for _, wantMetric := range []string{
		"magic_box_mesh_recovery_rollbacks_total 1",
		`magic_box_mesh_recovery_failovers_total{model="vaegis-4b",from_role="primary",to_role="standby_dr"} 1`,
		`magic_box_mesh_recovery_failovers_total{model="vaegis-4b",from_role="standby_dr",to_role="edge_autonomous"} 1`,
		`magic_box_mesh_recovery_active_tier{model="vaegis-4b",role="primary"} 1`,
		`magic_box_mesh_recovery_active_tier{model="vaegis-4b",role="standby_dr"} 0`,
		`magic_box_mesh_recovery_active_tier{model="vaegis-4b",role="edge_autonomous"} 0`,
	} {
		if !strings.Contains(metText, wantMetric) {
			t.Fatalf("GET /metrics missing expected series %q:\n%s", wantMetric, metText)
		}
	}
}
