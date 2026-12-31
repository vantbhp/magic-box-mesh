// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_CanaryAutoRollback(t *testing.T) {
	const (
		modelID     = "e2e-canary-70b"
		expID       = "exp-surgical-v1"
		adminEnvVar = "MBM_E2E_CANARY_ADMIN_KEY"
		adminToken  = "e2e-canary-admin-key-token-01"
	)

	bVanilla := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-vanilla",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: 4,
	})
	bSurgical := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-surgical",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: 4,
	})

	cfg := baseLoopbackMeshConfig("e2e-canary-rollback")
	cfg.Network.Auth = &planner.AuthConfig{
		AdminAPIKeyEnv: adminEnvVar,
	}
	// Keep breaker 5xx threshold above MinRequestsWindow (4) so canary auto-rollback trips directly on error rate.
	cfg.CircuitBreaker.Consecutive5xxToTrip = 12
	cfg.Canary = planner.CanaryConfig{
		Enabled:             true,
		HeaderOverride:      router.HeaderCanary,
		MaxConcurrentShadow: 8,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:      expID,
				Enabled:           planner.BoolPtr(true),
				ModelID:           modelID,
				BaselinePoolID:    "pool-vanilla",
				CanaryPoolID:      "pool-surgical",
				Mode:              planner.CanarySplitAndShadow,
				TrafficSplitPct:   50,
				ShadowSamplePct:   50,
				ShadowTimeoutMs:   2000,
				SessionStickiness: false,
				RequireMatchedSKU: true,
				AutoRollback: planner.AutoRollbackConfig{
					Enabled:                planner.BoolPtr(true),
					MinRequestsWindow:      4,
					WindowSec:              1,
					MaxErrorRatePct:        10.0,
					MaxTTFTRatioVsBaseline: 5.0,
					MaxTBTRatioVsBaseline:  5.0,
					MaxZombieTripsInWindow: 1,
					StickyRollback:         planner.BoolPtr(true),
					RollbackAction:         "set_split_zero_and_quarantine",
				},
			},
		},
	}

	cfg.FabricDomains = []planner.FabricDomainConfig{
		{
			DomainID:         "fabric-canary-01",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvswitch_5",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-vanilla", "node-surgical"},
		},
	}
	cfg.Nodes = []planner.NodeConfig{
		makeLoopbackNode("node-vanilla", planner.VendorNVIDIA, "B300_SXM", "sm_103a", "fabric-canary-01", planner.HypervisorCUDA, planner.CostFlagship),
		makeLoopbackNode("node-surgical", planner.VendorNVIDIA, "B300_SXM", "sm_103a", "fabric-canary-01", planner.HypervisorCUDA, planner.CostFlagship),
	}
	cfg.Pools = []planner.PoolConfig{
		{
			PoolID:          "pool-vanilla",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "baseline",
			SLATier:         planner.SLARealtime,
			Vendor:          planner.VendorNVIDIA,
			FabricDomainID:  "fabric-canary-01",
			WeightDType:     planner.QuantNVFP4,
			Engine:          "sglang",
			PatchMode:       planner.PatchVanilla,
			PatchEnvVar:     "CUDA_BOX_USE_PATCH",
			CostTier:        planner.CostFlagship,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-vanilla", "node-vanilla", bVanilla.URL(), planner.AdapterSGLang, 16, false),
			},
		},
		{
			PoolID:          "pool-surgical",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "canary",
			SLATier:         planner.SLARealtime,
			Vendor:          planner.VendorNVIDIA,
			FabricDomainID:  "fabric-canary-01",
			WeightDType:     planner.QuantNVFP4,
			Engine:          "sglang",
			PatchMode:       planner.PatchSurgical,
			PatchEnvVar:     "CUDA_BOX_USE_PATCH",
			CostTier:        planner.CostFlagship,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-surgical", "node-surgical", bSurgical.URL(), planner.AdapterSGLang, 16, true),
			},
		},
	}
	cfg.Models = []planner.ModelConfig{
		{
			ModelID:        modelID,
			DefaultSLATier: planner.SLARealtime,
			PoolIDs:        []string{"pool-vanilla", "pool-surgical"},
		},
	}

	mesh := newE2EMesh(
		t,
		cfg,
		map[string]*testutil.SimBackend{"node-vanilla": bVanilla, "node-surgical": bSurgical},
		[]*testutil.SimBackend{bVanilla, bSurgical},
		e2eMeshOptions{
			startScraper: true,
			envLookup: func(key string) (string, bool) {
				if key == adminEnvVar {
					return adminToken, true
				}
				return "", false
			},
		},
	)

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	reqBody := buildChatRequestBody(t, modelID, "Surgical canary test", "Verify traffic split and rollback", nil, true, 0)

	// Step 1: Healthy split_and_shadow traffic splits cleanly across both baseline (USE_PATCH=0) and surgical (USE_PATCH=1).
	baselineHits := 0
	surgicalHits := 0
	for i := range 24 {
		res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
			"X-Test-Req-ID": fmt.Sprintf("req-canary-healthy-%02d", i),
		})
		if err != nil {
			t.Fatalf("healthy request %d failed: %v", i, err)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone {
			t.Fatalf("healthy request %d unexpected: status=%d sawDone=%v", i, res.StatusCode, res.SawDone)
		}
		switch res.SelectedPool {
		case "pool-vanilla":
			baselineHits++
		case "pool-surgical":
			surgicalHits++
		default:
			t.Fatalf("healthy request %d unexpected pool %q", i, res.SelectedPool)
		}
	}
	if baselineHits == 0 || surgicalHits == 0 {
		t.Fatalf("expected healthy 50/50 traffic split across both pools, got vanilla=%d surgical=%d", baselineHits, surgicalHits)
	}

	stActive, ok := mesh.canaries.Status(expID)
	if !ok || stActive.State != canary.StateActive || stActive.EffectiveSplitPct != 50 || stActive.EffectiveShadowPct != 50 {
		t.Fatalf("expected active canary status (50/50), got %+v (ok=%v)", stActive, ok)
	}

	// Wait for healthy asynchronous shadow requests to finish before fault injection.
	if !waitUntil(2*time.Second, 10*time.Millisecond, func() bool {
		return bSurgical.ActiveRequests.Load() == 0 && bVanilla.ActiveRequests.Load() == 0
	}) {
		t.Fatalf("backends did not settle before fault injection")
	}

	// Step 2: Inject surgical patch fault (USE_PATCH=1 fault -> HTTP 500) until sticky rollback latches.
	bSurgical.UpdateKnobs(func(k *testutil.SimKnobs) {
		k.PatchFaultEnabled = true
	})

	rolledBack := false
	for i := range 40 {
		_, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
			router.HeaderCanary: "force",
			"X-Test-Req-ID":     fmt.Sprintf("req-canary-fault-%02d", i),
		})
		if err != nil {
			t.Fatalf("fault-injection request %d transport error: %v", i, err)
		}
		st, _ := mesh.canaries.Status(expID)
		if st.State == canary.StateRolledBack {
			rolledBack = true
			break
		}
	}
	if !rolledBack {
		st, _ := mesh.canaries.Status(expID)
		t.Fatalf("canary failed to auto-rollback after surgical faults: %+v", st)
	}

	stRB, _ := mesh.canaries.Status(expID)
	if stRB.EffectiveSplitPct != 0 || stRB.EffectiveShadowPct != 0 || stRB.RollbackReason == "" {
		t.Fatalf("rolled back canary must clamp split/shadow to 0 with reason, got %+v", stRB)
	}

	// Step 3: Clear surgical fault, wait past WindowSec (1s) so non-sticky windows would expire,
	// and verify 0/30 requests touch surgical (including X-MagicBox-Canary: force) — proving ZERO oscillation!
	if !waitUntil(2*time.Second, 10*time.Millisecond, func() bool {
		return bSurgical.ActiveRequests.Load() == 0 && bVanilla.ActiveRequests.Load() == 0
	}) {
		t.Fatalf("backends did not drain in-flight shadow requests after rollback")
	}
	bSurgical.UpdateKnobs(func(k *testutil.SimKnobs) {
		k.PatchFaultEnabled = false
	})

	time.Sleep(1150 * time.Millisecond)

	surgicalCountAtRollback := bSurgical.TotalRequests.Load()
	vanillaCountBefore := bVanilla.TotalRequests.Load()

	for i := range 30 {
		hdrs := map[string]string{
			"X-Test-Req-ID": fmt.Sprintf("req-post-rb-%02d", i),
		}
		if i < 15 {
			hdrs[router.HeaderCanary] = "force"
		}
		res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, hdrs)
		if err != nil {
			t.Fatalf("post-rollback request %d failed: %v", i, err)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone {
			t.Fatalf("post-rollback request %d unexpected: status=%d sawDone=%v", i, res.StatusCode, res.SawDone)
		}
		if res.SelectedPool != "pool-vanilla" {
			t.Fatalf("sticky rollback violated on request %d (force=%v): routed to %q, want pool-vanilla",
				i, i < 15, res.SelectedPool)
		}
	}

	if got := bSurgical.TotalRequests.Load() - surgicalCountAtRollback; got != 0 {
		t.Fatalf("surgical pool received %d/30 requests while sticky rolled back (oscillation detected!)", got)
	}
	if got := bVanilla.TotalRequests.Load() - vanillaCountBefore; got != 30 {
		t.Fatalf("vanilla baseline pool served %d/30 post-rollback requests, want 30", got)
	}

	// Step 4: Verify Admin API constant-time X-Admin-API-Key protection and explicit Resume().
	resumeURL := mesh.adminSrv.URL + "/admin/v1/canary/" + expID + "/resume"

	// Unauthenticated POST must be rejected with HTTP 401.
	unauthStatus := postAdminResume(t, ctx, mesh.client, resumeURL, "")
	if unauthStatus != http.StatusUnauthorized {
		t.Fatalf("unauthenticated canary resume status = %d, want 401", unauthStatus)
	}

	// Wrong key POST must be rejected with HTTP 401.
	wrongKeyStatus := postAdminResume(t, ctx, mesh.client, resumeURL, "wrong-admin-key")
	if wrongKeyStatus != http.StatusUnauthorized {
		t.Fatalf("wrong-key canary resume status = %d, want 401", wrongKeyStatus)
	}

	// Valid constant-time X-Admin-API-Key resumes experiment to StateActive.
	okStatus := postAdminResume(t, ctx, mesh.client, resumeURL, adminToken)
	if okStatus != http.StatusOK {
		t.Fatalf("authorized canary resume status = %d, want 200", okStatus)
	}

	stResumed, _ := mesh.canaries.Status(expID)
	if stResumed.State != canary.StateActive || stResumed.EffectiveSplitPct != 50 || stResumed.EffectiveShadowPct != 50 {
		t.Fatalf("expected resumed canary StateActive (50/50), got %+v", stResumed)
	}

	// Verify forced canary request routes to recovered surgical pool cleanly after Resume().
	resAfterResume, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
		router.HeaderCanary: "force",
		"X-Test-Req-ID":     "req-after-resume",
	})
	if err != nil {
		t.Fatalf("post-resume canary request failed: %v", err)
	}
	if resAfterResume.StatusCode != http.StatusOK || !resAfterResume.SawDone || resAfterResume.SelectedPool != "pool-surgical" {
		t.Fatalf("post-resume forced canary unexpected: status=%d sawDone=%v pool=%q",
			resAfterResume.StatusCode, resAfterResume.SawDone, resAfterResume.SelectedPool)
	}
}

func postAdminResume(t *testing.T, ctx context.Context, client *http.Client, url, apiKey string) int {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, http.NoBody)
	if err != nil {
		t.Fatalf("build admin resume request: %v", err)
	}
	if apiKey != "" {
		req.Header.Set(router.HeaderAdminAPIKey, apiKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("execute admin resume request: %v", err)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 16<<10))
	_ = resp.Body.Close()
	return resp.StatusCode
}
