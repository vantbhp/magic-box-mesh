// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_AntiThunderingHerd(t *testing.T) {
	const (
		modelID    = "e2e-antiherd-70b"
		burstCount = 18
	)

	bA := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-a",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: 4,
	})
	bB := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-b",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: 4,
	})
	bC := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-c",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: 4,
	})

	cfg := baseLoopbackMeshConfig("e2e-anti-herd")
	cfg.Routing.Weights = planner.ScoreWeights{
		WCache: 0.35,
		WQueue: 0.55,
		WCost:  0.10,
	}
	cfg.Routing.Normalization.MaxQueueRef = 4
	cfg.Routing.Normalization.KVSoftCap = 0.80
	cfg.Routing.Normalization.KVHardCap = 0.95
	cfg.Routing.Normalization.EpsilonTieBand = planner.Float64Ptr(0.02)
	// Generous TTFT timeout so all 18 barriered requests wait safely on TokenGate.
	cfg.CircuitBreaker.TTFTTimeoutMs = 10000
	cfg.CircuitBreaker.MaxTBTStallMs = 5000

	cfg.FabricDomains = []planner.FabricDomainConfig{
		{
			DomainID:         "fabric-herd-01",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvswitch_4",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-a", "node-b", "node-c"},
		},
	}
	cfg.Nodes = []planner.NodeConfig{
		makeLoopbackNode("node-a", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-herd-01", planner.HypervisorCUDA, planner.CostWorkhorse),
		makeLoopbackNode("node-b", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-herd-01", planner.HypervisorCUDA, planner.CostWorkhorse),
		makeLoopbackNode("node-c", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-herd-01", planner.HypervisorCUDA, planner.CostWorkhorse),
	}
	cfg.Pools = []planner.PoolConfig{
		{
			PoolID:          "pool-herd-shared",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "general",
			SLATier:         planner.SLAStandard,
			Vendor:          planner.VendorNVIDIA,
			FabricDomainID:  "fabric-herd-01",
			WeightDType:     planner.QuantFP8E4M3,
			Engine:          "sglang",
			PatchMode:       planner.PatchVanilla,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-a", "node-a", bA.URL(), planner.AdapterSGLang, 4, false),
				makeLoopbackSlice("slice-b", "node-b", bB.URL(), planner.AdapterSGLang, 4, false),
				makeLoopbackSlice("slice-c", "node-c", bC.URL(), planner.AdapterSGLang, 4, false),
			},
		},
	}
	cfg.Models = []planner.ModelConfig{
		{
			ModelID:        modelID,
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-herd-shared"},
		},
	}

	backends := map[string]*testutil.SimBackend{
		"node-a": bA,
		"node-b": bB,
		"node-c": bC,
	}
	mesh := newE2EMesh(t, cfg, backends, []*testutil.SimBackend{bA, bB, bC}, e2eMeshOptions{
		startScraper: true,
	})

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	// Step 1: Deterministically warm shared 1 KiB system prompt on node-a.
	if err := mesh.breakers.ForceDrain("slice-b", "warmup isolation"); err != nil {
		t.Fatalf("ForceDrain slice-b: %v", err)
	}
	if err := mesh.breakers.ForceDrain("slice-c", "warmup isolation"); err != nil {
		t.Fatalf("ForceDrain slice-c: %v", err)
	}

	sharedSysPrompt := makeSharedSystemPrompt(1024)
	warmBody := buildChatRequestBody(t, modelID, sharedSysPrompt, "Warmup query 0", nil, true, 0)
	warmRes, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, warmBody, map[string]string{
		"X-Test-Req-ID": "req-herd-warm",
	})
	if err != nil {
		t.Fatalf("warmup request failed: %v", err)
	}
	if warmRes.StatusCode != http.StatusOK || warmRes.SelectedNode != "node-a" {
		t.Fatalf("warmup unexpected result: status=%d node=%q, want 200 on node-a", warmRes.StatusCode, warmRes.SelectedNode)
	}

	if err := mesh.breakers.Reset("slice-b"); err != nil {
		t.Fatalf("Reset slice-b: %v", err)
	}
	if err := mesh.breakers.Reset("slice-c"); err != nil {
		t.Fatalf("Reset slice-c: %v", err)
	}

	if !waitUntil(2*time.Second, 5*time.Millisecond, func() bool {
		return mesh.scraper.LocalInFlight("slice-a") == 0 && bA.ActiveRequests.Load() == 0
	}) {
		t.Fatalf("slice-a did not return to idle after warmup")
	}
	mesh.scraper.ScrapeOnce(ctx)

	// Build identical-prefix burst payload sharing the warm 1 KiB system prompt + ~700B user payload
	// (PrefixMatch(slice-a) ~ 0.55..0.65 so warm affinity captures initial slots then spills >=3 each to B & C).
	burstUserContext := "Shared burst query context: " + strings.Repeat("telemetry-workload-context-block ", 22)
	burstBody := buildChatRequestBody(t, modelID, sharedSysPrompt, burstUserContext, nil, true, 0)

	burstKeys := mesh.prefix.ExtractKeys("chat", modelID, burstBody)
	prefixScores := mesh.prefix.Lookup(burstKeys, []string{"slice-a", "slice-b", "slice-c"})
	if prefixScores["slice-a"] <= 0.45 || prefixScores["slice-a"] >= 0.72 {
		t.Fatalf("unexpected warm prefix match ratio on slice-a: %.4f (want in (0.45, 0.72))", prefixScores["slice-a"])
	}

	// Step 2: Engage TokenGate barrier on all 3 backends and launch 18 concurrent identical-prefix requests.
	tokenGate := make(chan struct{})
	for _, b := range []*testutil.SimBackend{bA, bB, bC} {
		b.UpdateKnobs(func(k *testutil.SimKnobs) {
			k.TokenGate = tokenGate
		})
	}

	baseA := bA.TotalRequests.Load()
	baseB := bB.TotalRequests.Load()
	baseC := bC.TotalRequests.Load()

	type burstOutcome struct {
		idx int
		res *sseStreamResult
		err error
	}

	startCh := make(chan struct{})
	outcomes := make([]burstOutcome, burstCount)
	var wg sync.WaitGroup

	for i := range burstCount {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-startCh
			res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, burstBody, map[string]string{
				"X-Test-Req-ID": fmt.Sprintf("req-burst-%02d", idx),
			})
			outcomes[idx] = burstOutcome{idx: idx, res: res, err: reqErr}
		}(i)
	}

	close(startCh)

	// Wait until all 18 requests have arrived and are held simultaneously across the 3 backends.
	arrived := waitUntil(5*time.Second, 5*time.Millisecond, func() bool {
		totalDelta := (bA.TotalRequests.Load() - baseA) +
			(bB.TotalRequests.Load() - baseB) +
			(bC.TotalRequests.Load() - baseC)
		return totalDelta == burstCount
	})
	// Always release TokenGate before failing so goroutines exit cleanly.
	close(tokenGate)
	wg.Wait()

	if !arrived {
		t.Fatalf("timed out waiting for all %d burst requests to arrive at backends (a=%d b=%d c=%d)",
			burstCount,
			bA.TotalRequests.Load()-baseA,
			bB.TotalRequests.Load()-baseB,
			bC.TotalRequests.Load()-baseC)
	}

	// Clear TokenGate for subsequent KV hard-cap shedding sub-step.
	for _, b := range []*testutil.SimBackend{bA, bB, bC} {
		b.UpdateKnobs(func(k *testutil.SimKnobs) {
			k.TokenGate = nil
		})
	}

	countByNode := map[string]int{"node-a": 0, "node-b": 0, "node-c": 0}
	for _, out := range outcomes {
		if out.err != nil {
			t.Fatalf("burst request %d error: %v", out.idx, out.err)
		}
		if out.res.StatusCode != http.StatusOK {
			t.Fatalf("burst request %d status = %d, want 200 (body=%s)", out.idx, out.res.StatusCode, out.res.RawBody)
		}
		if !out.res.SawDone || len(out.res.ContentTokens) != 4 {
			t.Fatalf("burst request %d incomplete SSE: sawDone=%v tokens=%d", out.idx, out.res.SawDone, len(out.res.ContentTokens))
		}
		countByNode[out.res.SelectedNode]++
	}

	countA := countByNode["node-a"]
	countB := countByNode["node-b"]
	countC := countByNode["node-c"]
	if countA+countB+countC != burstCount {
		t.Fatalf("total routed burst count = %d, want %d (map=%v)", countA+countB+countC, burstCount, countByNode)
	}
	if countA >= burstCount {
		t.Fatalf("thundering herd regression: node-a absorbed %d/%d requests", countA, burstCount)
	}
	if countA < 2 {
		t.Fatalf("expected warm node-a to receive initial affinity requests (>= 2), got %d", countA)
	}
	if countB < 3 || countC < 3 {
		t.Fatalf("insufficient spillover to siblings: node-a=%d node-b=%d node-c=%d (want b>=3 and c>=3)",
			countA, countB, countC)
	}
	if bA.MaxConcurrentSeen.Load() >= burstCount {
		t.Fatalf("node-a max concurrent seen = %d, want < %d", bA.MaxConcurrentSeen.Load(), burstCount)
	}

	if !waitUntil(2*time.Second, 5*time.Millisecond, func() bool {
		return mesh.scraper.LocalInFlight("slice-a") == 0 &&
			mesh.scraper.LocalInFlight("slice-b") == 0 &&
			mesh.scraper.LocalInFlight("slice-c") == 0
	}) {
		t.Fatalf("localInFlight failed to drain to 0 after burst")
	}

	// Step 3: Inject InjectedKVUsage = 0.96 (>= 0.95 hard cap) on node-a, scrape, assert 0/5 hit node-a.
	bA.UpdateKnobs(func(k *testutil.SimKnobs) {
		k.InjectedKVUsage = 0.96
	})
	mesh.scraper.ScrapeOnce(ctx)

	snapA, ok := mesh.scraper.Get("slice-a")
	if !ok || !snapA.Fresh || !snapA.HasKVUsage || snapA.KVUsage < 0.95 {
		t.Fatalf("expected fresh saturated KV snapshot on slice-a (>= 0.95), got %+v (ok=%v)", snapA, ok)
	}

	nodeABeforeShed := bA.TotalRequests.Load()
	for i := range 5 {
		res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, warmBody, map[string]string{
			"X-Test-Req-ID": fmt.Sprintf("req-kvshed-%02d", i),
		})
		if reqErr != nil {
			t.Fatalf("KV shedding request %d failed: %v", i, reqErr)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone {
			t.Fatalf("KV shedding request %d unexpected status=%d sawDone=%v", i, res.StatusCode, res.SawDone)
		}
		if res.SelectedNode == "node-a" {
			t.Fatalf("KV hard-cap shedding violated on request %d: routed to saturated node-a (kv=%.2f)", i, snapA.KVUsage)
		}
	}
	if got := bA.TotalRequests.Load(); got != nodeABeforeShed {
		t.Fatalf("saturated node-a received %d requests after KV=0.96 hard cap, want 0", got-nodeABeforeShed)
	}
}
