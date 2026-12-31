// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_ZombieGPUTBTCircuitBreaker(t *testing.T) {
	t.Run("PositiveZombieKeepaliveIsolationAndPassiveRecovery", func(t *testing.T) {
		const modelID = "e2e-zombie-70b"

		bA := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-a",
			Vendor:        string(planner.VendorNVIDIA),
			ModelName:     modelID,
			MetricsMode:   testutil.MetricsSGLang,
			TokensPerResp: 4,
			TokenInterval: 10 * time.Millisecond,
		})
		bB := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-b",
			Vendor:        string(planner.VendorAMD),
			ModelName:     modelID,
			MetricsMode:   testutil.MetricsVLLMV1,
			TokensPerResp: 4,
			TokenInterval: 5 * time.Millisecond,
		})

		cfg := baseLoopbackMeshConfig("e2e-zombie-positive")
		// Runner-safe -race margins with passive single-flight recovery.
		cfg.CircuitBreaker.MaxTBTStallMs = 150
		cfg.CircuitBreaker.TTFTTimeoutMs = 600
		cfg.CircuitBreaker.OpenCooldownMs = 250
		cfg.CircuitBreaker.MaxCooldownMs = 1000
		cfg.CircuitBreaker.ConsecutiveStallsToTrip = 2
		cfg.CircuitBreaker.HalfOpenMaxProbes = 1
		cfg.CircuitBreaker.HalfOpenProbe = planner.HalfOpenProbeConfig{
			Enabled:          planner.BoolPtr(false),
			SuccessThreshold: 2,
		}

		cfg.FabricDomains = []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-z-nv",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvswitch_4",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-a"},
			},
			{
				DomainID:         "fabric-z-amd",
				Vendor:           planner.VendorAMD,
				InterconnectKind: "xgmi_full_8",
				CollectiveStack:  "rccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-b"},
			},
		}
		// node-a uses economy tier and node-b uses flagship tier so unpinned cold requests prefer node-a when CLOSED.
		cfg.Nodes = []planner.NodeConfig{
			makeLoopbackNode("node-a", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-z-nv", planner.HypervisorCUDA, planner.CostEconomy),
			makeLoopbackNode("node-b", planner.VendorAMD, "MI355X", "gfx950", "fabric-z-amd", planner.HypervisorROCm, planner.CostFlagship),
		}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID:          "pool-z-a",
				ModelID:         modelID,
				UpstreamModelID: modelID,
				Role:            "primary",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorNVIDIA,
				FabricDomainID:  "fabric-z-nv",
				WeightDType:     planner.QuantFP8E4M3,
				Engine:          "sglang",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostEconomy,
				Priority:        10,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-a", "node-a", bA.URL(), planner.AdapterSGLang, 16, false),
				},
			},
			{
				PoolID:          "pool-z-b",
				ModelID:         modelID,
				UpstreamModelID: modelID,
				Role:            "fallback",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorAMD,
				FabricDomainID:  "fabric-z-amd",
				WeightDType:     planner.QuantMXFP4,
				Engine:          "vllm",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostFlagship,
				Priority:        20,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-b", "node-b", bB.URL(), planner.AdapterVLLM, 16, false),
				},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{
				ModelID:        modelID,
				DefaultSLATier: planner.SLAStandard,
				PoolIDs:        []string{"pool-z-a", "pool-z-b"},
			},
		}

		mesh := newE2EMesh(
			t,
			cfg,
			map[string]*testutil.SimBackend{"node-a": bA, "node-b": bB},
			[]*testutil.SimBackend{bA, bB},
			e2eMeshOptions{startScraper: true},
		)

		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()

		// Step 1: Warm prefix affinity onto node-a while healthy.
		warmSys := makeSharedSystemPrompt(1024)
		warmBody := buildChatRequestBody(t, modelID, warmSys, "Warmup query on healthy node-a", nil, true, 0)
		warmRes, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, warmBody, map[string]string{
			"X-Test-Req-ID": "req-z-warm",
		})
		if err != nil || warmRes.StatusCode != http.StatusOK || warmRes.SelectedNode != "node-a" {
			t.Fatalf("warmup on node-a failed: err=%v status=%d node=%q", err, warmRes.StatusCode, warmRes.SelectedNode)
		}

		warmKeys := mesh.prefix.ExtractKeys("chat", modelID, warmBody)
		if got := mesh.prefix.Lookup(warmKeys, []string{"slice-a", "slice-b"})["slice-a"]; got != 1.0 {
			t.Fatalf("expected warm prefix affinity 1.0 on slice-a, got %.4f", got)
		}

		// Step 2: Turn node-a into a Zombie GPU (stalls after token 2 while sending : keep-alive every 10ms, /health stays 200).
		bA.UpdateKnobs(func(k *testutil.SimKnobs) {
			k.StallAfterToken = 2
			k.EmitKeepaliveComment = true
		})

		assertHealth200(ctx, t, mesh.client, bA.URL()+"/health")

		// Trigger 2 stalled streams hitting node-a using a distinct prompt so warmKeys proves O(1) generation bump.
		stallBody := buildChatRequestBody(t, modelID, "Trigger zombie stall prompt", "Run decode until kernel wedge", nil, true, 0)
		for attempt := 1; attempt <= 2; attempt++ {
			res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, stallBody, map[string]string{
				router.HeaderVendorPin: string(planner.VendorNVIDIA),
				"X-Test-Req-ID":        fmt.Sprintf("req-z-stall-%d", attempt),
			})
			if reqErr != nil {
				t.Fatalf("zombie stall attempt %d returned transport err: %v", attempt, reqErr)
			}
			if res.StatusCode != http.StatusOK {
				t.Fatalf("zombie stall attempt %d status = %d, want 200 (committed before stall)", attempt, res.StatusCode)
			}
			if !res.SawErrorEvent || res.SawDone {
				t.Fatalf("zombie stall attempt %d expected post-commit error event without [DONE]: sawErr=%v sawDone=%v",
					attempt, res.SawErrorEvent, res.SawDone)
			}
			if len(res.ContentTokens) != 2 {
				t.Fatalf("zombie stall attempt %d expected 2 tokens before stall, got %d (%v)",
					attempt, len(res.ContentTokens), res.ContentTokens)
			}
		}

		// Verify node-a breaker tripped OPEN, prefix affinity was invalidated in O(1), and /health still returns 200 OK.
		stA, ok := mesh.breakers.Status("slice-a")
		if !ok || stA.State != breaker.StateOpen || stA.TripCount < 1 {
			t.Fatalf("expected slice-a breaker OPEN after 2 zombie stalls, got %+v (ok=%v)", stA, ok)
		}
		if got := mesh.prefix.Lookup(warmKeys, []string{"slice-a", "slice-b"})["slice-a"]; got != 0.0 {
			t.Fatalf("expected slice-a prefix affinity invalidated to 0.0 on breaker trip, got %.4f", got)
		}
		assertHealth200(ctx, t, mesh.client, bA.URL()+"/health")

		// Step 3: Send 10 follow-up requests (using previously warmed prompt) -> 0/10 hit node-a, 10/10 succeed on node-b.
		nodeACountBefore := bA.TotalRequests.Load()
		for i := range 10 {
			res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, warmBody, map[string]string{
				"X-Test-Req-ID": fmt.Sprintf("req-z-failover-%02d", i),
			})
			if reqErr != nil {
				t.Fatalf("failover request %d failed: %v", i, reqErr)
			}
			if res.StatusCode != http.StatusOK || !res.SawDone || len(res.ContentTokens) != 4 {
				t.Fatalf("failover request %d incomplete: status=%d sawDone=%v tokens=%d", i, res.StatusCode, res.SawDone, len(res.ContentTokens))
			}
			if res.SelectedNode != "node-b" {
				t.Fatalf("failover request %d routed to %q, want healthy node-b", i, res.SelectedNode)
			}
		}
		if deltaA := bA.TotalRequests.Load() - nodeACountBefore; deltaA != 0 {
			t.Fatalf("isolated zombie node-a received %d/10 follow-up requests, want 0", deltaA)
		}

		// Step 4: Recovery test (OPEN -> HALF_OPEN -> CLOSED) after clearing stall and waiting past OpenCooldown (250ms).
		bA.UpdateKnobs(func(k *testutil.SimKnobs) {
			k.StallAfterToken = 0
			k.EmitKeepaliveComment = false
		})

		time.Sleep(300 * time.Millisecond)

		recoverBody := buildChatRequestBody(t, modelID, "Cold recovery probe prompt", "Verify silicon decode recovery", nil, true, 0)
		probe1, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, recoverBody, map[string]string{
			"X-Test-Req-ID": "req-z-recover-1",
		})
		if err != nil || probe1.StatusCode != http.StatusOK || !probe1.SawDone || probe1.SelectedNode != "node-a" {
			t.Fatalf("recovery probe 1 unexpected: err=%v status=%d sawDone=%v node=%q", err, probe1.StatusCode, probe1.SawDone, probe1.SelectedNode)
		}
		stHalf, _ := mesh.breakers.Status("slice-a")
		if stHalf.State != breaker.StateHalfOpen || stHalf.HalfOpenSuccesses != 1 {
			t.Fatalf("expected slice-a in HALF_OPEN with 1 success after probe 1, got %+v", stHalf)
		}

		probe2, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, recoverBody, map[string]string{
			"X-Test-Req-ID": "req-z-recover-2",
		})
		if err != nil || probe2.StatusCode != http.StatusOK || !probe2.SawDone || probe2.SelectedNode != "node-a" {
			t.Fatalf("recovery probe 2 unexpected: err=%v status=%d sawDone=%v node=%q", err, probe2.StatusCode, probe2.SawDone, probe2.SelectedNode)
		}
		stClosed, _ := mesh.breakers.Status("slice-a")
		if stClosed.State != breaker.StateClosed || stClosed.ConsecutiveTrips != 0 || stClosed.TripCount < 1 {
			t.Fatalf("expected slice-a recovered to CLOSED with ConsecutiveTrips=0 and monotonic TripCount>=1, got %+v", stClosed)
		}
	})

	// 5 Mandatory Negative Non-False-Positive Subtests (ConsecutiveStallsToTrip = 1 -> any false zombie trips immediately).
	newNegativeMesh := func(t *testing.T, knobs testutil.SimKnobs) (*e2eMesh, *testutil.SimBackend) {
		t.Helper()
		knobs.NodeID = "node-healthy"
		knobs.Vendor = string(planner.VendorNVIDIA)
		knobs.ModelName = "e2e-neg-model"
		knobs.MetricsMode = testutil.MetricsSGLang
		b := testutil.NewSimBackend(knobs)

		cfg := baseLoopbackMeshConfig("e2e-zombie-negative")
		cfg.CircuitBreaker.MaxTBTStallMs = 150
		cfg.CircuitBreaker.TTFTTimeoutMs = 600
		cfg.CircuitBreaker.OpenCooldownMs = 250
		cfg.CircuitBreaker.ConsecutiveStallsToTrip = 1
		cfg.CircuitBreaker.HalfOpenProbe = planner.HalfOpenProbeConfig{
			Enabled:          planner.BoolPtr(false),
			SuccessThreshold: 1,
		}
		cfg.FabricDomains = []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-neg",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvswitch_4",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-healthy"},
			},
		}
		cfg.Nodes = []planner.NodeConfig{
			makeLoopbackNode("node-healthy", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-neg", planner.HypervisorCUDA, planner.CostWorkhorse),
		}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID:          "pool-neg",
				ModelID:         "e2e-neg-model",
				UpstreamModelID: "e2e-neg-model",
				Role:            "general",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorNVIDIA,
				FabricDomainID:  "fabric-neg",
				WeightDType:     planner.QuantFP8E4M3,
				Engine:          "sglang",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostWorkhorse,
				Priority:        10,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-healthy", "node-healthy", b.URL(), planner.AdapterSGLang, 16, false),
				},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{
				ModelID:        "e2e-neg-model",
				DefaultSLATier: planner.SLAStandard,
				PoolIDs:        []string{"pool-neg"},
			},
		}

		mesh := newE2EMesh(
			t,
			cfg,
			map[string]*testutil.SimBackend{"node-healthy": b},
			[]*testutil.SimBackend{b},
			e2eMeshOptions{startScraper: false},
		)
		return mesh, b
	}

	assertZeroZombieTrips := func(t *testing.T, mesh *e2eMesh) {
		t.Helper()
		st, ok := mesh.breakers.Status("slice-healthy")
		if !ok {
			t.Fatalf("missing breaker status for slice-healthy")
		}
		if st.State != breaker.StateClosed || st.TripCount != 0 || st.ConsecutiveZombies != 0 || st.WindowZombies != 0 {
			t.Fatalf("false-positive zombie penalty recorded: %+v", st)
		}
	}

	t.Run("Negative1_LongPrefillExceedsTBTWithinTTFT", func(t *testing.T) {
		mesh, _ := newNegativeMesh(t, testutil.SimKnobs{
			TTFTDelay:     250 * time.Millisecond, // > TBTTimeout (150ms), < TTFTTimeout (600ms)
			TokensPerResp: 4,
			TokenInterval: 10 * time.Millisecond,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		body := buildChatRequestBody(t, "e2e-neg-model", "Long RAG prefill", "Summarize document", nil, true, 0)
		res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, body, nil)
		if err != nil {
			t.Fatalf("long prefill request failed: %v", err)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone || len(res.ContentTokens) != 4 {
			t.Fatalf("long prefill unexpected result: status=%d sawDone=%v tokens=%d", res.StatusCode, res.SawDone, len(res.ContentTokens))
		}
		assertZeroZombieTrips(t, mesh)
	})

	t.Run("Negative2_SlowDownstreamClient", func(t *testing.T) {
		mesh, _ := newNegativeMesh(t, testutil.SimKnobs{
			TokensPerResp: 6,
			TokenInterval: 15 * time.Millisecond,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		body := buildChatRequestBody(t, "e2e-neg-model", "Slow client test", "Stream tokens", nil, true, 0)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, mesh.dataSrv.URL+"/v1/chat/completions", bytes.NewReader(body))
		if err != nil {
			t.Fatalf("build slow-client request: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Test-Req-ID", "req-slow-client")

		resp, err := mesh.client.Do(req)
		if err != nil {
			t.Fatalf("do slow-client request: %v", err)
		}
		defer func() {
			_ = resp.Body.Close()
		}()

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("slow-client status = %d, want 200", resp.StatusCode)
		}

		reader := bufio.NewReaderSize(resp.Body, 4096)
		var tokens []string
		sawDone := false
		slept := false

		for {
			line, readErr := reader.ReadString('\n')
			if strings.HasPrefix(line, "data:") {
				payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
				if payload == "[DONE]" {
					sawDone = true
				} else if payload != "" {
					var chunk chatSSEChunk
					if jErr := json.Unmarshal([]byte(payload), &chunk); jErr != nil {
						t.Fatalf("bad SSE chunk: %v", jErr)
					}
					if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
						tokens = append(tokens, chunk.Choices[0].Delta.Content)
						if !slept {
							slept = true
							// Sleep 350ms (> 2 * TBTTimeout=150ms) between client reads.
							time.Sleep(350 * time.Millisecond)
						}
					}
				}
			}
			if readErr != nil {
				break
			}
		}

		if !slept || !sawDone || len(tokens) != 6 {
			t.Fatalf("slow-client incomplete stream: slept=%v sawDone=%v tokens=%d", slept, sawDone, len(tokens))
		}
		assertZeroZombieTrips(t, mesh)
	})

	t.Run("Negative3_ReasoningOnlyMode", func(t *testing.T) {
		mesh, _ := newNegativeMesh(t, testutil.SimKnobs{
			ReasoningOnlyMode: true,
			TokensPerResp:     6,
			// 5 intervals * 40ms = 200ms > TBTTimeout (150ms): proves delta.reasoning_content resets TBT.
			TokenInterval: 40 * time.Millisecond,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		body := buildChatRequestBody(t, "e2e-neg-model", "Reasoning model test", "Think step by step", nil, true, 0)
		res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, body, map[string]string{
			"X-Test-Req-ID": "req-reasoning",
		})
		if err != nil {
			t.Fatalf("reasoning stream failed: %v", err)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone || len(res.ReasoningTokens) != 6 {
			t.Fatalf("reasoning stream unexpected: status=%d sawDone=%v reasoningTokens=%d",
				res.StatusCode, res.SawDone, len(res.ReasoningTokens))
		}
		assertZeroZombieTrips(t, mesh)
	})

	t.Run("Negative4_ClientContextCanceledMidStream", func(t *testing.T) {
		mesh, b := newNegativeMesh(t, testutil.SimKnobs{
			TokensPerResp: 20,
			TokenInterval: 25 * time.Millisecond,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		streamCtx, streamCancel := context.WithCancel(ctx)
		defer streamCancel()

		body := buildChatRequestBody(t, "e2e-neg-model", "Cancel mid-stream test", "Generate long text", nil, true, 0)
		req, err := http.NewRequestWithContext(streamCtx, http.MethodPost, mesh.dataSrv.URL+"/v1/chat/completions", bytes.NewReader(body))
		if err != nil {
			t.Fatalf("build cancel request: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")

		resp, err := mesh.client.Do(req)
		if err != nil {
			t.Fatalf("do cancel request: %v", err)
		}
		reader := bufio.NewReaderSize(resp.Body, 4096)
		for {
			line, readErr := reader.ReadString('\n')
			if strings.HasPrefix(line, "data:") {
				streamCancel()
				break
			}
			if readErr != nil {
				break
			}
		}
		_ = resp.Body.Close()

		if !waitUntil(2*time.Second, 10*time.Millisecond, func() bool {
			return mesh.scraper.LocalInFlight("slice-healthy") == 0 && b.ActiveRequests.Load() == 0
		}) {
			t.Fatalf("in-flight count failed to drain after client cancel")
		}
		assertZeroZombieTrips(t, mesh)
	})

	t.Run("Negative5_SingleTokenImmediateFinish", func(t *testing.T) {
		mesh, _ := newNegativeMesh(t, testutil.SimKnobs{
			TokensPerResp: 1,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		body := buildChatRequestBody(t, "e2e-neg-model", "Single token test", "Reply yes", nil, true, 1)
		res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, body, map[string]string{
			"X-Test-Req-ID": "req-single-tok",
		})
		if err != nil {
			t.Fatalf("single-token request failed: %v", err)
		}
		if res.StatusCode != http.StatusOK || !res.SawDone || len(res.ContentTokens) != 1 || len(res.FinishReasons) == 0 {
			t.Fatalf("single-token unexpected result: status=%d sawDone=%v tokens=%d finish=%v",
				res.StatusCode, res.SawDone, len(res.ContentTokens), res.FinishReasons)
		}
		assertZeroZombieTrips(t, mesh)
	})
}

func assertHealth200(ctx context.Context, t *testing.T, client *http.Client, healthURL string) {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, healthURL, nil)
	if err != nil {
		t.Fatalf("build health request: %v", err)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("health check %s failed: %v", healthURL, err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health check %s status = %d, want 200", healthURL, resp.StatusCode)
	}
}
