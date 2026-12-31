// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_CrossVendorPhysicalGuards(t *testing.T) {
	// (a) Load and validate all 3 flagship presets under configs/meshes/*.yaml.
	t.Run("FlagshipPresetsFeasibleAndWarningFree", func(t *testing.T) {
		matches, err := filepath.Glob(filepath.Join("..", "..", "configs", "meshes", "*.yaml"))
		if err != nil {
			t.Fatalf("glob flagship presets: %v", err)
		}
		if len(matches) != 3 {
			t.Fatalf("expected 3 flagship presets under configs/meshes/*.yaml, found %d (%v)", len(matches), matches)
		}
		for _, path := range matches {
			cfg, loadErr := planner.LoadConfig(path)
			if loadErr != nil {
				t.Fatalf("LoadConfig(%s) failed: %v", path, loadErr)
			}
			report, planErr := planner.Plan(cfg)
			if planErr != nil {
				t.Fatalf("Plan(%s) failed: %v", path, planErr)
			}
			if !report.Feasible {
				t.Fatalf("flagship preset %s infeasible: violations=%+v", path, report.Violations)
			}
			if report.HasWarnings {
				t.Fatalf("flagship preset %s has warnings under strict verification: violations=%+v", path, report.Violations)
			}
		}
	})

	// (b) Negative fixtures must fail with MESH-GUARD-01/02 and MESH-GUARD-10.
	t.Run("NegativeFixturesRejectedByPhysicalGuards", func(t *testing.T) {
		crossPath := filepath.Join("..", "..", "tests", "fixtures", "negative_cross_vendor_collective.yaml")
		crossCfg, err := planner.LoadConfig(crossPath)
		if err != nil {
			t.Fatalf("LoadConfig(%s) failed: %v", crossPath, err)
		}
		crossRep, err := planner.Plan(crossCfg)
		if err != nil {
			t.Fatalf("Plan(%s) failed: %v", crossPath, err)
		}
		if crossRep.Feasible {
			t.Fatalf("expected negative_cross_vendor_collective.yaml to be infeasible")
		}
		if !hasGuardError(crossRep.Violations, planner.GuardCode01) {
			t.Fatalf("expected %s ERROR violation in %s, got %+v", planner.GuardCode01, crossPath, crossRep.Violations)
		}
		if !hasGuardError(crossRep.Violations, planner.GuardCode02) {
			t.Fatalf("expected %s ERROR violation in %s, got %+v", planner.GuardCode02, crossPath, crossRep.Violations)
		}

		pubPath := filepath.Join("..", "..", "tests", "fixtures", "negative_public_bind.yaml")
		pubCfg, err := planner.LoadConfig(pubPath)
		if err != nil {
			t.Fatalf("LoadConfig(%s) failed: %v", pubPath, err)
		}
		pubRep, err := planner.Plan(pubCfg)
		if err != nil {
			t.Fatalf("Plan(%s) failed: %v", pubPath, err)
		}
		if pubRep.Feasible {
			t.Fatalf("expected negative_public_bind.yaml to be infeasible")
		}
		if !hasGuardError(pubRep.Violations, planner.GuardCode10) {
			t.Fatalf("expected %s ERROR violation in %s, got %+v", planner.GuardCode10, pubPath, pubRep.Violations)
		}
	})

	// (c) Live 3-vendor heterogeneous loopback mesh with fail-closed vendor pinning.
	t.Run("Live3VendorHeterogeneousFailClosedPinning", func(t *testing.T) {
		const logicalModel = "hetero-frontier-70b"

		bNV := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-nvidia",
			Vendor:        string(planner.VendorNVIDIA),
			ModelName:     "sglang-nvidia-70b",
			MetricsMode:   testutil.MetricsSGLang,
			TokensPerResp: 4,
		})
		bAMD := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-amd",
			Vendor:        string(planner.VendorAMD),
			ModelName:     "vllm-amd-70b",
			MetricsMode:   testutil.MetricsVLLMV1,
			TokensPerResp: 4,
		})
		bTrn := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-neuron",
			Vendor:        string(planner.VendorAWSNeuron),
			ModelName:     "vllm-neuron-70b",
			MetricsMode:   testutil.MetricsVLLMNeuron,
			TokensPerResp: 4,
		})

		cfg := baseLoopbackMeshConfig("e2e-3vendor-guards")
		cfg.FabricDomains = []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-nv",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvswitch_5",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-nvidia"},
			},
			{
				DomainID:         "fabric-amd",
				Vendor:           planner.VendorAMD,
				InterconnectKind: "xgmi_full_8",
				CollectiveStack:  "rccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-amd"},
			},
			{
				DomainID:         "fabric-trn",
				Vendor:           planner.VendorAWSNeuron,
				InterconnectKind: "neuronlink_v3_torus_4x4",
				CollectiveStack:  "ncc_neuronlink",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-neuron"},
			},
		}
		cfg.Nodes = []planner.NodeConfig{
			makeLoopbackNode("node-nvidia", planner.VendorNVIDIA, "B300_SXM", "sm_103a", "fabric-nv", planner.HypervisorCUDA, planner.CostFlagship),
			makeLoopbackNode("node-amd", planner.VendorAMD, "MI355X", "gfx950", "fabric-amd", planner.HypervisorROCm, planner.CostWorkhorse),
			makeLoopbackNode("node-neuron", planner.VendorAWSNeuron, "trn2.48xlarge", "trn2", "fabric-trn", planner.HypervisorNKI, planner.CostEconomy),
		}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID:          "pool-nvidia",
				ModelID:         logicalModel,
				UpstreamModelID: "sglang-nvidia-70b",
				Role:            "flagship",
				SLATier:         planner.SLARealtime,
				Vendor:          planner.VendorNVIDIA,
				FabricDomainID:  "fabric-nv",
				WeightDType:     planner.QuantNVFP4,
				Engine:          "sglang",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostFlagship,
				Priority:        10,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-nvidia", "node-nvidia", bNV.URL(), planner.AdapterSGLang, 16, false),
				},
			},
			{
				PoolID:          "pool-amd",
				ModelID:         logicalModel,
				UpstreamModelID: "vllm-amd-70b",
				Role:            "workhorse",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorAMD,
				FabricDomainID:  "fabric-amd",
				WeightDType:     planner.QuantMXFP4,
				Engine:          "vllm",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostWorkhorse,
				Priority:        20,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-amd", "node-amd", bAMD.URL(), planner.AdapterVLLM, 16, false),
				},
			},
			{
				PoolID:          "pool-neuron",
				ModelID:         logicalModel,
				UpstreamModelID: "vllm-neuron-70b",
				Role:            "economy",
				SLATier:         planner.SLABatch,
				Vendor:          planner.VendorAWSNeuron,
				FabricDomainID:  "fabric-trn",
				WeightDType:     planner.QuantBF16,
				Engine:          "vllm-neuron",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostEconomy,
				Priority:        30,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-neuron", "node-neuron", bTrn.URL(), planner.AdapterVLLMNeuron, 16, false),
				},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{
				ModelID:        logicalModel,
				DefaultSLATier: planner.SLAStandard,
				PoolIDs:        []string{"pool-nvidia", "pool-amd", "pool-neuron"},
			},
		}

		mesh := newE2EMesh(
			t,
			cfg,
			map[string]*testutil.SimBackend{"node-nvidia": bNV, "node-amd": bAMD, "node-neuron": bTrn},
			[]*testutil.SimBackend{bNV, bAMD, bTrn},
			e2eMeshOptions{startScraper: true},
		)

		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()

		reqBody := buildChatRequestBody(t, logicalModel, makeSharedSystemPrompt(512), "Verify vendor isolation", nil, true, 0)

		// 100% of nvidia-pinned requests route to NVIDIA SGLang with upstream model rewrite.
		for i := range 5 {
			res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
				router.HeaderVendorPin: "nvidia",
				"X-Test-Req-ID":        fmt.Sprintf("req-nv-%d", i),
			})
			if err != nil {
				t.Fatalf("nvidia pin request %d failed: %v", i, err)
			}
			if res.StatusCode != http.StatusOK || !res.SawDone || res.SelectedNode != "node-nvidia" || res.SelectedVendor != string(planner.VendorNVIDIA) {
				t.Fatalf("nvidia pin request %d unexpected: status=%d node=%q vendor=%q", i, res.StatusCode, res.SelectedNode, res.SelectedVendor)
			}
		}
		if bNV.TotalRequests.Load() != 5 || bAMD.TotalRequests.Load() != 0 || bTrn.TotalRequests.Load() != 0 {
			t.Fatalf("nvidia pin leaked traffic: nv=%d amd=%d trn=%d", bNV.TotalRequests.Load(), bAMD.TotalRequests.Load(), bTrn.TotalRequests.Load())
		}
		if got := bNV.LastReceivedModel(); got != "sglang-nvidia-70b" {
			t.Fatalf("nvidia backend received model=%q, want rewritten sglang-nvidia-70b", got)
		}

		// 100% of aws-neuron-pinned requests (hyphenated alias) route to Trainium2.
		for i := range 5 {
			res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
				router.HeaderVendorPin: "aws-neuron",
				"X-Test-Req-ID":        fmt.Sprintf("req-trn-%d", i),
			})
			if err != nil {
				t.Fatalf("aws-neuron pin request %d failed: %v", i, err)
			}
			if res.StatusCode != http.StatusOK || !res.SawDone || res.SelectedNode != "node-neuron" || res.SelectedVendor != string(planner.VendorAWSNeuron) {
				t.Fatalf("aws-neuron pin request %d unexpected: status=%d node=%q vendor=%q", i, res.StatusCode, res.SelectedNode, res.SelectedVendor)
			}
		}
		if bNV.TotalRequests.Load() != 5 || bAMD.TotalRequests.Load() != 0 || bTrn.TotalRequests.Load() != 5 {
			t.Fatalf("aws-neuron pin leaked traffic: nv=%d amd=%d trn=%d", bNV.TotalRequests.Load(), bAMD.TotalRequests.Load(), bTrn.TotalRequests.Load())
		}
		if got := bTrn.LastReceivedModel(); got != "vllm-neuron-70b" {
			t.Fatalf("neuron backend received model=%q, want rewritten vllm-neuron-70b", got)
		}

		// 100% of amd-pinned requests route to AMD vLLM V1.
		for i := range 3 {
			res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
				router.HeaderVendorPin: "amd",
				"X-Test-Req-ID":        fmt.Sprintf("req-amd-%d", i),
			})
			if err != nil || res.StatusCode != http.StatusOK || res.SelectedNode != "node-amd" {
				t.Fatalf("amd pin request %d unexpected: err=%v status=%d node=%q", i, err, res.StatusCode, res.SelectedNode)
			}
		}

		// Absent vendor (google_tpu) MUST fail closed with HTTP 503 and ZERO cross-vendor bleed.
		nvBefore := bNV.TotalRequests.Load()
		amdBefore := bAMD.TotalRequests.Load()
		trnBefore := bTrn.TotalRequests.Load()

		for i := range 3 {
			res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
				router.HeaderVendorPin: "google_tpu",
			})
			if err != nil {
				t.Fatalf("absent vendor request %d error: %v", i, err)
			}
			if res.StatusCode != http.StatusServiceUnavailable {
				t.Fatalf("absent vendor google_tpu status = %d, want 503 (body=%s)", res.StatusCode, res.RawBody)
			}
		}
		if bNV.TotalRequests.Load() != nvBefore || bAMD.TotalRequests.Load() != amdBefore || bTrn.TotalRequests.Load() != trnBefore {
			t.Fatalf("absent vendor google_tpu leaked requests across vendors")
		}

		// Open Trainium2 breaker -> pinned aws-neuron MUST fail closed with 503 (zero bleed to NVIDIA/AMD).
		if err := mesh.breakers.ForceOpen("slice-neuron", "test vendor isolation"); err != nil {
			t.Fatalf("ForceOpen slice-neuron: %v", err)
		}
		resOpen, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
			router.HeaderVendorPin: "aws-neuron",
		})
		if err != nil {
			t.Fatalf("open-pinned vendor request error: %v", err)
		}
		if resOpen.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("open-pinned aws-neuron status = %d, want 503", resOpen.StatusCode)
		}
		if bNV.TotalRequests.Load() != nvBefore || bAMD.TotalRequests.Load() != amdBefore {
			t.Fatalf("open-pinned aws-neuron bled traffic to nvidia/amd")
		}
		_ = mesh.breakers.Reset("slice-neuron")

		// Unknown model MUST return HTTP 404 with zero backend hits.
		unknownBody := buildChatRequestBody(t, "nonexistent-model-999b", "", "hello", nil, true, 0)
		resUnk, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, unknownBody, nil)
		if err != nil {
			t.Fatalf("unknown model request error: %v", err)
		}
		if resUnk.StatusCode != http.StatusNotFound {
			t.Fatalf("unknown model status = %d, want 404", resUnk.StatusCode)
		}
	})

	// (d) Poisoned /metrics (NaN, +Inf, -Inf, -5, 5 MiB body) + 302 redirect node SSRF immunity.
	t.Run("PoisonedMetricsAnd302RedirectSSRFImmunity", func(t *testing.T) {
		const modelID = "e2e-poison-70b"

		var trapHits atomic.Int64
		trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			trapHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "TRAP_HIT\n")
		}))
		defer trapSrv.Close()

		bHealthy := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-healthy",
			Vendor:        string(planner.VendorNVIDIA),
			ModelName:     modelID,
			MetricsMode:   testutil.MetricsSGLang,
			TokensPerResp: 3,
		})
		bPoison := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:          "node-poison",
			Vendor:          string(planner.VendorNVIDIA),
			ModelName:       modelID,
			MetricsMode:     testutil.MetricsPoisoned,
			PoisonBodyBytes: 5 << 20, // 5 MiB > 4 MiB hard cap
			TokensPerResp:   3,
		})
		bRedirect := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:             "node-redirect",
			Vendor:             string(planner.VendorNVIDIA),
			ModelName:          modelID,
			MetricsMode:        testutil.MetricsSGLang,
			MetricsRedirectURL: trapSrv.URL + "/latest/meta-data/iam/security-credentials/",
			TokensPerResp:      3,
		})

		cfg := baseLoopbackMeshConfig("e2e-poison-immunity")
		cfg.Telemetry.ScrapeIntervalMs = 2500
		cfg.Telemetry.ScrapeTimeoutMs = 2000
		cfg.Telemetry.StaleAfterMs = 10000
		cfg.FabricDomains = []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-p",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvswitch_4",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-healthy", "node-poison", "node-redirect"},
			},
		}
		cfg.Nodes = []planner.NodeConfig{
			makeLoopbackNode("node-healthy", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-p", planner.HypervisorCUDA, planner.CostWorkhorse),
			makeLoopbackNode("node-poison", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-p", planner.HypervisorCUDA, planner.CostWorkhorse),
			makeLoopbackNode("node-redirect", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-p", planner.HypervisorCUDA, planner.CostWorkhorse),
		}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID:          "pool-poison-test",
				ModelID:         modelID,
				UpstreamModelID: modelID,
				Role:            "general",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorNVIDIA,
				FabricDomainID:  "fabric-p",
				WeightDType:     planner.QuantFP8E4M3,
				Engine:          "sglang",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostWorkhorse,
				Priority:        10,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-healthy", "node-healthy", bHealthy.URL(), planner.AdapterSGLang, 16, false),
					makeLoopbackSlice("slice-poison", "node-poison", bPoison.URL(), planner.AdapterSGLang, 16, false),
					makeLoopbackSlice("slice-redirect", "node-redirect", bRedirect.URL(), planner.AdapterSGLang, 16, false),
				},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{
				ModelID:        modelID,
				DefaultSLATier: planner.SLAStandard,
				PoolIDs:        []string{"pool-poison-test"},
			},
		}

		mesh := newE2EMesh(
			t,
			cfg,
			map[string]*testutil.SimBackend{
				"node-healthy":  bHealthy,
				"node-poison":   bPoison,
				"node-redirect": bRedirect,
			},
			[]*testutil.SimBackend{bHealthy, bPoison, bRedirect},
			e2eMeshOptions{startScraper: false},
		)

		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()

		// Initial scrape already ran in newE2EMesh; run an explicit pass to confirm repeatability.
		mesh.scraper.ScrapeOnce(ctx)

		if hits := trapHits.Load(); hits != 0 {
			t.Fatalf("SSRF redirect violation: trap server received %d hit(s), want 0", hits)
		}

		poisonSnap, ok := mesh.scraper.Get("slice-poison")
		if !ok {
			t.Fatalf("missing snapshot for slice-poison")
		}
		if !poisonSnap.Truncated {
			t.Fatalf("expected 5 MiB poisoned /metrics to set Truncated=true, got %+v", poisonSnap)
		}
		if poisonSnap.InvalidFloats < 3 || poisonSnap.ParseErrors < 1 {
			t.Fatalf("expected poisoned /metrics to drop invalid floats (>=3) and parse errors (>=1), got %+v", poisonSnap)
		}
		if math.IsNaN(poisonSnap.ScrapedRunning) || math.IsInf(poisonSnap.ScrapedRunning, 0) ||
			math.IsNaN(poisonSnap.ScrapedWaiting) || math.IsInf(poisonSnap.ScrapedWaiting, 0) ||
			math.IsNaN(poisonSnap.KVUsage) || math.IsInf(poisonSnap.KVUsage, 0) {
			t.Fatalf("poisoned telemetry leaked NaN/Inf into snapshot: %+v", poisonSnap)
		}

		redirSnap, ok := mesh.scraper.Get("slice-redirect")
		if !ok || redirSnap.ScrapeOK || !strings.Contains(strings.ToLower(redirSnap.LastError), "redirect") {
			t.Fatalf("expected blocked redirect error on slice-redirect, got %+v (ok=%v)", redirSnap, ok)
		}

		// Verify ScoreCandidates produces strictly finite scores across all 3 slices (zero NaN poisoning).
		pool := cfg.Pools[0]
		cands := []router.Candidate{
			{Pool: pool, Slice: pool.Slices[0], Node: cfg.Nodes[0]},
			{Pool: pool, Slice: pool.Slices[1], Node: cfg.Nodes[1]},
			{Pool: pool, Slice: pool.Slices[2], Node: cfg.Nodes[2]},
		}
		scored := router.ScoreCandidates(cands, nil, mesh.scraper, cfg.Routing.Weights, cfg.Routing.Normalization, time.Now())
		if len(scored) != 3 {
			t.Fatalf("expected 3 scored candidates, got %d", len(scored))
		}
		for _, sc := range scored {
			if math.IsNaN(sc.Score) || math.IsInf(sc.Score, 0) {
				t.Fatalf("NaN/Inf score leaked for slice %q: %+v", sc.Candidate.Slice.SliceID, sc)
			}
		}

		// Live traffic continues routing cleanly with HTTP 200.
		body := buildChatRequestBody(t, modelID, "Poison immunity live check", "Ping", nil, true, 0)
		for i := range 6 {
			res, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, body, map[string]string{
				"X-Test-Req-ID": fmt.Sprintf("req-poison-live-%d", i),
			})
			if err != nil || res.StatusCode != http.StatusOK || !res.SawDone {
				t.Fatalf("live request %d under poisoned telemetry failed: err=%v status=%d sawDone=%v",
					i, err, res.StatusCode, res.SawDone)
			}
		}
		if hits := trapHits.Load(); hits != 0 {
			t.Fatalf("SSRF trap server hit during live routing: %d", hits)
		}
	})

	// (e) Anthropic /v1/messages SSE passthrough + 413 MaxBytesReader protection + Data/Admin isolation.
	t.Run("AnthropicMessagesSSEAndMaxBytes413Guard", func(t *testing.T) {
		const modelID = "e2e-anthropic-70b"

		b := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-anth",
			Vendor:        string(planner.VendorNVIDIA),
			ModelName:     modelID,
			MetricsMode:   testutil.MetricsSGLang,
			TokensPerResp: 4,
		})

		cfg := baseLoopbackMeshConfig("e2e-anthropic-413")
		cfg.Routing.MaxRequestBodyBytes = 32 * 1024 // 32 KiB limit for fast 413 E2E check
		cfg.FabricDomains = []planner.FabricDomainConfig{
			{
				DomainID:         "fabric-anth",
				Vendor:           planner.VendorNVIDIA,
				InterconnectKind: "nvswitch_4",
				CollectiveStack:  "nccl",
				Scope:            "intra_node",
				NodeIDs:          []string{"node-anth"},
			},
		}
		cfg.Nodes = []planner.NodeConfig{
			makeLoopbackNode("node-anth", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-anth", planner.HypervisorCUDA, planner.CostWorkhorse),
		}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID:          "pool-anth",
				ModelID:         modelID,
				UpstreamModelID: modelID,
				Role:            "general",
				SLATier:         planner.SLAStandard,
				Vendor:          planner.VendorNVIDIA,
				FabricDomainID:  "fabric-anth",
				WeightDType:     planner.QuantFP8E4M3,
				Engine:          "sglang",
				PatchMode:       planner.PatchVanilla,
				CostTier:        planner.CostWorkhorse,
				Priority:        10,
				Slices: []planner.SliceConfig{
					makeLoopbackSlice("slice-anth", "node-anth", b.URL(), planner.AdapterSGLang, 16, false),
				},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{
				ModelID:        modelID,
				DefaultSLATier: planner.SLAStandard,
				PoolIDs:        []string{"pool-anth"},
				APIProtocols:   []string{"openai_chat", "anthropic_messages"},
			},
		}

		mesh := newE2EMesh(
			t,
			cfg,
			map[string]*testutil.SimBackend{"node-anth": b},
			[]*testutil.SimBackend{b},
			e2eMeshOptions{startScraper: false},
		)

		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		// 1. Anthropic POST /v1/messages SSE streaming passthrough.
		anthPayload, err := json.Marshal(map[string]any{
			"model":      modelID,
			"max_tokens": 4,
			"stream":     true,
			"system":     makeSharedSystemPrompt(512),
			"messages": []map[string]any{
				{"role": "user", "content": "Verify Anthropic Messages SSE passthrough."},
			},
		})
		if err != nil {
			t.Fatalf("marshal Anthropic payload: %v", err)
		}

		anthReq, err := http.NewRequestWithContext(ctx, http.MethodPost, mesh.dataSrv.URL+"/v1/messages", bytes.NewReader(anthPayload))
		if err != nil {
			t.Fatalf("build Anthropic request: %v", err)
		}
		anthReq.Header.Set("Content-Type", "application/json")
		anthReq.Header.Set("Anthropic-Version", "2023-06-01")
		anthReq.Header.Set("X-Test-Req-ID", "req-anth-01")

		anthResp, err := mesh.client.Do(anthReq)
		if err != nil {
			t.Fatalf("do Anthropic /v1/messages request: %v", err)
		}
		anthRaw, readErr := io.ReadAll(anthResp.Body)
		_ = anthResp.Body.Close()
		if readErr != nil {
			t.Fatalf("read Anthropic SSE stream: %v", readErr)
		}
		if anthResp.StatusCode != http.StatusOK {
			t.Fatalf("Anthropic /v1/messages status = %d, want 200 (body=%s)", anthResp.StatusCode, string(anthRaw))
		}
		if ct := anthResp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
			t.Fatalf("Anthropic Content-Type = %q, want text/event-stream", ct)
		}
		anthStream := string(anthRaw)
		for _, wantFragment := range []string{
			"event: message_start",
			"event: content_block_delta",
			"req-anth-01-tok-00",
			"req-anth-01-tok-03",
			"event: message_stop",
		} {
			if !strings.Contains(anthStream, wantFragment) {
				t.Fatalf("Anthropic SSE stream missing %q (got=%s)", wantFragment, anthStream)
			}
		}

		// 2. Oversized request body (> 32 KiB) MUST be rejected with HTTP 413 before reaching backend.
		hitsBefore413 := b.TotalRequests.Load()
		oversizedBody := buildChatRequestBody(t, modelID, strings.Repeat("A", 48*1024), "oversized", nil, true, 0)
		res413, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, oversizedBody, nil)
		if err != nil {
			t.Fatalf("oversized 413 request error: %v", err)
		}
		if res413.StatusCode != http.StatusRequestEntityTooLarge {
			t.Fatalf("oversized request status = %d, want 413 (body=%s)", res413.StatusCode, res413.RawBody)
		}
		if !strings.Contains(res413.RawBody, "request_body_too_large") {
			t.Fatalf("expected request_body_too_large code in 413 body, got %s", res413.RawBody)
		}
		if mesh.router.Stats().Rejected413 < 1 {
			t.Fatalf("expected Stats().Rejected413 >= 1, got %d", mesh.router.Stats().Rejected413)
		}
		if b.TotalRequests.Load() != hitsBefore413 {
			t.Fatalf("oversized request reached backend despite 413 guard")
		}

		// 3. Data Plane MUST physically isolate Admin Plane routes (/metrics & /admin/v1/state -> 404).
		for _, adminPath := range []string{"/metrics", "/admin/v1/state"} {
			req, reqErr := http.NewRequestWithContext(ctx, http.MethodGet, mesh.dataSrv.URL+adminPath, nil)
			if reqErr != nil {
				t.Fatalf("build data-plane isolation request %s: %v", adminPath, reqErr)
			}
			resp, doErr := mesh.client.Do(req)
			if doErr != nil {
				t.Fatalf("do data-plane isolation request %s: %v", adminPath, doErr)
			}
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusNotFound {
				t.Fatalf("data-plane %s status = %d, want 404", adminPath, resp.StatusCode)
			}
		}
	})
}

func hasGuardError(violations []planner.GuardViolation, code string) bool {
	for _, v := range violations {
		if v.Code == code && v.Severity == planner.SeverityError {
			return true
		}
	}
	return false
}
