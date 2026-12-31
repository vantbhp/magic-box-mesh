// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_KVPrefixAffinity(t *testing.T) {
	const modelID = "e2e-prefix-70b"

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
		MetricsMode:   testutil.MetricsVLLMV1,
		TokensPerResp: 4,
	})
	bC := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-c",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLangUnderscore,
		TokensPerResp: 4,
	})

	cfg := baseLoopbackMeshConfig("e2e-prefix-affinity")
	cfg.FabricDomains = []planner.FabricDomainConfig{
		{
			DomainID:         "fabric-nvidia-01",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvswitch_4",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-a", "node-b", "node-c"},
		},
	}
	cfg.Nodes = []planner.NodeConfig{
		makeLoopbackNode("node-a", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-nvidia-01", planner.HypervisorCUDA, planner.CostWorkhorse),
		makeLoopbackNode("node-b", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-nvidia-01", planner.HypervisorCUDA, planner.CostWorkhorse),
		makeLoopbackNode("node-c", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-nvidia-01", planner.HypervisorCUDA, planner.CostWorkhorse),
	}
	cfg.Pools = []planner.PoolConfig{
		{
			PoolID:          "pool-prefix-shared",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "general",
			SLATier:         planner.SLAStandard,
			Vendor:          planner.VendorNVIDIA,
			FabricDomainID:  "fabric-nvidia-01",
			WeightDType:     planner.QuantFP8E4M3,
			Engine:          "sglang",
			PatchMode:       planner.PatchVanilla,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-a", "node-a", bA.URL(), planner.AdapterSGLang, 16, false),
				makeLoopbackSlice("slice-b", "node-b", bB.URL(), planner.AdapterVLLM, 16, false),
				makeLoopbackSlice("slice-c", "node-c", bC.URL(), planner.AdapterSGLang, 16, false),
			},
		},
	}
	cfg.Models = []planner.ModelConfig{
		{
			ModelID:        modelID,
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-prefix-shared"},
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

	sysPrompt := makeSharedSystemPrompt(2048)
	baseTools := makeStandardTools("inspect_mesh_slices")

	// Step 1: Warm up 1 SSE request with shared 2 KiB system prompt + tools schema.
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	warmBody := buildChatRequestBody(t, modelID, sysPrompt, "Warmup question 0: summarize mesh readiness.", baseTools, true, 0)
	warmRes, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, warmBody, map[string]string{
		"X-Test-Req-ID": "req-warm",
	})
	if err != nil {
		t.Fatalf("warmup request failed: %v", err)
	}
	if warmRes.StatusCode != http.StatusOK {
		t.Fatalf("warmup status = %d, want 200 (body=%s)", warmRes.StatusCode, warmRes.RawBody)
	}
	if !warmRes.SawDone || len(warmRes.ContentTokens) != 4 {
		t.Fatalf("warmup SSE incomplete: sawDone=%v tokens=%d", warmRes.SawDone, len(warmRes.ContentTokens))
	}
	warmNode := warmRes.SelectedNode
	warmSlice := warmRes.SelectedSlice
	if warmNode == "" || warmSlice == "" {
		t.Fatalf("missing selected node/slice headers: node=%q slice=%q", warmNode, warmSlice)
	}

	allSliceIDs := []string{"slice-a", "slice-b", "slice-c"}
	warmKeys := mesh.prefix.ExtractKeys("chat", modelID, warmBody)
	if len(warmKeys) < 16 {
		t.Fatalf("expected >= 16 prefix blocks for 2 KiB system prompt + tools, got %d", len(warmKeys))
	}
	warmLookup := mesh.prefix.Lookup(warmKeys, allSliceIDs)
	if warmLookup[warmSlice] != 1.0 {
		t.Fatalf("expected exact 1.0 prefix match on warm slice %q, got %.4f", warmSlice, warmLookup[warmSlice])
	}

	// Step 2: Send 20 sequential multi-turn follow-up SSE requests sharing system prompt + tools.
	const followUpCount = 20
	warmHits := 0
	for i := 1; i <= followUpCount; i++ {
		userTurn := fmt.Sprintf("Follow-up turn #%02d: inspect shard telemetry delta and confirm KV locality.", i)
		reqBody := buildChatRequestBody(t, modelID, sysPrompt, userTurn, baseTools, true, 0)
		reqID := fmt.Sprintf("req-turn-%02d", i)

		res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, reqBody, map[string]string{
			"X-Test-Req-ID": reqID,
		})
		if reqErr != nil {
			t.Fatalf("follow-up %d failed: %v", i, reqErr)
		}
		if res.StatusCode != http.StatusOK {
			t.Fatalf("follow-up %d status = %d, want 200", i, res.StatusCode)
		}
		if !strings.Contains(res.ContentType, "text/event-stream") {
			t.Fatalf("follow-up %d Content-Type = %q, want text/event-stream", i, res.ContentType)
		}
		if !res.SawDone || len(res.ContentTokens) != 4 {
			t.Fatalf("follow-up %d incomplete SSE: sawDone=%v tokens=%v", i, res.SawDone, res.ContentTokens)
		}
		if res.SelectedNode == warmNode && res.SelectedSlice == warmSlice {
			warmHits++
		}
	}

	if warmHits != followUpCount {
		t.Fatalf("KV prefix affinity hits = %d/%d on warm node %q (counts: a=%d b=%d c=%d)",
			warmHits, followUpCount, warmNode,
			bA.TotalRequests.Load(), bB.TotalRequests.Load(), bC.TotalRequests.Load())
	}

	// Verify exact backend request counts: warm backend took 1 warmup + 20 follow-ups = 21; siblings took 0.
	for nodeID, b := range backends {
		got := b.TotalRequests.Load()
		if nodeID == warmNode {
			if got != int64(1+followUpCount) {
				t.Fatalf("warm backend %q total requests = %d, want %d", nodeID, got, 1+followUpCount)
			}
		} else if got != 0 {
			t.Fatalf("cold sibling backend %q total requests = %d, want 0", nodeID, got)
		}
	}

	// Step 3: Modified tools schema must drop PrefixMatch to 0.0 (tools hashed before messages in block 0).
	modifiedTools := []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "schedule_batch_evaluation",
				"description": "Dispatch an offline batch evaluation job with distinct schema parameters",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"dataset_uri":   map[string]any{"type": "string"},
						"fabric_filter": map[string]any{"type": "string"},
					},
					"required": []string{"dataset_uri"},
				},
			},
		},
	}
	modBody := buildChatRequestBody(t, modelID, sysPrompt, "Follow-up with modified tools schema.", modifiedTools, true, 0)
	modKeys := mesh.prefix.ExtractKeys("chat", modelID, modBody)
	if len(modKeys) == 0 {
		t.Fatalf("expected non-empty keys for modified tools payload")
	}
	modLookup := mesh.prefix.Lookup(modKeys, allSliceIDs)
	for _, sid := range allSliceIDs {
		if modLookup[sid] != 0.0 {
			t.Fatalf("modified tools schema leaked prefix match on slice %q: got %.4f, want 0.0", sid, modLookup[sid])
		}
	}

	// Different model ID must also produce 0.0 prefix match against warmed entries.
	otherModelKeys := mesh.prefix.ExtractKeys("chat", "other-model-id", warmBody)
	otherModelLookup := mesh.prefix.Lookup(otherModelKeys, allSliceIDs)
	if otherModelLookup[warmSlice] != 0.0 {
		t.Fatalf("different model leaked prefix match on slice %q: got %.4f, want 0.0", warmSlice, otherModelLookup[warmSlice])
	}

	// Confirm the modified-tools request still routes cleanly end-to-end with HTTP 200 SSE.
	modRes, err := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, modBody, map[string]string{
		"X-Test-Req-ID": "req-mod-tools",
	})
	if err != nil {
		t.Fatalf("modified tools request failed: %v", err)
	}
	if modRes.StatusCode != http.StatusOK || !modRes.SawDone || len(modRes.ContentTokens) != 4 {
		t.Fatalf("modified tools SSE unexpected result: status=%d sawDone=%v tokens=%d",
			modRes.StatusCode, modRes.SawDone, len(modRes.ContentTokens))
	}
}
