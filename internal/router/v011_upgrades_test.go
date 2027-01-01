// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bufio"
	"bytes"
	"context"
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
	"unicode/utf8"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

func makeValidReloadYAML(endpointA, endpointB string, includeB bool, priorityA, priorityB int) []byte {
	slicesYAML := fmt.Sprintf(`  - pool_id: pool-a
    model_id: reload-model
    upstream_model_id: reload-model
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-nv
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: flagship
    priority: %d
    slices:
      - slice_id: slice-a
        node_id: node-a
        endpoint: %q
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: passive_only
        hbm_budget_gib: 200.0
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0]
`, priorityA, endpointA)

	poolIDs := "[pool-a]"
	if includeB {
		slicesYAML += fmt.Sprintf(`  - pool_id: pool-b
    model_id: reload-model
    upstream_model_id: reload-model
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-nv
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: economy
    priority: %d
    slices:
      - slice_id: slice-b
        node_id: node-a
        endpoint: %q
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: passive_only
        hbm_budget_gib: 200.0
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [1]
`, priorityB, endpointB)
		poolIDs = "[pool-a, pool-b]"
	}

	raw := fmt.Sprintf(`apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: hot-reload-mesh
  cluster_id: hot-reload-01
  environment: gate1_mock
network:
  mode: loopback_mock
  listen_data_plane: "127.0.0.1:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  expose_debug_headers: true
  allowed_cidrs:
    - "127.0.0.0/8"
  auth:
    admin_api_key_env: MBM_RELOAD_ADMIN_KEY
routing:
  algorithm: strict_priority
  weights:
    w_cache: 0.35
    w_queue: 0.55
    w_cost: 0.10
  normalization:
    prefix_block_bytes: 128
    prefix_max_blocks: 256
    prefix_min_blocks: 1
    prefix_cache_capacity: 4096
    prefix_cache_ttl_sec: 300
    max_queue_ref: 16
    kv_soft_cap: 0.80
    kv_hard_cap: 0.95
    epsilon_tie_band: 0.0
  max_pre_first_byte_retries: 1
telemetry:
  enabled: false
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
circuit_breaker:
  enabled: true
  ttft_timeout_ms: 5000
  max_tbt_stall_ms: 3000
  consecutive_stalls_to_trip: 3
  consecutive_5xx_to_trip: 3
  open_cooldown_ms: 1000
  half_open_probe:
    enabled: false
  eject_scope: slice
  no_healthy_backends_mode: fail_closed
canary:
  enabled: false
  experiments: []
fabric_domains:
  - domain_id: fabric-nv
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [node-a]
nodes:
  - node_id: node-a
    display_name: "Loopback Node A"
    provider: local
    region: local
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-nv
    hypervisor:
      kind: cuda-magic-box
    cost:
      cost_tier: flagship
pools:
%s
models:
  - model_id: reload-model
    default_sla_tier: realtime
    pool_ids: %s
    api_protocols: [openai_chat]
`, slicesYAML, poolIDs)
	return []byte(raw)
}

// TestHotReloadDuringActiveSSEStream proves zero-downtime hot-reload via POST /admin/v1/reload
// under go test -race: active streaming SSE responses finish intact with ZERO dropped bytes
// while invalid configs are rejected untouched and subsequent requests route using the new snapshot.
func TestHotReloadDuringActiveSSEStream(t *testing.T) {
	const (
		streamCount = 8
		adminKey    = "hot-reload-secret-token-01"
	)

	var (
		activeInA   atomic.Int32
		allEnteredA = make(chan struct{})
		enteredOnce sync.Once
		releaseTail = make(chan struct{})
		hitsB       atomic.Int32
	)

	backendA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)

		// Emit first 2 semantic tokens before blocking mid-stream.
		_, _ = fmt.Fprint(w, "data: {\"id\":\"a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"alpha-1 \"},\"finish_reason\":null}]}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"id\":\"a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"alpha-2 \"},\"finish_reason\":null}]}\n\n")
		if fl != nil {
			fl.Flush()
		}

		if activeInA.Add(1) == streamCount {
			enteredOnce.Do(func() { close(allEnteredA) })
		}

		select {
		case <-releaseTail:
		case <-r.Context().Done():
			return
		}

		// Emit remaining 3 tokens + [DONE] after hot-reload has swapped the snapshot.
		_, _ = fmt.Fprint(w, "data: {\"id\":\"a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"alpha-3 \"},\"finish_reason\":null}]}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"id\":\"a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"alpha-4 \"},\"finish_reason\":null}]}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"id\":\"a\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"alpha-5\"},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
	}))
	defer backendA.Close()

	backendB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hitsB.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"beta-ok\"},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer backendB.Close()

	initYAML := makeValidReloadYAML(backendA.URL, backendB.URL, false, 10, 5)
	initCfg, err := planner.ParseConfig(initYAML)
	if err != nil {
		t.Fatalf("ParseConfig(initYAML) failed: %v", err)
	}

	brk := breaker.NewManager(initCfg.CircuitBreaker, []string{"slice-a"})
	defer func() { _ = brk.Close() }()
	sc := telemetry.NewScraper(initCfg.Telemetry, initCfg.Pools)
	defer func() { _ = sc.Close() }()
	cny := canary.NewController(initCfg.Canary)
	defer func() { _ = cny.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:   initCfg,
		Metrics:  sc,
		Breakers: brk,
		Canaries: cny,
		EnvLookup: func(k string) (string, bool) {
			if k == "MBM_RELOAD_ADMIN_KEY" {
				return adminKey, true
			}
			return "", false
		},
	})
	if err != nil {
		t.Fatalf("NewRouter failed: %v", err)
	}
	rt.Start(t.Context())
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()
	adminSrv := httptest.NewServer(rt.AdminHandler())
	defer adminSrv.Close()

	type streamOutcome struct {
		slice  string
		text   string
		done   bool
		status int
		err    error
	}

	outcomes := make([]streamOutcome, streamCount)
	var wg sync.WaitGroup
	reqPayload := []byte(`{"model":"reload-model","stream":true,"messages":[{"role":"user","content":"stream across reload"}]}`)

	for i := range streamCount {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			req, reqErr := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", bytes.NewReader(reqPayload))
			if reqErr != nil {
				outcomes[idx].err = reqErr
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, doErr := dataSrv.Client().Do(req)
			if doErr != nil {
				outcomes[idx].err = doErr
				return
			}
			defer func() { _ = resp.Body.Close() }()

			outcomes[idx].status = resp.StatusCode
			outcomes[idx].slice = resp.Header.Get(HeaderSelectedSlice)

			reader := bufio.NewReader(resp.Body)
			var sb strings.Builder
			for {
				line, rErr := reader.ReadString('\n')
				if strings.HasPrefix(line, "data:") {
					p := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
					if p == "[DONE]" {
						outcomes[idx].done = true
					} else if p != "" {
						var chunk struct {
							Choices []struct {
								Delta struct {
									Content string `json:"content"`
								} `json:"delta"`
							} `json:"choices"`
						}
						if json.Unmarshal([]byte(p), &chunk) == nil && len(chunk.Choices) > 0 {
							sb.WriteString(chunk.Choices[0].Delta.Content)
						}
					}
				}
				if rErr != nil {
					break
				}
			}
			outcomes[idx].text = sb.String()
		}(i)
	}

	// Wait until ALL 8 SSE streams are actively committed and streaming mid-flight on backendA.
	select {
	case <-allEnteredA:
	case <-time.After(5 * time.Second):
		close(releaseTail)
		t.Fatalf("timed out waiting for %d active streams on backendA (got %d)", streamCount, activeInA.Load())
	}

	// 1. Unauthenticated POST /admin/v1/reload MUST fail with 401.
	unauthReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/reload", bytes.NewReader(initYAML))
	unauthResp, err := adminSrv.Client().Do(unauthReq)
	if err != nil {
		close(releaseTail)
		t.Fatalf("unauth reload request failed: %v", err)
	}
	_ = unauthResp.Body.Close()
	if unauthResp.StatusCode != http.StatusUnauthorized {
		close(releaseTail)
		t.Fatalf("unauth reload status = %d, want 401", unauthResp.StatusCode)
	}

	// 2. Invalid YAML reload MUST fail with 400 and leave active snapshot untouched.
	badReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/reload", strings.NewReader("apiVersion: invalid/v0\nkind: Wrong\n"))
	badReq.Header.Set(HeaderAdminAPIKey, adminKey)
	badResp, err := adminSrv.Client().Do(badReq)
	if err != nil {
		close(releaseTail)
		t.Fatalf("invalid reload request failed: %v", err)
	}
	_ = badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		close(releaseTail)
		t.Fatalf("invalid reload status = %d, want 400", badResp.StatusCode)
	}

	// 3. Valid hot-reload adding slice-b with higher priority (priority 5 < 10) while all 8 streams are mid-flight!
	newYAML := makeValidReloadYAML(backendA.URL, backendB.URL, true, 10, 5)
	goodReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/reload", bytes.NewReader(newYAML))
	goodReq.Header.Set(HeaderAdminAPIKey, adminKey)
	goodResp, err := adminSrv.Client().Do(goodReq)
	if err != nil {
		close(releaseTail)
		t.Fatalf("valid reload request failed: %v", err)
	}
	goodBody, _ := io.ReadAll(goodResp.Body)
	_ = goodResp.Body.Close()
	if goodResp.StatusCode != http.StatusOK {
		close(releaseTail)
		t.Fatalf("valid reload status = %d, want 200 (body=%s)", goodResp.StatusCode, string(goodBody))
	}

	// Release remaining tokens on backendA and verify ALL 8 in-flight streams finished intact.
	close(releaseTail)
	wg.Wait()

	const wantStreamText = "alpha-1 alpha-2 alpha-3 alpha-4 alpha-5"
	for i, out := range outcomes {
		if out.err != nil {
			t.Fatalf("in-flight stream %d failed: %v", i, out.err)
		}
		if out.status != http.StatusOK || !out.done || out.slice != "slice-a" || out.text != wantStreamText {
			t.Fatalf("in-flight stream %d corrupted across hot-reload: status=%d done=%v slice=%q text=%q want=%q",
				i, out.status, out.done, out.slice, out.text, wantStreamText)
		}
	}

	// Subsequent requests MUST route to newly added higher-priority slice-b!
	postReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", bytes.NewReader(reqPayload))
	postReq.Header.Set("Content-Type", "application/json")
	postResp, err := dataSrv.Client().Do(postReq)
	if err != nil {
		t.Fatalf("post-reload request failed: %v", err)
	}
	postBody, _ := io.ReadAll(postResp.Body)
	_ = postResp.Body.Close()
	if postResp.StatusCode != http.StatusOK {
		t.Fatalf("post-reload status = %d, want 200 (body=%s)", postResp.StatusCode, string(postBody))
	}
	if gotSlice := postResp.Header.Get(HeaderSelectedSlice); gotSlice != "slice-b" {
		t.Fatalf("post-reload selected slice = %q, want slice-b", gotSlice)
	}
	if hitsB.Load() != 1 {
		t.Fatalf("expected backendB to receive 1 post-reload request, got %d", hitsB.Load())
	}
}

func TestScorer_AlgorithmAwareP2CBandWeightAndCostBounds(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

	t.Run("lowest_cost_first_excludes_higher_cost_from_P2C_band", func(t *testing.T) {
		cheap := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p-cheap", CostTier: planner.CostEconomy, Priority: 20},
			Slice: planner.SliceConfig{SliceID: "sl-cheap", MaxQueueRef: 16},
		}
		expensive := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p-exp", CostTier: planner.CostFlagship, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-exp", MaxQueueRef: 16},
		}
		scored := ScoreCandidates([]Candidate{expensive, cheap}, nil, nil,
			planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95},
			now,
		)
		sortByAlgorithm(scored, "lowest_cost_first")
		if scored[0].Candidate.Slice.SliceID != "sl-cheap" {
			t.Fatalf("expected sl-cheap first under lowest_cost_first, got %s", scored[0].Candidate.Slice.SliceID)
		}
		// Even with huge epsilon=1.0 and RNG biased toward index 1, expensive slice MUST NOT enter P2C band.
		for range 20 {
			idx := selectFromScored(scored, "lowest_cost_first", 1.0, func(n int) int { return n - 1 })
			if scored[idx].Candidate.Slice.SliceID != "sl-cheap" {
				t.Fatalf("lowest_cost_first leaked expensive slice into P2C band: picked %s", scored[idx].Candidate.Slice.SliceID)
			}
		}
	})

	t.Run("strict_priority_excludes_lower_priority_from_P2C_band", func(t *testing.T) {
		hi := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p-hi", CostTier: planner.CostFlagship, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-hi", MaxQueueRef: 16},
		}
		lo := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p-lo", CostTier: planner.CostEconomy, Priority: 20},
			Slice: planner.SliceConfig{SliceID: "sl-lo", MaxQueueRef: 16},
		}
		scored := ScoreCandidates([]Candidate{lo, hi}, nil, nil,
			planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95},
			now,
		)
		sortByAlgorithm(scored, "strict_priority")
		for range 20 {
			idx := selectFromScored(scored, "strict_priority", 1.0, func(n int) int { return n - 1 })
			if scored[idx].Candidate.Slice.SliceID != "sl-hi" {
				t.Fatalf("strict_priority leaked lower priority slice into P2C band: picked %s", scored[idx].Candidate.Slice.SliceID)
			}
		}
	})

	t.Run("slice_weight_biases_tie_break_and_cost_usd_hr_bounds_normalizes", func(t *testing.T) {
		hrLow := 10.0
		hrMid := 25.0
		cLow := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p1", CostTier: planner.CostFlagship, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-low", Weight: 9, MaxQueueRef: 16},
			Node:  planner.NodeConfig{Cost: planner.NodeCostConfig{HourlyUSD: &hrLow}},
		}
		cMid := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p2", CostTier: planner.CostFlagship, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-mid", Weight: 1, MaxQueueRef: 16},
			Node:  planner.NodeConfig{Cost: planner.NodeCostConfig{HourlyUSD: &hrMid}},
		}
		norm := planner.NormalizationConfig{
			MaxQueueRef: 16,
			KVSoftCap:   0.80,
			KVHardCap:   0.95,
			CostUSDHrBounds: &planner.CostBoundsConfig{
				MinUSDHr: 5.0,
				MaxUSDHr: 45.0, // span = 40 -> hrLow=10 => (10-5)/40 = 0.125; hrMid=25 => (25-5)/40 = 0.50
			},
		}
		scored := ScoreCandidates([]Candidate{cLow, cMid}, nil, nil,
			planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}, norm, now)
		if scored[0].Candidate.Slice.SliceID != "sl-low" {
			t.Fatalf("expected sl-low first, got %s", scored[0].Candidate.Slice.SliceID)
		}
		if scored[0].NormCostTier != 0.125 || scored[1].NormCostTier != 0.50 {
			t.Fatalf("CostUSDHrBounds norm cost mismatch: got [%.4f, %.4f], want [0.1250, 0.5000]",
				scored[0].NormCostTier, scored[1].NormCostTier)
		}

		// Verify SliceConfig.Weight biases equal-score tie-break (9 vs 1 -> 90% vs 10%).
		equalPair := []ScoredCandidate{
			{Candidate: Candidate{Slice: planner.SliceConfig{SliceID: "heavy", Weight: 9}}, Score: 0.5},
			{Candidate: Candidate{Slice: planner.SliceConfig{SliceID: "light", Weight: 1}}, Score: 0.5},
		}
		heavyWins := 0
		for r := range 10 {
			pick := pickBetterPair(equalPair, 0, 1, "composite_kv_queue_cost", func(int) int { return r })
			if pick == 0 {
				heavyWins++
			}
		}
		if heavyWins != 9 {
			t.Fatalf("expected Weight=9 vs Weight=1 to win 9/10 slots, got %d/10", heavyWins)
		}
	})
}

func TestRouter_ExplicitZeroRetries500RetryAndCrossVendorFallback(t *testing.T) {
	var hitsA, hitsB atomic.Int32
	srv500 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hitsA.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"transient 500"}`))
	}))
	defer srv500.Close()

	srvOK := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hitsB.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop"}]}`))
	}))
	defer srvOK.Close()

	buildCfg := func(retries int, allowCrossVendor bool) *planner.MeshConfig {
		return &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "retry-test", ClusterID: "retry-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm: "strict_priority",
				Weights:   planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				Normalization: planner.NormalizationConfig{
					EpsilonTieBand: planner.Float64Ptr(0.0),
					MaxQueueRef:    16,
					KVSoftCap:      0.80,
					KVHardCap:      0.95,
				},
				AllowCrossVendorL7Fallback: planner.BoolPtr(allowCrossVendor),
				MaxPreFirstByteRetries:     planner.IntPtr(retries),
			},
			Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(false)},
			Pools: []planner.PoolConfig{
				{
					PoolID: "p-nv", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10, CostTier: planner.CostFlagship,
					Slices: []planner.SliceConfig{{SliceID: "sl-nv", NodeID: "n1", Endpoint: srv500.URL, TelemetryAdapter: planner.AdapterPassiveOnly}},
				},
				{
					PoolID: "p-amd", ModelID: "m", Vendor: planner.VendorAMD, Priority: 20, CostTier: planner.CostWorkhorse,
					Slices: []planner.SliceConfig{{SliceID: "sl-amd", NodeID: "n2", Endpoint: srvOK.URL, TelemetryAdapter: planner.AdapterPassiveOnly}},
				},
			},
			Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p-nv", "p-amd"}}},
		}
	}

	reqBody := []byte(`{"model":"m","stream":false,"messages":[{"role":"user","content":"hi"}]}`)

	postChat := func(srv *httptest.Server) *http.Response {
		t.Helper()
		req, reqErr := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(reqBody))
		if reqErr != nil {
			t.Fatalf("NewRequestWithContext: %v", reqErr)
		}
		req.Header.Set("Content-Type", "application/json")
		r, doErr := srv.Client().Do(req)
		if doErr != nil {
			t.Fatalf("POST failed: %v", doErr)
		}
		return r
	}

	// 1. Explicit MaxPreFirstByteRetries=0: HTTP 500 on sl-nv MUST NOT retry sl-amd -> 503.
	rtZero, err := NewRouter(Dependencies{Config: buildCfg(0, true)})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rtZero.Close() }()
	rtZero.MarkReady()
	srvZero := httptest.NewServer(rtZero.DataHandler())
	defer srvZero.Close()

	resp := postChat(srvZero)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || hitsB.Load() != 0 {
		t.Fatalf("MaxPreFirstByteRetries=0 must not retry: status=%d hitsB=%d", resp.StatusCode, hitsB.Load())
	}

	// 2. AllowCrossVendorL7Fallback=false with retries=2: NVIDIA 500 MUST NOT fall back to AMD -> 503.
	rtNoCross, err := NewRouter(Dependencies{Config: buildCfg(2, false)})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rtNoCross.Close() }()
	rtNoCross.MarkReady()
	srvNoCross := httptest.NewServer(rtNoCross.DataHandler())
	defer srvNoCross.Close()

	resp2 := postChat(srvNoCross)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusServiceUnavailable || hitsB.Load() != 0 {
		t.Fatalf("AllowCrossVendorL7Fallback=false must block cross-vendor failover: status=%d hitsB=%d", resp2.StatusCode, hitsB.Load())
	}

	// 3. AllowCrossVendorL7Fallback=true with retries=2: HTTP 500 on NVIDIA safely retries AMD -> 200!
	rtRetry500, err := NewRouter(Dependencies{Config: buildCfg(2, true)})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rtRetry500.Close() }()
	rtRetry500.MarkReady()
	srvRetry := httptest.NewServer(rtRetry500.DataHandler())
	defer srvRetry.Close()

	resp3 := postChat(srvRetry)
	_ = resp3.Body.Close()
	if resp3.StatusCode != http.StatusOK || hitsB.Load() != 1 {
		t.Fatalf("expected HTTP 500 pre-commit retry to succeed on AMD sibling: status=%d hitsB=%d", resp3.StatusCode, hitsB.Load())
	}
}

func TestRouter_APIProtocolsContextRoleParityRoutesAndAnthropicAuth(t *testing.T) {
	var (
		lastPath    atomic.Value
		lastXAPIKey atomic.Value
		lastAnthVer atomic.Value
		lastAuthHdr atomic.Value
	)
	smallBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"small","choices":[{"index":0,"message":{"role":"assistant","content":"small"},"finish_reason":"stop"}]}`))
	}))
	defer smallBackend.Close()

	largeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastPath.Store(r.URL.Path)
		lastXAPIKey.Store(r.Header.Get("x-api-key"))
		lastAnthVer.Store(r.Header.Get("anthropic-version"))
		lastAuthHdr.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/messages/count_tokens" {
			_, _ = w.Write([]byte(`{"input_tokens":42}`))
			return
		}
		_, _ = w.Write([]byte(`{"id":"large","type":"message","content":[{"type":"text","text":"ok"}]}`))
	}))
	defer largeBackend.Close()

	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata:   planner.MetadataConfig{Name: "parity-mesh", ClusterID: "parity-01", Environment: "gate1_mock"},
		Network: planner.NetworkConfig{
			Mode:               planner.NetworkLoopbackMock,
			ListenDataPlane:    "127.0.0.1:8080",
			ListenAdmin:        "127.0.0.1:9090",
			ExposeDebugHeaders: true,
			Auth:               &planner.AuthConfig{DataPlaneBearerEnv: "DP_KEY"},
		},
		Routing: planner.RoutingConfig{
			Algorithm:     "strict_priority",
			Weights:       planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			Normalization: planner.NormalizationConfig{EpsilonTieBand: planner.Float64Ptr(0.0), MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95},
		},
		Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(true), OpenCooldownMs: 60000, HalfOpenProbe: planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)}},
		Pools: []planner.PoolConfig{
			{
				PoolID: "p-small", ModelID: "chat-model", Vendor: planner.VendorNVIDIA, Priority: 10, CostTier: planner.CostEconomy,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-small", NodeID: "n1", Endpoint: smallBackend.URL, TelemetryAdapter: planner.AdapterPassiveOnly,
					ServingRole: "unified", MaxContextTokens: 64,
				}},
			},
			{
				PoolID: "p-large", ModelID: "chat-model", Vendor: planner.VendorNVIDIA, Priority: 20, CostTier: planner.CostFlagship,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-large", NodeID: "n1", Endpoint: largeBackend.URL, TelemetryAdapter: planner.AdapterPassiveOnly,
					ServingRole: "unified", MaxContextTokens: 131072, APIKeyEnv: "UPSTREAM_ANTH_KEY",
				}},
			},
			{
				PoolID: "p-embed", ModelID: "embed-model", Vendor: planner.VendorAMD, Priority: 10, CostTier: planner.CostEconomy,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-embed", NodeID: "n2", Endpoint: smallBackend.URL, TelemetryAdapter: planner.AdapterPassiveOnly,
					ServingRole: "unified", MaxContextTokens: 8192,
				}},
			},
		},
		Models: []planner.ModelConfig{
			{ModelID: "chat-model", Aliases: []string{"chat-alias"}, DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p-small", "p-large"}, APIProtocols: []string{"openai_chat", "anthropic_messages"}},
			{ModelID: "embed-model", Aliases: []string{"bge-alias"}, DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p-embed"}, APIProtocols: []string{"openai_embeddings"}},
		},
	}

	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-small", "sl-large", "sl-embed"})
	defer func() { _ = brk.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:   cfg,
		Breakers: brk,
		EnvLookup: func(k string) (string, bool) {
			switch k {
			case "DP_KEY":
				return "client-key-01", true
			case "UPSTREAM_ANTH_KEY":
				return "upstream-anth-secret", true
			default:
				return "", false
			}
		},
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()
	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	// 1. Protocol enforcement: /v1/embeddings on chat-only model -> 400; /v1/chat/completions on embed-only model -> 400.
	doPost := func(path string, body string, headers map[string]string) *http.Response {
		t.Helper()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		r, doErr := srv.Client().Do(req)
		if doErr != nil {
			t.Fatalf("POST %s failed: %v", path, doErr)
		}
		return r
	}

	rBad1 := doPost("/v1/embeddings", `{"model":"chat-model","input":"hello"}`, map[string]string{"Authorization": "Bearer client-key-01"})
	_ = rBad1.Body.Close()
	if rBad1.StatusCode != http.StatusBadRequest {
		t.Fatalf("/v1/embeddings on chat-only model status = %d, want 400", rBad1.StatusCode)
	}

	rBad2 := doPost("/v1/chat/completions", `{"model":"embed-model","messages":[{"role":"user","content":"hi"}]}`, map[string]string{"Authorization": "Bearer client-key-01"})
	_ = rBad2.Body.Close()
	if rBad2.StatusCode != http.StatusBadRequest {
		t.Fatalf("/v1/chat/completions on embed-only model status = %d, want 400", rBad2.StatusCode)
	}

	// 2. MaxContextTokens filtering: large prompt (> 64 est tokens) skips sl-small (priority 10) and routes to sl-large!
	longPrompt := strings.Repeat("context token padding ", 40) // ~880 bytes -> ~220 est tokens > 64
	rLong := doPost("/v1/messages/count_tokens", fmt.Sprintf(`{"model":"chat-model","messages":[{"role":"user","content":%q}]}`, longPrompt), map[string]string{
		"x-api-key": "client-key-01", // Inbound Anthropic x-api-key auth!
	})
	longBody, _ := io.ReadAll(rLong.Body)
	_ = rLong.Body.Close()
	if rLong.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/messages/count_tokens with x-api-key status = %d, want 200 (body=%s)", rLong.StatusCode, string(longBody))
	}
	if got := rLong.Header.Get(HeaderSelectedSlice); got != "sl-large" {
		t.Fatalf("expected sl-large for prompt exceeding sl-small MaxContextTokens=64, got %q", got)
	}
	if p, _ := lastPath.Load().(string); p != "/v1/messages/count_tokens" {
		t.Fatalf("upstream path = %q, want /v1/messages/count_tokens", p)
	}
	if k, _ := lastXAPIKey.Load().(string); k != "upstream-anth-secret" {
		t.Fatalf("expected outbound x-api-key on Anthropic route, got %q", k)
	}
	if v, _ := lastAnthVer.Load().(string); v == "" {
		t.Fatalf("expected outbound anthropic-version header on Anthropic route")
	}
	if a, _ := lastAuthHdr.Load().(string); a != "" {
		t.Fatalf("expected empty Authorization header on Anthropic upstream, got %q", a)
	}

	// 3. GET /v1/models and GET /v1/models/{id}: aliases + health annotation when 100% of embed-model slices are OPEN.
	_ = brk.ForceOpen("sl-embed", "test_100pct_open")

	reqModels, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, srv.URL+"/v1/models", nil)
	reqModels.Header.Set("Authorization", "Bearer client-key-01")
	respModels, err := srv.Client().Do(reqModels)
	if err != nil {
		t.Fatalf("GET /v1/models failed: %v", err)
	}
	modelsRaw, _ := io.ReadAll(respModels.Body)
	_ = respModels.Body.Close()
	var listResp struct {
		Data []struct {
			ID      string   `json:"id"`
			Aliases []string `json:"aliases"`
			Healthy bool     `json:"healthy"`
			Status  string   `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(modelsRaw, &listResp); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	foundEmbed := false
	for _, item := range listResp.Data {
		if item.ID == "embed-model" {
			foundEmbed = true
			if item.Healthy || item.Status != "unavailable" || len(item.Aliases) != 1 || item.Aliases[0] != "bge-alias" {
				t.Fatalf("unexpected embed-model annotation: %+v", item)
			}
		}
	}
	if !foundEmbed {
		t.Fatalf("embed-model missing from /v1/models list")
	}

	// GET /v1/models/{id} resolves alias cleanly.
	reqOne, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, srv.URL+"/v1/models/chat-alias", nil)
	reqOne.Header.Set("Authorization", "Bearer client-key-01")
	respOne, err := srv.Client().Do(reqOne)
	if err != nil {
		t.Fatalf("GET /v1/models/chat-alias failed: %v", err)
	}
	oneRaw, _ := io.ReadAll(respOne.Body)
	_ = respOne.Body.Close()
	if respOne.StatusCode != http.StatusOK || !strings.Contains(string(oneRaw), `"chat-model"`) {
		t.Fatalf("GET /v1/models/chat-alias = %d (%s), want 200 resolving to chat-model", respOne.StatusCode, string(oneRaw))
	}
}

func TestRouter_AdminFailClosedCanaryPinCleanupAndPrometheusCounters(t *testing.T) {
	t.Run("non_loopback_admin_without_auth_fails_closed", func(t *testing.T) {
		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "fail-closed-admin", ClusterID: "fc-01", Environment: "gate1_mock"},
			Network: planner.NetworkConfig{
				Mode:              planner.NetworkTailscale,
				ListenDataPlane:   "100.64.0.10:8080",
				ListenAdmin:       "100.64.0.10:9090",
				AllowPrivateAdmin: true,
				Auth:              nil,
			},
			Telemetry: planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		}
		rt, err := NewRouter(Dependencies{Config: cfg})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		adminSrv := httptest.NewServer(rt.AdminHandler())
		defer adminSrv.Close()

		for _, tc := range []struct{ method, path string }{
			{http.MethodGet, "/metrics"},
			{http.MethodGet, "/admin/v1/state"},
			{http.MethodPost, "/admin/v1/drain"},
			{http.MethodPost, "/admin/v1/reload"},
		} {
			req, _ := http.NewRequestWithContext(t.Context(), tc.method, adminSrv.URL+tc.path, nil)
			resp, reqErr := adminSrv.Client().Do(req)
			if reqErr != nil {
				t.Fatalf("%s %s failed: %v", tc.method, tc.path, reqErr)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusUnauthorized {
				t.Fatalf("non-loopback admin without auth %s %s = %d, want fail-closed 401", tc.method, tc.path, resp.StatusCode)
			}
		}
	})

	t.Run("canary_attribution_cleared_when_vendor_pin_excludes_canary_pool_and_prom_counters_monotonic", func(t *testing.T) {
		amdSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"id":"amd-1","choices":[{"index":0,"message":{"role":"assistant","content":"from-amd"},"finish_reason":"stop"}]}`))
		}))
		defer amdSrv.Close()

		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "canary-pin-test", ClusterID: "cp-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090", ExposeDebugHeaders: true},
			Routing:    planner.RoutingConfig{Algorithm: "composite_kv_queue_cost", TrustInternalRoutingHeaders: true, Weights: planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}},
			Telemetry:  planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:        planner.BoolPtr(true),
				OpenCooldownMs: 1000,
				HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			},
			Canary: planner.CanaryConfig{
				Enabled: true,
				Experiments: []planner.CanaryExperimentConfig{{
					ExperimentID: "exp-nv", Enabled: planner.BoolPtr(true), ModelID: "m",
					BaselinePoolID: "p-nv-base", CanaryPoolID: "p-nv-surg",
					Mode: planner.CanarySplit, TrafficSplitPct: 100,
				}},
			},
			Pools: []planner.PoolConfig{
				{PoolID: "p-nv-base", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10, PatchMode: planner.PatchVanilla, Slices: []planner.SliceConfig{{SliceID: "sl-nv-base", NodeID: "n1", Endpoint: amdSrv.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p-nv-surg", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 20, PatchMode: planner.PatchSurgical, Slices: []planner.SliceConfig{{SliceID: "sl-nv-surg", NodeID: "n1", Endpoint: amdSrv.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p-amd", ModelID: "m", Vendor: planner.VendorAMD, Priority: 30, PatchMode: planner.PatchVanilla, Slices: []planner.SliceConfig{{SliceID: "sl-amd", NodeID: "n2", Endpoint: amdSrv.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
			},
			Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p-nv-base", "p-nv-surg", "p-amd"}}},
		}

		brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-nv-base", "sl-nv-surg", "sl-amd"})
		defer func() { _ = brk.Close() }()
		cny := canary.NewController(cfg.Canary)
		defer func() { _ = cny.Close() }()

		rt, err := NewRouter(Dependencies{Config: cfg, Breakers: brk, Canaries: cny})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()
		adminSrv := httptest.NewServer(rt.AdminHandler())
		defer adminSrv.Close()

		// Pin vendor to AMD (outside NVIDIA canary pools) -> must NOT record samples into exp-nv!
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m","stream":false,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(HeaderVendorPin, "amd")
		resp, err := dataSrv.Client().Do(req)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK || resp.Header.Get(HeaderSelectedSlice) != "sl-amd" {
			t.Fatalf("unexpected response: status=%d slice=%q", resp.StatusCode, resp.Header.Get(HeaderSelectedSlice))
		}
		if role := resp.Header.Get(HeaderCanaryRole); role != "" {
			t.Fatalf("expected empty X-MagicBox-Canary-Role for out-of-band vendor pin, got %q", role)
		}
		if st, _ := cny.Status("exp-nv"); st.CanarySamples != 0 || st.BaselineSamples != 0 {
			t.Fatalf("out-of-band vendor pin polluted canary metrics: %+v", st)
		}

		// Trip and reset sl-nv-base, then inspect Prometheus /metrics contract.
		_ = brk.ForceOpen("sl-nv-base", "test_trip")
		_ = brk.Reset("sl-nv-base")

		mReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/metrics", nil)
		mResp, err := adminSrv.Client().Do(mReq)
		if err != nil {
			t.Fatalf("GET /metrics failed: %v", err)
		}
		mRaw, _ := io.ReadAll(mResp.Body)
		_ = mResp.Body.Close()
		mText := string(mRaw)

		// Verify strict Prometheus counter contract (no mutable state label on counters; separate state gauges).
		for _, want := range []string{
			`magic_box_mesh_slice_breaker_trips_total{slice_id="sl-nv-base"} 1`,
			`magic_box_mesh_slice_breaker_state{slice_id="sl-nv-base",state="CLOSED"} 1`,
			`magic_box_mesh_canary_shadow_dispatched_total{experiment_id="exp-nv"} 0`,
			`magic_box_mesh_canary_shadow_dropped_total{experiment_id="exp-nv"} 0`,
			`magic_box_mesh_canary_shadow_panics_total{experiment_id="exp-nv"} 0`,
			`magic_box_mesh_canary_state{experiment_id="exp-nv",state="ACTIVE"} 1`,
		} {
			if !strings.Contains(mText, want) {
				t.Fatalf("/metrics missing expected series %q in:\n%s", want, mText)
			}
		}
		for _, forbidden := range []string{
			`magic_box_mesh_slice_breaker_trips_total{slice_id="sl-nv-base",state=`,
			`magic_box_mesh_canary_shadow_dispatched_total{experiment_id="exp-nv",state=`,
		} {
			if strings.Contains(mText, forbidden) {
				t.Fatalf("/metrics counter must NOT carry mutable state label %q", forbidden)
			}
		}
	})
}

func TestPrefixIndex_LookupMonotonicTTLAndUTF8SafeTruncation(t *testing.T) {
	t.Run("lookup_refreshes_lastSeen_so_sweepExpired_never_strands_entries", func(t *testing.T) {
		curTime := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		idx := NewShardedPrefixIndexWithSeed(128, 256, 1, 1024, 100*time.Second, func() time.Time { return curTime }, []byte("lru-ttl"))
		defer func() { _ = idx.Close() }()

		// Put two distinct keys into the SAME shard (k[0] == 0).
		keyA := BlockHash{0, 1}
		keyB := BlockHash{0, 2}

		idx.Record("sl-1", []BlockHash{keyA}) // t=0
		curTime = curTime.Add(50 * time.Second)
		idx.Record("sl-1", []BlockHash{keyB}) // t=50

		// Lookup keyA at t=80 -> updates keyA.lastSeen=80 and moves keyA to front (list: [A(80), B(50)]).
		curTime = curTime.Add(30 * time.Second)
		_ = idx.Lookup([]BlockHash{keyA}, []string{"sl-1"})

		// At t=160 (TTL=100): B(50) is expired (160-50=110>100), A(80) is fresh (160-80=80<=100).
		curTime = curTime.Add(80 * time.Second)
		idx.sweepExpired()
		if sz := idx.Size(); sz != 1 {
			t.Fatalf("expected 1 entry (keyA) after sweeping expired keyB, got %d", sz)
		}

		// At t=190: A(80) is also expired (190-80=110>100) -> sweepExpired must reach 0 (nothing stranded!).
		curTime = curTime.Add(30 * time.Second)
		idx.sweepExpired()
		if sz := idx.Size(); sz != 0 {
			t.Fatalf("expected 0 entries after TTL expiry, got %d stranded", sz)
		}
	})

	t.Run("utf8_vietnamese_and_cjk_truncation_never_splits_runes", func(t *testing.T) {
		samples := []string{
			"Xin chào thế giới tiếng Việt kiểm thử tiền tố bộ nhớ đệm KV-cache không cắt giữa ký tự",
			"日本語テスト中国語プレフィックスキャッシュ境界チェック😀🚀✨",
		}
		for _, text := range samples {
			for limit := 1; limit <= 80; limit++ {
				bw := newBoundedBuf(limit)
				writeQuotedJSONString(bw, text)
				if !utf8.Valid(bw.buf) {
					t.Fatalf("limit=%d produced invalid UTF-8 bytes: %x", limit, bw.buf)
				}
				if strings.ContainsRune(string(bw.buf), utf8.RuneError) {
					t.Fatalf("limit=%d produced UTF-8 replacement rune U+FFFD in %q", limit, string(bw.buf))
				}
			}
		}
	})
}

func TestRouter_SlowBodyDoSReturns408(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer backend.Close()

	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata:   planner.MetadataConfig{Name: "slow-body", ClusterID: "sb-01", Environment: "gate1_mock"},
		Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
		Routing:    planner.RoutingConfig{Algorithm: "composite_kv_queue_cost", Weights: planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}},
		Telemetry:  planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		Pools: []planner.PoolConfig{{
			PoolID: "p1", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10,
			Slices: []planner.SliceConfig{{SliceID: "sl-1", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly}},
		}},
		Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p1"}}},
	}

	rtIface, err := NewRouter(Dependencies{Config: cfg})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	rt := rtIface.(*meshRouter)
	rt.bodyReadTimeoutOverride = 80 * time.Millisecond
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	pr, pw := io.Pipe()
	go func() {
		_, _ = pw.Write([]byte(`{"model":"m","messages":[{"role":"user","content":"`))
		time.Sleep(300 * time.Millisecond)
		_ = pw.Close()
	}()

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", pr)
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("slow-body request returned transport err: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestTimeout {
		t.Fatalf("slow-body DoS status = %d, want 408 Request Timeout", resp.StatusCode)
	}
}
