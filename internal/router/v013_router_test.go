// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

func TestV013_TenantNamespacedPrefixIsolationAndTrustBoundary(t *testing.T) {
	idx := NewShardedPrefixIndexWithSeed(64, 64, 1, 1024, 5*time.Minute, time.Now, []byte("v013-tenant-seed"))
	defer func() { _ = idx.Close() }()

	body := []byte(`{"model":"m1","messages":[{"role":"system","content":"` + strings.Repeat("shared agent prompt block ", 16) + `"},{"role":"user","content":"hello"}]}`)

	keysDefault := idx.ExtractKeys("chat", "m1", body)
	keysEmpty := idx.ExtractKeysWithNamespace("", "chat", "m1", body)
	keysA := idx.ExtractKeysWithNamespace("tenant-a", "chat", "m1", body)
	keysB := idx.ExtractKeysWithNamespace("tenant-b", "chat", "m1", body)

	if len(keysDefault) == 0 || !slices.Equal(keysDefault, keysEmpty) {
		t.Fatalf("ExtractKeys must match ExtractKeysWithNamespace(\"\", ...): len=%d", len(keysDefault))
	}
	if len(keysA) != len(keysB) || len(keysA) == 0 {
		t.Fatalf("expected non-empty equal-length chains for tenants A and B")
	}
	for i := range keysA {
		if keysA[i] == keysB[i] || keysA[i] == keysDefault[i] || keysB[i] == keysDefault[i] {
			t.Fatalf("block %d collided across tenant namespaces", i)
		}
	}

	// End-to-end verification: tenant-a warm prefix on sl-a must NOT bias tenant-b.
	idx.Record("sl-a", keysA)
	if sc := idx.Lookup(keysA, []string{"sl-a", "sl-b"}); sc["sl-a"] != 1.0 || sc["sl-b"] != 0.0 {
		t.Fatalf("expected tenant-a warm hit on sl-a, got %+v", sc)
	}
	if sc := idx.Lookup(keysB, []string{"sl-a", "sl-b"}); sc["sl-a"] != 0.0 || sc["sl-b"] != 0.0 {
		t.Fatalf("expected tenant-b completely isolated from tenant-a cache, got %+v", sc)
	}
}

func TestV013_PrefillTokenAdmissionAndTTFTRelease(t *testing.T) {
	t.Run("scorer_soft_cap_penalty_and_hard_cap_rejection", func(t *testing.T) {
		now := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
		c1 := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p1", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-1", MaxQueueRef: 16, PrefillTokensSoftCap: 2000, MaxPrefillTokensInFlight: 4000},
		}
		c2 := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p2", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-2", MaxQueueRef: 16, PrefillTokensSoftCap: 2000, MaxPrefillTokensInFlight: 4000},
		}

		ms := newFakeMetricsStore()
		ms.Set("sl-1", telemetry.SliceMetricsSnapshot{SliceID: "sl-1", Fresh: true, ScrapeOK: true}, 0, true)
		ms.Set("sl-2", telemetry.SliceMetricsSnapshot{SliceID: "sl-2", Fresh: true, ScrapeOK: true}, 0, true)
		ms.AddPrefillTokensInFlight("sl-1", 2500)

		weights := planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}
		norm := planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95}

		// With est=500: sl-1 projected=3000 (>= soft 2000, <= hard 4000) -> penalized below sl-2.
		evalSoft := scoreCandidatesWithOptions([]Candidate{c1, c2}, nil, ms, weights, norm, now, scoreOptions{estPrefillToks: 500})
		if len(evalSoft.scored) != 2 || evalSoft.scored[0].Candidate.Slice.SliceID != "sl-2" {
			t.Fatalf("expected sl-2 ranked ahead of soft-capped sl-1, got %+v", evalSoft.scored)
		}
		if evalSoft.scored[1].NormQueueDepth <= 0 {
			t.Fatalf("expected positive soft-cap prefill penalty on sl-1, got %+v", evalSoft.scored[1])
		}

		// With est=2000: sl-1 projected=4500 (> hard 4000) -> hard-capped with prefill_token_hard_cap.
		evalHard := scoreCandidatesWithOptions([]Candidate{c1, c2}, nil, ms, weights, norm, now, scoreOptions{estPrefillToks: 2000})
		if len(evalHard.scored) != 1 || evalHard.scored[0].Candidate.Slice.SliceID != "sl-2" {
			t.Fatalf("expected sl-1 excluded at prefill hard cap, got scored=%+v", evalHard.scored)
		}
		if len(evalHard.saturated) != 1 || !evalHard.saturated[0].HardCapped || evalHard.saturated[0].RejectReason != "prefill_token_hard_cap" {
			t.Fatalf("expected sl-1 saturated with rejectReason=prefill_token_hard_cap, got %+v", evalHard.saturated)
		}
	})

	t.Run("releases_prefill_tokens_on_ttft_while_decode_streams", func(t *testing.T) {
		req1Entered := make(chan struct{})
		allowTTFT := make(chan struct{})
		allowFinishDecode := make(chan struct{})
		var reqNum atomic.Int32

		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := reqNum.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl, _ := w.(http.Flusher)

			if n == 1 {
				close(req1Entered)
				select {
				case <-allowTTFT:
				case <-r.Context().Done():
					return
				}
				_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok1\"},\"finish_reason\":null}]}\n\n")
				if fl != nil {
					fl.Flush()
				}
				// Hold decode stream open until test verifies prefill tokens were released on TTFT!
				select {
				case <-allowFinishDecode:
				case <-r.Context().Done():
					return
				}
				_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				if fl != nil {
					fl.Flush()
				}
				return
			}

			_, _ = fmt.Fprint(w, "data: {\"id\":\"ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"fast\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			if fl != nil {
				fl.Flush()
			}
		}))
		defer backend.Close()

		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "prefill-ttft", ClusterID: "pf-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm: "composite_kv_queue_cost",
				Weights:   planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				Normalization: planner.NormalizationConfig{
					MaxQueueRef:              16,
					KVSoftCap:                0.80,
					KVHardCap:                0.95,
					MaxPrefillTokensInFlight: 1500,
					FailFastOnAllSaturated:   true,
				},
			},
			Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(false)},
			Pools: []planner.PoolConfig{{
				PoolID: "p1", ModelID: "m1", Vendor: planner.VendorNVIDIA, Priority: 10,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-pf", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly,
				}},
			}},
			Models: []planner.ModelConfig{{ModelID: "m1", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}}},
		}

		ms := newFakeMetricsStore()
		ms.Set("sl-pf", telemetry.SliceMetricsSnapshot{SliceID: "sl-pf", Fresh: true, ScrapeOK: true}, 0, true)

		rt, err := NewRouter(Dependencies{Config: cfg, Metrics: ms})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		// Prompt ~4000 bytes -> ~1000 estimated prefill tokens (cap=1500 allows 1 in prefill, rejects 2nd!).
		largePrompt := strings.Repeat("word ", 800)
		payload := fmt.Sprintf(`{"model":"m1","stream":true,"messages":[{"role":"user","content":%q}]}`, largePrompt)

		var wg sync.WaitGroup
		req1Done := make(chan int, 1)
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(payload))
			req.Header.Set("Content-Type", "application/json")
			resp, reqErr := dataSrv.Client().Do(req)
			if reqErr != nil {
				req1Done <- 0
				return
			}
			_, _ = io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			req1Done <- resp.StatusCode
		}()

		<-req1Entered
		if pf := ms.LocalPrefillTokensInFlight("sl-pf"); pf <= 900 {
			t.Fatalf("expected reserved prefill tokens > 900 while waiting for TTFT, got %d", pf)
		}

		// Request 2 while Request 1 is still in prefill -> MUST shed with HTTP 429!
		req2, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(payload))
		req2.Header.Set("Content-Type", "application/json")
		resp2, err := dataSrv.Client().Do(req2)
		if err != nil {
			t.Fatalf("req2 failed: %v", err)
		}
		_ = resp2.Body.Close()
		if resp2.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("req2 during req1 prefill status = %d, want 429", resp2.StatusCode)
		}

		// Release TTFT on Request 1 (while keeping decode stream open): prefill tokens MUST drop to 0 immediately!
		close(allowTTFT)
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) && ms.LocalPrefillTokensInFlight("sl-pf") != 0 {
			time.Sleep(10 * time.Millisecond)
		}
		if pf := ms.LocalPrefillTokensInFlight("sl-pf"); pf != 0 {
			t.Fatalf("prefill tokens not released on TTFT while decode open: got %d, want 0", pf)
		}
		if inF := ms.LocalInFlight("sl-pf"); inF != 1 {
			t.Fatalf("LocalInFlight during open decode stream = %d, want 1", inF)
		}

		// Request 3 while Request 1 is STILL decoding -> MUST succeed with HTTP 200!
		req3, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(payload))
		req3.Header.Set("Content-Type", "application/json")
		resp3, err := dataSrv.Client().Do(req3)
		if err != nil {
			t.Fatalf("req3 failed: %v", err)
		}
		_, _ = io.ReadAll(resp3.Body)
		_ = resp3.Body.Close()
		if resp3.StatusCode != http.StatusOK {
			t.Fatalf("req3 after req1 TTFT release status = %d, want 200", resp3.StatusCode)
		}

		close(allowFinishDecode)
		if code1 := <-req1Done; code1 != http.StatusOK {
			t.Fatalf("req1 final status = %d, want 200", code1)
		}
		wg.Wait()
		if ms.LocalPrefillTokensInFlight("sl-pf") != 0 || ms.LocalInFlight("sl-pf") != 0 {
			t.Fatalf("leaked counters after completion: prefill=%d inFlight=%d",
				ms.LocalPrefillTokensInFlight("sl-pf"), ms.LocalInFlight("sl-pf"))
		}
	})

	t.Run("concurrent_prefill_admission_never_races_past_hard_cap", func(t *testing.T) {
		var maxObservedPrefill atomic.Int64
		ms := newFakeMetricsStore()
		ms.Set("sl-race", telemetry.SliceMetricsSnapshot{SliceID: "sl-race", Fresh: true, ScrapeOK: true}, 0, true)

		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			cur := ms.LocalPrefillTokensInFlight("sl-race")
			for {
				prev := maxObservedPrefill.Load()
				if cur <= prev || maxObservedPrefill.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(15 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
		}))
		defer backend.Close()

		const hardCap = 2200
		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "pf-race", ClusterID: "pfr-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm: "composite_kv_queue_cost",
				Weights:   planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				Normalization: planner.NormalizationConfig{
					MaxQueueRef:              64,
					KVSoftCap:                0.80,
					KVHardCap:                0.95,
					MaxPrefillTokensInFlight: hardCap,
					FailFastOnAllSaturated:   true,
				},
			},
			Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(false)},
			Pools: []planner.PoolConfig{{
				PoolID: "p1", ModelID: "m1", Vendor: planner.VendorNVIDIA, Priority: 10,
				Slices: []planner.SliceConfig{{SliceID: "sl-race", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly}},
			}},
			Models: []planner.ModelConfig{{ModelID: "m1", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}}},
		}

		rt, err := NewRouter(Dependencies{Config: cfg, Metrics: ms})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		// ~1000 tokens per request, hardCap=2200 -> at most 2 concurrent prefill requests!
		payload := fmt.Sprintf(`{"model":"m1","stream":false,"messages":[{"role":"user","content":%q}]}`, strings.Repeat("word ", 800))
		var wg sync.WaitGroup
		var okCnt, shedCnt atomic.Int32
		for range 16 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(payload))
				req.Header.Set("Content-Type", "application/json")
				resp, reqErr := dataSrv.Client().Do(req)
				if reqErr != nil {
					return
				}
				_, _ = io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				switch resp.StatusCode {
				case http.StatusOK:
					okCnt.Add(1)
				case http.StatusTooManyRequests:
					shedCnt.Add(1)
				}
			}()
		}
		wg.Wait()

		if maxObs := maxObservedPrefill.Load(); maxObs > hardCap {
			t.Fatalf("concurrent prefill admission raced past hardCap: observed=%d > hardCap=%d", maxObs, hardCap)
		}
		if okCnt.Load() == 0 || shedCnt.Load() == 0 {
			t.Fatalf("expected mix of 200 OK and 429 shedding under burst, got ok=%d shed429=%d", okCnt.Load(), shedCnt.Load())
		}
		if ms.LocalPrefillTokensInFlight("sl-race") != 0 {
			t.Fatalf("prefill tokens leaked after burst: %d", ms.LocalPrefillTokensInFlight("sl-race"))
		}
	})
}

func TestV013_PriorityLanesQoSSheddingAndTrustBoundary(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer backend.Close()

	makeRouter := func(trustHeaders bool) (Router, *fakeMetricsStore, *httptest.Server, *httptest.Server) {
		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "prio-lanes", ClusterID: "pl-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm:                   "composite_kv_queue_cost",
				Weights:                     planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				TrustInternalRoutingHeaders: trustHeaders,
				PriorityLanes:               &planner.PriorityLanesConfig{Enabled: true},
				Normalization: planner.NormalizationConfig{
					MaxQueueRef: 16,
					KVSoftCap:   0.80,
					KVHardCap:   0.95,
				},
			},
			Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(true)},
			CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(false)},
			Pools: []planner.PoolConfig{{
				PoolID: "p1", ModelID: "m1", Vendor: planner.VendorNVIDIA, Priority: 10,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-1", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterSGLang,
				}},
			}},
			Models: []planner.ModelConfig{{ModelID: "m1", DefaultSLATier: planner.SLABatch, PoolIDs: []string{"p1"}}},
		}
		ms := newFakeMetricsStore()
		// KV=0.80: batch cap=0.95*0.75=0.7125 (shed 429!), standard cap=0.95*0.90=0.855 (200 OK), realtime cap=0.95 (200 OK).
		ms.Set("sl-1", telemetry.SliceMetricsSnapshot{
			SliceID: "sl-1", KVUsage: 0.80, HasKVUsage: true, Fresh: true, ScrapeOK: true,
		}, 0, true)

		rt, err := NewRouter(Dependencies{Config: cfg, Metrics: ms})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		rt.MarkReady()
		return rt, ms, httptest.NewServer(rt.DataHandler()), httptest.NewServer(rt.AdminHandler())
	}

	rt, ms, dataSrv, adminSrv := makeRouter(true)
	defer func() { _ = rt.Close() }()
	defer dataSrv.Close()
	defer adminSrv.Close()

	sendWithSLA := func(srv *httptest.Server, sla string) int {
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"m1","stream":false,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Content-Type", "application/json")
		if sla != "" {
			req.Header.Set(HeaderSLATier, sla)
		}
		resp, err := srv.Client().Do(req)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		_ = resp.Body.Close()
		return resp.StatusCode
	}

	if code := sendWithSLA(dataSrv, "batch"); code != http.StatusTooManyRequests {
		t.Fatalf("batch at KV=0.80 status = %d, want 429", code)
	}
	if code := sendWithSLA(dataSrv, "standard"); code != http.StatusOK {
		t.Fatalf("standard at KV=0.80 status = %d, want 200", code)
	}
	if code := sendWithSLA(dataSrv, "realtime"); code != http.StatusOK {
		t.Fatalf("realtime at KV=0.80 status = %d, want 200", code)
	}

	// Raise KV to 0.88: standard (0.855) now sheds 429, realtime (0.95) still passes 200!
	ms.Set("sl-1", telemetry.SliceMetricsSnapshot{
		SliceID: "sl-1", KVUsage: 0.88, HasKVUsage: true, Fresh: true, ScrapeOK: true,
	}, 0, true)
	if code := sendWithSLA(dataSrv, "standard"); code != http.StatusTooManyRequests {
		t.Fatalf("standard at KV=0.88 status = %d, want 429", code)
	}
	if code := sendWithSLA(dataSrv, "realtime"); code != http.StatusOK {
		t.Fatalf("realtime at KV=0.88 status = %d, want 200", code)
	}

	// Check Prometheus lane counters.
	mReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/metrics", nil)
	mResp, err := adminSrv.Client().Do(mReq)
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	mRaw, _ := io.ReadAll(mResp.Body)
	_ = mResp.Body.Close()
	mText := string(mRaw)
	for _, want := range []string{
		`magic_box_mesh_priority_shed_429_total{lane="batch"} 1`,
		`magic_box_mesh_priority_shed_429_total{lane="standard"} 1`,
		`magic_box_mesh_priority_shed_429_total{lane="realtime"} 0`,
	} {
		if !strings.Contains(mText, want) {
			t.Fatalf("/metrics missing %q:\n%s", want, mText)
		}
	}

	// Trust boundary check: trust_internal_routing_headers=false ignores spoofed X-MagicBox-SLA: realtime.
	rtUntrusted, _, dataUntrusted, adminUntrusted := makeRouter(false)
	defer func() { _ = rtUntrusted.Close() }()
	defer dataUntrusted.Close()
	defer adminUntrusted.Close()
	if code := sendWithSLA(dataUntrusted, "realtime"); code != http.StatusTooManyRequests {
		t.Fatalf("untrusted spoofed realtime header bypassed batch default cap: status=%d want 429", code)
	}
}

func TestV013_ControlledFallbackModelsStrictHeaderAndDepthLimit(t *testing.T) {
	var seenModelMu sync.Mutex
	var seenModels []string

	makeModelBackend := func(statusCode int) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			var payload struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(raw, &payload)
			seenModelMu.Lock()
			seenModels = append(seenModels, payload.Model)
			seenModelMu.Unlock()

			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(statusCode)
			if statusCode == http.StatusOK {
				_, _ = fmt.Fprintf(w, `{"id":"ok","model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`, payload.Model)
				return
			}
			_, _ = w.Write([]byte(`{"error":{"type":"invalid_request_error","message":"bad prompt"}}`))
		}))
	}

	srv0BadReq := makeModelBackend(http.StatusBadRequest)
	defer srv0BadReq.Close()
	srvOK := makeModelBackend(http.StatusOK)
	defer srvOK.Close()

	buildCfg := func(exposeDebug bool) *planner.MeshConfig {
		return &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "fb-test", ClusterID: "fb-01", Environment: "gate1_mock"},
			Network: planner.NetworkConfig{
				Mode:               planner.NetworkLoopbackMock,
				ListenDataPlane:    "127.0.0.1:8080",
				ListenAdmin:        "127.0.0.1:9090",
				ExposeDebugHeaders: exposeDebug,
			},
			Routing: planner.RoutingConfig{
				Algorithm:                   "composite_kv_queue_cost",
				Weights:                     planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				AllowModelFallback:          true,
				TrustInternalRoutingHeaders: true,
				Normalization:               planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95},
			},
			Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(true), OpenCooldownMs: 60000, HalfOpenProbe: planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)}},
			Pools: []planner.PoolConfig{
				{PoolID: "p0", ModelID: "m0", UpstreamModelID: "up-m0", Vendor: planner.VendorNVIDIA, Priority: 10,
					Slices: []planner.SliceConfig{{SliceID: "sl-0", NodeID: "n1", Endpoint: srv0BadReq.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p1", ModelID: "m1", UpstreamModelID: "up-m1", Vendor: planner.VendorNVIDIA, Priority: 10,
					Slices: []planner.SliceConfig{{SliceID: "sl-1", NodeID: "n1", Endpoint: srvOK.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p2", ModelID: "m2", UpstreamModelID: "up-m2", Vendor: planner.VendorNVIDIA, Priority: 10,
					Slices: []planner.SliceConfig{{SliceID: "sl-2", NodeID: "n1", Endpoint: srvOK.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p3", ModelID: "m3", UpstreamModelID: "up-m3", Vendor: planner.VendorNVIDIA, Priority: 10,
					Slices: []planner.SliceConfig{{SliceID: "sl-3", NodeID: "n1", Endpoint: srvOK.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
				{PoolID: "p4", ModelID: "m4", UpstreamModelID: "up-m4", Vendor: planner.VendorNVIDIA, Priority: 10,
					Slices: []planner.SliceConfig{{SliceID: "sl-4", NodeID: "n1", Endpoint: srvOK.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
			},
			Models: []planner.ModelConfig{
				{ModelID: "m0", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p0"}, FallbackModels: []string{"m1"}},
				{ModelID: "m1", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}, FallbackModels: []string{"m2"}},
				{ModelID: "m2", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p2"}, FallbackModels: []string{"m3"}},
				{ModelID: "m3", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p3"}, FallbackModels: []string{"m4"}},
				{ModelID: "m4", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p4"}, FallbackModels: []string{"m0"}}, // Deliberate cycle in struct to prove runtime loop-safety!
			},
		}
	}

	cfg := buildCfg(true)
	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-0", "sl-1", "sl-2", "sl-3", "sl-4"})
	defer func() { _ = brk.Close() }()

	rt, err := NewRouter(Dependencies{Config: cfg, Breakers: brk})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()

	post := func(model string, strict bool) (int, http.Header) {
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(fmt.Sprintf(`{"model":%q,"stream":false,"messages":[{"role":"user","content":"hi"}]}`, model)))
		req.Header.Set("Content-Type", "application/json")
		if strict {
			req.Header.Set(HeaderStrictModel, "true")
		}
		resp, reqErr := dataSrv.Client().Do(req)
		if reqErr != nil {
			t.Fatalf("POST failed: %v", reqErr)
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode, resp.Header.Clone()
	}

	// 1. Upstream 400 on m0 MUST NOT trigger fallback -> returns 400 directly!
	if code, hdr := post("m0", false); code != http.StatusBadRequest || hdr.Get(HeaderFallbackModel) != "" {
		t.Fatalf("upstream 400 triggered fallback unexpectedly: code=%d hdr=%q", code, hdr.Get(HeaderFallbackModel))
	}

	// 2. Trip sl-0 OPEN -> m0 falls back to m1, rewrites JSON "model" to "up-m1", sets X-MagicBox-Fallback-Model!
	if err := brk.ForceOpen("sl-0", "open_test"); err != nil {
		t.Fatalf("ForceOpen sl-0: %v", err)
	}
	code, hdr := post("m0", false)
	if code != http.StatusOK || hdr.Get(HeaderFallbackModel) != "m1" {
		t.Fatalf("expected fallback to m1 with debug header, got code=%d hdr=%q", code, hdr.Get(HeaderFallbackModel))
	}
	seenModelMu.Lock()
	lastSeen := seenModels[len(seenModels)-1]
	seenModelMu.Unlock()
	if lastSeen != "up-m1" {
		t.Fatalf("fallback JSON model rewrite = %q, want %q", lastSeen, "up-m1")
	}
	if rt.Stats().ModelFallbacks != 1 {
		t.Fatalf("ModelFallbacks = %d, want 1", rt.Stats().ModelFallbacks)
	}

	// 3. X-MagicBox-Strict-Model: true blocks fallback -> returns 503!
	if codeStrict, _ := post("m0", true); codeStrict != http.StatusServiceUnavailable {
		t.Fatalf("strict model fallback status = %d, want 503", codeStrict)
	}

	// 4. Depth 3 succeeds (sl-0, sl-1, sl-2 OPEN -> routes to m3 at depth 3).
	_ = brk.ForceOpen("sl-1", "open")
	_ = brk.ForceOpen("sl-2", "open")
	if codeD3, hdrD3 := post("m0", false); codeD3 != http.StatusOK || hdrD3.Get(HeaderFallbackModel) != "m3" {
		t.Fatalf("expected depth-3 fallback to m3, got code=%d hdr=%q", codeD3, hdrD3.Get(HeaderFallbackModel))
	}

	// 5. Depth 4 blocked (sl-3 also OPEN -> m4 is at depth 4 > max 3 -> MUST return 503!).
	_ = brk.ForceOpen("sl-3", "open")
	if codeD4, _ := post("m0", false); codeD4 != http.StatusServiceUnavailable {
		t.Fatalf("expected depth-4 fallback blocked with 503, got %d", codeD4)
	}

	// 6. When expose_debug_headers: false, X-MagicBox-Fallback-Model MUST NOT be leaked.
	cfgNoDebug := buildCfg(false)
	brk2 := breaker.NewManager(cfgNoDebug.CircuitBreaker, []string{"sl-0", "sl-1", "sl-2", "sl-3", "sl-4"})
	defer func() { _ = brk2.Close() }()
	_ = brk2.ForceOpen("sl-0", "open")
	rt2, _ := NewRouter(Dependencies{Config: cfgNoDebug, Breakers: brk2})
	defer func() { _ = rt2.Close() }()
	rt2.MarkReady()
	srvNoDebug := httptest.NewServer(rt2.DataHandler())
	defer srvNoDebug.Close()
	reqND, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srvNoDebug.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"m0","stream":false,"messages":[{"role":"user","content":"hi"}]}`))
	reqND.Header.Set("Content-Type", "application/json")
	respND, err := srvNoDebug.Client().Do(reqND)
	if err != nil {
		t.Fatalf("POST no-debug failed: %v", err)
	}
	_ = respND.Body.Close()
	if respND.StatusCode != http.StatusOK || respND.Header.Get(HeaderFallbackModel) != "" {
		t.Fatalf("expose_debug_headers=false leaked X-MagicBox-Fallback-Model=%q (status=%d)",
			respND.Header.Get(HeaderFallbackModel), respND.StatusCode)
	}
}

func TestV013_ResidencyAdminLifecycle409GuardAuthAndMetrics(t *testing.T) {
	streamStarted := make(chan struct{})
	releaseStream := make(chan struct{})
	var backendHits atomic.Int32

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := backendHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok\"},\"finish_reason\":null}]}\n\n")
		if fl != nil {
			fl.Flush()
		}
		if n == 1 {
			close(streamStarted)
			select {
			case <-releaseStream:
			case <-r.Context().Done():
				return
			}
		}
		_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"end\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
	}))
	defer backend.Close()

	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata:   planner.MetadataConfig{Name: "residency-test", ClusterID: "res-01", Environment: "gate1_mock"},
		Network: planner.NetworkConfig{
			Mode:            planner.NetworkLoopbackMock,
			ListenDataPlane: "127.0.0.1:8080",
			ListenAdmin:     "127.0.0.1:9090",
			Auth:            &planner.AuthConfig{AdminAPIKeyEnv: "TEST_ADMIN_KEY"},
		},
		Routing:        planner.RoutingConfig{Algorithm: "composite_kv_queue_cost", Weights: planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}},
		Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(true), OpenCooldownMs: 60000, HalfOpenProbe: planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)}},
		Pools: []planner.PoolConfig{{
			PoolID: "p1", ModelID: "m1", Vendor: planner.VendorNVIDIA, Priority: 10,
			Slices: []planner.SliceConfig{
				{SliceID: "sl-1", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly, ResidencyPolicy: planner.ResidencyActive},
				{SliceID: "sl-standby", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly, ResidencyPolicy: planner.ResidencyWarmStandbyL1},
			},
		}},
		Models: []planner.ModelConfig{{ModelID: "m1", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}}},
	}

	ms := newFakeMetricsStore()
	ms.Set("sl-1", telemetry.SliceMetricsSnapshot{SliceID: "sl-1", Fresh: true, ScrapeOK: true}, 0, true)
	ms.Set("sl-standby", telemetry.SliceMetricsSnapshot{SliceID: "sl-standby", Fresh: true, ScrapeOK: true}, 0, true)

	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-1", "sl-standby"})
	defer func() { _ = brk.Close() }()
	prefixIdx := NewShardedPrefixIndexWithSeed(64, 64, 1, 1024, 5*time.Minute, time.Now, []byte("res-seed"))
	defer func() { _ = prefixIdx.Close() }()

	var sleepLogMu sync.Mutex
	sleepStates := map[string]bool{}

	rt, err := NewRouter(Dependencies{
		Config:   cfg,
		Metrics:  ms,
		Breakers: brk,
		Prefix:   prefixIdx,
		EnvLookup: func(k string) (string, bool) {
			if k == "TEST_ADMIN_KEY" {
				return "secret-admin-v013", true
			}
			return "", false
		},
		OnSliceSleepChange: func(sliceID string, sleeping bool) {
			sleepLogMu.Lock()
			sleepStates[sliceID] = sleeping
			sleepLogMu.Unlock()
		},
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	// Warm standby slice must have notified breaker + callback on init.
	if bSt, _ := brk.Status("sl-standby"); !bSt.Sleeping {
		t.Fatalf("expected warm_standby_l1 slice initialized sleeping on breaker")
	}

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()
	adminSrv := httptest.NewServer(rt.AdminHandler())
	defer adminSrv.Close()

	adminCall := func(method, path, body, key string) (int, string) {
		t.Helper()
		var rdr io.Reader
		if body != "" {
			rdr = strings.NewReader(body)
		}
		req, _ := http.NewRequestWithContext(t.Context(), method, adminSrv.URL+path, rdr)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		if key != "" {
			req.Header.Set(HeaderAdminAPIKey, key)
		}
		resp, reqErr := adminSrv.Client().Do(req)
		if reqErr != nil {
			t.Fatalf("%s %s failed: %v", method, path, reqErr)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode, string(raw)
	}

	// 1. Auth enforcement: missing admin key -> 401 on all new routes.
	if code, _ := adminCall(http.MethodGet, "/admin/v1/slice/sl-1/status", "", ""); code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated status code = %d, want 401", code)
	}

	// 2. Sleep while ACTIVE -> MUST return 409 Conflict!
	if code, _ := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/sleep", `{"level":1}`, "secret-admin-v013"); code != http.StatusConflict {
		t.Fatalf("sleep while ACTIVE status = %d, want 409", code)
	}

	// 3. Start an active SSE stream on sl-1, drain with wait=false, then try sleep -> 409 Conflict!
	reqBody := []byte(`{"model":"m1","stream":true,"messages":[{"role":"user","content":"` + strings.Repeat("warm prefix ", 12) + `"}]}`)
	streamDone := make(chan int, 1)
	go func() {
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", bytes.NewReader(reqBody))
		req.Header.Set("Content-Type", "application/json")
		resp, reqErr := dataSrv.Client().Do(req)
		if reqErr != nil {
			streamDone <- 0
			return
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		streamDone <- resp.StatusCode
	}()
	<-streamStarted

	if code, body := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/drain", `{"wait":false,"reason":"maintenance"}`, "secret-admin-v013"); code != http.StatusOK || !strings.Contains(body, `"DRAINING"`) {
		t.Fatalf("drain wait=false failed: code=%d body=%s", code, body)
	}
	if code, body := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/sleep", `{"level":1}`, "secret-admin-v013"); code != http.StatusConflict {
		t.Fatalf("sleep while in_flight>0 status = %d, want 409 (body=%s)", code, body)
	}

	// 4. Finish stream, wait-drain succeeds, then sleep succeeds and bumps prefix generation O(1)!
	close(releaseStream)
	if stCode := <-streamDone; stCode != http.StatusOK {
		t.Fatalf("active stream status = %d, want 200", stCode)
	}
	keys := prefixIdx.ExtractKeys("chat", "m1", reqBody)
	if sc := prefixIdx.Lookup(keys, []string{"sl-1"}); sc["sl-1"] != 1.0 {
		t.Fatalf("expected warm prefix on sl-1 before sleep, got %+v", sc)
	}

	if code, body := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/sleep", `{"level":1,"reason":"vmotion"}`, "secret-admin-v013"); code != http.StatusOK || !strings.Contains(body, `"SLEEPING_L1"`) {
		t.Fatalf("sleep after drain failed: code=%d body=%s", code, body)
	}
	if sc := prefixIdx.Lookup(keys, []string{"sl-1"}); sc["sl-1"] != 0.0 {
		t.Fatalf("expected O(1) prefix invalidation on sleep, got %+v", sc)
	}
	if bSt, _ := brk.Status("sl-1"); !bSt.Sleeping {
		t.Fatalf("expected breaker marked sleeping after /sleep")
	}
	sleepLogMu.Lock()
	cbSleeping := sleepStates["sl-1"]
	sleepLogMu.Unlock()
	if !cbSleeping {
		t.Fatalf("expected OnSliceSleepChange(sl-1, true) invoked on /sleep")
	}

	// 5. Wake ready=false -> WAKING, then wake ready=true -> ACTIVE + breaker reset!
	if err := brk.ForceOpen("sl-1", "test_reset_on_wake"); err != nil {
		t.Fatalf("ForceOpen: %v", err)
	}
	if code, body := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/wake", `{"ready":false}`, "secret-admin-v013"); code != http.StatusOK || !strings.Contains(body, `"WAKING"`) {
		t.Fatalf("wake ready=false failed: code=%d body=%s", code, body)
	}
	if code, body := adminCall(http.MethodPost, "/admin/v1/slice/sl-1/wake", `{"ready":true}`, "secret-admin-v013"); code != http.StatusOK || !strings.Contains(body, `"ACTIVE"`) {
		t.Fatalf("wake ready=true failed: code=%d body=%s", code, body)
	}
	if bSt, _ := brk.Status("sl-1"); bSt.State != breaker.StateClosed || bSt.Sleeping {
		t.Fatalf("expected breaker reset to CLOSED and Sleeping=false after wake, got %+v", bSt)
	}

	// 6. Verify /admin/v1/state exposes residency and /metrics exposes all 4 new Prometheus series.
	if code, body := adminCall(http.MethodGet, "/admin/v1/state", "", "secret-admin-v013"); code != http.StatusOK || !strings.Contains(body, `"residency"`) || !strings.Contains(body, `"SLEEPING_L1"`) {
		t.Fatalf("/admin/v1/state missing residency map: code=%d body=%s", code, body)
	}
	codeM, mText := adminCall(http.MethodGet, "/metrics", "", "secret-admin-v013")
	if codeM != http.StatusOK {
		t.Fatalf("GET /metrics code=%d", codeM)
	}
	for _, metric := range []string{
		`magic_box_mesh_slice_prefill_tokens_in_flight{slice_id="sl-1"}`,
		`magic_box_mesh_slice_residency_state{slice_id="sl-1",state="ACTIVE"} 1`,
		`magic_box_mesh_slice_residency_state{slice_id="sl-standby",state="SLEEPING_L1"} 1`,
		`magic_box_mesh_priority_shed_429_total{lane="batch"}`,
		`magic_box_mesh_model_fallbacks_total`,
	} {
		if !strings.Contains(mText, metric) {
			t.Fatalf("/metrics missing expected metric %q:\n%s", metric, mText)
		}
	}

	// 7. ResidencyManager.SyncPools preserves live SLEEPING_L1 state across hot-reload for surviving slices.
	rm := NewResidencyManager(cfg.Pools, time.Now)
	if _, err := rm.SetDraining("sl-1", "reload_test"); err != nil {
		t.Fatalf("SetDraining: %v", err)
	}
	if _, err := rm.MarkSleeping("sl-1", 1, "reload_test"); err != nil {
		t.Fatalf("MarkSleeping: %v", err)
	}
	sleepingAfterSync := rm.SyncPools(cfg.Pools)
	if st, ok := rm.State("sl-1"); !ok || st != ResidencyStateSleepingL1 {
		t.Fatalf("SyncPools lost live runtime residency state for sl-1: got %q", st)
	}
	if !slices.Contains(sleepingAfterSync, "sl-1") || !slices.Contains(sleepingAfterSync, "sl-standby") {
		t.Fatalf("SyncPools sleeping slice list incomplete: %v", sleepingAfterSync)
	}
}

func TestV013_DataPlaneNonProxyBarrierReturns404OnEngineControlPaths(t *testing.T) {
	var upstreamHits atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamHits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata:   planner.MetadataConfig{Name: "barrier-404", ClusterID: "b404-01", Environment: "gate1_mock"},
		Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
		Routing:    planner.RoutingConfig{Algorithm: "composite_kv_queue_cost", Weights: planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}},
		Telemetry:  planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		CircuitBreaker: planner.CircuitBreakerConfig{
			Enabled: planner.BoolPtr(false),
		},
		Pools: []planner.PoolConfig{{
			PoolID: "p1", ModelID: "m1", Vendor: planner.VendorNVIDIA, Priority: 10,
			Slices: []planner.SliceConfig{{
				SliceID: "sl-1", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterPassiveOnly,
			}},
		}},
		Models: []planner.ModelConfig{{ModelID: "m1", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}}},
	}

	rt, err := NewRouter(Dependencies{Config: cfg})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()

	forbiddenPaths := []string{
		"/sleep",
		"/wake_up",
		"/release_memory_occupation",
		"/resume_memory_occupation",
		"/collective_rpc",
	}

	for _, path := range forbiddenPaths {
		for _, method := range []string{http.MethodGet, http.MethodPost} {
			req, _ := http.NewRequestWithContext(t.Context(), method, dataSrv.URL+path, strings.NewReader(`{}`))
			resp, reqErr := dataSrv.Client().Do(req)
			if reqErr != nil {
				t.Fatalf("%s %s failed: %v", method, path, reqErr)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusNotFound {
				t.Fatalf("Data Plane %s %s returned HTTP %d, want 404", method, path, resp.StatusCode)
			}
		}
	}

	if upstreamHits.Load() != 0 {
		t.Fatalf("Data Plane proxied %d request(s) to upstream on forbidden engine control paths, want 0", upstreamHits.Load())
	}
}
