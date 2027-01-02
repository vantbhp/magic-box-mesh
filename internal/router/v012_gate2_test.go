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
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

type gate2FakeMetricsStore struct {
	snaps         map[string]telemetry.SliceMetricsSnapshot
	inFlight      map[string]int64
	prefillTokens map[string]int64
}

func (f *gate2FakeMetricsStore) Get(sliceID string) (telemetry.SliceMetricsSnapshot, bool) {
	s, ok := f.snaps[sliceID]
	return s, ok
}

func (f *gate2FakeMetricsStore) SnapshotAll() map[string]telemetry.SliceMetricsSnapshot {
	out := make(map[string]telemetry.SliceMetricsSnapshot, len(f.snaps))
	for k, v := range f.snaps {
		out[k] = v
	}
	return out
}

func (f *gate2FakeMetricsStore) IsFresh(sliceID string, _ time.Time) bool {
	s, ok := f.snaps[sliceID]
	return ok && s.Fresh && s.ScrapeOK
}

func (f *gate2FakeMetricsStore) LocalInFlight(sliceID string) int64 {
	return f.inFlight[sliceID]
}

func (f *gate2FakeMetricsStore) IncInFlight(sliceID string) int64 {
	if f.inFlight == nil {
		f.inFlight = map[string]int64{}
	}
	f.inFlight[sliceID]++
	return f.inFlight[sliceID]
}

func (f *gate2FakeMetricsStore) DecInFlight(sliceID string) int64 {
	if f.inFlight[sliceID] > 0 {
		f.inFlight[sliceID]--
	}
	return f.inFlight[sliceID]
}

func (f *gate2FakeMetricsStore) LocalPrefillTokensInFlight(sliceID string) int64 {
	return f.prefillTokens[sliceID]
}

func (f *gate2FakeMetricsStore) AddPrefillTokensInFlight(sliceID string, delta int64) int64 {
	if f.prefillTokens == nil {
		f.prefillTokens = map[string]int64{}
	}
	next := f.prefillTokens[sliceID] + delta
	if next < 0 {
		next = 0
	}
	f.prefillTokens[sliceID] = next
	return next
}

func (f *gate2FakeMetricsStore) ObserveProxyLatency(sliceID string, ttftMs, tbtMs float64) {
	s := f.snaps[sliceID]
	if ttftMs > 0 {
		s.ObservedTTFTMs = ttftMs
	}
	if tbtMs > 0 {
		s.ObservedTBTMs = tbtMs
	}
	f.snaps[sliceID] = s
}

func TestGate2_G1QueueHardCapSoftCapAndDistinctHTTP429(t *testing.T) {
	now := time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC)

	t.Run("scorer_queue_soft_penalty_and_hard_cap_filtering", func(t *testing.T) {
		c1 := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p1", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-1", MaxQueueRef: 32, QueueSoftCap: 6, QueueHardCap: 12},
		}
		c2 := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p2", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-2", MaxQueueRef: 32, QueueSoftCap: 6, QueueHardCap: 12},
		}

		// sl-1 has scraped_waiting=9 (>= soft cap 6 -> soft ramp > baseQueue 9/32), sl-2 has waiting=2.
		ms := &gate2FakeMetricsStore{
			snaps: map[string]telemetry.SliceMetricsSnapshot{
				"sl-1": {SliceID: "sl-1", ScrapedWaiting: 9, KVUsage: 0.40, HasKVUsage: true, Fresh: true, ScrapeOK: true},
				"sl-2": {SliceID: "sl-2", ScrapedWaiting: 2, KVUsage: 0.40, HasKVUsage: true, Fresh: true, ScrapeOK: true},
			},
			inFlight: map[string]int64{},
		}
		weights := planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}
		norm := planner.NormalizationConfig{MaxQueueRef: 32, KVSoftCap: 0.80, KVHardCap: 0.95, FailFastOnAllSaturated: true}

		scored := ScoreCandidates([]Candidate{c1, c2}, nil, ms, weights, norm, now)
		if len(scored) != 2 || scored[0].Candidate.Slice.SliceID != "sl-2" {
			t.Fatalf("expected sl-2 ranked first over soft-capped sl-1, got %+v", scored)
		}
		if scored[1].NormQueueDepth <= 9.0/32.0 {
			t.Fatalf("expected queue_soft_cap penalty > baseQueue (%.4f), got %.4f", 9.0/32.0, scored[1].NormQueueDepth)
		}

		// Push sl-1 over queue_hard_cap=12 while kv_usage remains 0.60 (< 0.95): sl-1 must be filtered out.
		ms.snaps["sl-1"] = telemetry.SliceMetricsSnapshot{
			SliceID: "sl-1", ScrapedWaiting: 12, KVUsage: 0.60, HasKVUsage: true, Fresh: true, ScrapeOK: true,
		}
		scored2 := ScoreCandidates([]Candidate{c1, c2}, nil, ms, weights, norm, now)
		if len(scored2) != 1 || scored2[0].Candidate.Slice.SliceID != "sl-2" {
			t.Fatalf("expected queue-hard-capped sl-1 filtered out, got %+v", scored2)
		}

		// Push BOTH over queue_hard_cap with fail_fast=true -> nil.
		ms.snaps["sl-2"] = telemetry.SliceMetricsSnapshot{
			SliceID: "sl-2", ScrapedWaiting: 15, KVUsage: 0.60, HasKVUsage: true, Fresh: true, ScrapeOK: true,
		}
		if scored3 := ScoreCandidates([]Candidate{c1, c2}, nil, ms, weights, norm, now); len(scored3) != 0 {
			t.Fatalf("expected empty scored list when all queue-hard-capped with fail_fast=true, got %+v", scored3)
		}
	})

	t.Run("http_429_on_queue_and_kv_saturation_vs_503_on_open_breaker", func(t *testing.T) {
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
		}))
		defer backend.Close()

		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "g1-429-test", ClusterID: "g1-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm: "composite_kv_queue_cost",
				Weights:   planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				Normalization: planner.NormalizationConfig{
					MaxQueueRef:            16,
					QueueSoftCap:           8,
					QueueHardCap:           12,
					KVSoftCap:              0.80,
					KVHardCap:              0.92,
					FailFastOnAllSaturated: true,
					EpsilonTieBand:         planner.Float64Ptr(0.02),
				},
			},
			Telemetry: planner.TelemetryConfig{Enabled: planner.BoolPtr(true)},
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:        planner.BoolPtr(true),
				OpenCooldownMs: 60000,
				HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			},
			Pools: []planner.PoolConfig{
				{
					PoolID: "p-qwen", ModelID: "qwen4-35b", Vendor: planner.VendorNVIDIA, Priority: 10, CostTier: planner.CostEconomy,
					Slices: []planner.SliceConfig{
						{SliceID: "sl-qwen", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterSGLang},
					},
				},
				{
					PoolID: "p-bg", ModelID: "bg-model", Vendor: planner.VendorNVIDIA, Priority: 10, CostTier: planner.CostEconomy,
					Slices: []planner.SliceConfig{
						{SliceID: "sl-bg", NodeID: "n1", Endpoint: backend.URL, TelemetryAdapter: planner.AdapterSGLang},
					},
				},
			},
			Models: []planner.ModelConfig{
				{ModelID: "qwen4-35b", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p-qwen"}},
				{ModelID: "bg-model", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p-bg"}},
			},
		}

		ms := &gate2FakeMetricsStore{
			snaps: map[string]telemetry.SliceMetricsSnapshot{
				// Simulates Phase 2B hybrid Mamba: kv_usage=0.60 (< 0.92) but waiting queue=20 (>= 12)!
				"sl-qwen": {SliceID: "sl-qwen", ScrapedRunning: 22, ScrapedWaiting: 20, KVUsage: 0.60, HasKVUsage: true, Fresh: true, ScrapeOK: true},
				"sl-bg":   {SliceID: "sl-bg", ScrapedRunning: 1, ScrapedWaiting: 0, KVUsage: 0.10, HasKVUsage: true, Fresh: true, ScrapeOK: true},
			},
			inFlight: map[string]int64{},
		}
		brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-qwen", "sl-bg"})
		defer func() { _ = brk.Close() }()

		rt, err := NewRouter(Dependencies{Config: cfg, Metrics: ms, Breakers: brk})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()
		adminSrv := httptest.NewServer(rt.AdminHandler())
		defer adminSrv.Close()

		postReq := func(model string) (int, http.Header, string) {
			t.Helper()
			req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
				strings.NewReader(fmt.Sprintf(`{"model":%q,"stream":false,"messages":[{"role":"user","content":"hi"}]}`, model)))
			req.Header.Set("Content-Type", "application/json")
			resp, reqErr := dataSrv.Client().Do(req)
			if reqErr != nil {
				t.Fatalf("POST failed: %v", reqErr)
			}
			raw, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			return resp.StatusCode, resp.Header.Clone(), string(raw)
		}

		// 1. Queue hard-cap saturation -> HTTP 429 + Retry-After: 1 + rate_limit_error / slice_overloaded.
		status1, hdr1, body1 := postReq("qwen4-35b")
		if status1 != http.StatusTooManyRequests {
			t.Fatalf("queue hard-cap status = %d, want 429 (body=%s)", status1, body1)
		}
		if ra := hdr1.Get("Retry-After"); ra != "1" {
			t.Fatalf("429 Retry-After = %q, want 1", ra)
		}
		var errPayload struct {
			Error struct {
				Type    string `json:"type"`
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(body1), &errPayload); err != nil {
			t.Fatalf("decode 429 body: %v (%s)", err, body1)
		}
		if errPayload.Error.Type != "rate_limit_error" || errPayload.Error.Code != "slice_overloaded" {
			t.Fatalf("unexpected 429 error payload: %+v", errPayload.Error)
		}

		// 2. KV hard-cap saturation -> HTTP 429.
		ms.snaps["sl-qwen"] = telemetry.SliceMetricsSnapshot{
			SliceID: "sl-qwen", ScrapedRunning: 1, ScrapedWaiting: 0, KVUsage: 0.95, HasKVUsage: true, Fresh: true, ScrapeOK: true,
		}
		status2, _, body2 := postReq("qwen4-35b")
		if status2 != http.StatusTooManyRequests {
			t.Fatalf("kv hard-cap status = %d, want 429 (body=%s)", status2, body2)
		}

		// 3. Breaker OPEN on sl-qwen (even though KV=0.95) -> MUST return HTTP 503, NOT 429!
		if err := brk.ForceOpen("sl-qwen", "zombie_trip"); err != nil {
			t.Fatalf("ForceOpen: %v", err)
		}
		status3, _, body3 := postReq("qwen4-35b")
		if status3 != http.StatusServiceUnavailable {
			t.Fatalf("OPEN breaker status = %d, want 503 (body=%s)", status3, body3)
		}

		// 4. Verify Prometheus exposes magic_box_mesh_rejected_429_total == 2 and 503 == 1.
		mReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/metrics", nil)
		mResp, err := adminSrv.Client().Do(mReq)
		if err != nil {
			t.Fatalf("GET /metrics: %v", err)
		}
		mRaw, _ := io.ReadAll(mResp.Body)
		_ = mResp.Body.Close()
		mText := string(mRaw)
		if !strings.Contains(mText, "magic_box_mesh_rejected_429_total 2\n") {
			t.Fatalf("expected magic_box_mesh_rejected_429_total 2 in /metrics, got:\n%s", mText)
		}
		if !strings.Contains(mText, "magic_box_mesh_rejected_503_total 1\n") {
			t.Fatalf("expected magic_box_mesh_rejected_503_total 1 in /metrics, got:\n%s", mText)
		}
	})
}

func TestGate2_G2WLatencyDegradedRoutingAndTimeoutOverrides(t *testing.T) {
	now := time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC)

	t.Run("w_latency_prefers_faster_slice", func(t *testing.T) {
		cSlow := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p1", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-slow", MaxQueueRef: 16},
		}
		cFast := Candidate{
			Pool:  planner.PoolConfig{PoolID: "p2", CostTier: planner.CostWorkhorse, Priority: 10},
			Slice: planner.SliceConfig{SliceID: "sl-fast", MaxQueueRef: 16},
		}
		ms := &gate2FakeMetricsStore{
			snaps: map[string]telemetry.SliceMetricsSnapshot{
				"sl-slow": {SliceID: "sl-slow", ObservedTTFTMs: 900, ObservedTBTMs: 45, Fresh: true, ScrapeOK: true},
				"sl-fast": {SliceID: "sl-fast", ObservedTTFTMs: 100, ObservedTBTMs: 10, Fresh: true, ScrapeOK: true},
			},
			inFlight: map[string]int64{},
		}
		weights := planner.ScoreWeights{WCache: 0.25, WQueue: 0.50, WCost: 0.10, WLatency: 0.15}
		norm := planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95, LatencyRefTTFTMs: 1000, LatencyRefTBTMs: 50}

		scored := ScoreCandidates([]Candidate{cSlow, cFast}, nil, ms, weights, norm, now)
		if scored[0].Candidate.Slice.SliceID != "sl-fast" {
			t.Fatalf("expected w_latency to rank sl-fast first, got %+v", scored)
		}
		if scored[0].Score <= scored[1].Score {
			t.Fatalf("expected sl-fast score (%.4f) > sl-slow score (%.4f)", scored[0].Score, scored[1].Score)
		}
	})

	t.Run("degraded_breaker_steers_away_even_with_warm_prefix", func(t *testing.T) {
		var hitsA, hitsB atomic.Int32
		srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hitsA.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"a","choices":[{"index":0,"message":{"role":"assistant","content":"a"},"finish_reason":"stop"}]}`))
		}))
		defer srvA.Close()
		srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hitsB.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"b","choices":[{"index":0,"message":{"role":"assistant","content":"b"},"finish_reason":"stop"}]}`))
		}))
		defer srvB.Close()

		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "slow-burn-steer", ClusterID: "sb-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing: planner.RoutingConfig{
				Algorithm:     "composite_kv_queue_cost",
				Weights:       planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
				Normalization: planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95, EpsilonTieBand: planner.Float64Ptr(0.0)},
			},
			Telemetry: planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:                planner.BoolPtr(true),
				SlowBurnTTFTMs:         500,
				SlowBurnMinSamples:     3,
				SlowBurnTripOnDegraded: false,
				HalfOpenProbe:          planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			},
			Pools: []planner.PoolConfig{{
				PoolID: "p1", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10, CostTier: planner.CostWorkhorse,
				Slices: []planner.SliceConfig{
					{SliceID: "sl-a", NodeID: "n1", Endpoint: srvA.URL, TelemetryAdapter: planner.AdapterPassiveOnly},
					{SliceID: "sl-b", NodeID: "n1", Endpoint: srvB.URL, TelemetryAdapter: planner.AdapterPassiveOnly},
				},
			}},
			Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"p1"}}},
		}

		brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-a", "sl-b"})
		defer func() { _ = brk.Close() }()
		// Mark sl-a as slow-burn Degraded.
		for range 3 {
			brk.RecordOutcome("sl-a", breaker.RequestOutcome{Kind: breaker.OutcomeSuccess, TTFTMs: 1200, ObservedAt: now})
		}
		if st, _ := brk.Status("sl-a"); !st.Degraded {
			t.Fatalf("expected sl-a Degraded=true, got %+v", st)
		}

		prefixIdx := NewShardedPrefixIndexWithSeed(128, 256, 1, 1024, 5*time.Minute, time.Now, []byte("deg-seed"))
		defer func() { _ = prefixIdx.Close() }()

		rt, err := NewRouter(Dependencies{Config: cfg, Breakers: brk, Prefix: prefixIdx})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		reqBody := []byte(`{"model":"m","stream":false,"messages":[{"role":"system","content":"` + strings.Repeat("shared prefix block ", 20) + `"},{"role":"user","content":"hi"}]}`)
		// Warm prefix on sl-a!
		keys := prefixIdx.ExtractKeys("chat", "m", reqBody)
		prefixIdx.Record("sl-a", keys)

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()
		adminSrv := httptest.NewServer(rt.AdminHandler())
		defer adminSrv.Close()

		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions", bytes.NewReader(reqBody))
		req.Header.Set("Content-Type", "application/json")
		resp, err := dataSrv.Client().Do(req)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK || hitsB.Load() != 1 || hitsA.Load() != 0 {
			t.Fatalf("expected degraded sl-a to steer to healthy sl-b despite warm prefix: status=%d hitsA=%d hitsB=%d",
				resp.StatusCode, hitsA.Load(), hitsB.Load())
		}

		// Verify /admin/v1/state exposes degraded + ewma_ttft_ms + baseline_ttft_ms.
		sReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/admin/v1/state", nil)
		sResp, err := adminSrv.Client().Do(sReq)
		if err != nil {
			t.Fatalf("GET /admin/v1/state: %v", err)
		}
		sRaw, _ := io.ReadAll(sResp.Body)
		_ = sResp.Body.Close()
		sText := string(sRaw)
		for _, want := range []string{`"degraded":true`, `"ewma_ttft_ms"`, `"baseline_ttft_ms"`} {
			if !strings.Contains(sText, want) {
				t.Fatalf("/admin/v1/state missing %s in: %s", want, sText)
			}
		}
	})

	t.Run("per_pool_and_per_slice_tbt_timeout_overrides_global", func(t *testing.T) {
		stallSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl, _ := w.(http.Flusher)
			_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok1\"},\"finish_reason\":null}]}\n\n")
			if fl != nil {
				fl.Flush()
			}
			select {
			case <-time.After(300 * time.Millisecond):
				_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				if fl != nil {
					fl.Flush()
				}
			case <-r.Context().Done():
			}
		}))
		defer stallSrv.Close()

		// Global MaxTBTStallMs=5000 (would allow 300ms pause), Pool=2000, Slice=80ms (MUST abort!).
		cfg := &planner.MeshConfig{
			APIVersion: planner.CanonicalAPIVersion,
			Kind:       planner.CanonicalKind,
			Metadata:   planner.MetadataConfig{Name: "timeout-override", ClusterID: "to-01", Environment: "gate1_mock"},
			Network:    planner.NetworkConfig{Mode: planner.NetworkLoopbackMock, ListenDataPlane: "127.0.0.1:8080", ListenAdmin: "127.0.0.1:9090"},
			Routing:    planner.RoutingConfig{Algorithm: "composite_kv_queue_cost", Weights: planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}},
			Telemetry:  planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:                 planner.BoolPtr(true),
				TTFTTimeoutMs:           5000,
				MaxTBTStallMs:           5000,
				ConsecutiveStallsToTrip: 1,
				OpenCooldownMs:          10000,
				HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			},
			Pools: []planner.PoolConfig{{
				PoolID: "p1", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10,
				MaxTBTStallMs: 2000,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-strict-tbt", NodeID: "n1", Endpoint: stallSrv.URL,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					MaxTBTStallMs:    80, // Slice override wins over pool (2000ms) and global (5000ms)!
				}},
			}},
			Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p1"}}},
		}

		brk := breaker.NewManager(cfg.CircuitBreaker, []string{"sl-strict-tbt"})
		defer func() { _ = brk.Close() }()
		rt, err := NewRouter(Dependencies{Config: cfg, Breakers: brk})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"go"}]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, err := dataSrv.Client().Do(req)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()

		if !strings.Contains(string(raw), "stream_aborted") {
			t.Fatalf("expected slice MaxTBTStallMs=80 override to abort 300ms pause, got body: %s", string(raw))
		}
		if st, _ := brk.Status("sl-strict-tbt"); st.State != breaker.StateOpen {
			t.Fatalf("expected slice breaker OPEN after slice-override TBT abort, got %+v", st)
		}
	})
}

func TestGate2_G8SafeByDefaultHidesDebugHeadersAndIgnoresSpoofedRoutingHeaders(t *testing.T) {
	var nvBaseHits, nvCanaryHits, amdHits atomic.Int32
	var shadowReceived atomic.Int32

	makeSrv := func(counter *atomic.Int32, tag string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get(HeaderShadow) == "1" {
				shadowReceived.Add(1)
			} else {
				counter.Add(1)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":%q,"choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}]}`, tag, tag)
		}))
	}

	srvBase := makeSrv(&nvBaseHits, "nv-base")
	defer srvBase.Close()
	srvCanary := makeSrv(&nvCanaryHits, "nv-canary")
	defer srvCanary.Close()
	srvAMD := makeSrv(&amdHits, "amd")
	defer srvAMD.Close()

	// Default OSS Safe-by-Default config: ExposeDebugHeaders=false, TrustInternalRoutingHeaders=false.
	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata:   planner.MetadataConfig{Name: "oss-safe-default", ClusterID: "oss-01", Environment: "production"},
		Network: planner.NetworkConfig{
			Mode:               planner.NetworkLoopbackMock,
			ListenDataPlane:    "127.0.0.1:8080",
			ListenAdmin:        "127.0.0.1:9090",
			RequirePrivateBind: planner.BoolPtr(true),
		},
		Routing: planner.RoutingConfig{
			Algorithm:     "strict_priority",
			Weights:       planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			Normalization: planner.NormalizationConfig{MaxQueueRef: 16, KVSoftCap: 0.80, KVHardCap: 0.95, EpsilonTieBand: planner.Float64Ptr(0.0)},
		},
		Telemetry:      planner.TelemetryConfig{Enabled: planner.BoolPtr(false)},
		CircuitBreaker: planner.CircuitBreakerConfig{Enabled: planner.BoolPtr(false)},
		Canary: planner.CanaryConfig{
			Enabled:             true,
			HeaderOverride:      HeaderCanary,
			MaxConcurrentShadow: 8,
			Experiments: []planner.CanaryExperimentConfig{{
				ExperimentID:    "exp-shadow",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m",
				BaselinePoolID:  "p-nv-base",
				CanaryPoolID:    "p-nv-surg",
				Mode:            planner.CanaryShadow,
				TrafficSplitPct: 0,
				ShadowSamplePct: 100,
				ShadowTimeoutMs: 2000,
			}},
		},
		Pools: []planner.PoolConfig{
			{PoolID: "p-nv-base", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 10, PatchMode: planner.PatchVanilla,
				Slices: []planner.SliceConfig{{SliceID: "sl-nv-base", NodeID: "n1", Endpoint: srvBase.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
			{PoolID: "p-nv-surg", ModelID: "m", Vendor: planner.VendorNVIDIA, Priority: 20, PatchMode: planner.PatchSurgical,
				Slices: []planner.SliceConfig{{SliceID: "sl-nv-surg", NodeID: "n1", Endpoint: srvCanary.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
			{PoolID: "p-amd", ModelID: "m", Vendor: planner.VendorAMD, Priority: 30, PatchMode: planner.PatchVanilla,
				Slices: []planner.SliceConfig{{SliceID: "sl-amd", NodeID: "n2", Endpoint: srvAMD.URL, TelemetryAdapter: planner.AdapterPassiveOnly}}},
		},
		Models: []planner.ModelConfig{{ModelID: "m", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"p-nv-base", "p-nv-surg", "p-amd"}}},
	}

	cny := canary.NewController(cfg.Canary)
	defer func() { _ = cny.Close() }()
	rt, err := NewRouter(Dependencies{Config: cfg, Canaries: cny})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()

	// Send spoofed internal headers: Vendor=amd, Canary=force, Shadow=1 (attempting to suppress shadow!), SLA, ServingRole.
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"m","stream":false,"messages":[{"role":"user","content":"untrusted caller"}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderVendorPin, "amd")
	req.Header.Set(HeaderVendorPinAlias, "amd")
	req.Header.Set(HeaderCanary, "force")
	req.Header.Set(HeaderShadow, "1")
	req.Header.Set(HeaderSLATier, "batch")
	req.Header.Set(HeaderSLATierAlias, "batch")
	req.Header.Set(HeaderServingRole, "prefill")
	req.Header.Set(HeaderSessionID, "spoofed-session")

	resp, err := dataSrv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body=%s)", resp.StatusCode, string(body))
	}

	// 1. ZERO X-MagicBox-* debug headers may be leaked in responses by default!
	for _, forbidden := range []string{
		HeaderSelectedNode, HeaderSelectedPool, HeaderSelectedSlice,
		HeaderSelectedVendor, HeaderMeshState, HeaderCanaryRole,
	} {
		if v := resp.Header.Get(forbidden); v != "" {
			t.Fatalf("Safe-by-Default leaked response header %s=%q", forbidden, v)
		}
	}
	for k := range resp.Header {
		if strings.HasPrefix(strings.ToLower(k), "x-magicbox-") {
			t.Fatalf("Safe-by-Default leaked unexpected X-MagicBox-* header %q", k)
		}
	}

	// 2. Spoofed Vendor=amd & Canary=force MUST be ignored -> request routed to p-nv-base (0 AMD, 0 canary primary)!
	if nvBaseHits.Load() != 1 || amdHits.Load() != 0 || nvCanaryHits.Load() != 0 {
		t.Fatalf("spoofed headers were honored: nvBase=%d amd=%d nvCanary=%d",
			nvBaseHits.Load(), amdHits.Load(), nvCanaryHits.Load())
	}

	// 3. Spoofed X-MagicBox-Shadow: 1 MUST NOT suppress async shadow mirroring!
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && shadowReceived.Load() == 0 {
		time.Sleep(15 * time.Millisecond)
	}
	if shadowReceived.Load() != 1 {
		t.Fatalf("spoofed X-MagicBox-Shadow: 1 suppressed shadow dispatch (shadowReceived=%d, want 1)", shadowReceived.Load())
	}

	// 4. Verify /healthz, /readyz, and /v1/models also emit zero X-MagicBox-* headers by default.
	for _, path := range []string{"/healthz", "/readyz", "/v1/models"} {
		gReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, dataSrv.URL+path, nil)
		gResp, gErr := dataSrv.Client().Do(gReq)
		if gErr != nil {
			t.Fatalf("GET %s failed: %v", path, gErr)
		}
		_ = gResp.Body.Close()
		if v := gResp.Header.Get(HeaderMeshState); v != "" {
			t.Fatalf("GET %s leaked %s=%q when ExposeDebugHeaders=false", path, HeaderMeshState, v)
		}
	}
}
