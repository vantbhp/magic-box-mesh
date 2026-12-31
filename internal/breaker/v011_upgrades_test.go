// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestWatchdog_OnFrameDoesNotOverwriteTimedOut(t *testing.T) {
	wd := NewStreamBudgetWatchdog(200*time.Millisecond, 100*time.Millisecond)
	wd.AfterRead(250 * time.Millisecond)
	if !wd.TimedOut() {
		t.Fatalf("expected TimedOut() == true after exceeding TTFT budget")
	}

	// Late semantic token or terminal frame MUST NOT clear timedOut or disarm.
	wd.OnFrame(SSEFrameSemanticToken)
	if !wd.TimedOut() || wd.Disarmed() {
		t.Fatalf("late SSEFrameSemanticToken overwrote timedOut: timedOut=%v disarmed=%v", wd.TimedOut(), wd.Disarmed())
	}
	wd.OnFrame(SSEFrameTerminal)
	if !wd.TimedOut() || wd.Disarmed() {
		t.Fatalf("late SSEFrameTerminal overwrote timedOut: timedOut=%v disarmed=%v", wd.TimedOut(), wd.Disarmed())
	}
}

func TestClassifySSELine_MultiChoiceNoPrematureDisarm(t *testing.T) {
	// 1. Multi-choice chunk where choice 0 finished and choice 1 is still active -> NOT terminal.
	partialMulti := `data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":null}]}`
	if got := ClassifySSELine([]byte(partialMulti)); got == SSEFrameTerminal {
		t.Fatalf("partial multi-choice chunk must NOT disarm early: got %s", got)
	}

	// 2. Multi-choice chunk where choice 0 finished and choice 1 emitted content -> SemanticToken.
	partialWithToken := `data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{"content":"hi"},"finish_reason":null}]}`
	if got := ClassifySSELine([]byte(partialWithToken)); got != SSEFrameSemanticToken {
		t.Fatalf("partial multi-choice chunk with content = %s, want semantic_token", got)
	}

	// 3. Single choice chunk with index > 0 and finish_reason -> NOT terminal (must wait for [DONE]).
	higherIndexFinish := `data: {"id":"1","choices":[{"index":1,"delta":{},"finish_reason":"stop"}]}`
	if got := ClassifySSELine([]byte(higherIndexFinish)); got == SSEFrameTerminal {
		t.Fatalf("index>0 finish_reason must NOT disarm early before [DONE]: got %s", got)
	}

	// 4. All choices in multi-choice chunk terminal -> Terminal.
	allDoneMulti := `data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"length"}]}`
	if got := ClassifySSELine([]byte(allDoneMulti)); got != SSEFrameTerminal {
		t.Fatalf("all-terminal multi-choice chunk = %s, want terminal", got)
	}

	// 5. Stateful StreamBudgetWatchdog across multi-choice stream: choice 0 finishing after
	//    choice 1 was seen MUST NOT disarm until data: [DONE].
	wd := NewStreamBudgetWatchdog(1*time.Second, 200*time.Millisecond)
	wd.OnLine([]byte(`data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}`))
	wd.OnLine([]byte(`data: {"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":null}]}`))
	wd.OnLine([]byte(`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`))
	if wd.Disarmed() {
		t.Fatalf("watchdog disarmed prematurely when choice 0 finished in n>1 stream")
	}
	wd.OnLine([]byte(`data: [DONE]`))
	if !wd.Disarmed() {
		t.Fatalf("watchdog failed to disarm on explicit data: [DONE]")
	}
}

func TestBreaker_EmbeddingAndAnthropicActiveProbes(t *testing.T) {
	t.Run("embedding_only_slice_probes_v1_embeddings_and_recovers", func(t *testing.T) {
		var embedHits atomic.Int32
		var wrongPathHits atomic.Int32

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/embeddings" {
				wrongPathHits.Add(1)
				http.NotFound(w, r)
				return
			}
			body, _ := io.ReadAll(r.Body)
			var req struct {
				Model string `json:"model"`
				Input string `json:"input"`
			}
			if err := json.Unmarshal(body, &req); err != nil || req.Input == "" || req.Model != "bge-m3-bf16" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			embedHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]}]}`))
		}))
		defer srv.Close()

		cfg := &planner.MeshConfig{
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:        planner.BoolPtr(true),
				OpenCooldownMs: 30,
				MaxCooldownMs:  120,
				HalfOpenProbe: planner.HalfOpenProbeConfig{
					Enabled:          planner.BoolPtr(true),
					EndpointPath:     "/v1/chat/completions",
					Prompt:           "ping",
					MaxTokens:        4,
					ProbeTimeoutMs:   500,
					SuccessThreshold: 2,
				},
			},
			Pools: []planner.PoolConfig{
				{
					PoolID:          "pool-embed",
					ModelID:         "bge-m3-bf16",
					UpstreamModelID: "bge-m3-bf16",
					Slices: []planner.SliceConfig{
						{SliceID: "sl-embed", Endpoint: srv.URL},
					},
				},
			},
			Models: []planner.ModelConfig{
				{
					ModelID:      "bge-m3-bf16",
					PoolIDs:      []string{"pool-embed"},
					APIProtocols: []string{"openai_embeddings"},
				},
			},
		}

		mgr := NewManager(cfg.CircuitBreaker, []string{"sl-embed"},
			WithProbeTargets(ProbeTargetsFromConfig(cfg)),
			WithProbeInterval(15*time.Millisecond),
		)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		mgr.Start(ctx)
		defer func() { _ = mgr.Close() }()

		if err := mgr.ForceOpen("sl-embed", "test_embed_trip"); err != nil {
			t.Fatalf("ForceOpen failed: %v", err)
		}

		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if st, _ := mgr.Status("sl-embed"); st.State == StateClosed {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}

		st, _ := mgr.Status("sl-embed")
		if st.State != StateClosed {
			t.Fatalf("embedding slice remained stuck in %s (embedHits=%d wrongPathHits=%d)", st.State, embedHits.Load(), wrongPathHits.Load())
		}
		if wrongPathHits.Load() != 0 || embedHits.Load() < 2 {
			t.Fatalf("unexpected probe hits: embed=%d wrongPath=%d", embedHits.Load(), wrongPathHits.Load())
		}
	})

	t.Run("anthropic_only_slice_probes_v1_messages_with_x_api_key", func(t *testing.T) {
		const anthEnv = "MBM_TEST_ANTHROPIC_PROBE_KEY"
		t.Setenv(anthEnv, "anth-probe-secret-123")

		var gotXAPIKey atomic.Value
		var gotVersion atomic.Value
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/messages" {
				http.NotFound(w, r)
				return
			}
			gotXAPIKey.Store(r.Header.Get("x-api-key"))
			gotVersion.Store(r.Header.Get("anthropic-version"))
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","content":[{"type":"text","text":"pong"}]}`))
		}))
		defer srv.Close()

		cfg := &planner.MeshConfig{
			CircuitBreaker: planner.CircuitBreakerConfig{
				Enabled:        planner.BoolPtr(true),
				OpenCooldownMs: 30,
				MaxCooldownMs:  120,
				HalfOpenProbe: planner.HalfOpenProbeConfig{
					Enabled:          planner.BoolPtr(true),
					EndpointPath:     "/v1/chat/completions",
					Prompt:           "ping",
					MaxTokens:        4,
					ProbeTimeoutMs:   500,
					SuccessThreshold: 1,
				},
			},
			Pools: []planner.PoolConfig{
				{
					PoolID:          "pool-anth",
					ModelID:         "claude-mesh",
					UpstreamModelID: "claude-mesh",
					Slices: []planner.SliceConfig{
						{SliceID: "sl-anth", Endpoint: srv.URL, APIKeyEnv: anthEnv},
					},
				},
			},
			Models: []planner.ModelConfig{
				{
					ModelID:      "claude-mesh",
					PoolIDs:      []string{"pool-anth"},
					APIProtocols: []string{"anthropic_messages"},
				},
			},
		}

		mgr := NewManager(cfg.CircuitBreaker, []string{"sl-anth"},
			WithProbeTargets(ProbeTargetsFromConfig(cfg)),
			WithProbeInterval(15*time.Millisecond),
		)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		mgr.Start(ctx)
		defer func() { _ = mgr.Close() }()

		_ = mgr.ForceOpen("sl-anth", "test_anth_trip")
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if st, _ := mgr.Status("sl-anth"); st.State == StateClosed {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}
		if st, _ := mgr.Status("sl-anth"); st.State != StateClosed {
			t.Fatalf("anthropic slice failed to recover: %+v", st)
		}
		if k, _ := gotXAPIKey.Load().(string); k != "anth-probe-secret-123" {
			t.Fatalf("expected x-api-key header, got %q", k)
		}
		if v, _ := gotVersion.Load().(string); v == "" {
			t.Fatalf("expected non-empty anthropic-version header")
		}
	})
}

func TestBreaker_EjectScopeGPUAndNodeCascade(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	topo := map[string]SliceTopology{
		"sl-n1-g0-a": {SliceID: "sl-n1-g0-a", NodeID: "node-1", GPUIndices: []int{0}},
		"sl-n1-g0-b": {SliceID: "sl-n1-g0-b", NodeID: "node-1", GPUIndices: []int{0}},
		"sl-n1-g1-c": {SliceID: "sl-n1-g1-c", NodeID: "node-1", GPUIndices: []int{1}},
		"sl-n2-g0-d": {SliceID: "sl-n2-g0-d", NodeID: "node-2", GPUIndices: []int{0}},
	}
	allIDs := []string{"sl-n1-g0-a", "sl-n1-g0-b", "sl-n1-g1-c", "sl-n2-g0-d"}

	t.Run("gpu_scope_ejects_only_shared_gpu_siblings_on_same_node", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			ConsecutiveStallsToTrip: 1,
			OpenCooldownMs:          10000,
			EjectScope:              "gpu",
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, allIDs, WithClock(clock.Now), WithSliceTopology(topo))
		defer func() { _ = mgr.Close() }()

		mgr.RecordOutcome("sl-n1-g0-a", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})

		if st, _ := mgr.Status("sl-n1-g0-a"); st.State != StateOpen {
			t.Fatalf("primary slice should be OPEN, got %s", st.State)
		}
		if st, _ := mgr.Status("sl-n1-g0-b"); st.State != StateOpen {
			t.Fatalf("sibling sharing node-1 GPU 0 should be OPEN, got %s", st.State)
		}
		if st, _ := mgr.Status("sl-n1-g1-c"); st.State != StateClosed {
			t.Fatalf("different GPU 1 slice on node-1 should stay CLOSED, got %s", st.State)
		}
		if st, _ := mgr.Status("sl-n2-g0-d"); st.State != StateClosed {
			t.Fatalf("different node-2 GPU 0 slice should stay CLOSED, got %s", st.State)
		}
	})

	t.Run("node_scope_ejects_all_slices_on_same_node", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			ConsecutiveStallsToTrip: 1,
			OpenCooldownMs:          10000,
			EjectScope:              "node",
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, allIDs, WithClock(clock.Now), WithSliceTopology(topo))
		defer func() { _ = mgr.Close() }()

		mgr.RecordOutcome("sl-n1-g0-a", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})

		for _, id := range []string{"sl-n1-g0-a", "sl-n1-g0-b", "sl-n1-g1-c"} {
			if st, _ := mgr.Status(id); st.State != StateOpen {
				t.Fatalf("node-1 slice %s should be OPEN under node eject_scope, got %s", id, st.State)
			}
		}
		if st, _ := mgr.Status("sl-n2-g0-d"); st.State != StateClosed {
			t.Fatalf("node-2 slice should stay CLOSED under node eject_scope, got %s", st.State)
		}
	})
}

func TestBreaker_MonotonicTripCountAcrossReset(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	mgr := NewManager(planner.CircuitBreakerConfig{
		Enabled:                 planner.BoolPtr(true),
		ConsecutiveStallsToTrip: 1,
		OpenCooldownMs:          1000,
		HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
	}, []string{"sl-1"}, WithClock(clock.Now))
	defer func() { _ = mgr.Close() }()

	mgr.RecordOutcome("sl-1", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	if err := mgr.Reset("sl-1"); err != nil {
		t.Fatalf("Reset failed: %v", err)
	}
	st1, _ := mgr.Status("sl-1")
	if st1.TripCount != 1 || st1.ConsecutiveTrips != 0 {
		t.Fatalf("expected monotonic TripCount=1 and ConsecutiveTrips=0 after Reset, got %+v", st1)
	}

	mgr.RecordOutcome("sl-1", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	st2, _ := mgr.Status("sl-1")
	if st2.TripCount != 2 || st2.ConsecutiveTrips != 1 {
		t.Fatalf("expected TripCount=2 and ConsecutiveTrips=1 on second trip, got %+v", st2)
	}
}

func TestBreaker_HalfOpenActiveProbeNoConcurrentLeak(t *testing.T) {
	var inFlight atomic.Int32
	var maxInFlight atomic.Int32
	var totalProbes atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		cur := inFlight.Add(1)
		for {
			prev := maxInFlight.Load()
			if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
				break
			}
		}
		totalProbes.Add(1)
		time.Sleep(60 * time.Millisecond)
		inFlight.Add(-1)
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"still broken"}`))
	}))
	defer srv.Close()

	cfg := planner.CircuitBreakerConfig{
		Enabled:        planner.BoolPtr(true),
		OpenCooldownMs: 25,
		MaxCooldownMs:  100,
		HalfOpenProbe: planner.HalfOpenProbeConfig{
			Enabled:          planner.BoolPtr(true),
			EndpointPath:     "/v1/chat/completions",
			Prompt:           "ping",
			MaxTokens:        4,
			ProbeTimeoutMs:   500,
			SuccessThreshold: 1,
		},
	}

	mgr := NewManager(cfg, []string{"sl-probe"},
		WithProbeTargets(map[string]ProbeTarget{
			"sl-probe": {
				SliceID:         "sl-probe",
				Endpoint:        srv.URL,
				UpstreamModelID: "test-model",
				APIProtocols:    []string{"openai_chat"},
			},
		}),
		WithProbeInterval(10*time.Millisecond),
	)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mgr.Start(ctx)
	defer func() { _ = mgr.Close() }()

	if err := mgr.ForceOpen("sl-probe", "test_probe_concurrency"); err != nil {
		t.Fatalf("ForceOpen failed: %v", err)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && totalProbes.Load() < 2 {
		time.Sleep(15 * time.Millisecond)
	}
	if totalProbes.Load() < 1 {
		t.Fatalf("expected at least 1 active half-open probe, got %d", totalProbes.Load())
	}
	if maxInFlight.Load() > 1 {
		t.Fatalf("Half-Open active probe concurrency leak: maxInFlight=%d, want <= 1", maxInFlight.Load())
	}
}
