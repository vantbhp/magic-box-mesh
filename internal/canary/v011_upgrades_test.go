// SPDX-License-Identifier: Apache-2.0

package canary

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestCanary_P95LatencyRollbackResistsSingleOutlier(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 14, 0, 0, 0, time.UTC))
	ctrl := NewController(planner.CanaryConfig{
		Enabled: true,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-p95",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m-p95",
				BaselinePoolID:  "pool-base",
				CanaryPoolID:    "pool-canary",
				Mode:            planner.CanarySplit,
				TrafficSplitPct: 20,
				AutoRollback: planner.AutoRollbackConfig{
					Enabled:                planner.BoolPtr(true),
					MinRequestsWindow:      20,
					WindowSec:              60,
					MaxErrorRatePct:        50.0,
					MaxTTFTRatioVsBaseline: 1.50,
					MaxTBTRatioVsBaseline:  1.50,
					MaxZombieTripsInWindow: 5,
				},
			},
		},
	}, WithClock(clock.Now))
	defer func() { _ = ctrl.Close() }()

	// 20 baseline samples at 100ms TTFT / 20ms TBT.
	for range 20 {
		ctrl.RecordOutcome("exp-p95", OutcomeSample{Role: RoleBaseline, TTFTMs: 100, TBTMs: 20})
	}
	// 19 fast canary samples (100ms / 20ms) + 1 extreme outlier (5000ms / 1000ms).
	// Arithmetic mean would be 345ms (3.45x > 1.50x), whereas p95 stays 100ms -> NO false rollback!
	for range 19 {
		ctrl.RecordOutcome("exp-p95", OutcomeSample{Role: RoleCanary, TTFTMs: 100, TBTMs: 20})
	}
	ctrl.RecordOutcome("exp-p95", OutcomeSample{Role: RoleCanary, TTFTMs: 5000, TBTMs: 1000})

	st, _ := ctrl.Status("exp-p95")
	if st.State != StateActive {
		t.Fatalf("single outlier triggered false rollback under p95 gate: %+v", st)
	}
	if st.CanaryP95TTFTMs != 100 || st.BaselineP95TTFTMs != 100 {
		t.Fatalf("expected p95 TTFT = 100ms for both, got canary=%v baseline=%v", st.CanaryP95TTFTMs, st.BaselineP95TTFTMs)
	}

	// Add a second slow sample (now 2/21 = 9.5% tail > 5%) -> p95 jumps to 5000ms -> rollback!
	ctrl.RecordOutcome("exp-p95", OutcomeSample{Role: RoleCanary, TTFTMs: 5000, TBTMs: 20})
	st2, _ := ctrl.Status("exp-p95")
	if st2.State != StateRolledBack {
		t.Fatalf("expected ROLLED_BACK once p95 breached 1.50x threshold, got %+v", st2)
	}
}

func TestCanary_RollbackActions(t *testing.T) {
	t.Run("log_only_keeps_experiment_active", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 6, 1, 15, 0, 0, 0, time.UTC))
		ctrl := NewController(planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-log-only",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "m",
					BaselinePoolID:  "base",
					CanaryPoolID:    "can",
					Mode:            planner.CanarySplit,
					TrafficSplitPct: 100,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						MinRequestsWindow:      2,
						WindowSec:              60,
						MaxErrorRatePct:        10,
						MaxZombieTripsInWindow: 1,
						RollbackAction:         "log_only",
					},
				},
			},
		}, WithClock(clock.Now))
		defer func() { _ = ctrl.Close() }()

		ctrl.RecordOutcome("exp-log-only", OutcomeSample{Role: RoleCanary, IsZombieTrip: true})
		st, _ := ctrl.Status("exp-log-only")
		if st.State != StateActive {
			t.Fatalf("log_only must keep StateActive, got %+v", st)
		}
		if st.RollbackReason == "" {
			t.Fatalf("expected recorded breach reason under log_only")
		}
	})

	t.Run("set_split_zero_keep_shadow_keeps_shadow_active", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 6, 1, 15, 0, 0, 0, time.UTC))
		ctrl := NewController(planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-keep-shadow",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "m",
					BaselinePoolID:  "base",
					CanaryPoolID:    "can",
					Mode:            planner.CanarySplitAndShadow,
					TrafficSplitPct: 50,
					ShadowSamplePct: 100,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						MinRequestsWindow:      2,
						WindowSec:              60,
						MaxErrorRatePct:        10,
						MaxZombieTripsInWindow: 1,
						RollbackAction:         "set_split_zero_keep_shadow",
					},
				},
			},
		}, WithClock(clock.Now))
		defer func() { _ = ctrl.Close() }()

		ctrl.RecordOutcome("exp-keep-shadow", OutcomeSample{Role: RoleCanary, IsZombieTrip: true})
		dec := ctrl.Decide("m", "", "force")
		if dec.Role != RoleBaseline || dec.TargetPoolID != "base" || !dec.RolledBack {
			t.Fatalf("expected live traffic on baseline after rollback, got %+v", dec)
		}
		if !dec.ShouldShadow || dec.ShadowPoolID != "can" {
			t.Fatalf("expected shadow kept active under set_split_zero_keep_shadow, got %+v", dec)
		}
	})
}

type panickingTransport struct{}

func (panickingTransport) RoundTrip(*http.Request) (*http.Response, error) {
	panic("simulated shadow transport panic")
}

func TestCanary_ShadowSSEMeasurementAnthropicHeadersAndPanicRecovery(t *testing.T) {
	t.Run("shadow_sse_measures_semantic_ttft_tbt_and_anthropic_headers", func(t *testing.T) {
		const anthEnv = "MBM_TEST_SHADOW_ANTH_KEY"
		t.Setenv(anthEnv, "shadow-anth-secret")

		var gotXAPIKey atomic.Value
		var gotAuth atomic.Value
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotXAPIKey.Store(r.Header.Get("x-api-key"))
			gotAuth.Store(r.Header.Get("Authorization"))
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl, _ := w.(http.Flusher)
			_, _ = fmt.Fprint(w, ": keep-alive\n\n")
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(25 * time.Millisecond)
			_, _ = fmt.Fprint(w, "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n")
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(15 * time.Millisecond)
			_, _ = fmt.Fprint(w, "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n\n")
			_, _ = fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
		}))
		defer srv.Close()

		ctrl := NewController(planner.CanaryConfig{
			Enabled:             true,
			MaxConcurrentShadow: 4,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-sse-shadow",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "claude-mesh",
					BaselinePoolID:  "base",
					CanaryPoolID:    "can",
					Mode:            planner.CanaryShadow,
					ShadowSamplePct: 100,
					ShadowTimeoutMs: 2000,
					AutoRollback:    planner.AutoRollbackConfig{Enabled: planner.BoolPtr(false)},
				},
			},
		})
		ctrl.Start(t.Context())
		defer func() { _ = ctrl.Close() }()

		ok := ctrl.DispatchShadow(ShadowRequest{
			ExperimentID:  "exp-sse-shadow",
			TargetPoolID:  "can",
			TargetSlice:   planner.SliceConfig{SliceID: "sl-1", Endpoint: srv.URL, APIKeyEnv: anthEnv},
			UpstreamModel: "claude-mesh",
			Method:        http.MethodPost,
			Path:          "/v1/messages",
			Body:          []byte(`{"model":"claude-mesh","stream":true}`),
		})
		if !ok {
			t.Fatalf("expected DispatchShadow to accept request")
		}

		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if st, _ := ctrl.Status("exp-sse-shadow"); st.CanarySamples >= 1 {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}

		st, _ := ctrl.Status("exp-sse-shadow")
		if st.CanarySamples != 1 || st.CanaryAvgTTFTMs < 15 || st.CanaryAvgTBTMs < 5 {
			t.Fatalf("expected real semantic SSE TTFT/TBT measured (skipping keepalive), got %+v", st)
		}
		if k, _ := gotXAPIKey.Load().(string); k != "shadow-anth-secret" {
			t.Fatalf("expected x-api-key on Anthropic shadow request, got %q", k)
		}
		if a, _ := gotAuth.Load().(string); a != "" {
			t.Fatalf("expected empty Authorization header on Anthropic shadow request, got %q", a)
		}
	})

	t.Run("shadow_panic_is_recovered_and_counted", func(t *testing.T) {
		ctrl := NewController(planner.CanaryConfig{
			Enabled:             true,
			MaxConcurrentShadow: 2,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-panic",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "m",
					BaselinePoolID:  "base",
					CanaryPoolID:    "can",
					Mode:            planner.CanaryShadow,
					ShadowSamplePct: 100,
					ShadowTimeoutMs: 1000,
					AutoRollback:    planner.AutoRollbackConfig{Enabled: planner.BoolPtr(false)},
				},
			},
		}, WithHTTPClient(&http.Client{Transport: panickingTransport{}}))
		ctrl.Start(t.Context())
		defer func() { _ = ctrl.Close() }()

		if !ctrl.DispatchShadow(ShadowRequest{
			ExperimentID: "exp-panic",
			TargetPoolID: "can",
			TargetSlice:  planner.SliceConfig{SliceID: "sl-1", Endpoint: "http://127.0.0.1:1"},
			Method:       http.MethodPost,
			Path:         "/v1/chat/completions",
			Body:         []byte(`{"model":"m"}`),
		}) {
			t.Fatalf("expected DispatchShadow to accept request")
		}

		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if st, _ := ctrl.Status("exp-panic"); st.ShadowPanics == 1 {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		if st, _ := ctrl.Status("exp-panic"); st.ShadowPanics != 1 {
			t.Fatalf("expected ShadowPanics=1 after recovered panic, got %+v", st)
		}
	})
}
