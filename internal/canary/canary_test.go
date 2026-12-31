// SPDX-License-Identifier: Apache-2.0

package canary

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start}
}

func (f *fakeClock) Now() time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.now
}

func (f *fakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	f.now = f.now.Add(d)
	f.mu.Unlock()
}

func TestCanary_StickyRollbackNoOscillation(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 4, 1, 12, 0, 0, 0, time.UTC))

	cfg := planner.CanaryConfig{
		Enabled:             true,
		HeaderOverride:      "X-MagicBox-Canary",
		MaxConcurrentShadow: 4,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-surgical-v1",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "deepseek-v3",
				BaselinePoolID:  "pool-vanilla",
				CanaryPoolID:    "pool-surgical",
				Mode:            planner.CanarySplitAndShadow,
				TrafficSplitPct: 50.0,
				ShadowSamplePct: 50.0,
				ShadowTimeoutMs: 1000,
				AutoRollback: planner.AutoRollbackConfig{
					Enabled:                planner.BoolPtr(true),
					MinRequestsWindow:      10,
					WindowSec:              60,
					MaxErrorRatePct:        5.0,
					MaxTTFTRatioVsBaseline: 1.5,
					MaxTBTRatioVsBaseline:  1.5,
					MaxZombieTripsInWindow: 3,
					StickyRollback:         planner.BoolPtr(true),
				},
			},
		},
	}

	// Deterministic RNG always returning 0.01 (1%), which would always hit canary while active.
	ctrl := NewController(
		cfg,
		WithClock(clock.Now),
		WithRandFloat64(func() float64 { return 0.01 }),
	)
	defer func() { _ = ctrl.Close() }()

	var rollbackCalls atomic.Int32
	var rollbackPool string
	var rollbackReason string
	ctrl.SetOnRollback(func(expID, canaryPoolID, reason string) {
		rollbackCalls.Add(1)
		rollbackPool = canaryPoolID
		rollbackReason = reason
		// Re-entrant Status() call verifies callback executes outside mutex (no deadlock).
		st, ok := ctrl.Status(expID)
		if !ok || st.State != StateRolledBack {
			t.Errorf("expected ROLLED_BACK inside onRollback callback, got ok=%v state=%s", ok, st.State)
		}
	})

	// Before rollback, RNG=1% routes to canary.
	before := ctrl.Decide("deepseek-v3", "", "")
	if before.Role != RoleCanary || before.TargetPoolID != "pool-surgical" || before.RolledBack {
		t.Fatalf("expected active canary route before rollback, got %+v", before)
	}

	// Feed 10 canary samples with 2 errors (20% > 5% max).
	for i := 0; i < 10; i++ {
		ctrl.RecordOutcome("exp-surgical-v1", OutcomeSample{
			Role:       RoleCanary,
			IsError:    i < 2,
			TTFTMs:     100,
			TBTMs:      20,
			ObservedAt: clock.Now(),
		})
	}

	if got := rollbackCalls.Load(); got != 1 {
		t.Fatalf("expected exactly 1 rollback callback, got %d", got)
	}
	if rollbackPool != "pool-surgical" || rollbackReason == "" {
		t.Fatalf("unexpected callback args pool=%q reason=%q", rollbackPool, rollbackReason)
	}

	st, ok := ctrl.Status("exp-surgical-v1")
	if !ok {
		t.Fatal("expected experiment status")
	}
	if st.State != StateRolledBack || st.EffectiveSplitPct != 0 || st.EffectiveShadowPct != 0 {
		t.Fatalf("expected ROLLED_BACK with 0%% split/shadow, got %+v", st)
	}

	// Advance fake clock 2 * WindowSec (120s) so all old error samples expire.
	clock.Advance(120 * time.Second)

	// Send 30 requests including headerOverride="force" — MUST hit canary 0/30 times.
	canaryHits := 0
	for i := 0; i < 30; i++ {
		override := ""
		if i%2 == 0 {
			override = "force"
		}
		dec := ctrl.Decide("deepseek-v3", "session-a", override)
		if dec.Role == RoleCanary || dec.TargetPoolID == "pool-surgical" || dec.ShouldShadow {
			canaryHits++
		}
		if dec.Role != RoleBaseline || dec.TargetPoolID != "pool-vanilla" || !dec.RolledBack || dec.RollbackReason == "" {
			t.Fatalf("request %d: expected sticky rollback baseline decision, got %+v", i, dec)
		}
	}
	if canaryHits != 0 {
		t.Fatalf("expected 0/30 canary hits during sticky rollback, got %d", canaryHits)
	}

	// Explicit Resume() clears sticky latch and resets windows cleanly.
	if err := ctrl.Resume("exp-surgical-v1"); err != nil {
		t.Fatalf("Resume failed: %v", err)
	}

	after := ctrl.Decide("deepseek-v3", "", "force")
	if after.Role != RoleCanary || after.TargetPoolID != "pool-surgical" || after.RolledBack {
		t.Fatalf("expected canary routing after Resume(), got %+v", after)
	}
}

func TestCanary_LatencyRatioAndZombieRollback(t *testing.T) {
	t.Run("TTFT_ratio_rollback", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 4, 1, 13, 0, 0, 0, time.UTC))
		ctrl := NewController(planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-ttft",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "qwen-72b",
					BaselinePoolID:  "pool-base",
					CanaryPoolID:    "pool-canary",
					Mode:            planner.CanarySplit,
					TrafficSplitPct: 20,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						MinRequestsWindow:      5,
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

		// 5 canary samples with slow TTFT (200ms), only 4 baseline samples so far -> NOT rolled back yet.
		for i := 0; i < 5; i++ {
			ctrl.RecordOutcome("exp-ttft", OutcomeSample{Role: RoleCanary, TTFTMs: 200, TBTMs: 20})
		}
		for i := 0; i < 4; i++ {
			ctrl.RecordOutcome("exp-ttft", OutcomeSample{Role: RoleBaseline, TTFTMs: 100, TBTMs: 20})
		}
		if st, _ := ctrl.Status("exp-ttft"); st.State != StateActive {
			t.Fatalf("expected ACTIVE before baseline hits MinRequestsWindow, got %s", st.State)
		}

		// 5th baseline sample completes window -> 200ms > 100ms * 1.50 triggers rollback.
		ctrl.RecordOutcome("exp-ttft", OutcomeSample{Role: RoleBaseline, TTFTMs: 100, TBTMs: 20})
		st, _ := ctrl.Status("exp-ttft")
		if st.State != StateRolledBack {
			t.Fatalf("expected ROLLED_BACK on TTFT ratio breach, got %+v", st)
		}
		if st.CanaryAvgTTFTMs != 200 || st.BaselineAvgTTFTMs != 100 {
			t.Fatalf("unexpected TTFT averages: canary=%v baseline=%v", st.CanaryAvgTTFTMs, st.BaselineAvgTTFTMs)
		}
	})

	t.Run("TBT_ratio_rollback", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 4, 1, 13, 10, 0, 0, time.UTC))
		ctrl := NewController(planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-tbt",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "qwen-72b",
					BaselinePoolID:  "pool-base",
					CanaryPoolID:    "pool-canary",
					Mode:            planner.CanarySplit,
					TrafficSplitPct: 20,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						MinRequestsWindow:      5,
						WindowSec:              60,
						MaxErrorRatePct:        50.0,
						MaxTTFTRatioVsBaseline: 2.0,
						MaxTBTRatioVsBaseline:  1.35,
						MaxZombieTripsInWindow: 5,
					},
				},
			},
		}, WithClock(clock.Now))
		defer func() { _ = ctrl.Close() }()

		for i := 0; i < 5; i++ {
			ctrl.RecordOutcome("exp-tbt", OutcomeSample{Role: RoleBaseline, TTFTMs: 100, TBTMs: 20})
		}
		for i := 0; i < 5; i++ {
			ctrl.RecordOutcome("exp-tbt", OutcomeSample{Role: RoleCanary, TTFTMs: 110, TBTMs: 30}) // 30 > 20 * 1.35 = 27
		}
		st, _ := ctrl.Status("exp-tbt")
		if st.State != StateRolledBack {
			t.Fatalf("expected ROLLED_BACK on TBT ratio breach, got %+v", st)
		}
	})

	t.Run("immediate_zombie_trip_rollback_before_min_requests", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 4, 1, 13, 20, 0, 0, time.UTC))
		ctrl := NewController(planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-zombie",
					Enabled:         planner.BoolPtr(true),
					ModelID:         "deepseek-r1",
					BaselinePoolID:  "pool-base",
					CanaryPoolID:    "pool-canary",
					Mode:            planner.CanarySplit,
					TrafficSplitPct: 10,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						MinRequestsWindow:      20, // High min window; zombie must still trip immediately at 1!
						WindowSec:              60,
						MaxErrorRatePct:        5.0,
						MaxTTFTRatioVsBaseline: 1.5,
						MaxTBTRatioVsBaseline:  1.35,
						MaxZombieTripsInWindow: 1,
					},
				},
			},
		}, WithClock(clock.Now))
		defer func() { _ = ctrl.Close() }()

		var tripped atomic.Bool
		ctrl.SetOnRollback(func(expID, canaryPoolID, reason string) {
			tripped.Store(true)
		})

		ctrl.RecordOutcome("exp-zombie", OutcomeSample{
			Role:         RoleCanary,
			IsZombieTrip: true,
		})

		if !tripped.Load() {
			t.Fatal("expected immediate zombie rollback callback")
		}
		st, _ := ctrl.Status("exp-zombie")
		if st.State != StateRolledBack || st.CanarySamples != 1 || st.CanaryZombieTrips != 1 {
			t.Fatalf("expected immediate ROLLED_BACK on 1st zombie trip, got %+v", st)
		}
	})
}

func TestCanary_ShadowIsolationBoundsAndHeaderSanitization(t *testing.T) {
	releaseHung := make(chan struct{})
	var closeHungOnce sync.Once
	unlockHung := func() {
		closeHungOnce.Do(func() { close(releaseHung) })
	}
	defer unlockHung()

	type capturedReq struct {
		shadowHdr   string
		authHdr     string
		cookieHdr   string
		apiKeyHdr   string
		adminKeyHdr string
		proxyAuth   string
		corrID      string
		modelField  string
		path        string
		rawQuery    string
	}
	var capMu sync.Mutex
	var captured []capturedReq
	reachedTwo := make(chan struct{})
	var inHandler atomic.Int32

	hungSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(body, &parsed)
		modelStr, _ := parsed["model"].(string)

		capMu.Lock()
		captured = append(captured, capturedReq{
			shadowHdr:   r.Header.Get(ShadowHeaderName),
			authHdr:     r.Header.Get("Authorization"),
			cookieHdr:   r.Header.Get("Cookie"),
			apiKeyHdr:   r.Header.Get("X-Api-Key"),
			adminKeyHdr: r.Header.Get("X-Admin-API-Key"),
			proxyAuth:   r.Header.Get("Proxy-Authorization"),
			corrID:      r.Header.Get("X-Correlation-ID"),
			modelField:  modelStr,
			path:        r.URL.Path,
			rawQuery:    r.URL.RawQuery,
		})
		capMu.Unlock()

		if inHandler.Add(1) == 2 {
			close(reachedTwo)
		}

		select {
		case <-releaseHung:
		case <-r.Context().Done():
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer hungSrv.Close()
	defer unlockHung()

	ctrl := NewController(planner.CanaryConfig{
		Enabled:             true,
		HeaderOverride:      "X-MagicBox-Canary",
		MaxConcurrentShadow: 2,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-shadow",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "llama-70b",
				BaselinePoolID:  "pool-base",
				CanaryPoolID:    "pool-canary",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 100,
				ShadowTimeoutMs: 5000,
				AutoRollback: planner.AutoRollbackConfig{
					Enabled: planner.BoolPtr(false),
				},
			},
		},
	})

	ctrl.Start(t.Context())

	// 1) Oversized 300 KiB payload must be rejected & counted as dropped.
	oversized := bytes.Repeat([]byte("a"), 300*1024)
	if ok := ctrl.DispatchShadow(ShadowRequest{
		ExperimentID:  "exp-shadow",
		TargetPoolID:  "pool-canary",
		TargetSlice:   planner.SliceConfig{SliceID: "sl-1", Endpoint: hungSrv.URL},
		UpstreamModel: "upstream/llama-70b-surgical",
		Method:        http.MethodPost,
		Path:          "/v1/chat/completions",
		Body:          oversized,
	}); ok {
		t.Fatal("expected oversized 300 KiB shadow payload to be dropped")
	}

	// 2) Loop-header request carrying X-MagicBox-Shadow: 1 must be dropped.
	loopHdr := make(http.Header)
	loopHdr.Set(ShadowHeaderName, "1")
	if ok := ctrl.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-shadow",
		TargetPoolID: "pool-canary",
		TargetSlice:  planner.SliceConfig{SliceID: "sl-1", Endpoint: hungSrv.URL},
		Headers:      loopHdr,
		Body:         []byte(`{"model":"llama-70b"}`),
	}); ok {
		t.Fatal("expected recursive shadow request carrying X-MagicBox-Shadow to be dropped")
	}

	// 3) Burst 20 requests with sensitive headers against MaxConcurrentShadow=2 hung server.
	dispatched := 0
	dropped := 0
	for i := 0; i < 20; i++ {
		hdr := make(http.Header)
		hdr.Set("Authorization", "Bearer secret-tok")
		hdr.Set("Proxy-Authorization", "Basic secret-proxy")
		hdr.Set("Cookie", "session=secret-cookie")
		hdr.Set("X-Api-Key", "secret-api-key")
		hdr.Set("X-Admin-API-Key", "secret-admin-key")
		hdr.Set("Content-Type", "application/json")

		accepted := ctrl.DispatchShadow(ShadowRequest{
			ExperimentID:  "exp-shadow",
			TargetPoolID:  "pool-canary",
			TargetSlice:   planner.SliceConfig{SliceID: "sl-1", Endpoint: hungSrv.URL},
			UpstreamModel: "upstream/llama-70b-surgical",
			Method:        http.MethodPost,
			Path:          "/v1/chat/completions",
			RawQuery:      "trace=1",
			Headers:       hdr,
			Body:          []byte(`{"model":"llama-70b","messages":[{"role":"user","content":"hi"}]}`),
			CorrelationID: "corr-shadow-test",
		})
		// Mutate caller header immediately to verify zero race with shadow goroutine.
		hdr.Set("Authorization", "mutated-after-dispatch")
		if accepted {
			dispatched++
		} else {
			dropped++
		}
	}

	if dispatched != 2 {
		t.Fatalf("expected exactly 2 bounded shadow dispatches, got %d", dispatched)
	}
	if dropped != 18 {
		t.Fatalf("expected exactly 18 semaphore-dropped shadow requests in burst, got %d", dropped)
	}

	select {
	case <-reachedTwo:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for 2 shadow requests to reach hung backend")
	}

	st, ok := ctrl.Status("exp-shadow")
	if !ok {
		t.Fatal("expected exp-shadow status")
	}
	if st.ShadowDispatched != 2 {
		t.Fatalf("expected ShadowDispatched == 2, got %d", st.ShadowDispatched)
	}
	// 18 semaphore drops + 1 oversized + 1 loop guard = 20 (>= 18).
	if st.ShadowDropped < 18 {
		t.Fatalf("expected ShadowDropped >= 18, got %d", st.ShadowDropped)
	}

	capMu.Lock()
	if len(captured) != 2 {
		capMu.Unlock()
		t.Fatalf("expected 2 captured shadow requests, got %d", len(captured))
	}
	for idx, c := range captured {
		if c.shadowHdr != "1" {
			t.Errorf("req %d: expected %s=1, got %q", idx, ShadowHeaderName, c.shadowHdr)
		}
		if c.authHdr != "" || c.cookieHdr != "" || c.apiKeyHdr != "" || c.adminKeyHdr != "" || c.proxyAuth != "" {
			t.Errorf("req %d: sensitive headers leaked: %+v", idx, c)
		}
		if c.modelField != "upstream/llama-70b-surgical" {
			t.Errorf("req %d: expected rewritten model upstream/llama-70b-surgical, got %q", idx, c.modelField)
		}
		if c.corrID != "corr-shadow-test" || c.path != "/v1/chat/completions" || c.rawQuery != "trace=1" {
			t.Errorf("req %d: unexpected metadata: %+v", idx, c)
		}
	}
	capMu.Unlock()

	// Concurrent Close() + DispatchShadow() storm under -race must never panic (TRAP-10).
	var stormWG sync.WaitGroup
	for i := 0; i < 8; i++ {
		stormWG.Add(1)
		go func() {
			defer stormWG.Done()
			for j := 0; j < 25; j++ {
				ctrl.DispatchShadow(ShadowRequest{
					ExperimentID: "exp-shadow",
					TargetPoolID: "pool-canary",
					TargetSlice:  planner.SliceConfig{SliceID: "sl-1", Endpoint: hungSrv.URL},
					Body:         []byte(`{"model":"llama-70b"}`),
				})
			}
		}()
	}

	unlockHung()
	if err := ctrl.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	// Idempotent second Close().
	if err := ctrl.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}
	stormWG.Wait()

	// Post-Close DispatchShadow MUST return false with zero panics.
	if ctrl.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-shadow",
		TargetPoolID: "pool-canary",
		TargetSlice:  planner.SliceConfig{SliceID: "sl-1", Endpoint: hungSrv.URL},
		Body:         []byte(`{"model":"llama-70b"}`),
	}) {
		t.Fatal("expected DispatchShadow to return false after Close()")
	}
}

func TestCanary_ShadowOwnAPIKeyRedirectBlockAndPanicRecovery(t *testing.T) {
	t.Setenv("TEST_SHADOW_SLICE_TOKEN", "slice-owned-bearer-value")

	var trapHits atomic.Int32
	trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		trapHits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer trapSrv.Close()

	var gotAuth atomic.Value
	redirectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth.Store(r.Header.Get("Authorization"))
		http.Redirect(w, r, trapSrv.URL+"/imds", http.StatusFound)
	}))
	defer redirectSrv.Close()

	ctrl := NewController(planner.CanaryConfig{
		Enabled:             true,
		MaxConcurrentShadow: 4,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-redir",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m1",
				BaselinePoolID:  "base",
				CanaryPoolID:    "can",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 100,
				ShadowTimeoutMs: 2000,
				AutoRollback: planner.AutoRollbackConfig{
					Enabled:           planner.BoolPtr(true),
					MinRequestsWindow: 1,
					WindowSec:         60,
					MaxErrorRatePct:   1.0,
				},
			},
		},
	})

	rolledBackCh := make(chan struct{}, 1)
	ctrl.SetOnRollback(func(_, _, _ string) {
		select {
		case rolledBackCh <- struct{}{}:
		default:
		}
	})

	if !ctrl.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-redir",
		TargetPoolID: "can",
		TargetSlice: planner.SliceConfig{
			SliceID:   "sl-redir",
			Endpoint:  redirectSrv.URL,
			APIKeyEnv: "TEST_SHADOW_SLICE_TOKEN",
		},
		Body: []byte(`{"model":"m1"}`),
	}) {
		t.Fatal("expected shadow dispatch to succeed")
	}

	// Wait deterministically for the background shadow worker to record the 302 error
	// and trigger rollback before closing the controller.
	select {
	case <-rolledBackCh:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for shadow 302 error to trigger rollback")
	}

	if err := ctrl.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	if trapHits.Load() != 0 {
		t.Fatalf("expected 0 hits on redirect trap server (TRAP-08), got %d", trapHits.Load())
	}
	if auth, _ := gotAuth.Load().(string); auth != "Bearer slice-owned-bearer-value" {
		t.Fatalf("expected slice-owned Authorization header, got %q", auth)
	}

	// Blocked 302 counts as shadow error and triggers rollback (MinRequestsWindow=1).
	st, ok := ctrl.Status("exp-redir")
	if !ok || st.State != StateRolledBack || st.CanarySamples != 1 || st.CanaryErrorRatePct != 100 {
		t.Fatalf("expected shadow 302 to record error and trigger rollback, got %+v", st)
	}

	// Verify panic inside custom RoundTripper is recovered cleanly without crashing proxy.
	panicClient := &http.Client{
		Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			panic("simulated shadow transport panic")
		}),
	}
	ctrlPanic := NewController(planner.CanaryConfig{
		Enabled:             true,
		MaxConcurrentShadow: 2,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-panic",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m2",
				BaselinePoolID:  "base",
				CanaryPoolID:    "can",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 100,
			},
		},
	}, WithHTTPClient(panicClient))

	if !ctrlPanic.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-panic",
		TargetPoolID: "can",
		TargetSlice:  planner.SliceConfig{SliceID: "sl-p", Endpoint: "http://127.0.0.1:1"},
		Body:         []byte(`{"model":"m2"}`),
	}) {
		t.Fatal("expected dispatch acceptance before panic recovery")
	}
	if err := ctrlPanic.Close(); err != nil {
		t.Fatalf("Close after recovered panic failed: %v", err)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestCanary_SessionStickinessAndSnapshotIsolation(t *testing.T) {
	ctrl := NewController(planner.CanaryConfig{
		Enabled: true,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:      "exp-sticky",
				Enabled:           planner.BoolPtr(true),
				ModelID:           "deepseek-v3",
				BaselinePoolID:    "pool-base",
				CanaryPoolID:      "pool-canary",
				Mode:              planner.CanarySplit,
				TrafficSplitPct:   50.0,
				SessionStickiness: true,
			},
		},
	})
	defer func() { _ = ctrl.Close() }()

	// Every session key must stick deterministically to the same role across repeated calls.
	seenBaseline := 0
	seenCanary := 0
	for i := 0; i < 40; i++ {
		sessionKey := "tenant-session-" + string(rune('A'+i%26)) + string(rune('0'+i/26))
		first := ctrl.Decide("deepseek-v3", sessionKey, "")
		for j := 0; j < 10; j++ {
			next := ctrl.Decide("deepseek-v3", sessionKey, "")
			if next.Role != first.Role || next.TargetPoolID != first.TargetPoolID {
				t.Fatalf("session %q oscillated between %s and %s", sessionKey, first.Role, next.Role)
			}
		}
		if first.Role == RoleCanary {
			seenCanary++
		} else if first.Role == RoleBaseline {
			seenBaseline++
		}
	}
	if seenBaseline == 0 || seenCanary == 0 {
		t.Fatalf("expected sticky hash to distribute across both baseline (%d) and canary (%d)", seenBaseline, seenCanary)
	}

	// SnapshotAll returns a fresh map (mutating it must not affect internal state).
	snap := ctrl.SnapshotAll()
	if len(snap) != 1 {
		t.Fatalf("expected 1 experiment in SnapshotAll, got %d", len(snap))
	}
	delete(snap, "exp-sticky")
	if _, ok := ctrl.Status("exp-sticky"); !ok {
		t.Fatal("mutating SnapshotAll map unexpectedly affected internal state")
	}

	// Manual TriggerRollback + Resume error handling on unknown experiment.
	if err := ctrl.TriggerRollback("missing", "test"); err == nil {
		t.Fatal("expected error on unknown experiment TriggerRollback")
	}
	if err := ctrl.Resume("missing"); err == nil {
		t.Fatal("expected error on unknown experiment Resume")
	}
	if err := ctrl.TriggerRollback("exp-sticky", "operator halt"); err != nil {
		t.Fatalf("TriggerRollback failed: %v", err)
	}
	dec := ctrl.Decide("deepseek-v3", "any", "force")
	if !dec.RolledBack || dec.Role != RoleBaseline || dec.RollbackReason != "operator halt" {
		t.Fatalf("expected manual rollback decision, got %+v", dec)
	}
}

func TestCanary_ModesOverridesDrainCapAndStartCancel(t *testing.T) {
	// 1) Disabled config returns RoleNone and refuses Resume.
	disabledCtrl := NewController(planner.CanaryConfig{
		Enabled: false,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:   "exp-disabled",
				Enabled:        planner.BoolPtr(true),
				ModelID:        "m-dis",
				BaselinePoolID: "base",
				CanaryPoolID:   "can",
				Mode:           planner.CanarySplit,
			},
		},
	})
	defer func() { _ = disabledCtrl.Close() }()
	if dec := disabledCtrl.Decide("m-dis", "s1", "force"); dec.Role != RoleNone {
		t.Fatalf("expected RoleNone when globally disabled, got %+v", dec)
	}
	if err := disabledCtrl.Resume("exp-disabled"); err == nil {
		t.Fatal("expected error resuming disabled experiment")
	}

	// 2) SplitAndShadow mode + headerOverride variants ("baseline", "shadow", "force").
	rngVal := 0.80 // 80% > 20% split, < 90% shadow
	ctrl := NewController(planner.CanaryConfig{
		Enabled: true,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-both",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m-both",
				BaselinePoolID:  "base",
				CanaryPoolID:    "can",
				Mode:            planner.CanarySplitAndShadow,
				TrafficSplitPct: 20,
				ShadowSamplePct: 90,
			},
		},
	}, WithRandFloat64(func() float64 { return rngVal }))
	defer func() { _ = ctrl.Close() }()

	if dec := ctrl.Decide("m-both", "", ""); dec.Role != RoleBaseline || !dec.ShouldShadow || dec.ShadowPoolID != "can" {
		t.Fatalf("expected baseline+shadow in split_and_shadow mode, got %+v", dec)
	}
	if dec := ctrl.Decide("m-both", "", "baseline"); dec.Role != RoleBaseline || dec.ShouldShadow {
		t.Fatalf("expected baseline-only on baseline override, got %+v", dec)
	}
	if dec := ctrl.Decide("m-both", "", "shadow"); dec.Role != RoleBaseline || !dec.ShouldShadow || dec.ShadowPoolID != "can" {
		t.Fatalf("expected baseline+shadow on shadow override, got %+v", dec)
	}

	// 3) Large 128 KiB shadow response is drained capped at 64 KiB cleanly and recorded.
	doneSrv := make(chan struct{})
	largeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(bytes.Repeat([]byte("x"), 128*1024))
	}))
	defer largeSrv.Close()

	ctrlDrain := NewController(planner.CanaryConfig{
		Enabled:             true,
		MaxConcurrentShadow: 2,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-drain",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m-drain",
				BaselinePoolID:  "base",
				CanaryPoolID:    "can",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 100,
				ShadowTimeoutMs: 2000,
			},
		},
	})

	if !ctrlDrain.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-drain",
		TargetPoolID: "can",
		TargetSlice:  planner.SliceConfig{SliceID: "sl-d", Endpoint: largeSrv.URL},
		Body:         []byte(`{"model":"m-drain"}`),
	}) {
		t.Fatal("expected shadow dispatch to succeed")
	}

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if st, ok := ctrlDrain.Status("exp-drain"); ok && st.CanarySamples == 1 {
			close(doneSrv)
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	select {
	case <-doneSrv:
	default:
		t.Fatal("timed out waiting for capped shadow drain outcome")
	}
	if err := ctrlDrain.Close(); err != nil {
		t.Fatalf("ctrlDrain Close failed: %v", err)
	}

	// 4) Cancelling parent context passed to Start(ctx) cancels in-flight hung shadow.
	startedHung := make(chan struct{})
	cancelledHung := make(chan struct{})
	releaseCancelSrv := make(chan struct{})
	var closeReleaseOnce sync.Once
	unlockCancelSrv := func() {
		closeReleaseOnce.Do(func() { close(releaseCancelSrv) })
	}
	cancelSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Drain request body so net/http activates background disconnect detection.
		_, _ = io.Copy(io.Discard, r.Body)
		close(startedHung)
		select {
		case <-r.Context().Done():
			close(cancelledHung)
		case <-releaseCancelSrv:
		}
		w.WriteHeader(http.StatusRequestTimeout)
	}))
	defer cancelSrv.Close()
	defer unlockCancelSrv()

	parentCtx, parentCancel := context.WithCancel(t.Context())
	ctrlCancel := NewController(planner.CanaryConfig{
		Enabled:             true,
		MaxConcurrentShadow: 2,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-cancel",
				Enabled:         planner.BoolPtr(true),
				ModelID:         "m-cancel",
				BaselinePoolID:  "base",
				CanaryPoolID:    "can",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 100,
				ShadowTimeoutMs: 10000,
			},
		},
	})
	ctrlCancel.Start(parentCtx)

	if !ctrlCancel.DispatchShadow(ShadowRequest{
		ExperimentID: "exp-cancel",
		TargetPoolID: "can",
		TargetSlice:  planner.SliceConfig{SliceID: "sl-c", Endpoint: cancelSrv.URL},
		Body:         []byte(`{"model":"m-cancel"}`),
	}) {
		t.Fatal("expected dispatch for start-cancel test")
	}

	select {
	case <-startedHung:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for shadow request to reach cancelSrv")
	}
	parentCancel()
	select {
	case <-cancelledHung:
	case <-time.After(3 * time.Second):
		t.Fatal("expected parentCtx cancellation to abort in-flight shadow")
	}
	if err := ctrlCancel.Close(); err != nil {
		t.Fatalf("ctrlCancel Close failed: %v", err)
	}
}
