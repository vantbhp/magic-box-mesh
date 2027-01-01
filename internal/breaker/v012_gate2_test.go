// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestGate2_G2SlidingWindowZombieCountTripsWithInterleavedSuccesses(t *testing.T) {
	clock := newFakeClock(time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC))
	mgr := NewManager(planner.CircuitBreakerConfig{
		Enabled:                 planner.BoolPtr(true),
		ConsecutiveStallsToTrip: 3,
		WindowSec:               30,
		MinWindowSamples:        50, // High so zombie_rate_threshold does not trigger first.
		ZombieRateThreshold:     0.90,
		WindowZombieCountToTrip: 3,
		OpenCooldownMs:          15000,
		HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
	}, []string{"sl-muse"}, WithClock(clock.Now))
	defer func() { _ = mgr.Close() }()

	// Interleave successes between TBT zombies: consecutive count resets to 0 after each success,
	// but sliding-window zombie count MUST accumulate to 3 and trip OPEN!
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	clock.Advance(2 * time.Second)
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 250, ObservedAt: clock.Now()})
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 250, ObservedAt: clock.Now()})
	clock.Advance(2 * time.Second)
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	clock.Advance(2 * time.Second)
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 250, ObservedAt: clock.Now()})

	if st, _ := mgr.Status("sl-muse"); st.State != StateClosed || st.ConsecutiveZombies != 0 || st.WindowZombies != 2 {
		t.Fatalf("expected CLOSED with ConsecutiveZombies=0 WindowZombies=2 before 3rd stall, got %+v", st)
	}

	clock.Advance(2 * time.Second)
	mgr.RecordOutcome("sl-muse", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})

	st, _ := mgr.Status("sl-muse")
	if st.State != StateOpen {
		t.Fatalf("expected OPEN on 3rd non-consecutive zombie inside window, got %+v", st)
	}
	if st.LastTripReason != "window_tbt_zombie:3" {
		t.Fatalf("LastTripReason = %q, want %q", st.LastTripReason, "window_tbt_zombie:3")
	}
}

func TestGate2_G2SlowBurnTTFTEWMAAndAutoRecovery(t *testing.T) {
	clock := newFakeClock(time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC))

	t.Run("marks_degraded_without_poisoning_baseline_and_recovers", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                planner.BoolPtr(true),
			SlowBurnTTFTRatio:      4.0,
			SlowBurnMinSamples:     5,
			SlowBurnTripOnDegraded: false,
			HalfOpenProbe:          planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-qwen"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		// 5 healthy warmup samples at 200ms establish baseline=200ms.
		for range 5 {
			mgr.RecordOutcome("sl-qwen", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 200.0, ObservedAt: clock.Now()})
		}
		st, _ := mgr.Status("sl-qwen")
		if st.Degraded || st.BaselineTTFTMs != 200.0 || st.EWMATTFTMs != 200.0 {
			t.Fatalf("unexpected post-warmup state: %+v", st)
		}

		// Contention hits: 1600ms TTFT (8x baseline). After 2 samples EWMA = 812.5ms >= 800ms (4x).
		mgr.RecordOutcome("sl-qwen", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 1600.0, ObservedAt: clock.Now()})
		mgr.RecordOutcome("sl-qwen", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 1600.0, ObservedAt: clock.Now()})

		stDeg, _ := mgr.Status("sl-qwen")
		if !stDeg.Degraded || stDeg.State != StateClosed {
			t.Fatalf("expected Degraded=true and State=CLOSED, got %+v", stDeg)
		}
		if stDeg.BaselineTTFTMs != 200.0 {
			t.Fatalf("slow-burn spikes poisoned baseline TTFT: got %.2f, want 200.0", stDeg.BaselineTTFTMs)
		}

		// Latency recovers to 200ms -> Degraded automatically clears!
		mgr.RecordOutcome("sl-qwen", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 200.0, ObservedAt: clock.Now()})
		stRec, _ := mgr.Status("sl-qwen")
		if stRec.Degraded {
			t.Fatalf("expected Degraded to clear after EWMA recovery, got %+v", stRec)
		}
	})

	t.Run("slow_burn_trip_on_degraded_trips_breaker_open", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                planner.BoolPtr(true),
			SlowBurnTTFTMs:         900.0,
			SlowBurnMinSamples:     3,
			SlowBurnTripOnDegraded: true,
			OpenCooldownMs:         10000,
			HalfOpenProbe:          planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-slow"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		for range 3 {
			mgr.RecordOutcome("sl-slow", RequestOutcome{Kind: OutcomeSuccess, TTFTMs: 1200.0, ObservedAt: clock.Now()})
		}
		st, _ := mgr.Status("sl-slow")
		if st.State != StateOpen || st.LastTripReason != "slow_burn_ttft_degraded" {
			t.Fatalf("expected OPEN with slow_burn_ttft_degraded, got %+v", st)
		}
	})
}

func TestGate2_G3HealthAssistedFastReprobeZeroThunderingHerdAndAntiFlap(t *testing.T) {
	t.Run("anti_flap_floor_enforced_after_half_open_failure", func(t *testing.T) {
		clock := newFakeClock(time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC))
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:        planner.BoolPtr(true),
			OpenCooldownMs: 15000,
			MaxCooldownMs:  60000,
			HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-flap"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		if err := mgr.ForceOpen("sl-flap", "initial_trip"); err != nil {
			t.Fatalf("ForceOpen: %v", err)
		}
		// Advance past 15s cooldown -> HALF_OPEN -> fail probe -> trips OPEN for 30s and stamps lastHalfOpenFailureAt.
		clock.Advance(15 * time.Second)
		allowed, rel := mgr.Allow("sl-flap")
		if !allowed {
			t.Fatalf("expected HALF_OPEN admission")
		}
		failTime := clock.Now()
		mgr.RecordOutcome("sl-flap", RequestOutcome{Kind: OutcomeHTTP5xx, StatusCode: 503, ObservedAt: failTime})
		rel()

		// 500ms later, feed 2 consecutive healthy scrapes -> OpenUntil must NOT be pulled earlier than failTime + 5s!
		clock.Advance(500 * time.Millisecond)
		mgr.NotifyScrapeHealth("sl-flap", true)
		mgr.NotifyScrapeHealth("sl-flap", true)

		st, _ := mgr.Status("sl-flap")
		wantFloor := failTime.Add(5 * time.Second)
		if st.OpenUntil.Before(wantFloor) {
			t.Fatalf("anti-flap floor violated: openUntil=%v < floor=%v", st.OpenUntil, wantFloor)
		}
		if !st.OpenUntil.Equal(wantFloor) {
			t.Fatalf("expected openUntil pulled to anti-flap floor %v (from 30s backoff), got %v", wantFloor, st.OpenUntil)
		}
	})

	t.Run("fast_reprobe_recovers_under_3s_with_zero_thundering_herd", func(t *testing.T) {
		var (
			probeHits       atomic.Int32
			inFlightProbes  atomic.Int32
			maxActiveProbes atomic.Int32
		)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			cur := inFlightProbes.Add(1)
			for {
				prev := maxActiveProbes.Load()
				if cur <= prev || maxActiveProbes.CompareAndSwap(prev, cur) {
					break
				}
			}
			probeHits.Add(1)
			time.Sleep(30 * time.Millisecond)
			inFlightProbes.Add(-1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"id":"ok","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`))
		}))
		defer srv.Close()

		cfg := planner.CircuitBreakerConfig{
			Enabled:           planner.BoolPtr(true),
			OpenCooldownMs:    60000, // 60s normal cooldown
			MaxCooldownMs:     60000,
			HalfOpenMaxProbes: 1,
			HalfOpenProbe: planner.HalfOpenProbeConfig{
				Enabled:          planner.BoolPtr(true),
				EndpointPath:     "/v1/chat/completions",
				Prompt:           "ping",
				MaxTokens:        4,
				ProbeTimeoutMs:   1000,
				SuccessThreshold: 2,
			},
		}

		mgr := NewManager(cfg, []string{"sl-fast"},
			WithProbeTargets(map[string]ProbeTarget{
				"sl-fast": {
					SliceID:         "sl-fast",
					Endpoint:        srv.URL,
					UpstreamModelID: "m",
					APIProtocols:    []string{"openai_chat"},
				},
			}),
			WithProbeInterval(50*time.Millisecond),
		)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		mgr.Start(ctx)
		defer func() { _ = mgr.Close() }()

		if err := mgr.ForceOpen("sl-fast", "kill9_restart"); err != nil {
			t.Fatalf("ForceOpen: %v", err)
		}

		// Continuously hammer Allow() from 8 concurrent user goroutines while OPEN & HALF_OPEN.
		var herdViolations atomic.Int32
		stopHammer := make(chan struct{})
		var hammerWG sync.WaitGroup
		for range 8 {
			hammerWG.Add(1)
			go func() {
				defer hammerWG.Done()
				for {
					select {
					case <-stopHammer:
						return
					default:
						stBefore, _ := mgr.Status("sl-fast")
						if stBefore.State == StateOpen || stBefore.State == StateHalfOpen {
							if allowed, rel := mgr.Allow("sl-fast"); allowed {
								stAfter, _ := mgr.Status("sl-fast")
								rel()
								if stAfter.State != StateClosed {
									herdViolations.Add(1)
								}
							}
						}
						time.Sleep(5 * time.Millisecond)
					}
				}
			}()
		}

		start := time.Now()
		mgr.NotifyScrapeHealth("sl-fast", true)
		mgr.NotifyScrapeHealth("sl-fast", true)

		recovered := false
		deadline := start.Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if st, _ := mgr.Status("sl-fast"); st.State == StateClosed {
				recovered = true
				break
			}
			time.Sleep(25 * time.Millisecond)
		}
		elapsed := time.Since(start)
		close(stopHammer)
		hammerWG.Wait()

		if !recovered {
			st, _ := mgr.Status("sl-fast")
			t.Fatalf("health-assisted fast re-probe did not recover within 3s (state=%+v probes=%d)", st, probeHits.Load())
		}
		if elapsed >= 3*time.Second {
			t.Fatalf("recovery took %v, want < 3s", elapsed)
		}
		if herdViolations.Load() != 0 {
			t.Fatalf("thundering herd violation: %d user Allow() calls admitted during OPEN/HALF_OPEN", herdViolations.Load())
		}
		if maxActiveProbes.Load() > 1 || probeHits.Load() < 2 {
			t.Fatalf("expected single-flight active probes (>=2 total, max 1 concurrent), got total=%d maxConcurrent=%d",
				probeHits.Load(), maxActiveProbes.Load())
		}
	})
}

func TestGate2_G3SIGSTOPScrapeAndStreamStallFastDetect(t *testing.T) {
	clock := newFakeClock(time.Date(2027, 1, 1, 16, 0, 0, 0, time.UTC))

	t.Run("idle_slice_scrape_failures_do_not_trip", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:        planner.BoolPtr(true),
			OpenCooldownMs: 15000,
			HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-idle"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		mgr.ObserveTelemetry("sl-idle", TelemetrySample{ScrapeOK: false, ActiveInFlight: 0, ScrapeSeq: 1, ObservedAt: clock.Now()})
		mgr.ObserveTelemetry("sl-idle", TelemetrySample{ScrapeOK: false, ActiveInFlight: 0, ScrapeSeq: 2, ObservedAt: clock.Now()})
		if st, _ := mgr.Status("sl-idle"); st.State != StateClosed {
			t.Fatalf("idle slice must stay CLOSED on scrape failure, got %+v", st)
		}
	})

	t.Run("active_inflight_plus_2_scrape_failures_trips_fast", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:        planner.BoolPtr(true),
			OpenCooldownMs: 15000,
			HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-sigstop-1"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		mgr.ObserveTelemetry("sl-sigstop-1", TelemetrySample{ScrapeOK: false, ActiveInFlight: 2, ScrapeSeq: 1, ObservedAt: clock.Now()})
		if st, _ := mgr.Status("sl-sigstop-1"); st.State != StateClosed {
			t.Fatalf("single scrape failure must not trip yet, got %+v", st)
		}
		// Duplicate ScrapeSeq must be deduplicated cleanly.
		mgr.ObserveTelemetry("sl-sigstop-1", TelemetrySample{ScrapeOK: false, ActiveInFlight: 2, ScrapeSeq: 1, ObservedAt: clock.Now()})
		if st, _ := mgr.Status("sl-sigstop-1"); st.State != StateClosed {
			t.Fatalf("duplicate ScrapeSeq must not double-count, got %+v", st)
		}
		mgr.ObserveTelemetry("sl-sigstop-1", TelemetrySample{ScrapeOK: false, ActiveInFlight: 2, ScrapeSeq: 2, ObservedAt: clock.Now()})
		st, _ := mgr.Status("sl-sigstop-1")
		if st.State != StateOpen || st.LastTripReason != "scrape_and_stream_stall" {
			t.Fatalf("expected OPEN with scrape_and_stream_stall, got %+v", st)
		}
	})

	t.Run("recent_window_zombie_plus_2_scrape_failures_trips_fast", func(t *testing.T) {
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			ConsecutiveStallsToTrip: 3,
			OpenCooldownMs:          15000,
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-sigstop-2"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		mgr.RecordOutcome("sl-sigstop-2", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
		mgr.NotifyScrapeHealth("sl-sigstop-2", false)
		mgr.NotifyScrapeHealth("sl-sigstop-2", false)

		st, _ := mgr.Status("sl-sigstop-2")
		if st.State != StateOpen || st.LastTripReason != "scrape_and_stream_stall" {
			t.Fatalf("expected OPEN with scrape_and_stream_stall after recent zombie + 2 failed scrapes, got %+v", st)
		}
	})
}
