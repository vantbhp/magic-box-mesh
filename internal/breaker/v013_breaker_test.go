// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV013_ObserveTelemetryStampsWallClockTransitionTime(t *testing.T) {
	base := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)

	mgr := NewManager(planner.CircuitBreakerConfig{
		Enabled:        planner.BoolPtr(true),
		OpenCooldownMs: 15000,
		MaxCooldownMs:  60000,
		HalfOpenProbe:  planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
	}, []string{"sl-wallclock"}, WithClock(clock.Now))
	defer func() { _ = mgr.Close() }()

	// Simulate stale ObservedAt from 10 minutes earlier (last successful scrape timestamp).
	staleObservedAt := base.Add(-10 * time.Minute)
	clock.Advance(30 * time.Second)
	wallNow := clock.Now()

	mgr.ObserveTelemetry("sl-wallclock", TelemetrySample{
		ScrapeOK:       false,
		ActiveInFlight: 3,
		ScrapeSeq:      1,
		ObservedAt:     staleObservedAt,
	})
	mgr.ObserveTelemetry("sl-wallclock", TelemetrySample{
		ScrapeOK:       false,
		ActiveInFlight: 3,
		ScrapeSeq:      2,
		ObservedAt:     staleObservedAt,
	})

	st, ok := mgr.Status("sl-wallclock")
	if !ok || st.State != StateOpen || st.LastTripReason != "scrape_and_stream_stall" {
		t.Fatalf("expected OPEN with scrape_and_stream_stall, got %+v", st)
	}
	if !st.LastTransitionAt.Equal(wallNow) {
		t.Fatalf("LastTransitionAt = %v, want wall-clock %v (must not use stale ObservedAt %v)",
			st.LastTransitionAt, wallNow, staleObservedAt)
	}
	wantOpenUntil := wallNow.Add(15 * time.Second)
	if !st.OpenUntil.Equal(wantOpenUntil) {
		t.Fatalf("OpenUntil = %v, want %v", st.OpenUntil, wantOpenUntil)
	}

	// Telemetry metadata must still preserve original sample.ObservedAt.
	lastSample, hasSample := mgr.LastTelemetry("sl-wallclock")
	if !hasSample || !lastSample.ObservedAt.Equal(staleObservedAt) {
		t.Fatalf("LastTelemetry.ObservedAt = %v, want preserved metadata %v", lastSample.ObservedAt, staleObservedAt)
	}
}

func TestV013_SetSliceSleepingSuppressesScrapeTripsAndActiveProbes(t *testing.T) {
	t.Run("suppresses_scrape_failure_and_stall_trips_while_sleeping", func(t *testing.T) {
		clock := newFakeClock(time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC))
		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			ConsecutiveStallsToTrip: 3,
			OpenCooldownMs:          15000,
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
		}, []string{"sl-sleep"}, WithClock(clock.Now))
		defer func() { _ = mgr.Close() }()

		// Record a window zombie first, then mark slice sleeping.
		mgr.RecordOutcome("sl-sleep", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
		mgr.SetSliceSleeping("sl-sleep", true)

		if st, _ := mgr.Status("sl-sleep"); !st.Sleeping {
			t.Fatalf("expected Sleeping=true in Status, got %+v", st)
		}

		// Repeated scrape failures via both ObserveTelemetry and NotifyScrapeHealth must NOT trip while sleeping.
		for seq := uint64(1); seq <= 5; seq++ {
			mgr.ObserveTelemetry("sl-sleep", TelemetrySample{
				ScrapeOK:       false,
				ActiveInFlight: 2,
				ScrapeSeq:      seq,
				ObservedAt:     clock.Now(),
			})
			mgr.NotifyScrapeHealth("sl-sleep", false)
		}
		if st, _ := mgr.Status("sl-sleep"); st.State != StateClosed || st.TripCount != 0 {
			t.Fatalf("sleeping slice tripped breaker falsely: %+v", st)
		}

		// Wake slice: subsequent real scrape failures must trip cleanly.
		mgr.SetSliceSleeping("sl-sleep", false)
		mgr.ObserveTelemetry("sl-sleep", TelemetrySample{ScrapeOK: false, ActiveInFlight: 1, ScrapeSeq: 6, ObservedAt: clock.Now()})
		mgr.ObserveTelemetry("sl-sleep", TelemetrySample{ScrapeOK: false, ActiveInFlight: 1, ScrapeSeq: 7, ObservedAt: clock.Now()})
		if st, _ := mgr.Status("sl-sleep"); st.State != StateOpen || st.LastTripReason != "scrape_and_stream_stall" {
			t.Fatalf("awake slice failed to trip after real scrape failures: %+v", st)
		}
	})

	t.Run("active_half_open_prober_skips_sleeping_slice", func(t *testing.T) {
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		mgr := NewManager(planner.CircuitBreakerConfig{
			Enabled:        planner.BoolPtr(true),
			OpenCooldownMs: 50,
			HalfOpenProbe: planner.HalfOpenProbeConfig{
				Enabled:          planner.BoolPtr(true),
				EndpointPath:     "/v1/chat/completions",
				Prompt:           "ping",
				MaxTokens:        4,
				ProbeTimeoutMs:   500,
				SuccessThreshold: 1,
			},
		}, []string{"sl-parked"},
			WithProbeTargets(map[string]ProbeTarget{
				"sl-parked": {SliceID: "sl-parked", Endpoint: srv.URL, UpstreamModelID: "m"},
			}),
			WithProbeInterval(50*time.Millisecond),
		)
		if err := mgr.ForceOpen("sl-parked", "pre_sleep"); err != nil {
			t.Fatalf("ForceOpen: %v", err)
		}
		mgr.SetSliceSleeping("sl-parked", true)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		mgr.Start(ctx)
		time.Sleep(180 * time.Millisecond)
		_ = mgr.Close()

		if hits.Load() != 0 {
			t.Fatalf("active half-open prober hit sleeping slice %d time(s), want 0", hits.Load())
		}
	})
}
