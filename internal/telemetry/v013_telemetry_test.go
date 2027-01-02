// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV013_PrefillTokensAtomicTrackingAndFloorZero(t *testing.T) {
	pools := []planner.PoolConfig{{
		PoolID:  "p1",
		ModelID: "m1",
		Slices: []planner.SliceConfig{{
			SliceID:          "sl-1",
			Endpoint:         "http://127.0.0.1:18081",
			TelemetryAdapter: planner.AdapterPassiveOnly,
		}},
	}}
	sc := NewScraper(planner.TelemetryConfig{Enabled: planner.BoolPtr(false)}, pools)
	defer func() { _ = sc.Close() }()

	if got := sc.LocalPrefillTokensInFlight("sl-1"); got != 0 {
		t.Fatalf("initial LocalPrefillTokensInFlight = %d, want 0", got)
	}

	// Concurrent reserve + release must return cleanly to 0 with zero races.
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				sc.AddPrefillTokensInFlight("sl-1", 512)
				sc.AddPrefillTokensInFlight("sl-1", -512)
			}
		}()
	}
	wg.Wait()

	if got := sc.LocalPrefillTokensInFlight("sl-1"); got != 0 {
		t.Fatalf("post-concurrent LocalPrefillTokensInFlight = %d, want 0", got)
	}

	// Reserve 1000, inspect snapshot, then over-release by -5000 -> must clamp at 0.
	if after := sc.AddPrefillTokensInFlight("sl-1", 1000); after != 1000 {
		t.Fatalf("after +1000 = %d, want 1000", after)
	}
	snap, ok := sc.Get("sl-1")
	if !ok || snap.LocalPrefillTokensInFlight != 1000 {
		t.Fatalf("Get().LocalPrefillTokensInFlight = %d, want 1000", snap.LocalPrefillTokensInFlight)
	}
	all := sc.SnapshotAll()
	if all["sl-1"].LocalPrefillTokensInFlight != 1000 {
		t.Fatalf("SnapshotAll().LocalPrefillTokensInFlight = %d, want 1000", all["sl-1"].LocalPrefillTokensInFlight)
	}
	if after := sc.AddPrefillTokensInFlight("sl-1", -5000); after != 0 {
		t.Fatalf("over-release = %d, want 0 (never negative)", after)
	}
	if got := sc.LocalPrefillTokensInFlight("sl-1"); got != 0 {
		t.Fatalf("after over-release LocalPrefillTokensInFlight = %d, want 0", got)
	}
}

func TestV013_SetSliceSleepingSkipsScrapesWithoutFailurePenalty(t *testing.T) {
	var activeHits, sleepHits, standbyHits atomic.Int32

	makeMetricsSrv := func(hits *atomic.Int32, fail bool) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hits.Add(1)
			if fail {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			_, _ = w.Write([]byte("sglang:num_running_reqs 1\nsglang:num_queue_reqs 0\nsglang:token_usage 0.25\n"))
		}))
	}

	activeSrv := makeMetricsSrv(&activeHits, false)
	defer activeSrv.Close()
	sleepSrv := makeMetricsSrv(&sleepHits, true)
	defer sleepSrv.Close()
	standbySrv := makeMetricsSrv(&standbyHits, true)
	defer standbySrv.Close()

	var failedCallbacks atomic.Int32
	pools := []planner.PoolConfig{{
		PoolID:  "p1",
		ModelID: "m1",
		Slices: []planner.SliceConfig{
			{SliceID: "sl-active", Endpoint: activeSrv.URL, MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterSGLang, ResidencyPolicy: planner.ResidencyActive},
			{SliceID: "sl-sleep", Endpoint: sleepSrv.URL, MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterSGLang, ResidencyPolicy: planner.ResidencyActive},
			{SliceID: "sl-standby", Endpoint: standbySrv.URL, MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterSGLang, ResidencyPolicy: planner.ResidencyWarmStandbyL1},
		},
	}}

	sc := NewScraper(
		planner.TelemetryConfig{
			Enabled:          planner.BoolPtr(true),
			ScrapeIntervalMs: 500,
			ScrapeTimeoutMs:  300,
			StaleAfterMs:     1500,
		},
		pools,
		WithOnSnapshot(func(snap SliceMetricsSnapshot) {
			if !snap.ScrapeOK {
				failedCallbacks.Add(1)
			}
		}),
	)
	defer func() { _ = sc.Close() }()

	// Mark sl-sleep as sleeping before scraping; sl-standby starts sleeping from ResidencyWarmStandbyL1.
	sc.SetSliceSleeping("sl-sleep", true)
	sc.ScrapeOnce(t.Context())

	if activeHits.Load() != 1 {
		t.Fatalf("active slice scrape hits = %d, want 1", activeHits.Load())
	}
	if sleepHits.Load() != 0 {
		t.Fatalf("sleeping slice scrape hits = %d, want 0", sleepHits.Load())
	}
	if standbyHits.Load() != 0 {
		t.Fatalf("warm_standby_l1 slice scrape hits = %d, want 0", standbyHits.Load())
	}
	if failedCallbacks.Load() != 0 {
		t.Fatalf("expected 0 failure callbacks for sleeping slices, got %d", failedCallbacks.Load())
	}

	// Wake sl-sleep and verify scrapes resume immediately.
	sc.SetSliceSleeping("sl-sleep", false)
	sc.ScrapeOnce(t.Context())
	if sleepHits.Load() != 1 {
		t.Fatalf("woken slice scrape hits = %d, want 1", sleepHits.Load())
	}
}
