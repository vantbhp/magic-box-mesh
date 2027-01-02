// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV015_ScraperHotReconfigureTimeoutIntervalEnabledAndZeroLeaks(t *testing.T) {
	var srvHits atomic.Int32
	slowMetricsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		srvHits.Add(1)
		select {
		case <-time.After(120 * time.Millisecond):
		case <-r.Context().Done():
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		_, _ = w.Write([]byte("sglang:num_running_reqs 2\nsglang:num_queue_reqs 1\nsglang:token_usage 0.42\n"))
	}))
	defer slowMetricsSrv.Close()

	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	baseGoroutines := runtime.NumGoroutine()

	pools := []planner.PoolConfig{{
		PoolID:  "pool-slow",
		ModelID: "m1",
		Slices: []planner.SliceConfig{{
			SliceID:          "sl-slow",
			Endpoint:         slowMetricsSrv.URL,
			MetricsPath:      "/metrics",
			TelemetryAdapter: planner.AdapterSGLang,
		}},
	}}

	// Start with tight 50ms timeout against 120ms slow mock server -> scrape_ok MUST be false.
	sc := NewScraper(planner.TelemetryConfig{
		Enabled:          planner.BoolPtr(true),
		ScrapeIntervalMs: 80,
		ScrapeTimeoutMs:  50,
		StaleAfterMs:     400,
		ConcurrencyLimit: 2,
	}, pools)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	sc.Start(ctx)

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		snap, ok := sc.Get("sl-slow")
		if ok && snap.ScrapeSeq > 0 && !snap.ScrapeOK && snap.LastError != "" {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	snapBefore, ok := sc.Get("sl-slow")
	if !ok || snapBefore.ScrapeSeq == 0 || snapBefore.ScrapeOK {
		_ = sc.Close()
		t.Fatalf("expected failed scrape under 50ms timeout against 120ms server, got %+v", snapBefore)
	}

	// Preserve in-flight counter across hot-reconfigure.
	sc.IncInFlight("sl-slow")

	// Hot-reconfigure live to relaxed 500ms timeout / 600ms interval -> scrape_ok transitions false -> true!
	sc.SyncPools(planner.TelemetryConfig{
		Enabled:          planner.BoolPtr(true),
		ScrapeIntervalMs: 600,
		ScrapeTimeoutMs:  500,
		StaleAfterMs:     2000,
		ConcurrencyLimit: 4,
	}, pools)

	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		snap, found := sc.Get("sl-slow")
		if found && snap.ScrapeOK && snap.Fresh && snap.ScrapedRunning == 2 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	snapAfter, ok := sc.Get("sl-slow")
	if !ok || !snapAfter.ScrapeOK || !snapAfter.Fresh || snapAfter.ScrapedRunning != 2 || snapAfter.LocalInFlight != 1 {
		_ = sc.Close()
		t.Fatalf("expected scrape_ok=true, fresh=true, running=2, localInFlight=1 after hot-reconfigure, got %+v", snapAfter)
	}
	sc.DecInFlight("sl-slow")

	// Hot-reconfigure to enabled=false -> stops background loops cleanly without leaking goroutines.
	sc.SyncPools(planner.TelemetryConfig{
		Enabled:          planner.BoolPtr(false),
		ScrapeIntervalMs: 600,
		ScrapeTimeoutMs:  500,
		StaleAfterMs:     2000,
		ConcurrencyLimit: 4,
	}, pools)

	hitsWhenDisabled := srvHits.Load()
	time.Sleep(200 * time.Millisecond)
	if got := srvHits.Load(); got != hitsWhenDisabled {
		_ = sc.Close()
		t.Fatalf("expected 0 scrapes after disabling telemetry via SyncPools, got delta=%d", got-hitsWhenDisabled)
	}

	if err := sc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	leakDeadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(leakDeadline) {
		runtime.GC()
		if runtime.NumGoroutine() <= baseGoroutines+2 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if afterG := runtime.NumGoroutine(); afterG > baseGoroutines+2 {
		t.Fatalf("potential goroutine leak after scraper hot-reconfigure + Close: before=%d after=%d", baseGoroutines, afterG)
	}
}
