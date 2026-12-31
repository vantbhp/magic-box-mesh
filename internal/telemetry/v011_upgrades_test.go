// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestScraper_IsFreshRequiresScrapeOKAndDisablesEnvProxy(t *testing.T) {
	var failNext atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if failNext.Load() {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("sglang:num_running_reqs 2\nsglang:num_queue_reqs 1\nsglang:token_usage 0.40\n"))
	}))
	defer srv.Close()

	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	pools := []planner.PoolConfig{
		{
			PoolID:  "pool-a",
			ModelID: "m",
			Slices: []planner.SliceConfig{
				{
					SliceID:          "sl-a",
					Endpoint:         srv.URL,
					MetricsPath:      "/metrics",
					TelemetryAdapter: planner.AdapterSGLang,
				},
			},
		},
	}
	sc := NewScraper(planner.TelemetryConfig{
		ScrapeIntervalMs: 500,
		ScrapeTimeoutMs:  300,
		StaleAfterMs:     5000,
	}, pools, WithClock(func() time.Time { return now }))
	defer func() { _ = sc.Close() }()

	if sc.ownedTransport == nil || sc.ownedTransport.Proxy != nil {
		t.Fatalf("expected owned transport to disable ProxyFromEnvironment (Proxy == nil)")
	}

	// Scrape 1 succeeds -> Fresh == true, ScrapeOK == true, MatchedSeries == 3.
	sc.ScrapeOnce(t.Context())
	snap1, ok := sc.Get("sl-a")
	if !ok || !snap1.ScrapeOK || !snap1.Fresh || !sc.IsFresh("sl-a", now) {
		t.Fatalf("expected fresh OK snapshot after scrape 1, got %+v", snap1)
	}
	if snap1.MatchedSeries != 3 {
		t.Fatalf("MatchedSeries = %d, want 3", snap1.MatchedSeries)
	}

	// Scrape 2 fails with 500 BEFORE StaleAfterMs elapses -> IsFresh MUST immediately return false.
	failNext.Store(true)
	now = now.Add(100 * time.Millisecond)
	sc.ScrapeOnce(t.Context())

	snap2, _ := sc.Get("sl-a")
	if snap2.ScrapeOK {
		t.Fatalf("expected ScrapeOK=false after failed scrape, got %+v", snap2)
	}
	if snap2.Fresh || sc.IsFresh("sl-a", now) {
		t.Fatalf("expected Fresh=false when ScrapeOK=false even within StaleAfterMs, got %+v", snap2)
	}
}

func TestParsePrometheusStream_MatchedSeriesZeroOnUnrelatedMetrics(t *testing.T) {
	body := "# TYPE go_goroutines gauge\ngo_goroutines 42\nprocess_cpu_seconds_total 1.25\n"
	snap, err := ParsePrometheusStream(strings.NewReader(body), planner.AdapterSGLang, "m", nil, 1<<20)
	if err != nil {
		t.Fatalf("ParsePrometheusStream unexpected error: %v", err)
	}
	if snap.MatchedSeries != 0 {
		t.Fatalf("expected MatchedSeries=0 for unrelated metrics, got %d", snap.MatchedSeries)
	}
}
