// SPDX-License-Identifier: Apache-2.0

// Package telemetry implements pure-Go Prometheus/OpenMetrics scraping,
// multi-engine metric normalization (SGLang, vLLM V0/V1, vLLM-Neuron,
// NKI Gateway, Generic), and lock-minimized in-flight and latency tracking.
package telemetry

import (
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

// Default scraping and parsing safety bounds.
const (
	DefaultMaxScrapeBodyBytes int64 = planner.DefaultMaxScrapeBody // 4 MiB hard body cap
	MaxLineBytes              int   = 64 << 10                     // 64 KiB single-line cap
	defaultScrapeIntervalMs   int   = 500
	defaultScrapeTimeoutMs    int   = 300
	defaultConcurrencyLimit   int   = 32
)

// SliceMetricsSnapshot holds the normalized telemetry state for a single inference slice.
type SliceMetricsSnapshot struct {
	SliceID                    string                   `json:"slice_id"`
	PoolID                     string                   `json:"pool_id"`
	Adapter                    planner.TelemetryAdapter `json:"adapter"`
	ScrapedRunning             float64                  `json:"scraped_running"`
	ScrapedWaiting             float64                  `json:"scraped_waiting"`
	KVUsage                    float64                  `json:"kv_usage"` // [0.0, 1.0], or -1.0 if unavailable
	HasKVUsage                 bool                     `json:"has_kv_usage"`
	PrefixCacheHits            float64                  `json:"prefix_cache_hits"`
	PrefixCacheQuery           float64                  `json:"prefix_cache_query"`
	CacheHitRate               float64                  `json:"cache_hit_rate"` // [0.0, 1.0], or -1.0 if unavailable
	BaselineInFlight           int64                    `json:"baseline_in_flight"`
	LocalInFlight              int64                    `json:"local_in_flight"`
	LocalPrefillTokensInFlight int64                    `json:"local_prefill_tokens_in_flight"`
	ObservedTTFTMs             float64                  `json:"observed_ttft_ms"`
	ObservedTBTMs              float64                  `json:"observed_tbt_ms"`
	ObservedAt                 time.Time                `json:"observed_at"`
	ScrapeSeq                  uint64                   `json:"scrape_seq,omitempty"`
	Fresh                      bool                     `json:"fresh"`
	ScrapeOK                   bool                     `json:"scrape_ok"`
	MatchedSeries              int                      `json:"matched_series"`
	Truncated                  bool                     `json:"truncated"`
	ParseErrors                int64                    `json:"parse_errors"`
	InvalidFloats              int64                    `json:"invalid_floats"`
	LastError                  string                   `json:"last_error,omitempty"`
}

// MetricsStore is consumed by internal/router and admin observability endpoints.
type MetricsStore interface {
	Get(sliceID string) (SliceMetricsSnapshot, bool)
	SnapshotAll() map[string]SliceMetricsSnapshot
	IsFresh(sliceID string, now time.Time) bool
	LocalInFlight(sliceID string) int64
	IncInFlight(sliceID string) int64
	DecInFlight(sliceID string) int64
	LocalPrefillTokensInFlight(sliceID string) int64
	AddPrefillTokensInFlight(sliceID string, delta int64) int64
	ObserveProxyLatency(sliceID string, ttftMs, tbtMs float64)
}

func newEmptySnapshot(sliceID, poolID string, adapter planner.TelemetryAdapter) SliceMetricsSnapshot {
	return SliceMetricsSnapshot{
		SliceID:      sliceID,
		PoolID:       poolID,
		Adapter:      adapter,
		KVUsage:      -1.0,
		HasKVUsage:   false,
		CacheHitRate: -1.0,
		Fresh:        false,
		ScrapeOK:     false,
	}
}
