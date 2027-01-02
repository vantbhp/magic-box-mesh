// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"math"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV014_LlamaCppPrometheusParsingAndSanitization(t *testing.T) {
	t.Run("parses_colon_metrics_processing_deferred_and_kv_ratio", func(t *testing.T) {
		payload := strings.Join([]string{
			"# HELP llamacpp:requests_processing Number of requests processing.",
			"# TYPE llamacpp:requests_processing gauge",
			"llamacpp:requests_processing 3",
			"# HELP llamacpp:requests_deferred Number of requests deferred.",
			"# TYPE llamacpp:requests_deferred gauge",
			"llamacpp:requests_deferred 5",
			"# HELP llamacpp:kv_cache_usage_ratio KV-cache usage. 1 means 100 percent usage.",
			"# TYPE llamacpp:kv_cache_usage_ratio gauge",
			"llamacpp:kv_cache_usage_ratio 0.625",
			"llamacpp:tokens_predicted_total 12345",
		}, "\n") + "\n"

		snap, err := ParsePrometheusStream(
			strings.NewReader(payload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream(llamacpp_prometheus): %v", err)
		}
		if snap.ScrapedRunning != 3 {
			t.Fatalf("ScrapedRunning = %v, want 3", snap.ScrapedRunning)
		}
		if snap.ScrapedWaiting != 5 {
			t.Fatalf("ScrapedWaiting = %v, want 5", snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || math.Abs(snap.KVUsage-0.625) > 1e-9 {
			t.Fatalf("KVUsage = (%v, has=%t), want (0.625, true)", snap.KVUsage, snap.HasKVUsage)
		}
		if snap.MatchedSeries != 3 || snap.InvalidFloats != 0 || snap.ParseErrors != 0 {
			t.Fatalf("unexpected counts: matched=%d invalid=%d parseErr=%d",
				snap.MatchedSeries, snap.InvalidFloats, snap.ParseErrors)
		}
	})

	t.Run("parses_underscore_prefix_and_kv_scale", func(t *testing.T) {
		payload := strings.Join([]string{
			`llamacpp_requests_processing{model_name="vaegis-4b"} 2`,
			`llamacpp_requests_deferred{model_name="vaegis-4b"} 1`,
			`llamacpp_kv_cache_usage_ratio{model_name="vaegis-4b"} 45`,
			`llamacpp_requests_processing{model_name="other-model"} 99`,
		}, "\n") + "\n"

		snap, err := ParsePrometheusStream(
			strings.NewReader(payload),
			planner.AdapterLlamaCpp,
			"vaegis-4b",
			&planner.GenericMetricOverride{KVUsageScale: 100},
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream underscore/scale: %v", err)
		}
		if snap.ScrapedRunning != 2 || snap.ScrapedWaiting != 1 {
			t.Fatalf("running/waiting = (%v, %v), want (2, 1)", snap.ScrapedRunning, snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || math.Abs(snap.KVUsage-0.45) > 1e-9 {
			t.Fatalf("KVUsage = (%v, has=%t), want (0.45, true)", snap.KVUsage, snap.HasKVUsage)
		}
	})

	t.Run("rejects_nan_inf_and_negative_values", func(t *testing.T) {
		payload := strings.Join([]string{
			"llamacpp:requests_processing NaN",
			"llamacpp:requests_deferred -4",
			"llamacpp:kv_cache_usage_ratio +Inf",
			"llamacpp:kv_cache_usage_ratio -Inf",
			"llamacpp:kv_cache_usage_ratio -0.25",
		}, "\n") + "\n"

		snap, err := ParsePrometheusStream(
			strings.NewReader(payload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream invalid floats: %v", err)
		}
		if snap.InvalidFloats != 5 {
			t.Fatalf("InvalidFloats = %d, want 5", snap.InvalidFloats)
		}
		if snap.HasKVUsage || snap.ScrapedRunning != 0 || snap.ScrapedWaiting != 0 || snap.MatchedSeries != 0 {
			t.Fatalf("invalid samples leaked into snapshot: %+v", snap)
		}
	})
}
