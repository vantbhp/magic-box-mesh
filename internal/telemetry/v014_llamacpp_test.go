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

	t.Run("homebrew_llama_server_build_13368_idle_preserves_zero_running", func(t *testing.T) {
		// Exact Prometheus exposition emitted by Homebrew llama-server v1.2.0 build 13368
		// when idle (note: llamacpp:kv_cache_usage_ratio is absent and n_busy_slots_per_decode is 1).
		payload := strings.Join([]string{
			"# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.",
			"# TYPE llamacpp:prompt_tokens_total counter",
			"llamacpp:prompt_tokens_total 0",
			"# HELP llamacpp:prompt_seconds_total Prompt process time",
			"# TYPE llamacpp:prompt_seconds_total counter",
			"llamacpp:prompt_seconds_total 0",
			"# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.",
			"# TYPE llamacpp:tokens_predicted_total counter",
			"llamacpp:tokens_predicted_total 0",
			"# HELP llamacpp:tokens_predicted_seconds_total Predict process time",
			"# TYPE llamacpp:tokens_predicted_seconds_total counter",
			"llamacpp:tokens_predicted_seconds_total 0",
			"# HELP llamacpp:n_decode_total Total number of llama_decode() calls",
			"# TYPE llamacpp:n_decode_total counter",
			"llamacpp:n_decode_total 0",
			"# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call",
			"# TYPE llamacpp:n_busy_slots_per_decode counter",
			"llamacpp:n_busy_slots_per_decode 1",
			"# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s.",
			"# TYPE llamacpp:prompt_tokens_seconds gauge",
			"llamacpp:prompt_tokens_seconds 0",
			"# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s.",
			"# TYPE llamacpp:predicted_tokens_seconds gauge",
			"llamacpp:predicted_tokens_seconds 0",
			"# HELP llamacpp:requests_processing Number of requests processing.",
			"# TYPE llamacpp:requests_processing gauge",
			"llamacpp:requests_processing 0",
			"# HELP llamacpp:requests_deferred Number of requests deferred.",
			"# TYPE llamacpp:requests_deferred gauge",
			"llamacpp:requests_deferred 0",
		}, "\n") + "\n"

		snap, err := ParsePrometheusStream(
			strings.NewReader(payload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream(build 13368 idle): %v", err)
		}
		if snap.ScrapedRunning != 0 {
			t.Fatalf("idle ScrapedRunning = %v, want 0 (must not overwrite requests_processing=0 with n_busy_slots_per_decode=1)", snap.ScrapedRunning)
		}
		if snap.ScrapedWaiting != 0 {
			t.Fatalf("idle ScrapedWaiting = %v, want 0", snap.ScrapedWaiting)
		}
		if snap.HasKVUsage || snap.KVUsage != -1.0 {
			t.Fatalf("absent kv_cache_usage_ratio: HasKVUsage=%t KVUsage=%v, want false/-1.0", snap.HasKVUsage, snap.KVUsage)
		}
		if snap.MatchedSeries != 3 || snap.InvalidFloats != 0 || snap.ParseErrors != 0 {
			t.Fatalf("unexpected counts: matched=%d invalid=%d parseErr=%d",
				snap.MatchedSeries, snap.InvalidFloats, snap.ParseErrors)
		}
	})

	t.Run("homebrew_llama_server_build_13368_active_and_fallback_and_sanitization", func(t *testing.T) {
		activePayload := strings.Join([]string{
			"llamacpp:n_busy_slots_per_decode 2",
			"llamacpp:requests_processing 3",
			"llamacpp:requests_deferred 1",
		}, "\n") + "\n"

		snapActive, err := ParsePrometheusStream(
			strings.NewReader(activePayload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream(active): %v", err)
		}
		if snapActive.ScrapedRunning != 3 || snapActive.ScrapedWaiting != 1 || snapActive.MatchedSeries != 3 || snapActive.HasKVUsage {
			t.Fatalf("unexpected active snapshot: %+v", snapActive)
		}

		// When requests_processing is absent, n_busy_slots_per_decode acts as fallback running count.
		fallbackPayload := "llamacpp:n_busy_slots_per_decode 2\n"
		snapFallback, err := ParsePrometheusStream(
			strings.NewReader(fallbackPayload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream(fallback): %v", err)
		}
		if snapFallback.ScrapedRunning != 2 || snapFallback.MatchedSeries != 1 {
			t.Fatalf("unexpected fallback snapshot: %+v", snapFallback)
		}

		// Invalid float values on n_busy_slots_per_decode must be rejected.
		badPayload := strings.Join([]string{
			"llamacpp:n_busy_slots_per_decode NaN",
			"llamacpp:n_busy_slots_per_decode +Inf",
			"llamacpp:n_busy_slots_per_decode -Inf",
			"llamacpp:n_busy_slots_per_decode -1",
		}, "\n") + "\n"
		snapBad, err := ParsePrometheusStream(
			strings.NewReader(badPayload),
			planner.AdapterLlamaCpp,
			"",
			nil,
			DefaultMaxScrapeBodyBytes,
		)
		if err != nil {
			t.Fatalf("ParsePrometheusStream(bad busy slots): %v", err)
		}
		if snapBad.InvalidFloats != 4 || snapBad.MatchedSeries != 0 || snapBad.ScrapedRunning != 0 {
			t.Fatalf("invalid n_busy_slots_per_decode leaked: %+v", snapBad)
		}
	})
}
