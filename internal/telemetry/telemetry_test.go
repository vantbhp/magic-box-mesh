// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestTelemetry_MultiEngineAggregationAndPoisonImmunity(t *testing.T) {
	t.Run("SGLang_TP4_MaxNotSum_DP2_Sum_AndCacheSources", func(t *testing.T) {
		payload := strings.Join([]string{
			`# HELP sglang:num_running_reqs Running requests`,
			`# TYPE sglang:num_running_reqs gauge`,
			// DP=0, TP=0..3: all report 5 running, 2 queue, 1 prealloc -> max across TP is 5, 2, 1.
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="0",pp_rank="0"} 5`,
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="1",pp_rank="0"} 5`,
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="2",pp_rank="0"} 5`,
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="3",pp_rank="0"} 5`,
			`sglang:num_queue_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="0"} 2`,
			`sglang:num_queue_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="1"} 2`,
			`sglang:num_prefill_prealloc_queue_reqs{model_name="deepseek-v4",dp_rank="0",tp_rank="0"} 1`,
			`sglang:token_usage{model_name="deepseek-v4",dp_rank="0",tp_rank="0"} 0.40`,
			`sglang:token_usage{model_name="deepseek-v4",dp_rank="0",tp_rank="1"} 0.38`,
			// Cached tokens with device+host cache_source duplicated across TP=0,1:
			// rank0 sum=120, rank1 sum=120 -> max across TP=120.
			`sglang:cached_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="0",cache_source="device"} 100`,
			`sglang:cached_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="0",cache_source="host"} 20`,
			`sglang:cached_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="1",cache_source="device"} 100`,
			`sglang:cached_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="1",cache_source="host"} 20`,
			`sglang:prompt_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="0"} 200`,
			`sglang:prompt_tokens_total{model_name="deepseek-v4",dp_rank="0",tp_rank="1"} 200`,
			// DP=1, TP=0..3: reports 5 running, 3 queue, 0.92 token_usage.
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="1",tp_rank="0"} 5`,
			`sglang:num_running_reqs{model_name="deepseek-v4",dp_rank="1",tp_rank="1"} 4`,
			`sglang:num_queue_reqs{model_name="deepseek-v4",dp_rank="1",tp_rank="0"} 3`,
			`sglang:token_usage{model_name="deepseek-v4",dp_rank="1",tp_rank="0"} 0.92`,
			`sglang:cached_tokens_total{model_name="deepseek-v4",dp_rank="1",tp_rank="0",cache_source="device"} 80`,
			`sglang:prompt_tokens_total{model_name="deepseek-v4",dp_rank="1",tp_rank="0"} 200`,
			// Different model should be excluded by modelFilter.
			`sglang:num_running_reqs{model_name="other-model",dp_rank="0",tp_rank="0"} 99`,
			`sglang:token_usage{model_name="other-model",dp_rank="0",tp_rank="0"} 0.99`,
			`# EOF`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterSGLang, "deepseek-v4", nil, 0)
		if err != nil {
			t.Fatalf("ParsePrometheusStream unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 10 {
			t.Fatalf("ScrapedRunning = %v, want 10 (5 per DP replica, max across TP)", snap.ScrapedRunning)
		}
		if snap.ScrapedWaiting != 6 {
			t.Fatalf("ScrapedWaiting = %v, want 6 (DP0: 2+1, DP1: 3)", snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.92, 1e-9) {
			t.Fatalf("KVUsage = %v (HasKV=%v), want 0.92", snap.KVUsage, snap.HasKVUsage)
		}
		if snap.PrefixCacheHits != 200 {
			t.Fatalf("PrefixCacheHits = %v, want 200 (120+80)", snap.PrefixCacheHits)
		}
		if snap.PrefixCacheQuery != 400 {
			t.Fatalf("PrefixCacheQuery = %v, want 400 (200+200)", snap.PrefixCacheQuery)
		}
		if !almostEqual(snap.CacheHitRate, 0.50, 1e-9) {
			t.Fatalf("CacheHitRate = %v, want 0.50", snap.CacheHitRate)
		}
	})

	t.Run("SGLang_UnderscorePrefixNormalization", func(t *testing.T) {
		payload := strings.Join([]string{
			`sglang_num_running_reqs{model_name="m",tp_rank="0",dp_rank="0"} 7`,
			`sglang_num_running_reqs{model_name="m",tp_rank="1",dp_rank="0"} 7`,
			`sglang_num_queue_reqs{model_name="m",tp_rank="0",dp_rank="0"} 4`,
			`sglang_token_usage{model_name="m",tp_rank="0",dp_rank="0"} 0.77`,
			`sglang_cache_hit_rate{model_name="m",tp_rank="0",dp_rank="0"} 0.65`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterSGLang, "m", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 7 || snap.ScrapedWaiting != 4 {
			t.Fatalf("got running=%v waiting=%v, want 7, 4", snap.ScrapedRunning, snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.77, 1e-9) {
			t.Fatalf("got KVUsage=%v (HasKV=%v), want 0.77", snap.KVUsage, snap.HasKVUsage)
		}
		if !almostEqual(snap.CacheHitRate, 0.65, 1e-9) {
			t.Fatalf("got CacheHitRate=%v, want 0.65", snap.CacheHitRate)
		}
	})

	t.Run("VLLM_V1_RatioNotDividedBy100_MultiEngine_AndBareCounters", func(t *testing.T) {
		payload := strings.Join([]string{
			`vllm:num_requests_running{model_name="llama-3",engine="0"} 6 1712345678900`,
			`vllm:num_requests_running{model_name="llama-3",engine="1"} 4`,
			`vllm:num_requests_waiting{model_name="llama-3",engine="0"} 2`,
			`vllm:num_requests_waiting{model_name="llama-3",engine="1"} 3`,
			`vllm:kv_cache_usage_perc{model_name="llama-3",engine="0"} 0.61`,
			`vllm:kv_cache_usage_perc{model_name="llama-3",engine="1"} 0.96`,
			// Engine 0 uses _total counters; Engine 1 uses bare counter names + OpenMetrics exemplar.
			`vllm:prefix_cache_hits_total{model_name="llama-3",engine="0"} 300 # {trace_id="abc"} 1.0`,
			`vllm:prefix_cache_queries_total{model_name="llama-3",engine="0"} 500`,
			`vllm:prefix_cache_hits{model_name="llama-3",engine="1"} 100`,
			`vllm:prefix_cache_queries{model_name="llama-3",engine="1"} 500`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterVLLM, "llama-3", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 10 {
			t.Fatalf("ScrapedRunning = %v, want 10", snap.ScrapedRunning)
		}
		if snap.ScrapedWaiting != 5 {
			t.Fatalf("ScrapedWaiting = %v, want 5", snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.96, 1e-9) {
			t.Fatalf("KVUsage = %v (HasKV=%v), want 0.96 (must NOT divide by 100)", snap.KVUsage, snap.HasKVUsage)
		}
		if snap.PrefixCacheHits != 400 || snap.PrefixCacheQuery != 1000 {
			t.Fatalf("cache counters = %v/%v, want 400/1000", snap.PrefixCacheHits, snap.PrefixCacheQuery)
		}
		if !almostEqual(snap.CacheHitRate, 0.40, 1e-9) {
			t.Fatalf("CacheHitRate = %v, want 0.40", snap.CacheHitRate)
		}
	})

	t.Run("VLLM_V0_LegacyGPUCacheAndSwapped", func(t *testing.T) {
		payload := strings.Join([]string{
			`vllm:num_requests_running{model_name="qwen-72b"} 3`,
			`vllm:num_requests_waiting{model_name="qwen-72b"} 2`,
			`vllm:num_requests_swapped{model_name="qwen-72b"} 3`,
			`vllm:gpu_cache_usage_perc{model_name="qwen-72b"} 0.85`,
			`vllm:gpu_prefix_cache_hit_rate{model_name="qwen-72b"} 0.42`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterVLLM, "qwen-72b", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 3 || snap.ScrapedWaiting != 5 {
			t.Fatalf("got running=%v waiting=%v, want 3, 5 (waiting+swapped)", snap.ScrapedRunning, snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.85, 1e-9) {
			t.Fatalf("KVUsage = %v (HasKV=%v), want 0.85", snap.KVUsage, snap.HasKVUsage)
		}
		if !almostEqual(snap.CacheHitRate, 0.42, 1e-9) {
			t.Fatalf("CacheHitRate = %v, want 0.42", snap.CacheHitRate)
		}
	})

	t.Run("VLLM_Neuron_WithNeuronDiagnostics", func(t *testing.T) {
		payload := strings.Join([]string{
			`vllm:num_requests_running{model_name="deepseek",engine="0"} 8`,
			`vllm:num_requests_waiting{model_name="deepseek",engine="0"} 1`,
			`vllm:kv_cache_usage_perc{model_name="deepseek",engine="0"} 0.71`,
			`vllm_neuron:neff_execution_count{model_name="deepseek",bucket_name="b1"} 1234`,
			`vllm_neuron:num_seqs_padding_count{model_name="deepseek",bucket_name="b1"} 56`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterVLLMNeuron, "deepseek", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 8 || snap.ScrapedWaiting != 1 || !almostEqual(snap.KVUsage, 0.71, 1e-9) {
			t.Fatalf("unexpected vllm-neuron snapshot: %+v", snap)
		}
		if snap.ParseErrors != 0 || snap.InvalidFloats != 0 {
			t.Fatalf("unexpected errors: parse=%d invalid=%d", snap.ParseErrors, snap.InvalidFloats)
		}
	})

	t.Run("NKIGateway_PrimaryAndVLLMFallback", func(t *testing.T) {
		primary := strings.Join([]string{
			`nki_box_inflight_requests{slice="trn2-0"} 4`,
			`nki_box_queue_depth{slice="trn2-0"} 2`,
			`nki_box_kv_cache_utilization{slice="trn2-0"} 0.68`,
		}, "\n")
		snap, err := ParsePrometheusStream(strings.NewReader(primary), planner.AdapterNKIGateway, "deepseek", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 4 || snap.ScrapedWaiting != 2 || !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.68, 1e-9) {
			t.Fatalf("unexpected NKI primary snapshot: %+v", snap)
		}

		fallback := strings.Join([]string{
			`vllm:num_requests_running{model_name="deepseek",engine="0"} 5`,
			`vllm:num_requests_waiting{model_name="deepseek",engine="0"} 3`,
			`vllm:kv_cache_usage_perc{model_name="deepseek",engine="0"} 0.79`,
		}, "\n")
		snapFB, err := ParsePrometheusStream(strings.NewReader(fallback), planner.AdapterNKIGateway, "deepseek", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snapFB.ScrapedRunning != 5 || snapFB.ScrapedWaiting != 3 || !snapFB.HasKVUsage || !almostEqual(snapFB.KVUsage, 0.79, 1e-9) {
			t.Fatalf("unexpected NKI fallback snapshot: %+v", snapFB)
		}
	})

	t.Run("Generic_OverrideScale100_AndLabelUnescaping", func(t *testing.T) {
		ov := &planner.GenericMetricOverride{
			RunningMetric:  "custom_running",
			WaitingMetric:  "custom_waiting",
			QueueMetric:    "custom_extra_queue",
			KVUsageMetric:  "custom_kv_pct",
			CacheHitMetric: "custom_cache_hit",
			KVUsageScale:   100.0,
		}
		modelName := "org/\"quoted\"\\model\nline"
		payload := strings.Join([]string{
			`custom_running{model_name="org/\"quoted\"\\model\nline", other="ignored",} 9`,
			`custom_waiting{ model_name = "org/\"quoted\"\\model\nline" } 3`,
			`custom_extra_queue{model_name="org/\"quoted\"\\model\nline"} 2`,
			`custom_kv_pct{model_name="org/\"quoted\"\\model\nline"} 87.5`,
			`custom_cache_hit{model_name="org/\"quoted\"\\model\nline"} 0.55`,
		}, "\n")

		snap, err := ParsePrometheusStream(strings.NewReader(payload), planner.AdapterGeneric, modelName, ov, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.ScrapedRunning != 9 || snap.ScrapedWaiting != 5 {
			t.Fatalf("got running=%v waiting=%v, want 9, 5", snap.ScrapedRunning, snap.ScrapedWaiting)
		}
		if !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.875, 1e-9) {
			t.Fatalf("KVUsage = %v (HasKV=%v), want 0.875", snap.KVUsage, snap.HasKVUsage)
		}
		if !almostEqual(snap.CacheHitRate, 0.55, 1e-9) {
			t.Fatalf("CacheHitRate = %v, want 0.55", snap.CacheHitRate)
		}
	})

	t.Run("PassiveOnly_CleanUnknownSnapshot", func(t *testing.T) {
		snap, err := ParsePrometheusStream(strings.NewReader("vllm:num_requests_running 99\n"), planner.AdapterPassiveOnly, "", nil, 0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if snap.Fresh || snap.HasKVUsage || snap.KVUsage != -1.0 || snap.ScrapedRunning != 0 {
			t.Fatalf("passive_only snapshot polluted: %+v", snap)
		}
	})

	t.Run("PoisonImmunity_NaN_Inf_Negative_BrokenQuotes_80KiBLine_5MiBBody", func(t *testing.T) {
		var sb strings.Builder
		// Oversized 80 KiB single line (> 64 KiB MaxLineBytes) MUST be drained cleanly (TRAP-03).
		sb.WriteString(`vllm:num_requests_running{model_name="`)
		sb.WriteString(strings.Repeat("x", 80*1024))
		sb.WriteString(`"} 999`)
		sb.WriteByte('\n')

		// Valid metrics AFTER the 80 KiB line MUST still be parsed!
		sb.WriteString("vllm:num_requests_running{model_name=\"m\",engine=\"0\"} 4\n")
		sb.WriteString("vllm:num_requests_waiting{model_name=\"m\",engine=\"0\"} 2\n")
		sb.WriteString("vllm:kv_cache_usage_perc{model_name=\"m\",engine=\"0\"} 0.55\n")

		// Poisoned floats (TRAP-11).
		sb.WriteString("vllm:num_requests_running{model_name=\"m\",engine=\"1\"} NaN\n")
		sb.WriteString("vllm:num_requests_waiting{model_name=\"m\",engine=\"1\"} +Inf\n")
		sb.WriteString("vllm:kv_cache_usage_perc{model_name=\"m\",engine=\"1\"} -Inf\n")
		sb.WriteString("vllm:num_requests_running{model_name=\"m\",engine=\"2\"} -5\n")

		// Broken quotes and invalid escape sequence.
		sb.WriteString("vllm:num_requests_running{model_name=\"unclosed} 77\n")
		sb.WriteString("vllm:num_requests_running{model_name=\"bad\\escape\"} 77\n")

		// Pad payload past 5 MiB (> 4 MiB DefaultMaxScrapeBodyBytes) (TRAP-08).
		padLine := "python_gc_objects_collected_total{generation=\"0\"} 12345678901234567890123456789012345678901234567890\n"
		for sb.Len() < 5*1024*1024 {
			sb.WriteString(padLine)
		}
		// Metric beyond 5 MiB MUST NOT be reached.
		sb.WriteString("vllm:num_requests_running{model_name=\"m\",engine=\"9\"} 1000\n")

		snap, err := ParsePrometheusStream(strings.NewReader(sb.String()), planner.AdapterVLLM, "m", nil, DefaultMaxScrapeBodyBytes)
		if err != nil {
			t.Fatalf("unexpected error on poisoned stream: %v", err)
		}
		if !snap.Truncated {
			t.Fatalf("expected Truncated=true for 5 MiB body, got false")
		}
		if snap.InvalidFloats < 4 {
			t.Fatalf("InvalidFloats = %d, want >= 4 (NaN, +Inf, -Inf, -5)", snap.InvalidFloats)
		}
		if snap.ParseErrors < 3 {
			t.Fatalf("ParseErrors = %d, want >= 3 (80 KiB line + broken quote + bad escape)", snap.ParseErrors)
		}
		if snap.ScrapedRunning != 4 || snap.ScrapedWaiting != 2 || !snap.HasKVUsage || !almostEqual(snap.KVUsage, 0.55, 1e-9) {
			t.Fatalf("valid metrics corrupted by poison: %+v", snap)
		}
		if math.IsNaN(snap.ScrapedRunning) || math.IsInf(snap.ScrapedRunning, 0) ||
			math.IsNaN(snap.ScrapedWaiting) || math.IsInf(snap.ScrapedWaiting, 0) ||
			math.IsNaN(snap.KVUsage) || math.IsInf(snap.KVUsage, 0) {
			t.Fatalf("NaN/Inf leaked into snapshot: %+v", snap)
		}
	})
}

func TestScraper_Blocks302RedirectSSRF(t *testing.T) {
	var trapHits atomic.Int64
	trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		trapHits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("vllm:num_requests_running 99\n"))
	}))
	defer trapSrv.Close()

	redirectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, trapSrv.URL+"/latest/meta-data/", http.StatusFound)
	}))
	defer redirectSrv.Close()

	pools := []planner.PoolConfig{
		{
			PoolID:  "pool-ssrf",
			ModelID: "test-model",
			Slices: []planner.SliceConfig{
				{
					SliceID:          "slice-redirect",
					Endpoint:         redirectSrv.URL,
					MetricsPath:      "/metrics",
					TelemetryAdapter: planner.AdapterVLLM,
				},
			},
		},
	}
	cfg := planner.TelemetryConfig{
		ScrapeIntervalMs: 500,
		ScrapeTimeoutMs:  300,
		StaleAfterMs:     1500,
		ConcurrencyLimit: 4,
	}

	// Case 1: Default internal HTTP client blocks 302.
	sDefault := NewScraper(cfg, pools)
	defer func() { _ = sDefault.Close() }()
	sDefault.ScrapeOnce(t.Context())

	if got := trapHits.Load(); got != 0 {
		t.Fatalf("default client followed 302 redirect: trapHits = %d, want 0", got)
	}
	snap, ok := sDefault.Get("slice-redirect")
	if !ok {
		t.Fatalf("expected slice-redirect in store")
	}
	if snap.ScrapeOK || snap.Fresh || snap.HasKVUsage || snap.KVUsage != -1.0 {
		t.Fatalf("expected failed non-fresh snapshot after redirect block, got %+v", snap)
	}
	if !strings.Contains(snap.LastError, "302") {
		t.Fatalf("expected redirect error mentioning 302, got %q", snap.LastError)
	}

	// Case 2: Injected custom HTTP client is safely cloned (caller not mutated) and STILL blocks 302.
	customClient := &http.Client{Timeout: 2 * time.Second}
	sCustom := NewScraper(cfg, pools, WithHTTPClient(customClient))
	defer func() { _ = sCustom.Close() }()
	sCustom.ScrapeOnce(t.Context())

	if customClient.CheckRedirect != nil {
		t.Fatalf("WithHTTPClient mutated caller's http.Client.CheckRedirect")
	}
	if got := trapHits.Load(); got != 0 {
		t.Fatalf("custom client followed 302 redirect: trapHits = %d, want 0", got)
	}
}

func TestScraper_LifecycleFreshnessAndCounterReset(t *testing.T) {
	var (
		clockMu sync.Mutex
		nowTime = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	)
	fakeNow := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return nowTime
	}
	advanceClock := func(d time.Duration) {
		clockMu.Lock()
		nowTime = nowTime.Add(d)
		clockMu.Unlock()
	}

	var scrapeStep atomic.Int64
	vllmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			http.NotFound(w, r)
			return
		}
		step := scrapeStep.Add(1)
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		switch step {
		case 1:
			_, _ = fmt.Fprint(w, strings.Join([]string{
				`vllm:num_requests_running{model_name="m",engine="0"} 3`,
				`vllm:num_requests_waiting{model_name="m",engine="0"} 1`,
				`vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.45`,
				`vllm:prefix_cache_hits_total{model_name="m",engine="0"} 800`,
				`vllm:prefix_cache_queries_total{model_name="m",engine="0"} 1000`,
			}, "\n")+"\n")
		case 2:
			// Delta: +200 hits / +500 queries = 0.40
			_, _ = fmt.Fprint(w, strings.Join([]string{
				`vllm:num_requests_running{model_name="m",engine="0"} 4`,
				`vllm:num_requests_waiting{model_name="m",engine="0"} 2`,
				`vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.50`,
				`vllm:prefix_cache_hits_total{model_name="m",engine="0"} 1000`,
				`vllm:prefix_cache_queries_total{model_name="m",engine="0"} 1500`,
			}, "\n")+"\n")
		case 3:
			// Engine restarted -> counter reset (curr < prev): 30 / 50 = 0.60
			_, _ = fmt.Fprint(w, strings.Join([]string{
				`vllm:num_requests_running{model_name="m",engine="0"} 1`,
				`vllm:num_requests_waiting{model_name="m",engine="0"} 0`,
				`vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.20`,
				`vllm:prefix_cache_hits_total{model_name="m",engine="0"} 30`,
				`vllm:prefix_cache_queries_total{model_name="m",engine="0"} 50`,
			}, "\n")+"\n")
		default:
			// Idle scrape (delta = 0): retains rolling hit rate 0.60.
			_, _ = fmt.Fprint(w, strings.Join([]string{
				`vllm:num_requests_running{model_name="m",engine="0"} 1`,
				`vllm:num_requests_waiting{model_name="m",engine="0"} 0`,
				`vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.20`,
				`vllm:prefix_cache_hits_total{model_name="m",engine="0"} 30`,
				`vllm:prefix_cache_queries_total{model_name="m",engine="0"} 50`,
			}, "\n")+"\n")
		}
	}))
	defer vllmSrv.Close()

	notFoundSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.NotFound(w, r)
	}))
	defer notFoundSrv.Close()

	pools := []planner.PoolConfig{
		{
			PoolID:          "pool-main",
			ModelID:         "m",
			UpstreamModelID: "m",
			Slices: []planner.SliceConfig{
				{
					SliceID:          "slice-vllm",
					Endpoint:         vllmSrv.URL,
					MetricsPath:      "/metrics",
					TelemetryAdapter: planner.AdapterVLLM,
				},
				{
					SliceID:          "slice-404",
					Endpoint:         notFoundSrv.URL,
					MetricsPath:      "/metrics",
					TelemetryAdapter: planner.AdapterVLLM,
				},
				{
					SliceID:          "slice-passive",
					Endpoint:         notFoundSrv.URL,
					MetricsPath:      "/metrics",
					TelemetryAdapter: planner.AdapterPassiveOnly,
				},
			},
		},
	}
	cfg := planner.TelemetryConfig{
		ScrapeIntervalMs: 50,
		ScrapeTimeoutMs:  35,
		StaleAfterMs:     150,
		ConcurrencyLimit: 8,
	}

	var (
		callbackCount atomic.Int64
		scraper       *Scraper
	)
	scraper = NewScraper(
		cfg,
		pools,
		WithClock(fakeNow),
		WithOnSnapshot(func(snap SliceMetricsSnapshot) {
			callbackCount.Add(1)
			// Verify callback runs outside locks (no deadlock on re-entrant Get).
			_, _ = scraper.Get(snap.SliceID)
		}),
	)

	// Set proxy in-flight count and latency before Scrape 1 (TRAP-04 baseline capture).
	if n := scraper.IncInFlight("slice-vllm"); n != 1 {
		t.Fatalf("IncInFlight = %d, want 1", n)
	}
	if n := scraper.IncInFlight("slice-vllm"); n != 2 {
		t.Fatalf("IncInFlight = %d, want 2", n)
	}
	scraper.ObserveProxyLatency("slice-vllm", 120.0, 20.0)
	scraper.ObserveProxyLatency("slice-vllm", math.NaN(), math.Inf(1)) // Must be ignored.

	// Scrape 1: initial counter observation (800/1000 = 0.80).
	scraper.ScrapeOnce(t.Context())

	snap1, ok := scraper.Get("slice-vllm")
	if !ok {
		t.Fatalf("slice-vllm missing")
	}
	if !snap1.ScrapeOK || !snap1.Fresh || !scraper.IsFresh("slice-vllm", fakeNow()) {
		t.Fatalf("expected fresh OK snapshot after Scrape 1: %+v", snap1)
	}
	if snap1.BaselineInFlight != 2 {
		t.Fatalf("BaselineInFlight = %d, want 2", snap1.BaselineInFlight)
	}
	if !almostEqual(snap1.CacheHitRate, 0.80, 1e-9) {
		t.Fatalf("Scrape 1 CacheHitRate = %v, want 0.80", snap1.CacheHitRate)
	}
	if !almostEqual(snap1.ObservedTTFTMs, 120.0, 1e-9) || !almostEqual(snap1.ObservedTBTMs, 20.0, 1e-9) {
		t.Fatalf("proxy latency not preserved across scrape: ttft=%v tbt=%v", snap1.ObservedTTFTMs, snap1.ObservedTBTMs)
	}

	// Verify 404 and passive_only preserve Fresh=false, HasKVUsage=false, KVUsage=-1.0.
	for _, id := range []string{"slice-404", "slice-passive"} {
		st, found := scraper.Get(id)
		if !found {
			t.Fatalf("%s missing from store", id)
		}
		if st.Fresh || st.HasKVUsage || st.KVUsage != -1.0 {
			t.Fatalf("%s expected Fresh=false, HasKVUsage=false, KVUsage=-1.0; got %+v", id, st)
		}
	}

	// Stale expiry via injected clock (advance beyond 150ms StaleAfterMs).
	advanceClock(151 * time.Millisecond)
	if scraper.IsFresh("slice-vllm", fakeNow()) {
		t.Fatalf("expected slice-vllm stale after 151ms")
	}
	if staleSnap, _ := scraper.Get("slice-vllm"); staleSnap.Fresh {
		t.Fatalf("Get().Fresh = true after stale expiry, want false")
	}
	if all := scraper.SnapshotAll(); all["slice-vllm"].Fresh {
		t.Fatalf("SnapshotAll()[slice-vllm].Fresh = true after stale expiry, want false")
	}

	// Scrape 2: rolling delta (+200/+500 = 0.40).
	scraper.ScrapeOnce(t.Context())
	if snap2, _ := scraper.Get("slice-vllm"); !snap2.Fresh || !almostEqual(snap2.CacheHitRate, 0.40, 1e-9) {
		t.Fatalf("Scrape 2 CacheHitRate = %v (Fresh=%v), want 0.40 (true)", snap2.CacheHitRate, snap2.Fresh)
	}

	// Scrape 3: counter reset guard (30/50 = 0.60, never negative).
	advanceClock(50 * time.Millisecond)
	scraper.ScrapeOnce(t.Context())
	if snap3, _ := scraper.Get("slice-vllm"); !almostEqual(snap3.CacheHitRate, 0.60, 1e-9) || snap3.CacheHitRate < 0 {
		t.Fatalf("Scrape 3 counter reset CacheHitRate = %v, want 0.60", snap3.CacheHitRate)
	}

	// Scrape 4: zero delta retains rolling hit rate 0.60.
	advanceClock(50 * time.Millisecond)
	scraper.ScrapeOnce(t.Context())
	if snap4, _ := scraper.Get("slice-vllm"); !almostEqual(snap4.CacheHitRate, 0.60, 1e-9) {
		t.Fatalf("Scrape 4 idle CacheHitRate = %v, want 0.60", snap4.CacheHitRate)
	}

	// Verify SnapshotAll returns a freshly allocated map of value copies.
	allCopy := scraper.SnapshotAll()
	mut := allCopy["slice-vllm"]
	mut.ScrapedRunning = 99999
	allCopy["slice-vllm"] = mut
	delete(allCopy, "slice-404")
	if check, foundVLLM := scraper.Get("slice-vllm"); !foundVLLM || check.ScrapedRunning == 99999 {
		t.Fatalf("mutating SnapshotAll affected internal store")
	}
	if _, found404 := scraper.Get("slice-404"); !found404 {
		t.Fatalf("deleting from SnapshotAll affected internal store")
	}

	// Verify TRAP-04: BaselineInFlight is captured right when HTTP 200 headers arrive
	// (reflecting increments that occurred before headers returned).
	var trap04Scraper *Scraper
	headerTimingSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Simulate a request admitted while the scrape request is in transit to the backend.
		trap04Scraper.IncInFlight("slice-gen")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, "my_running 5\nmy_queue 2\nmy_kv_pct 75\n")
	}))
	defer headerTimingSrv.Close()

	trap04Pools := []planner.PoolConfig{
		{
			PoolID:  "pool-gen",
			ModelID: "gen-model",
			Slices: []planner.SliceConfig{
				{
					SliceID:          "slice-gen",
					Endpoint:         headerTimingSrv.URL,
					TelemetryAdapter: planner.AdapterGeneric,
				},
			},
		},
	}
	trap04Cfg := planner.TelemetryConfig{
		ScrapeIntervalMs: 500,
		ScrapeTimeoutMs:  300,
		StaleAfterMs:     1500,
		Adapters: map[string]planner.GenericMetricOverride{
			"slice-gen": {
				RunningMetric: "my_running",
				QueueMetric:   "my_queue",
				KVUsageMetric: "my_kv_pct",
				KVUsageScale:  100.0,
			},
		},
	}
	trap04Scraper = NewScraper(trap04Cfg, trap04Pools, WithClock(fakeNow))
	defer func() { _ = trap04Scraper.Close() }()
	trap04Scraper.IncInFlight("slice-gen") // 1 before scrape starts; server bumps to 2 before headers return.
	trap04Scraper.ScrapeOnce(t.Context())

	genSnap, ok := trap04Scraper.Get("slice-gen")
	if !ok {
		t.Fatalf("slice-gen missing")
	}
	if genSnap.BaselineInFlight != 2 {
		t.Fatalf("TRAP-04 BaselineInFlight = %d, want 2 (captured on header arrival)", genSnap.BaselineInFlight)
	}
	if genSnap.ScrapedRunning != 5 || genSnap.ScrapedWaiting != 2 || !genSnap.HasKVUsage || !almostEqual(genSnap.KVUsage, 0.75, 1e-9) {
		t.Fatalf("generic adapter override mismatch: %+v", genSnap)
	}

	// DecInFlight never underflows below zero.
	scraper.DecInFlight("slice-vllm")
	scraper.DecInFlight("slice-vllm")
	if n := scraper.DecInFlight("slice-vllm"); n != 0 {
		t.Fatalf("DecInFlight underflowed to %d, want 0", n)
	}

	// Concurrent Start + SnapshotAll + IncInFlight/DecInFlight + ScrapeOnce + Close under -race (TRAP-10).
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	scraper.Start(ctx)

	var raceWG sync.WaitGroup
	for g := 0; g < 8; g++ {
		raceWG.Add(1)
		go func(id int) {
			defer raceWG.Done()
			for i := 0; i < 40; i++ {
				scraper.IncInFlight("slice-vllm")
				_ = scraper.LocalInFlight("slice-vllm")
				_ = scraper.SnapshotAll()
				_, _ = scraper.Get("slice-vllm")
				_ = scraper.IsFresh("slice-vllm", fakeNow())
				scraper.ObserveProxyLatency("slice-vllm", float64(50+id), float64(10+id))
				if i%10 == 0 {
					scraper.ScrapeOnce(ctx)
				}
				scraper.DecInFlight("slice-vllm")
			}
		}(g)
	}

	// Trigger concurrent Close() while workers are active (TRAP-10 wg.Add/Close race test).
	time.Sleep(15 * time.Millisecond)
	if err := scraper.Close(); err != nil {
		t.Fatalf("Close returned error: %v", err)
	}
	raceWG.Wait()

	// Post-Close calls must be safe no-ops without panics.
	scraper.Start(ctx)
	scraper.ScrapeOnce(ctx)
	if err := scraper.Close(); err != nil {
		t.Fatalf("second Close returned error: %v", err)
	}

	if scraper.LocalInFlight("slice-vllm") != 0 {
		t.Fatalf("LocalInFlight after balanced concurrent inc/dec = %d, want 0", scraper.LocalInFlight("slice-vllm"))
	}
	if callbackCount.Load() == 0 {
		t.Fatalf("expected WithOnSnapshot callbacks to fire")
	}
}
