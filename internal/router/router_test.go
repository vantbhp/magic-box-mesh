// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

// fakeMetricsStore provides deterministic in-memory MetricsStore control for unit tests.
type fakeMetricsStore struct {
	mu            sync.RWMutex
	snaps         map[string]telemetry.SliceMetricsSnapshot
	inFlight      map[string]int64
	prefillTokens map[string]int64
	fresh         map[string]bool
}

func newFakeMetricsStore() *fakeMetricsStore {
	return &fakeMetricsStore{
		snaps:         make(map[string]telemetry.SliceMetricsSnapshot),
		inFlight:      make(map[string]int64),
		prefillTokens: make(map[string]int64),
		fresh:         make(map[string]bool),
	}
}

func (f *fakeMetricsStore) Set(sliceID string, snap telemetry.SliceMetricsSnapshot, local int64, isFresh bool) {
	f.mu.Lock()
	f.snaps[sliceID] = snap
	f.inFlight[sliceID] = local
	f.fresh[sliceID] = isFresh
	f.mu.Unlock()
}

func (f *fakeMetricsStore) Get(sliceID string) (telemetry.SliceMetricsSnapshot, bool) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	s, ok := f.snaps[sliceID]
	return s, ok
}

func (f *fakeMetricsStore) SnapshotAll() map[string]telemetry.SliceMetricsSnapshot {
	f.mu.RLock()
	defer f.mu.RUnlock()
	out := make(map[string]telemetry.SliceMetricsSnapshot, len(f.snaps))
	for k, v := range f.snaps {
		out[k] = v
	}
	return out
}

func (f *fakeMetricsStore) IsFresh(sliceID string, _ time.Time) bool {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.fresh[sliceID]
}

func (f *fakeMetricsStore) LocalInFlight(sliceID string) int64 {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.inFlight[sliceID]
}

func (f *fakeMetricsStore) IncInFlight(sliceID string) int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.inFlight[sliceID]++
	return f.inFlight[sliceID]
}

func (f *fakeMetricsStore) DecInFlight(sliceID string) int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.inFlight[sliceID]--
	if f.inFlight[sliceID] < 0 {
		f.inFlight[sliceID] = 0
	}
	return f.inFlight[sliceID]
}

func (f *fakeMetricsStore) LocalPrefillTokensInFlight(sliceID string) int64 {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.prefillTokens[sliceID]
}

func (f *fakeMetricsStore) AddPrefillTokensInFlight(sliceID string, delta int64) int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.prefillTokens == nil {
		f.prefillTokens = make(map[string]int64)
	}
	next := f.prefillTokens[sliceID] + delta
	if next < 0 {
		next = 0
	}
	f.prefillTokens[sliceID] = next
	return next
}

func (f *fakeMetricsStore) ObserveProxyLatency(sliceID string, ttftMs, tbtMs float64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	s := f.snaps[sliceID]
	s.ObservedTTFTMs = ttftMs
	s.ObservedTBTMs = tbtMs
	f.snaps[sliceID] = s
}

func buildTestConfig(pools []planner.PoolConfig, nodes []planner.NodeConfig, models []planner.ModelConfig) *planner.MeshConfig {
	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata: planner.MetadataConfig{
			Name:        "router-unit-mesh",
			ClusterID:   "cluster-unit-1",
			Environment: "gate1_mock",
		},
		Network: planner.NetworkConfig{
			Mode:            planner.NetworkLoopbackMock,
			ListenDataPlane: "127.0.0.1:8080",
			ListenAdmin:     "127.0.0.1:9090",
		},
		Telemetry: planner.TelemetryConfig{
			Enabled: planner.BoolPtr(false),
		},
		Nodes:  nodes,
		Pools:  pools,
		Models: models,
	}
	planner.ApplyDefaults(cfg)
	cfg.CircuitBreaker.HalfOpenProbe.Enabled = planner.BoolPtr(false)
	return cfg
}

func makeSimpleTwoSliceMesh(urlA, urlB string) *planner.MeshConfig {
	nodes := []planner.NodeConfig{
		{
			NodeID: "node-a",
			Vendor: planner.VendorNVIDIA,
			SKU:    "B300_SXM",
			Arch:   "blackwell",
			Cost:   planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		},
		{
			NodeID: "node-b",
			Vendor: planner.VendorAMD,
			SKU:    "MI355X",
			Arch:   "cdna4",
			Cost:   planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		},
	}
	pools := []planner.PoolConfig{
		{
			PoolID:          "pool-a",
			ModelID:         "mesh-llm",
			UpstreamModelID: "mesh-llm",
			Vendor:          planner.VendorNVIDIA,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				{
					SliceID:          "slice-a",
					NodeID:           "node-a",
					Endpoint:         urlA,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					MaxQueueRef:      16,
				},
			},
		},
		{
			PoolID:          "pool-b",
			ModelID:         "mesh-llm",
			UpstreamModelID: "mesh-llm",
			Vendor:          planner.VendorAMD,
			CostTier:        planner.CostWorkhorse,
			Priority:        20,
			Slices: []planner.SliceConfig{
				{
					SliceID:          "slice-b",
					NodeID:           "node-b",
					Endpoint:         urlB,
					TelemetryAdapter: planner.AdapterPassiveOnly,
					MaxQueueRef:      16,
				},
			},
		},
	}
	models := []planner.ModelConfig{
		{
			ModelID:        "mesh-llm",
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-a", "pool-b"},
		},
	}
	return buildTestConfig(pools, nodes, models)
}

// 1. TestSSEParser_LargeToolCallAndByteByByteFragmentation (TRAP-03)
func TestSSEParser_LargeToolCallAndByteByByteFragmentation(t *testing.T) {
	t.Run("128KiB_tool_call_and_no_space_data_prefix", func(t *testing.T) {
		p := NewSSEParser(MaxSSELineBytes)
		cls := NewSSEEventClassifier(MaxSSELineBytes)

		largeArg := strings.Repeat("x", 128*1024)
		lineNoSpace := fmt.Sprintf(
			`data:{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","function":{"arguments":"%s"}}]}}]}`,
			largeArg,
		)
		stream := lineNoSpace + "\n\ndata: [DONE]\n\n"

		var kinds []breaker.SSEFrameKind
		var lines []string
		// Feed in irregular chunks simulating TCP segmentation.
		raw := []byte(stream)
		for off := 0; off < len(raw); off += 4093 {
			end := min(off+4093, len(raw))
			err := p.Feed(raw[off:end], func(line, _ []byte) error {
				lines = append(lines, string(line))
				k := cls.ClassifyLine(line)
				if k != breaker.SSEFrameIgnore {
					kinds = append(kinds, k)
				}
				return nil
			}, nil)
			if err != nil {
				t.Fatalf("Feed failed on 128 KiB tool call: %v", err)
			}
		}

		if len(kinds) != 2 {
			t.Fatalf("expected 2 classified frames (semantic + terminal), got %d (%v)", len(kinds), kinds)
		}
		if kinds[0] != breaker.SSEFrameSemanticToken {
			t.Fatalf("expected first frame SSEFrameSemanticToken, got %v", kinds[0])
		}
		if kinds[1] != breaker.SSEFrameTerminal {
			t.Fatalf("expected second frame SSEFrameTerminal, got %v", kinds[1])
		}
		if lines[0] != lineNoSpace {
			t.Fatalf("128 KiB line corrupted: got len=%d want len=%d", len(lines[0]), len(lineNoSpace))
		}
	})

	t.Run("1_byte_drip_crlf_and_4byte_utf8_rocket", func(t *testing.T) {
		p := NewSSEParser(MaxSSELineBytes)
		cls := NewSSEEventClassifier(MaxSSELineBytes)

		frame1 := "data: {\"choices\":[{\"delta\":{\"content\":\"launch 🚀 ok\"}}]}\r\n\r\n"
		frame2 := "data:{\"choices\":[{\"delta\":{\"content\":\"second 🚀\"}}]}\r\n\r\n"
		frame3 := "data: [DONE]\r\n\r\n"
		full := []byte(frame1 + frame2 + frame3)

		var reconstructed bytes.Buffer
		var semanticCount int
		var terminalCount int
		var splitLFCount int

		for i := range full {
			err := p.Feed(full[i:i+1], func(line, rawEOL []byte) error {
				reconstructed.Write(line)
				reconstructed.Write(rawEOL)
				switch cls.ClassifyLine(line) {
				case breaker.SSEFrameSemanticToken:
					semanticCount++
				case breaker.SSEFrameTerminal:
					terminalCount++
				}
				return nil
			}, func() error {
				splitLFCount++
				reconstructed.WriteByte('\n')
				return nil
			})
			if err != nil {
				t.Fatalf("1-byte drip Feed failed at byte %d: %v", i, err)
			}
		}

		if semanticCount != 2 {
			t.Fatalf("expected 2 semantic tokens under 1-byte drip, got %d", semanticCount)
		}
		if terminalCount != 1 {
			t.Fatalf("expected 1 terminal frame under 1-byte drip, got %d", terminalCount)
		}
		if splitLFCount != 6 {
			t.Fatalf("expected 6 cross-chunk CR|LF splits, got %d", splitLFCount)
		}
		if !bytes.Equal(reconstructed.Bytes(), full) {
			t.Fatalf("reconstructed bytes mismatch: got %q want %q", reconstructed.String(), string(full))
		}
	})

	t.Run("3MiB_unterminated_line_returns_ErrSSELineTooLong", func(t *testing.T) {
		p := NewSSEParser(MaxSSELineBytes)
		chunk := bytes.Repeat([]byte("a"), 64*1024)
		var gotErr error
		for range 48 { // 48 * 64 KiB = 3 MiB without newline
			if err := p.Feed(chunk, nil, nil); err != nil {
				gotErr = err
				break
			}
		}
		if !errors.Is(gotErr, ErrSSELineTooLong) {
			t.Fatalf("expected ErrSSELineTooLong, got %v", gotErr)
		}
	})

	t.Run("end_to_end_proxy_128KiB_tool_call_and_1byte_drip", func(t *testing.T) {
		back := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:             "node-drip",
			Vendor:             "nvidia",
			ModelName:          "mesh-llm",
			LargeToolCallBytes: 128 * 1024,
		})
		defer back.Close()

		backDrip := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:         "node-drip2",
			Vendor:         "amd",
			ModelName:      "mesh-llm",
			TokensPerResp:  3,
			DripByteByByte: true,
		})
		defer backDrip.Close()

		cfg := makeSimpleTwoSliceMesh(back.URL(), backDrip.URL())
		cfg.Routing.TrustInternalRoutingHeaders = true
		rt, err := NewRouter(Dependencies{Config: cfg, PrefixSeed: []byte("seed-sse")})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		srv := httptest.NewServer(rt.DataHandler())
		defer srv.Close()

		// 128 KiB tool call pinned to nvidia
		reqBody := `{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"run big tool"}]}`
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(HeaderVendorPin, "nvidia")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("large tool call request failed: %v", err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 for 128 KiB tool call, got %d: %s", resp.StatusCode, string(body))
		}
		if len(body) < 128*1024 || !strings.Contains(string(body), "data: [DONE]") {
			t.Fatalf("expected full >=128 KiB SSE payload with [DONE], got len=%d", len(body))
		}

		// 1-byte drip with 🚀 UTF-8 pinned to amd
		req2, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
		req2.Header.Set("Content-Type", "application/json")
		req2.Header.Set(HeaderVendorPin, "amd")
		resp2, err := http.DefaultClient.Do(req2)
		if err != nil {
			t.Fatalf("drip request failed: %v", err)
		}
		body2, _ := io.ReadAll(resp2.Body)
		_ = resp2.Body.Close()
		if resp2.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 for 1-byte drip, got %d", resp2.StatusCode)
		}
		if !strings.Contains(string(body2), "🚀") || !strings.Contains(string(body2), "data: [DONE]") {
			t.Fatalf("expected UTF-8 rocket and [DONE] in 1-byte drip output, got %q", string(body2))
		}
	})
}

// 2. TestPrefixIndex_BoundedCapDoSAndInvalidation (TRAP-07 + Founder Lock #1)
func TestPrefixIndex_BoundedCapDoSAndInvalidation(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	t.Run("bounded_cap_200k_inserts_never_exceeds_max_blocks", func(t *testing.T) {
		const maxCap = 4096
		idx := NewShardedPrefixIndexWithSeed(128, 256, 1, maxCap, 5*time.Minute, clock, []byte("cap-seed"))
		defer func() { _ = idx.Close() }()

		var key BlockHash
		for i := range 200000 {
			key[0] = byte(i)
			key[1] = byte(i >> 8)
			key[2] = byte(i >> 16)
			key[3] = byte(i >> 24)
			idx.Record("slice-a", []BlockHash{key})
		}
		if sz := idx.Size(); sz > maxCap {
			t.Fatalf("prefix index exceeded capacity cap: got %d > %d", sz, maxCap)
		}
		if sz := idx.Size(); sz == 0 {
			t.Fatalf("expected non-empty prefix index after 200k inserts")
		}
	})

	t.Run("3MiB_base64_image_url_bounded_and_fast", func(t *testing.T) {
		idx := NewShardedPrefixIndexWithSeed(128, 256, 1, 4096, 5*time.Minute, clock, []byte("img-seed"))
		defer func() { _ = idx.Close() }()

		rawImg := bytes.Repeat([]byte("M"), 2*1024*1024+256*1024)
		b64 := base64.StdEncoding.EncodeToString(rawImg) // ~3 MiB
		payload := fmt.Sprintf(
			`{"model":"vision-m","messages":[{"role":"user","content":[{"type":"text","text":"describe this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s","detail":"high"}}]}]}`,
			b64,
		)

		start := time.Now()
		keys := idx.ExtractKeys("chat", "vision-m", []byte(payload))
		elapsed := time.Since(start)
		if len(keys) == 0 {
			t.Fatalf("expected at least 1 prefix key for 3 MiB multimodal payload")
		}
		if len(keys) > 256 {
			t.Fatalf("expected keys <= 256, got %d", len(keys))
		}
		if elapsed > 2*time.Second {
			t.Fatalf("3 MiB image canonicalization took too long: %v", elapsed)
		}
		// Identical image payload must produce identical hash; different image produces different hash.
		keysSame := idx.ExtractKeys("chat", "vision-m", []byte(payload))
		if len(keysSame) != len(keys) || keysSame[0] != keys[0] {
			t.Fatalf("expected deterministic hash for identical image_url")
		}
	})

	t.Run("reordered_keys_match_tools_and_model_diverge_and_O1_invalidation", func(t *testing.T) {
		idx := NewShardedPrefixIndexWithSeed(128, 256, 1, 4096, 5*time.Minute, clock, []byte("canon-seed"))
		defer func() { _ = idx.Close() }()

		sysPrompt := strings.Repeat("You are a disciplined systems engineer. ", 8)
		body1 := fmt.Sprintf(
			`{"model":"m1","tools":[{"type":"function","function":{"name":"calc","parameters":{"b":2,"a":1}}}],"messages":[{"role":"system","content":%q},{"role":"user","content":"hello"}]}`,
			sysPrompt,
		)
		// Same semantics with reordered top-level and nested keys.
		bodyReordered := fmt.Sprintf(
			`{"messages":[{"content":%q,"role":"system"},{"content":"hello","role":"user"}],"tools":[{"function":{"parameters":{"a":1,"b":2},"name":"calc"},"type":"function"}],"model":"m1"}`,
			sysPrompt,
		)
		// Different tools definition -> must yield 0.0 match because tools precede messages.
		bodyDiffTools := fmt.Sprintf(
			`{"model":"m1","tools":[{"type":"function","function":{"name":"search","parameters":{"q":"str"}}}],"messages":[{"role":"system","content":%q},{"role":"user","content":"hello"}]}`,
			sysPrompt,
		)

		k1 := idx.ExtractKeys("chat", "m1", []byte(body1))
		k2 := idx.ExtractKeys("chat", "m1", []byte(bodyReordered))
		kDiffTools := idx.ExtractKeys("chat", "m1", []byte(bodyDiffTools))
		kDiffModel := idx.ExtractKeys("chat", "m2", []byte(body1))

		if len(k1) < 2 {
			t.Fatalf("expected >=2 blocks, got %d", len(k1))
		}
		if len(k1) != len(k2) {
			t.Fatalf("reordered JSON key lengths differ: %d vs %d", len(k1), len(k2))
		}
		for i := range k1 {
			if k1[i] != k2[i] {
				t.Fatalf("block %d mismatch for reordered JSON keys", i)
			}
		}

		idx.Record("slice-a", k1)
		if sc := idx.Lookup(k2, []string{"slice-a", "slice-b"}); sc["slice-a"] != 1.0 || sc["slice-b"] != 0.0 {
			t.Fatalf("expected slice-a=1.0 slice-b=0.0, got %v", sc)
		}
		if sc := idx.Lookup(kDiffTools, []string{"slice-a"}); sc["slice-a"] != 0.0 {
			t.Fatalf("changed tools must yield 0.0 prefix match, got %v", sc["slice-a"])
		}
		if sc := idx.Lookup(kDiffModel, []string{"slice-a"}); sc["slice-a"] != 0.0 {
			t.Fatalf("changed model must yield 0.0 prefix match, got %v", sc["slice-a"])
		}

		// O(1) BumpSliceGeneration immediately invalidates slice-a without scanning shards.
		idx.BumpSliceGeneration("slice-a")
		if sc := idx.Lookup(k1, []string{"slice-a"}); sc["slice-a"] != 0.0 {
			t.Fatalf("expected 0.0 after BumpSliceGeneration, got %v", sc["slice-a"])
		}
	})

	t.Run("anthropic_messages_canonicalization_system_string_and_blocks", func(t *testing.T) {
		idx := NewShardedPrefixIndexWithSeed(128, 256, 1, 4096, 5*time.Minute, clock, []byte("anth-seed"))
		defer func() { _ = idx.Close() }()

		msgStr := `{"model":"claude-mesh","system":"Be concise and exact.","tools":[{"name":"get_weather","input_schema":{"b":1,"a":2}}],"messages":[{"role":"user","content":"weather in SF?"}]}`
		msgStrReordered := `{"messages":[{"content":"weather in SF?","role":"user"}],"tools":[{"input_schema":{"a":2,"b":1},"name":"get_weather"}],"system":"Be concise and exact.","model":"claude-mesh"}`
		msgBlockArr := `{"model":"claude-mesh","system":[{"type":"text","text":"Be concise and exact."}],"messages":[{"role":"user","content":"weather in SF?"}]}`

		ka := idx.ExtractKeys("messages", "claude-mesh", []byte(msgStr))
		kb := idx.ExtractKeys("messages", "claude-mesh", []byte(msgStrReordered))
		kc := idx.ExtractKeys("messages", "claude-mesh", []byte(msgBlockArr))

		if len(ka) == 0 || len(ka) != len(kb) || ka[0] != kb[0] {
			t.Fatalf("expected identical keys for reordered Anthropic /v1/messages payload")
		}
		if len(kc) == 0 {
			t.Fatalf("expected non-empty keys for content-block array system prompt")
		}
	})
}

// 3. TestScorer_DeltaReconciliationAll5EdgeCases (TRAP-04 + TRAP-11)
func TestScorer_DeltaReconciliationAll5EdgeCases(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	norm := planner.NormalizationConfig{
		MaxQueueRef: 10,
		KVSoftCap:   0.80,
		KVHardCap:   0.95,
		CostTierScores: map[planner.CostTier]float64{
			planner.CostEconomy:  0.35,
			planner.CostFlagship: 1.00,
		},
	}
	weights := planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10}

	makeCand := func(id string, tier planner.CostTier) Candidate {
		return Candidate{
			Pool:  planner.PoolConfig{PoolID: "p-" + id, CostTier: tier, Priority: 10},
			Slice: planner.SliceConfig{SliceID: id, MaxQueueRef: 10},
			Node:  planner.NodeConfig{NodeID: "n-" + id, Cost: planner.NodeCostConfig{CostTier: tier}},
		}
	}

	// All 5 delta-reconciliation edge cases.
	cases := []struct {
		name           string
		scrapedRunning float64
		scrapedWaiting float64
		baseline       int64
		localInFlight  int64
		wantEffQ       float64
	}{
		{
			name:           "1_steady_state_zero_double_count",
			scrapedRunning: 4,
			scrapedWaiting: 0,
			baseline:       4,
			localInFlight:  4,
			wantEffQ:       4,
		},
		{
			name:           "2_instant_burst_visibility_mid_scrape",
			scrapedRunning: 4,
			scrapedWaiting: 0,
			baseline:       4,
			localInFlight:  9,
			wantEffQ:       9,
		},
		{
			name:           "3_external_load_preserved",
			scrapedRunning: 6,
			scrapedWaiting: 3,
			baseline:       2,
			localInFlight:  2,
			wantEffQ:       9,
		},
		{
			name:           "4_fast_completion_relief",
			scrapedRunning: 5,
			scrapedWaiting: 0,
			baseline:       5,
			localInFlight:  0,
			wantEffQ:       0,
		},
		{
			name:           "5_external_load_with_local_drain",
			scrapedRunning: 8,
			scrapedWaiting: 2,
			baseline:       5,
			localInFlight:  1,
			wantEffQ:       6,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ms := newFakeMetricsStore()
			ms.Set("s1", telemetry.SliceMetricsSnapshot{
				SliceID:          "s1",
				ScrapedRunning:   tc.scrapedRunning,
				ScrapedWaiting:   tc.scrapedWaiting,
				BaselineInFlight: tc.baseline,
				KVUsage:          0.20,
				HasKVUsage:       true,
				ScrapeOK:         true,
				Fresh:            true,
			}, tc.localInFlight, true)

			scored := ScoreCandidates([]Candidate{makeCand("s1", planner.CostWorkhorse)}, nil, ms, weights, norm, now)
			if len(scored) != 1 {
				t.Fatalf("expected 1 scored candidate, got %d", len(scored))
			}
			if math.Abs(scored[0].EffectiveQueue-tc.wantEffQ) > 1e-9 {
				t.Fatalf("EffectiveQueue = %v, want %v", scored[0].EffectiveQueue, tc.wantEffQ)
			}
		})
	}

	t.Run("nan_and_inf_immunity", func(t *testing.T) {
		ms := newFakeMetricsStore()
		ms.Set("poison", telemetry.SliceMetricsSnapshot{
			SliceID:        "poison",
			ScrapedRunning: math.NaN(),
			ScrapedWaiting: math.Inf(1),
			KVUsage:        math.NaN(),
			HasKVUsage:     true,
			ScrapeOK:       true,
			Fresh:          true,
		}, 1, true)
		ms.Set("clean", telemetry.SliceMetricsSnapshot{
			SliceID:        "clean",
			ScrapedRunning: 0,
			KVUsage:        0.10,
			HasKVUsage:     true,
			ScrapeOK:       true,
			Fresh:          true,
		}, 0, true)

		prefix := map[string]float64{
			"poison": math.NaN(),
			"clean":  0.5,
		}
		scored := ScoreCandidates(
			[]Candidate{makeCand("poison", planner.CostFlagship), makeCand("clean", planner.CostEconomy)},
			prefix,
			ms,
			weights,
			norm,
			now,
		)
		if len(scored) != 2 {
			t.Fatalf("expected 2 candidates, got %d", len(scored))
		}
		for _, sc := range scored {
			if math.IsNaN(sc.Score) || math.IsInf(sc.Score, 0) {
				t.Fatalf("non-finite score leaked for %s: %v", sc.Candidate.Slice.SliceID, sc.Score)
			}
		}
		if scored[0].Candidate.Slice.SliceID != "clean" {
			t.Fatalf("expected clean slice ranked #1, got %s", scored[0].Candidate.Slice.SliceID)
		}
	})

	t.Run("spillover_theorem_and_kv_hard_cap", func(t *testing.T) {
		ms := newFakeMetricsStore()
		// Warm slice A at 70% queue exceeds theta_spill = 0.35/0.55 = 0.6364 -> must spill to idle cold B.
		ms.Set("warm-a", telemetry.SliceMetricsSnapshot{
			SliceID:          "warm-a",
			ScrapedRunning:   7,
			BaselineInFlight: 7,
			KVUsage:          0.30,
			HasKVUsage:       true,
			ScrapeOK:         true,
			Fresh:            true,
		}, 7, true)
		ms.Set("cold-b", telemetry.SliceMetricsSnapshot{
			SliceID:          "cold-b",
			ScrapedRunning:   0,
			BaselineInFlight: 0,
			KVUsage:          0.10,
			HasKVUsage:       true,
			ScrapeOK:         true,
			Fresh:            true,
		}, 0, true)
		ms.Set("sat-c", telemetry.SliceMetricsSnapshot{
			SliceID:          "sat-c",
			ScrapedRunning:   0,
			BaselineInFlight: 0,
			KVUsage:          0.96, // >= 0.95 hard cap -> excluded!
			HasKVUsage:       true,
			ScrapeOK:         true,
			Fresh:            true,
		}, 0, true)

		prefix := map[string]float64{"warm-a": 1.0, "cold-b": 0.0, "sat-c": 1.0}
		scored := ScoreCandidates(
			[]Candidate{
				makeCand("warm-a", planner.CostWorkhorse),
				makeCand("cold-b", planner.CostWorkhorse),
				makeCand("sat-c", planner.CostWorkhorse),
			},
			prefix,
			ms,
			weights,
			norm,
			now,
		)
		if len(scored) != 2 {
			t.Fatalf("expected sat-c excluded by KV hard cap (len=2), got %d", len(scored))
		}
		if scored[0].Candidate.Slice.SliceID != "cold-b" {
			t.Fatalf("spillover theorem violated: expected cold-b #1 over warm-a (Q=0.70 > 0.636), got %s (scores: %+v)",
				scored[0].Candidate.Slice.SliceID, scored)
		}

		// All-saturated graceful fallback picks least-saturated slice unless FailFastOnAllSaturated is set.
		msAllSat := newFakeMetricsStore()
		msAllSat.Set("sat-99", telemetry.SliceMetricsSnapshot{SliceID: "sat-99", KVUsage: 0.99, HasKVUsage: true, ScrapeOK: true, Fresh: true}, 0, true)
		msAllSat.Set("sat-96", telemetry.SliceMetricsSnapshot{SliceID: "sat-96", KVUsage: 0.96, HasKVUsage: true, ScrapeOK: true, Fresh: true}, 0, true)
		fallback := ScoreCandidates(
			[]Candidate{makeCand("sat-99", planner.CostWorkhorse), makeCand("sat-96", planner.CostWorkhorse)},
			nil, msAllSat, weights, norm, now,
		)
		if len(fallback) != 1 || fallback[0].Candidate.Slice.SliceID != "sat-96" {
			t.Fatalf("expected least-saturated fallback sat-96, got %+v", fallback)
		}

		normFailFast := norm
		normFailFast.FailFastOnAllSaturated = true
		empty := ScoreCandidates(
			[]Candidate{makeCand("sat-99", planner.CostWorkhorse), makeCand("sat-96", planner.CostWorkhorse)},
			nil, msAllSat, weights, normFailFast, now,
		)
		if len(empty) != 0 {
			t.Fatalf("expected 0 candidates when FailFastOnAllSaturated=true, got %d", len(empty))
		}
	})
}

// 4a. TestRouter_NoRetryAfterCommit (TRAP-01)
func TestRouter_NoRetryAfterCommit(t *testing.T) {
	backA := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:                "node-a",
		Vendor:                "nvidia",
		ModelName:             "mesh-llm",
		TokensPerResp:         5,
		HijackCloseAfterToken: 2, // Force-close TCP after chunk 2!
	})
	defer backA.Close()

	backB := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-b",
		Vendor:        "amd",
		ModelName:     "mesh-llm",
		TokensPerResp: 5,
	})
	defer backB.Close()

	cfg := makeSimpleTwoSliceMesh(backA.URL(), backB.URL())
	cfg.Routing.Normalization.EpsilonTieBand = planner.Float64Ptr(0.0) // Deterministic selection of slice-a (priority 10)
	rt, err := NewRouter(Dependencies{
		Config:     cfg,
		PrefixSeed: []byte("no-retry-commit"),
		RandIntN:   func(int) int { return 0 },
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	reqBody := `{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"stream then drop"}]}`
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Test-Req-ID", "abort1")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected committed HTTP 200, got %d", resp.StatusCode)
	}
	s := string(body)
	if !strings.Contains(s, "abort1-tok-00") || !strings.Contains(s, "abort1-tok-01") {
		t.Fatalf("expected first 2 tokens before TCP drop, got: %s", s)
	}
	if !strings.Contains(s, "event: error\n") || !strings.Contains(s, `"code":"stream_aborted"`) {
		t.Fatalf("expected terminal stream_aborted SSE event, got: %s", s)
	}
	if hitsB := backB.TotalRequests.Load(); hitsB != 0 {
		t.Fatalf("post-commit retry violation: backend B received %d requests (must be 0)", hitsB)
	}
	stats := rt.Stats()
	if stats.PostFirstByteAborts != 1 {
		t.Fatalf("expected PostFirstByteAborts == 1, got %d", stats.PostFirstByteAborts)
	}
	if stats.PreFirstByteRetries != 0 {
		t.Fatalf("expected PreFirstByteRetries == 0, got %d", stats.PreFirstByteRetries)
	}
}

// 4b. TestRouter_SafePreCommitRetryOnKeepaliveOnlyStall (TRAP-01 + TRAP-05)
func TestRouter_SafePreCommitRetryOnKeepaliveOnlyStall(t *testing.T) {
	backA := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:                "node-a",
		Vendor:                "nvidia",
		ModelName:             "mesh-llm",
		StallBeforeFirstToken: true,
		EmitKeepaliveComment:  true, // Spoofs keepalive comments every 10ms without any semantic token
	})
	defer backA.Close()

	backB := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-b",
		Vendor:        "amd",
		ModelName:     "mesh-llm",
		TokensPerResp: 4,
	})
	defer backB.Close()

	cfg := makeSimpleTwoSliceMesh(backA.URL(), backB.URL())
	cfg.Routing.Normalization.EpsilonTieBand = planner.Float64Ptr(0.0)
	cfg.CircuitBreaker.TTFTTimeoutMs = 120
	cfg.CircuitBreaker.MaxTBTStallMs = 120

	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"slice-a", "slice-b"})
	defer func() { _ = brk.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:     cfg,
		Breakers:   brk,
		PrefixSeed: []byte("keepalive-retry"),
		RandIntN:   func(int) int { return 0 },
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	reqBody := `{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"retry after keepalive stall"}]}`
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Test-Req-ID", "retry1")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected clean 200 OK from backend B after pre-commit retry, got %d: %s", resp.StatusCode, string(body))
	}
	s := string(body)
	if strings.Contains(s, ": keep-alive") {
		t.Fatalf("keepalive comments from stalled backend A leaked into client response: %s", s)
	}
	for i := range 4 {
		wantTok := fmt.Sprintf("retry1-tok-%02d", i)
		if !strings.Contains(s, wantTok) {
			t.Fatalf("missing token %s from backend B in response: %s", wantTok, s)
		}
	}
	if backA.TotalRequests.Load() != 1 || backB.TotalRequests.Load() != 1 {
		t.Fatalf("expected hitsA=1 hitsB=1, got hitsA=%d hitsB=%d", backA.TotalRequests.Load(), backB.TotalRequests.Load())
	}
	if got := rt.Stats().PreFirstByteRetries; got != 1 {
		t.Fatalf("expected PreFirstByteRetries == 1, got %d", got)
	}
}

// 5. TestRouter_UpstreamModelRewriteAcrossRetries (TRAP-13)
func TestRouter_UpstreamModelRewriteAcrossRetries(t *testing.T) {
	backA := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:             "node-a",
		Vendor:             "nvidia",
		ModelName:          "engram-750b",
		HTTPStatusOverride: http.StatusServiceUnavailable, // 503 triggers pre-commit retry
	})
	defer backA.Close()

	backB := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-b",
		Vendor:        "amd",
		ModelName:     "deepseek-v4.1-flash",
		TokensPerResp: 2,
	})
	defer backB.Close()

	cfg := makeSimpleTwoSliceMesh(backA.URL(), backB.URL())
	cfg.Routing.Normalization.EpsilonTieBand = planner.Float64Ptr(0.0)
	cfg.Models[0].ModelID = "flamo-deepseek-v4-750b"
	cfg.Pools[0].ModelID = "flamo-deepseek-v4-750b"
	cfg.Pools[0].UpstreamModelID = "engram-750b"
	cfg.Pools[1].ModelID = "flamo-deepseek-v4-750b"
	cfg.Pools[1].UpstreamModelID = "deepseek-v4.1-flash"

	rt, err := NewRouter(Dependencies{
		Config:     cfg,
		PrefixSeed: []byte("rewrite-seed"),
		RandIntN:   func(int) int { return 0 },
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	origPayload := []byte(`{"model":"flamo-deepseek-v4-750b","stream":false,"temperature":0.2,"custom_ext":{"keep":true},"messages":[{"role":"user","content":"hi"}]}`)
	origCopy := bytes.Clone(origPayload)

	req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(origPayload))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected HTTP 200 from backend B, got %d: %s", resp.StatusCode, string(body))
	}
	if gotA := backA.LastReceivedModel(); gotA != "engram-750b" {
		t.Fatalf("backend A received model %q, want %q", gotA, "engram-750b")
	}
	if gotB := backB.LastReceivedModel(); gotB != "deepseek-v4.1-flash" {
		t.Fatalf("backend B received model %q, want %q", gotB, "deepseek-v4.1-flash")
	}
	if !bytes.Equal(origPayload, origCopy) {
		t.Fatalf("original request payload was mutated")
	}
	if rt.Stats().PreFirstByteRetries != 1 {
		t.Fatalf("expected PreFirstByteRetries == 1, got %d", rt.Stats().PreFirstByteRetries)
	}
}

// 6. TestRouter_MaxBytesReader413AndAnthropicMessagesPassthrough (FOUNDER LOCK #1 & #2a)
func TestRouter_MaxBytesReader413AndAnthropicMessagesPassthrough(t *testing.T) {
	back := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-anth",
		Vendor:        "nvidia",
		ModelName:     "claude-upstream",
		TokensPerResp: 3,
	})
	defer back.Close()

	cfg := makeSimpleTwoSliceMesh(back.URL(), back.URL())
	cfg.Pools = cfg.Pools[:1]
	cfg.Pools[0].UpstreamModelID = "claude-upstream"
	cfg.Models[0].PoolIDs = []string{"pool-a"}
	cfg.Routing.MaxRequestBodyBytes = 4096 // Small configurable cap for fast deterministic 413 test

	rt, err := NewRouter(Dependencies{Config: cfg, PrefixSeed: []byte("anth-413-seed")})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	// 1. Oversized body (> 4096 bytes) MUST fail with HTTP 413 and ZERO upstream hits!
	oversized := fmt.Sprintf(`{"model":"mesh-llm","messages":[{"role":"user","content":"%s"}]}`, strings.Repeat("Z", 5000))
	req413, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(oversized))
	req413.Header.Set("Content-Type", "application/json")
	resp413, err := http.DefaultClient.Do(req413)
	if err != nil {
		t.Fatalf("413 test request failed: %v", err)
	}
	body413, _ := io.ReadAll(resp413.Body)
	_ = resp413.Body.Close()

	if resp413.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected HTTP 413, got %d: %s", resp413.StatusCode, string(body413))
	}
	if !strings.Contains(string(body413), "request_body_too_large") {
		t.Fatalf("expected request_body_too_large error code, got %s", string(body413))
	}
	if back.TotalRequests.Load() != 0 {
		t.Fatalf("oversized 413 request touched upstream %d times (must be 0)", back.TotalRequests.Load())
	}
	if rt.Stats().Rejected413 != 1 {
		t.Fatalf("expected Rejected413 == 1, got %d", rt.Stats().Rejected413)
	}

	// 2. Non-streaming POST /v1/messages succeeds end-to-end with model rewrite.
	nonStreamBody := `{"model":"mesh-llm","stream":false,"system":"Be brief.","messages":[{"role":"user","content":"ping"}]}`
	reqNS, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(nonStreamBody))
	reqNS.Header.Set("Content-Type", "application/json")
	reqNS.Header.Set("X-Test-Req-ID", "anthNS")
	respNS, err := http.DefaultClient.Do(reqNS)
	if err != nil {
		t.Fatalf("non-streaming /v1/messages failed: %v", err)
	}
	bodyNS, _ := io.ReadAll(respNS.Body)
	_ = respNS.Body.Close()

	if respNS.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on non-streaming /v1/messages, got %d: %s", respNS.StatusCode, string(bodyNS))
	}
	if !strings.Contains(string(bodyNS), `"type":"message"`) || !strings.Contains(string(bodyNS), "anthNS-tok-00") {
		t.Fatalf("unexpected non-streaming Anthropic response: %s", string(bodyNS))
	}
	if back.LastReceivedModel() != "claude-upstream" {
		t.Fatalf("expected rewritten upstream model claude-upstream, got %q", back.LastReceivedModel())
	}

	// 3. Streaming POST /v1/messages preserves message_start, content_block_start, content_block_delta, message_stop.
	streamBody := `{"model":"mesh-llm","stream":true,"system":[{"type":"text","text":"Be helpful."}],"messages":[{"role":"user","content":"stream"}]}`
	reqS, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(streamBody))
	reqS.Header.Set("Content-Type", "application/json")
	reqS.Header.Set("X-Test-Req-ID", "anthSSE")
	respS, err := http.DefaultClient.Do(reqS)
	if err != nil {
		t.Fatalf("streaming /v1/messages failed: %v", err)
	}
	bodyS, _ := io.ReadAll(respS.Body)
	_ = respS.Body.Close()

	if respS.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on streaming /v1/messages, got %d: %s", respS.StatusCode, string(bodyS))
	}
	sseStr := string(bodyS)
	for _, want := range []string{"event: message_start", "event: content_block_start", "event: content_block_delta", "anthSSE-tok-00", "anthSSE-tok-02", "event: message_stop"} {
		if !strings.Contains(sseStr, want) {
			t.Fatalf("streaming /v1/messages missing %q in:\n%s", want, sseStr)
		}
	}
}

// 7. TestRouter_AdminAPIKeyConstantTimeAuthAndPlaneIsolation (FOUNDER LOCK #2b + TRAP-08)
func TestRouter_AdminAPIKeyConstantTimeAuthAndPlaneIsolation(t *testing.T) {
	back := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:    "node-a",
		Vendor:    "nvidia",
		ModelName: "mesh-llm",
	})
	defer back.Close()

	cfg := makeSimpleTwoSliceMesh(back.URL(), back.URL())
	cfg.Network.Auth = &planner.AuthConfig{
		AdminAPIKeyEnv:     "MBM_TEST_ADMIN_KEY",
		DataPlaneBearerEnv: "MBM_TEST_DATA_TOKEN",
	}
	cfg.Canary = planner.CanaryConfig{
		Enabled: true,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-1",
				ModelID:         "mesh-llm",
				BaselinePoolID:  "pool-a",
				CanaryPoolID:    "pool-b",
				Mode:            planner.CanarySplit,
				TrafficSplitPct: 10,
			},
		},
	}

	envMap := map[string]string{
		"MBM_TEST_ADMIN_KEY":  "admin-secret-value-alpha-01",
		"MBM_TEST_DATA_TOKEN": "data-secret-value-beta-02",
	}
	var envMu sync.RWMutex
	envLookup := func(k string) (string, bool) {
		envMu.RLock()
		defer envMu.RUnlock()
		v, ok := envMap[k]
		return v, ok
	}

	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"slice-a", "slice-b"})
	defer func() { _ = brk.Close() }()
	cny := canary.NewController(cfg.Canary)
	defer func() { _ = cny.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:    cfg,
		Breakers:  brk,
		Canaries:  cny,
		EnvLookup: envLookup,
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()

	// Operational State starts in LOADING before MarkReady -> /readyz returns 503.
	if st := rt.OperationalState(); st != OpStateLoading {
		t.Fatalf("expected initial OperationalState LOADING, got %s", st)
	}

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()
	adminSrv := httptest.NewServer(rt.AdminHandler())
	defer adminSrv.Close()

	// Check /readyz returns 503 in LOADING, then 200 after MarkReady().
	readyReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/readyz", nil)
	readyBefore, err := http.DefaultClient.Do(readyReq)
	if err != nil {
		t.Fatalf("GET /readyz failed: %v", err)
	}
	_ = readyBefore.Body.Close()
	if readyBefore.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on /readyz in LOADING, got %d", readyBefore.StatusCode)
	}

	rt.MarkReady()
	if st := rt.OperationalState(); st != OpStateSteady {
		t.Fatalf("expected OperationalState STEADY after MarkReady, got %s", st)
	}

	// Plane isolation (TRAP-08): DataHandler MUST return 404 on /metrics and /admin/*.
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/metrics"},
		{http.MethodGet, "/admin/v1/state"},
		{http.MethodPost, "/admin/v1/drain"},
		{http.MethodPost, "/admin/v1/canary/exp-1/rollback"},
	} {
		req, _ := http.NewRequestWithContext(t.Context(), tc.method, dataSrv.URL+tc.path, nil)
		resp, reqErr := http.DefaultClient.Do(req)
		if reqErr != nil {
			t.Fatalf("data plane request %s %s failed: %v", tc.method, tc.path, reqErr)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("plane isolation failed: DataHandler %s %s returned %d, want 404", tc.method, tc.path, resp.StatusCode)
		}
	}

	// Data-plane bearer auth: missing/wrong -> 401; valid -> 200.
	reqNoAuth, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, dataSrv.URL+"/v1/models", nil)
	respNoAuth, err := http.DefaultClient.Do(reqNoAuth)
	if err != nil {
		t.Fatalf("GET /v1/models without auth failed: %v", err)
	}
	_ = respNoAuth.Body.Close()
	if respNoAuth.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on /v1/models without bearer token, got %d", respNoAuth.StatusCode)
	}
	reqGoodAuth, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, dataSrv.URL+"/v1/models", nil)
	reqGoodAuth.Header.Set("Authorization", "Bearer data-secret-value-beta-02")
	respGoodAuth, err := http.DefaultClient.Do(reqGoodAuth)
	if err != nil {
		t.Fatalf("GET /v1/models with auth failed: %v", err)
	}
	_ = respGoodAuth.Body.Close()
	if respGoodAuth.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /v1/models with valid bearer token, got %d", respGoodAuth.StatusCode)
	}

	// Health/readiness probes remain accessible without admin API key.
	for _, p := range []string{"/healthz", "/readyz"} {
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+p, nil)
		resp, reqErr := http.DefaultClient.Do(req)
		if reqErr != nil {
			t.Fatalf("GET %s failed: %v", p, reqErr)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 on admin probe %s, got %d", p, resp.StatusCode)
		}
	}

	// Admin observability endpoints (/metrics, /admin/v1/state) MUST enforce requireAdminAuth when configured.
	for _, p := range []string{"/metrics", "/admin/v1/state"} {
		reqUnauth, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+p, nil)
		respUnauth, reqErr := http.DefaultClient.Do(reqUnauth)
		if reqErr != nil {
			t.Fatalf("GET %s without auth failed: %v", p, reqErr)
		}
		_ = respUnauth.Body.Close()
		if respUnauth.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401 on guarded admin %s without key, got %d", p, respUnauth.StatusCode)
		}

		req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+p, nil)
		req.Header.Set(HeaderAdminAPIKey, "admin-secret-value-alpha-01")
		resp, reqErr := http.DefaultClient.Do(req)
		if reqErr != nil {
			t.Fatalf("GET %s with auth failed: %v", p, reqErr)
		}
		rawBody, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 on guarded admin %s with valid key, got %d", p, resp.StatusCode)
		}
		if p == "/admin/v1/state" {
			var stResp adminStateResponse
			if err := json.Unmarshal(rawBody, &stResp); err != nil {
				t.Fatalf("invalid JSON from /admin/v1/state: %v", err)
			}
			if stResp.OperationalState != OpStateSteady {
				t.Fatalf("expected STEADY in /admin/v1/state, got %s", stResp.OperationalState)
			}
		}
	}

	// Mutating admin POST routes MUST reject missing key, wrong key, and unset/empty env var with 401!
	mutatingPaths := []string{
		"/admin/v1/breaker/slice-a/open",
		"/admin/v1/canary/exp-1/rollback",
		"/admin/v1/drain",
	}
	for _, path := range mutatingPaths {
		// Missing key -> 401
		req1, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+path, nil)
		r1, err1 := http.DefaultClient.Do(req1)
		if err1 != nil {
			t.Fatalf("POST %s failed: %v", path, err1)
		}
		_ = r1.Body.Close()
		if r1.StatusCode != http.StatusUnauthorized {
			t.Fatalf("POST %s without key: got %d, want 401", path, r1.StatusCode)
		}

		// Wrong key -> 401
		req2, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+path, nil)
		req2.Header.Set(HeaderAdminAPIKey, "wrong-admin-secret")
		r2, err2 := http.DefaultClient.Do(req2)
		if err2 != nil {
			t.Fatalf("POST %s with wrong key failed: %v", path, err2)
		}
		_ = r2.Body.Close()
		if r2.StatusCode != http.StatusUnauthorized {
			t.Fatalf("POST %s with wrong key: got %d, want 401", path, r2.StatusCode)
		}
	}

	// Unset / empty env var -> MUST fail closed with 401 even if header is sent!
	envMu.Lock()
	envMap["MBM_TEST_ADMIN_KEY"] = ""
	envMu.Unlock()

	reqEmptyEnv, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/breaker/slice-a/open", nil)
	reqEmptyEnv.Header.Set(HeaderAdminAPIKey, "admin-secret-value-alpha-01")
	rEmptyEnv, err := http.DefaultClient.Do(reqEmptyEnv)
	if err != nil {
		t.Fatalf("POST with empty env failed: %v", err)
	}
	_ = rEmptyEnv.Body.Close()
	if rEmptyEnv.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected fail-closed 401 when admin env var is empty, got %d", rEmptyEnv.StatusCode)
	}

	// Restore valid admin key -> both X-Admin-API-Key and Authorization: Bearer succeed with 200!
	envMu.Lock()
	envMap["MBM_TEST_ADMIN_KEY"] = "admin-secret-value-alpha-01"
	envMu.Unlock()

	// 1) Breaker open via X-Admin-API-Key
	reqOpen, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/breaker/slice-a/open", strings.NewReader(`{"reason":"maintenance"}`))
	reqOpen.Header.Set(HeaderAdminAPIKey, "admin-secret-value-alpha-01")
	rOpen, err := http.DefaultClient.Do(reqOpen)
	if err != nil {
		t.Fatalf("POST breaker open failed: %v", err)
	}
	_ = rOpen.Body.Close()
	if rOpen.StatusCode != http.StatusOK {
		t.Fatalf("POST breaker open with X-Admin-API-Key: got %d, want 200", rOpen.StatusCode)
	}
	if st := rt.OperationalState(); st != OpStateDegraded {
		t.Fatalf("expected DEGRADED state with 1/2 slices open, got %s", st)
	}

	// 2) Canary rollback via Authorization: Bearer
	reqRB, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/canary/exp-1/rollback", strings.NewReader(`{"reason":"operator halt"}`))
	reqRB.Header.Set("Authorization", "Bearer admin-secret-value-alpha-01")
	rRB, err := http.DefaultClient.Do(reqRB)
	if err != nil {
		t.Fatalf("POST canary rollback failed: %v", err)
	}
	_ = rRB.Body.Close()
	if rRB.StatusCode != http.StatusOK {
		t.Fatalf("POST canary rollback with Bearer token: got %d, want 200", rRB.StatusCode)
	}
	if cst, ok := cny.Status("exp-1"); !ok || cst.State != canary.StateRolledBack {
		t.Fatalf("expected canary exp-1 ROLLED_BACK, got %+v (ok=%v)", cst, ok)
	}

	// 3) Drain via X-Admin-API-Key
	reqDrain, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminSrv.URL+"/admin/v1/drain", nil)
	reqDrain.Header.Set(HeaderAdminAPIKey, "admin-secret-value-alpha-01")
	rDrain, err := http.DefaultClient.Do(reqDrain)
	if err != nil {
		t.Fatalf("POST drain failed: %v", err)
	}
	_ = rDrain.Body.Close()
	if rDrain.StatusCode != http.StatusOK {
		t.Fatalf("POST drain with X-Admin-API-Key: got %d, want 200", rDrain.StatusCode)
	}
	if !rt.IsDraining() || rt.OperationalState() != OpStateDraining {
		t.Fatalf("expected DRAINING state after /admin/v1/drain, got %s", rt.OperationalState())
	}
}

// 8. TestLifecycle_ZeroGoroutineAndFDLeak (TRAP-10 + TRAP-02 + TRAP-06)
func TestLifecycle_ZeroGoroutineAndFDLeak(t *testing.T) {
	backA := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-a",
		Vendor:        "nvidia",
		ModelName:     "mesh-llm",
		TokensPerResp: 4,
		TokenInterval: 5 * time.Millisecond,
	})
	defer backA.Close()

	backB := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-b",
		Vendor:        "amd",
		ModelName:     "mesh-llm",
		TokensPerResp: 4,
		TokenInterval: 5 * time.Millisecond,
	})
	defer backB.Close()

	cfg := makeSimpleTwoSliceMesh(backA.URL(), backB.URL())
	cfg.Canary = planner.CanaryConfig{
		Enabled:             true,
		MaxConcurrentShadow: 4,
		Experiments: []planner.CanaryExperimentConfig{
			{
				ExperimentID:    "exp-shadow",
				ModelID:         "mesh-llm",
				BaselinePoolID:  "pool-a",
				CanaryPoolID:    "pool-b",
				Mode:            planner.CanaryShadow,
				ShadowSamplePct: 50,
			},
		},
	}

	scraper := telemetry.NewScraper(cfg.Telemetry, cfg.Pools)
	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"slice-a", "slice-b"})
	cny := canary.NewController(cfg.Canary)

	rt, err := NewRouter(Dependencies{
		Config:     cfg,
		Metrics:    scraper,
		Breakers:   brk,
		Canaries:   cny,
		PrefixSeed: []byte("lifecycle-seed"),
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}

	runCtx, cancelRun := context.WithCancel(t.Context())
	rt.Start(runCtx)
	cny.Start(runCtx)
	brk.Start(runCtx)
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	adminSrv := httptest.NewServer(rt.AdminHandler())

	// Baseline goroutine count after servers are up.
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	baseGoroutines := runtime.NumGoroutine()

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        64,
			MaxIdleConnsPerHost: 64,
		},
	}

	var wg sync.WaitGroup
	var completed atomic.Int64
	var canceled atomic.Int64

	// Concurrent admin snapshot & metrics polling to catch map/race bugs under -race (TRAP-02).
	stopPoll := make(chan struct{})
	var pollWG sync.WaitGroup
	pollWG.Add(1)
	go func() {
		defer pollWG.Done()
		for {
			select {
			case <-stopPoll:
				return
			default:
				req1, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/admin/v1/state", nil)
				r1, e1 := client.Do(req1)
				if e1 == nil {
					_, _ = io.Copy(io.Discard, r1.Body)
					_ = r1.Body.Close()
				}
				req2, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/metrics", nil)
				r2, e2 := client.Do(req2)
				if e2 == nil {
					_, _ = io.Copy(io.Discard, r2.Body)
					_ = r2.Body.Close()
				}
				time.Sleep(5 * time.Millisecond)
			}
		}
	}()

	// 40 concurrent SSE streams: 30 complete + 10 client-aborted mid-stream + incoming shadow-loop check.
	for i := range 40 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx := t.Context()
			var cancel context.CancelFunc
			if idx%4 == 0 {
				reqCtx, cancel = context.WithCancel(reqCtx)
				defer cancel()
			}

			tag := fmt.Sprintf("lc%02d", idx)
			payload := fmt.Sprintf(`{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"msg-%d"}]}`, idx)
			req, _ := http.NewRequestWithContext(reqCtx, http.MethodPost, dataSrv.URL+"/v1/chat/completions", strings.NewReader(payload))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("X-Test-Req-ID", tag)
			if idx == 39 {
				// TRAP-06: Incoming shadow header must not recurse shadow fan-out.
				req.Header.Set(HeaderShadow, "1")
			}

			resp, doErr := client.Do(req)
			if doErr != nil {
				if cancel != nil {
					canceled.Add(1)
				}
				return
			}
			defer func() { _ = resp.Body.Close() }()

			if cancel != nil {
				// Read partial bytes then cancel client mid-stream.
				var tmp [64]byte
				_, _ = resp.Body.Read(tmp[:])
				cancel()
				canceled.Add(1)
				return
			}

			body, readErr := io.ReadAll(resp.Body)
			if readErr == nil && resp.StatusCode == http.StatusOK && strings.Contains(string(body), tag+"-tok-00") {
				completed.Add(1)
			}
		}(i)
	}

	wg.Wait()
	close(stopPoll)
	pollWG.Wait()

	if completed.Load() != 30 {
		t.Fatalf("expected 30 completed streams, got %d", completed.Load())
	}
	if canceled.Load() != 10 {
		t.Fatalf("expected 10 client-canceled streams, got %d", canceled.Load())
	}

	// Deterministic shutdown order (TRAP-10).
	rt.BeginDrain()
	client.CloseIdleConnections()
	dataSrv.Close()
	adminSrv.Close()
	cancelRun()
	_ = rt.Close()
	_ = cny.Close()
	_ = brk.Close()
	_ = scraper.Close()

	// Verify zero lingering in-flight requests or breaker trips from client cancellations.
	if li := scraper.LocalInFlight("slice-a") + scraper.LocalInFlight("slice-b"); li != 0 {
		t.Fatalf("expected 0 localInFlight after shutdown, got %d", li)
	}
	if active := backA.ActiveRequests.Load() + backB.ActiveRequests.Load(); active != 0 {
		t.Fatalf("expected 0 backend ActiveRequests after shutdown, got %d", active)
	}
	if st := rt.Stats().ActiveStreams; st != 0 {
		t.Fatalf("expected 0 ActiveStreams after shutdown, got %d", st)
	}
	for _, sid := range []string{"slice-a", "slice-b"} {
		if bSt, ok := brk.Status(sid); !ok || bSt.TripCount != 0 {
			t.Fatalf("client cancellations must incur 0 breaker trips on %s, got %+v", sid, bSt)
		}
	}

	// Verify goroutine count returns near baseline with zero leaks.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		if runtime.NumGoroutine() <= baseGoroutines+2 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if finalG := runtime.NumGoroutine(); finalG > baseGoroutines+2 {
		t.Fatalf("goroutine leak detected: base=%d final=%d", baseGoroutines, finalG)
	}
}

// 9. TestRouter_VendorPinningFailClosedAndBreakerTripPrefixInvalidation (Vendor Pin + TRAP-06/07)
func TestRouter_VendorPinningFailClosedAndBreakerTripPrefixInvalidation(t *testing.T) {
	backNV := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-nv",
		Vendor:        "nvidia",
		ModelName:     "mesh-llm",
		TokensPerResp: 2,
	})
	defer backNV.Close()

	backTrn := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-trn",
		Vendor:        "aws_neuron",
		ModelName:     "mesh-llm",
		TokensPerResp: 2,
	})
	defer backTrn.Close()

	cfg := makeSimpleTwoSliceMesh(backNV.URL(), backTrn.URL())
	cfg.Network.ExposeDebugHeaders = true
	cfg.Routing.TrustInternalRoutingHeaders = true
	cfg.Nodes[1].Vendor = planner.VendorAWSNeuron
	cfg.Pools[1].Vendor = planner.VendorAWSNeuron

	brk := breaker.NewManager(cfg.CircuitBreaker, []string{"slice-a", "slice-b"})
	defer func() { _ = brk.Close() }()

	prefixIdx := NewShardedPrefixIndexWithSeed(128, 256, 1, 4096, 5*time.Minute, time.Now, []byte("pin-seed"))
	defer func() { _ = prefixIdx.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:   cfg,
		Breakers: brk,
		Prefix:   prefixIdx,
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	srv := httptest.NewServer(rt.DataHandler())
	defer srv.Close()

	// X-MBM-Vendor: aws-neuron normalizes to aws_neuron and pins cleanly to slice-b.
	promptBody := `{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"route to trainium please"}]}`
	reqTrn, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(promptBody))
	reqTrn.Header.Set("Content-Type", "application/json")
	reqTrn.Header.Set(HeaderVendorPinAlias, "aws-neuron")
	respTrn, err := http.DefaultClient.Do(reqTrn)
	if err != nil {
		t.Fatalf("aws-neuron request failed: %v", err)
	}
	_, _ = io.Copy(io.Discard, respTrn.Body)
	_ = respTrn.Body.Close()

	if respTrn.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for aws-neuron pin, got %d", respTrn.StatusCode)
	}
	if got := respTrn.Header.Get(HeaderSelectedVendor); got != string(planner.VendorAWSNeuron) {
		t.Fatalf("expected selected vendor aws_neuron, got %q", got)
	}
	if backTrn.TotalRequests.Load() != 1 || backNV.TotalRequests.Load() != 0 {
		t.Fatalf("expected only trainium backend hit, got nv=%d trn=%d", backNV.TotalRequests.Load(), backTrn.TotalRequests.Load())
	}

	// Prefix affinity was recorded for slice-b; tripping breaker on slice-b must O(1) invalidate it!
	keys := prefixIdx.ExtractKeys("chat", "mesh-llm", []byte(promptBody))
	if sc := prefixIdx.Lookup(keys, []string{"slice-b"}); sc["slice-b"] != 1.0 {
		t.Fatalf("expected warm prefix affinity 1.0 on slice-b, got %v", sc["slice-b"])
	}
	if err := brk.ForceOpen("slice-b", "test trip"); err != nil {
		t.Fatalf("ForceOpen: %v", err)
	}
	if sc := prefixIdx.Lookup(keys, []string{"slice-b"}); sc["slice-b"] != 0.0 {
		t.Fatalf("expected O(1) prefix invalidation (0.0) on breaker trip, got %v", sc["slice-b"])
	}

	// Pinned vendor with 0 matching candidates (google_tpu) MUST fail closed with HTTP 503.
	reqTPU, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(promptBody))
	reqTPU.Header.Set("Content-Type", "application/json")
	reqTPU.Header.Set(HeaderVendorPin, "google_tpu")
	respTPU, err := http.DefaultClient.Do(reqTPU)
	if err != nil {
		t.Fatalf("google_tpu pin request failed: %v", err)
	}
	_ = respTPU.Body.Close()
	if respTPU.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected fail-closed 503 for absent pinned vendor, got %d", respTPU.StatusCode)
	}
}

// 10. TestRouter_PostCommitTBTKeepaliveZombieAndAuthAndRedirectGuards (TRAP-05 + TRAP-06 + TRAP-08)
func TestRouter_PostCommitTBTKeepaliveZombieAndAuthAndRedirectGuards(t *testing.T) {
	t.Run("post_commit_tbt_zombie_with_keepalive_spoofing_trips_breaker_and_canary", func(t *testing.T) {
		backZombie := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:               "node-zombie",
			Vendor:               "nvidia",
			ModelName:            "mesh-llm",
			TokensPerResp:        5,
			StallAfterToken:      2,
			EmitKeepaliveComment: true,
		})
		defer backZombie.Close()

		backHealthy := testutil.NewSimBackend(testutil.SimKnobs{
			NodeID:        "node-healthy",
			Vendor:        "nvidia",
			ModelName:     "mesh-llm",
			TokensPerResp: 3,
		})
		defer backHealthy.Close()

		cfg := makeSimpleTwoSliceMesh(backHealthy.URL(), backZombie.URL())
		cfg.Nodes[1].Vendor = planner.VendorNVIDIA
		cfg.Pools[1].Vendor = planner.VendorNVIDIA
		cfg.CircuitBreaker.TTFTTimeoutMs = 500
		cfg.CircuitBreaker.MaxTBTStallMs = 120
		cfg.CircuitBreaker.ConsecutiveStallsToTrip = 1
		cfg.Canary = planner.CanaryConfig{
			Enabled: true,
			Experiments: []planner.CanaryExperimentConfig{
				{
					ExperimentID:    "exp-zombie",
					ModelID:         "mesh-llm",
					BaselinePoolID:  "pool-a",
					CanaryPoolID:    "pool-b",
					Mode:            planner.CanarySplit,
					TrafficSplitPct: 100,
					AutoRollback: planner.AutoRollbackConfig{
						Enabled:                planner.BoolPtr(true),
						StickyRollback:         planner.BoolPtr(true),
						MaxZombieTripsInWindow: 1,
					},
				},
			},
		}

		brk := breaker.NewManager(cfg.CircuitBreaker, []string{"slice-a", "slice-b"})
		defer func() { _ = brk.Close() }()
		cny := canary.NewController(cfg.Canary)
		defer func() { _ = cny.Close() }()
		prefixIdx := NewShardedPrefixIndexWithSeed(128, 256, 1, 4096, 5*time.Minute, time.Now, []byte("zombie-seed"))
		defer func() { _ = prefixIdx.Close() }()

		rt, err := NewRouter(Dependencies{
			Config:   cfg,
			Breakers: brk,
			Canaries: cny,
			Prefix:   prefixIdx,
		})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		srv := httptest.NewServer(rt.DataHandler())
		defer srv.Close()

		prompt := `{"model":"mesh-llm","stream":true,"messages":[{"role":"user","content":"trigger post commit tbt zombie"}]}`
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(prompt))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Test-Req-ID", "zmb1")

		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("zombie stream request failed: %v", err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()

		s := string(body)
		if !strings.Contains(s, "zmb1-tok-00") || !strings.Contains(s, "zmb1-tok-01") {
			t.Fatalf("expected 2 tokens before TBT zombie abort, got: %s", s)
		}
		if !strings.Contains(s, `"code":"stream_aborted"`) {
			t.Fatalf("expected stream_aborted terminal SSE event after TBT stall, got: %s", s)
		}

		if bst, ok := brk.Status("slice-b"); !ok || bst.State != breaker.StateOpen {
			t.Fatalf("expected slice-b breaker OPEN after keepalive-spoofed TBT stall, got %+v", bst)
		}
		if cst, ok := cny.Status("exp-zombie"); !ok || cst.State != canary.StateRolledBack {
			t.Fatalf("expected canary exp-zombie ROLLED_BACK after zombie trip, got %+v", cst)
		}
		keys := prefixIdx.ExtractKeys("chat", "mesh-llm", []byte(prompt))
		if sc := prefixIdx.Lookup(keys, []string{"slice-b"}); sc["slice-b"] != 0.0 {
			t.Fatalf("expected prefix keys evicted/invalidated for rolled-back zombie slice-b, got %v", sc["slice-b"])
		}
	})

	t.Run("upstream_api_key_injection_strips_client_auth_and_blocks_302_redirect", func(t *testing.T) {
		var trapHits atomic.Int64
		trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			trapHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer trapSrv.Close()

		var gotAuthHeader atomic.Value
		var gotCookieHeader atomic.Value
		upstreamSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/completions" {
				http.Redirect(w, r, trapSrv.URL+"/imds", http.StatusFound)
				return
			}
			gotAuthHeader.Store(r.Header.Get("Authorization"))
			gotCookieHeader.Store(r.Header.Get("Cookie"))
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"ok","choices":[{"message":{"content":"hello"}}]}`)
		}))
		defer upstreamSrv.Close()

		cfg := makeSimpleTwoSliceMesh(upstreamSrv.URL, upstreamSrv.URL)
		cfg.Pools = cfg.Pools[:1]
		cfg.Pools[0].Slices[0].APIKeyEnv = "UPSTREAM_SLICE_SECRET"
		cfg.Models[0].PoolIDs = []string{"pool-a"}

		rt, err := NewRouter(Dependencies{
			Config: cfg,
			EnvLookup: func(k string) (string, bool) {
				if k == "UPSTREAM_SLICE_SECRET" {
					return "slice-upstream-cred-42", true
				}
				return "", false
			},
		})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		srv := httptest.NewServer(rt.DataHandler())
		defer srv.Close()

		// 1. Client auth/cookie stripped; upstream slice APIKeyEnv bearer injected.
		req1, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"mesh-llm","stream":false,"messages":[{"role":"user","content":"hi"}]}`))
		req1.Header.Set("Content-Type", "application/json")
		req1.Header.Set("Authorization", "Bearer client-private-token")
		req1.Header.Set("Cookie", "session=client-cookie")
		resp1, err := http.DefaultClient.Do(req1)
		if err != nil {
			t.Fatalf("chat request failed: %v", err)
		}
		_, _ = io.Copy(io.Discard, resp1.Body)
		_ = resp1.Body.Close()

		if resp1.StatusCode != http.StatusOK {
			t.Fatalf("expected 200, got %d", resp1.StatusCode)
		}
		if got, _ := gotAuthHeader.Load().(string); got != "Bearer slice-upstream-cred-42" {
			t.Fatalf("expected injected upstream bearer token, got %q", got)
		}
		if got, _ := gotCookieHeader.Load().(string); got != "" {
			t.Fatalf("expected client Cookie stripped, got %q", got)
		}

		// 2. Upstream 302 redirect MUST NOT be followed (CheckRedirect blocks SSRF).
		req2, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/completions",
			strings.NewReader(`{"model":"mesh-llm","prompt":"redirect test"}`))
		req2.Header.Set("Content-Type", "application/json")
		resp2, err := http.DefaultClient.Do(req2)
		if err != nil {
			t.Fatalf("completions redirect request failed: %v", err)
		}
		_, _ = io.Copy(io.Discard, resp2.Body)
		_ = resp2.Body.Close()
		if trapHits.Load() != 0 {
			t.Fatalf("SSRF violation: router followed upstream 302 redirect (%d trap hits)", trapHits.Load())
		}
	})
}
