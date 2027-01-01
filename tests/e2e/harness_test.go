// SPDX-License-Identifier: Apache-2.0

package e2e_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

type e2eMeshOptions struct {
	startScraper      bool
	skipInitialScrape bool
	envLookup         func(string) (string, bool)
	randIntN          func(int) int
	prefixSeed        []byte
}

type e2eMesh struct {
	cfg             *planner.MeshConfig
	backends        map[string]*testutil.SimBackend
	orderedBackends []*testutil.SimBackend
	scraper         *telemetry.Scraper
	breakers        *breaker.FSMManager
	canaries        *canary.Controller
	prefix          *router.ShardedPrefixIndex
	router          router.Router
	dataSrv         *httptest.Server
	adminSrv        *httptest.Server
	client          *http.Client
	ctx             context.Context
	cancel          context.CancelFunc
	closeOnce       sync.Once
}

func newE2EMesh(
	t *testing.T,
	cfg *planner.MeshConfig,
	backends map[string]*testutil.SimBackend,
	orderedBackends []*testutil.SimBackend,
	opts e2eMeshOptions,
) *e2eMesh {
	t.Helper()

	planner.ApplyDefaults(cfg)

	sliceIDs := make([]string, 0, len(orderedBackends))
	for _, p := range cfg.Pools {
		for _, sl := range p.Slices {
			sliceIDs = append(sliceIDs, sl.SliceID)
		}
	}

	scraper := telemetry.NewScraper(cfg.Telemetry, cfg.Pools)
	breakers := breaker.NewManager(
		cfg.CircuitBreaker,
		sliceIDs,
		breaker.WithProbeTargets(breaker.ProbeTargetsFromPools(cfg.Pools)),
	)
	canaries := canary.NewController(cfg.Canary)

	seed := opts.prefixSeed
	if len(seed) == 0 {
		seed = []byte("magic-box-mesh-e2e-deterministic-seed")
	}
	norm := cfg.Routing.Normalization
	prefixIdx := router.NewShardedPrefixIndexWithSeed(
		norm.PrefixBlockBytes,
		norm.PrefixMaxBlocks,
		norm.PrefixMinBlocks,
		norm.PrefixCacheCapacity,
		time.Duration(norm.PrefixCacheTTLSec)*time.Second,
		nil,
		seed,
	)

	rtr, err := router.NewRouter(router.Dependencies{
		Config:    cfg,
		Metrics:   scraper,
		Breakers:  breakers,
		Canaries:  canaries,
		Prefix:    prefixIdx,
		RandIntN:  opts.randIntN,
		EnvLookup: opts.envLookup,
	})
	if err != nil {
		t.Fatalf("router.NewRouter failed: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())

	if !opts.skipInitialScrape {
		scraper.ScrapeOnce(ctx)
	}
	if opts.startScraper {
		scraper.Start(ctx)
	}
	breakers.Start(ctx)
	canaries.Start(ctx)
	rtr.Start(ctx)
	rtr.MarkReady()

	dataSrv := httptest.NewServer(rtr.DataHandler())
	adminSrv := httptest.NewServer(rtr.AdminHandler())

	tr := &http.Transport{
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 128,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}
	client := &http.Client{
		Transport: tr,
	}

	m := &e2eMesh{
		cfg:             cfg,
		backends:        backends,
		orderedBackends: orderedBackends,
		scraper:         scraper,
		breakers:        breakers,
		canaries:        canaries,
		prefix:          prefixIdx,
		router:          rtr,
		dataSrv:         dataSrv,
		adminSrv:        adminSrv,
		client:          client,
		ctx:             ctx,
		cancel:          cancel,
	}
	t.Cleanup(m.Close)
	return m
}

func (m *e2eMesh) Close() {
	m.closeOnce.Do(func() {
		if m.client != nil {
			m.client.CloseIdleConnections()
		}
		if m.dataSrv != nil {
			m.dataSrv.Close()
		}
		if m.adminSrv != nil {
			m.adminSrv.Close()
		}
		if m.cancel != nil {
			m.cancel()
		}
		if m.router != nil {
			_ = m.router.Close()
		}
		if m.canaries != nil {
			_ = m.canaries.Close()
		}
		if m.breakers != nil {
			_ = m.breakers.Close()
		}
		if m.scraper != nil {
			_ = m.scraper.Close()
		}
		for _, b := range m.orderedBackends {
			if b != nil {
				b.Close()
			}
		}
	})
}

type sseStreamResult struct {
	StatusCode      int
	Headers         http.Header
	ContentType     string
	ContentTokens   []string
	ReasoningTokens []string
	FinishReasons   []string
	RawBody         string
	SawDone         bool
	SawErrorEvent   bool
	SelectedNode    string
	SelectedPool    string
	SelectedSlice   string
	SelectedVendor  string
	CanaryRole      string
}

type chatSSEChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
}

func doChatSSE(
	ctx context.Context,
	client *http.Client,
	baseURL string,
	reqBody []byte,
	headers map[string]string,
) (*sseStreamResult, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(reqBody))
	if err != nil {
		return nil, fmt.Errorf("build chat request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("do chat request: %w", err)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	res := &sseStreamResult{
		StatusCode:     resp.StatusCode,
		Headers:        resp.Header.Clone(),
		ContentType:    resp.Header.Get("Content-Type"),
		SelectedNode:   resp.Header.Get(router.HeaderSelectedNode),
		SelectedPool:   resp.Header.Get(router.HeaderSelectedPool),
		SelectedSlice:  resp.Header.Get(router.HeaderSelectedSlice),
		SelectedVendor: resp.Header.Get(router.HeaderSelectedVendor),
		CanaryRole:     resp.Header.Get(router.HeaderCanaryRole),
	}

	if resp.StatusCode != http.StatusOK {
		raw, readErr := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		if readErr != nil {
			return res, fmt.Errorf("read non-200 body: %w", readErr)
		}
		res.RawBody = string(raw)
		return res, nil
	}

	if err := readOpenAISSEStream(resp.Body, res); err != nil {
		return res, err
	}
	return res, nil
}

func readOpenAISSEStream(body io.Reader, res *sseStreamResult) error {
	reader := bufio.NewReaderSize(body, 64*1024)
	var currentEvent string

	for {
		line, err := reader.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimRight(line, "\r\n")
			switch {
			case trimmed == "":
				currentEvent = ""
			case strings.HasPrefix(trimmed, ":"):
				// SSE comment / keep-alive line; ignored for semantic payload parsing.
			case strings.HasPrefix(trimmed, "event:"):
				currentEvent = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
				if currentEvent == "error" {
					res.SawErrorEvent = true
				}
			case strings.HasPrefix(trimmed, "data:"):
				payload := strings.TrimPrefix(trimmed, "data:")
				payload = strings.TrimPrefix(payload, " ")
				if payload == "[DONE]" {
					res.SawDone = true
				} else if currentEvent == "error" {
					res.SawErrorEvent = true
				} else if payload != "" {
					var chunk chatSSEChunk
					if unmarshalErr := json.Unmarshal([]byte(payload), &chunk); unmarshalErr != nil {
						return fmt.Errorf("invalid SSE JSON chunk %q: %w", payload, unmarshalErr)
					}
					for _, ch := range chunk.Choices {
						if ch.Delta.Content != "" {
							res.ContentTokens = append(res.ContentTokens, ch.Delta.Content)
						}
						if ch.Delta.ReasoningContent != "" {
							res.ReasoningTokens = append(res.ReasoningTokens, ch.Delta.ReasoningContent)
						}
						if ch.FinishReason != nil && *ch.FinishReason != "" {
							res.FinishReasons = append(res.FinishReasons, *ch.FinishReason)
						}
					}
				}
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
	}
}

func buildChatRequestBody(
	t *testing.T,
	model string,
	systemPrompt string,
	userPrompt string,
	tools any,
	stream bool,
	maxTokens int,
) []byte {
	t.Helper()

	msgs := make([]map[string]any, 0, 2)
	if systemPrompt != "" {
		msgs = append(msgs, map[string]any{
			"role":    "system",
			"content": systemPrompt,
		})
	}
	msgs = append(msgs, map[string]any{
		"role":    "user",
		"content": userPrompt,
	})

	payload := map[string]any{
		"model":    model,
		"messages": msgs,
		"stream":   stream,
	}
	if tools != nil {
		payload["tools"] = tools
	}
	if maxTokens > 0 {
		payload["max_tokens"] = maxTokens
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal chat request: %v", err)
	}
	return raw
}

func makeSharedSystemPrompt(minBytes int) string {
	const segment = "You are a deterministic distributed inference routing assistant operating over a heterogeneous multi-vendor accelerator mesh with strict KV prefix caching and zero cross-vendor collective boundaries. "
	var sb strings.Builder
	sb.Grow(minBytes + len(segment))
	for i := 0; sb.Len() < minBytes; i++ {
		fmt.Fprintf(&sb, "[section-%02d] %s", i, segment)
	}
	return sb.String()
}

func makeStandardTools(toolName string) []map[string]any {
	props := map[string]any{
		"query": map[string]any{
			"type":        "string",
			"description": "Structured cluster inventory query expression",
		},
		"limit": map[string]any{
			"type":        "integer",
			"description": "Maximum result count to return",
		},
	}
	return []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        toolName,
				"description": "Inspect mesh accelerator slice inventory and KV residency",
				"parameters": map[string]any{
					"type":       "object",
					"properties": props,
					"required":   []string{"query"},
				},
			},
		},
	}
}

func waitUntil(timeout, interval time.Duration, cond func() bool) bool {
	if cond() {
		return true
	}
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		if cond() {
			return true
		}
		if time.Now().After(deadline) {
			return cond()
		}
		<-ticker.C
	}
}

func makeLoopbackNode(
	nodeID string,
	vendor planner.Vendor,
	sku string,
	arch string,
	fabricID string,
	hv planner.HypervisorKind,
	costTier planner.CostTier,
) planner.NodeConfig {
	return planner.NodeConfig{
		NodeID:          nodeID,
		DisplayName:     "E2E Loopback " + nodeID,
		Provider:        "bare_metal",
		Region:          "e2e-loopback",
		Vendor:          vendor,
		SKU:             sku,
		Arch:            arch,
		DeviceCount:     8,
		HBMGiBPerDevice: 192,
		FabricDomainID:  fabricID,
		Hypervisor: planner.HypervisorConfig{
			Kind: hv,
		},
		Cost: planner.NodeCostConfig{
			CostTier: costTier,
		},
	}
}

func makeLoopbackSlice(
	sliceID string,
	nodeID string,
	endpoint string,
	adapter planner.TelemetryAdapter,
	maxQueueRef int,
	usePatch bool,
) planner.SliceConfig {
	return planner.SliceConfig{
		SliceID:          sliceID,
		NodeID:           nodeID,
		Endpoint:         endpoint,
		HealthPath:       "/health",
		MetricsPath:      "/metrics",
		TelemetryAdapter: adapter,
		HBMBudgetGiB:     192,
		MaxContextTokens: 32768,
		MaxQueueRef:      maxQueueRef,
		UsePatch:         usePatch,
		Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
		HardwareSlice:    planner.HardwareSliceConfig{Kind: "nvidia_exclusive", GPUIndices: []int{0}},
	}
}

func baseLoopbackMeshConfig(name string) *planner.MeshConfig {
	return &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata: planner.MetadataConfig{
			Name:        name,
			ClusterID:   name + "-01",
			Environment: "gate1_mock",
			Revision:    "v0.1.0-gate1",
		},
		Network: planner.NetworkConfig{
			Mode:               planner.NetworkLoopbackMock,
			ListenDataPlane:    "127.0.0.1:8080",
			ListenAdmin:        "127.0.0.1:9090",
			RequirePrivateBind: planner.BoolPtr(true),
			ExposeDebugHeaders: true,
		},
		Routing: planner.RoutingConfig{
			Algorithm:                   "composite_kv_queue_cost",
			TrustInternalRoutingHeaders: true,
			Weights: planner.ScoreWeights{
				WCache: 0.35,
				WQueue: 0.55,
				WCost:  0.10,
			},
			Normalization: planner.NormalizationConfig{
				PrefixBlockBytes:    128,
				PrefixMaxBlocks:     256,
				PrefixMinBlocks:     1,
				PrefixCacheCapacity: 65536,
				PrefixCacheTTLSec:   300,
				MaxQueueRef:         16,
				KVSoftCap:           0.80,
				KVHardCap:           0.95,
				EpsilonTieBand:      planner.Float64Ptr(0.02),
			},
			MaxPreFirstByteRetries:          planner.IntPtr(2),
			UpstreamConnectTimeoutMs:        2000,
			UpstreamResponseHeaderTimeoutMs: 5000,
			DownstreamWriteTimeoutMs:        10000,
		},
		Telemetry: planner.TelemetryConfig{
			Enabled:          planner.BoolPtr(true),
			ScrapeIntervalMs: 100,
			ScrapeTimeoutMs:  80,
			StaleAfterMs:     3000,
			ConcurrencyLimit: 8,
		},
		CircuitBreaker: planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			TTFTTimeoutMs:           5000,
			MaxTBTStallMs:           2000,
			ConsecutiveStallsToTrip: 3,
			Consecutive5xxToTrip:    3,
			WindowSec:               30,
			MinWindowSamples:        5,
			ZombieRateThreshold:     0.50,
			OpenCooldownMs:          1000,
			MaxCooldownMs:           4000,
			HalfOpenMaxProbes:       1,
			HalfOpenProbe: planner.HalfOpenProbeConfig{
				Enabled:          planner.BoolPtr(false),
				SuccessThreshold: 1,
			},
			EjectScope:            "slice",
			NoHealthyBackendsMode: "fail_closed",
		},
	}
}
