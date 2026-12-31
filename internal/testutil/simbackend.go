// SPDX-License-Identifier: Apache-2.0

package testutil

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultTokensPerResp = 6
	defaultModelName     = "sim-model"
	maxSimReqBodyBytes   = 16 << 20
	keepaliveTickPeriod  = 10 * time.Millisecond
)

// MetricsMode controls the Prometheus exposition dialect served by GET /metrics.
type MetricsMode string

const (
	MetricsSGLang           MetricsMode = "sglang"
	MetricsSGLangUnderscore MetricsMode = "sglang_underscore"
	MetricsVLLMV1           MetricsMode = "vllm_v1"
	MetricsVLLMV0           MetricsMode = "vllm_v0"
	MetricsVLLMNeuron       MetricsMode = "vllm_neuron"
	MetricsNKIGateway       MetricsMode = "nki_gateway"
	MetricsGeneric404       MetricsMode = "generic_404"
	MetricsPoisoned         MetricsMode = "poisoned"
)

// SimKnobs configures the simulated HTTP/SSE and Prometheus behavior of a SimBackend.
type SimKnobs struct {
	NodeID                string
	Vendor                string
	ModelName             string
	MetricsMode           MetricsMode
	TokensPerResp         int
	TTFTDelay             time.Duration
	TokenInterval         time.Duration
	StallAfterToken       int
	StallBeforeFirstToken bool
	EmitKeepaliveComment  bool
	ReasoningOnlyMode     bool
	HijackCloseAfterToken int
	LargeToolCallBytes    int
	DripByteByByte        bool
	PatchFaultEnabled     bool
	HTTPStatusOverride    int
	MetricsRedirectURL    string
	InjectedWaitingReqs   float64
	InjectedKVUsage       float64
	InjectedTPRanks       int
	InjectedDPRanks       int
	PoisonBodyBytes       int
	TokenGate             chan struct{}
	StallEnteredCh        chan struct{}
	ReleaseStallCh        chan struct{}
}

// SimBackend is a real loopback HTTP/1.1 OpenAI/Anthropic SSE and Prometheus server
// for deterministic, race-free router and E2E verification.
type SimBackend struct {
	Server            *httptest.Server
	ActiveRequests    atomic.Int64
	TotalRequests     atomic.Int64
	MaxConcurrentSeen atomic.Int64
	MetricsScrapes    atomic.Int64
	HealthChecks      atomic.Int64

	mu             sync.RWMutex
	knobs          SimKnobs
	lastModel      string
	receivedModels []string
	lastHeaders    http.Header

	scrapeCondMu sync.Mutex
	scrapeNotify chan struct{}

	closeOnce sync.Once
	doneCh    chan struct{}
}

type simInferenceRequest struct {
	Model     string `json:"model"`
	Stream    bool   `json:"stream"`
	MaxTokens int    `json:"max_tokens"`
}

// NewSimBackend creates and starts a loopback simulated inference backend.
func NewSimBackend(knobs SimKnobs) *SimBackend {
	if knobs.TokensPerResp <= 0 {
		knobs.TokensPerResp = defaultTokensPerResp
	}
	if knobs.InjectedTPRanks <= 0 {
		knobs.InjectedTPRanks = 1
	}
	if knobs.InjectedDPRanks <= 0 {
		knobs.InjectedDPRanks = 1
	}
	if knobs.MetricsMode == "" {
		knobs.MetricsMode = MetricsSGLang
	}

	b := &SimBackend{
		knobs:        knobs,
		lastHeaders:  make(http.Header),
		scrapeNotify: make(chan struct{}),
		doneCh:       make(chan struct{}),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", b.handleHealth)
	mux.HandleFunc("/readyz", b.handleHealth)
	mux.HandleFunc("/metrics", b.handleMetrics)
	mux.HandleFunc("/v1/models", b.handleModels)
	mux.HandleFunc("/v1/chat/completions", b.handleChatCompletions)
	mux.HandleFunc("/v1/completions", b.handleCompletions)
	mux.HandleFunc("/v1/embeddings", b.handleEmbeddings)
	mux.HandleFunc("/v1/messages", b.handleMessages)

	b.Server = httptest.NewServer(mux)
	return b
}

// URL returns the base loopback HTTP URL of the simulated backend.
func (b *SimBackend) URL() string {
	return b.Server.URL
}

// UpdateKnobs atomically mutates the simulator configuration for subsequent requests.
func (b *SimBackend) UpdateKnobs(fn func(*SimKnobs)) {
	if fn == nil {
		return
	}
	b.mu.Lock()
	fn(&b.knobs)
	b.mu.Unlock()
}

// WaitForScrapes blocks until MetricsScrapes reaches at least target or timeout expires.
func (b *SimBackend) WaitForScrapes(target int64, timeout time.Duration) bool {
	if b.MetricsScrapes.Load() >= target {
		return true
	}
	if timeout <= 0 {
		return false
	}

	timer := time.NewTimer(timeout)
	defer timer.Stop()

	for {
		b.scrapeCondMu.Lock()
		if b.MetricsScrapes.Load() >= target {
			b.scrapeCondMu.Unlock()
			return true
		}
		ch := b.scrapeNotify
		b.scrapeCondMu.Unlock()

		select {
		case <-ch:
		case <-timer.C:
			return b.MetricsScrapes.Load() >= target
		case <-b.doneCh:
			return b.MetricsScrapes.Load() >= target
		}
	}
}

// LastReceivedModel returns the model field from the most recent inference request.
func (b *SimBackend) LastReceivedModel() string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.lastModel
}

// LastReceivedHeader returns the canonical header value from the most recent inference request.
func (b *SimBackend) LastReceivedHeader(key string) string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.lastHeaders == nil {
		return ""
	}
	return b.lastHeaders.Get(key)
}

// ReceivedModels returns a copy of all model names received across inference requests in order.
func (b *SimBackend) ReceivedModels() []string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]string, len(b.receivedModels))
	copy(out, b.receivedModels)
	return out
}

// Close unblocks any stalled handlers and shuts down the loopback server cleanly.
func (b *SimBackend) Close() {
	b.closeOnce.Do(func() {
		close(b.doneCh)
		b.Server.Close()
	})
}

func (b *SimBackend) snapshotKnobs() SimKnobs {
	b.mu.RLock()
	k := b.knobs
	b.mu.RUnlock()
	if k.TokensPerResp <= 0 {
		k.TokensPerResp = defaultTokensPerResp
	}
	if k.InjectedTPRanks <= 0 {
		k.InjectedTPRanks = 1
	}
	if k.InjectedDPRanks <= 0 {
		k.InjectedDPRanks = 1
	}
	if k.MetricsMode == "" {
		k.MetricsMode = MetricsSGLang
	}
	return k
}

func (b *SimBackend) recordMaxConcurrent(cur int64) {
	for {
		prev := b.MaxConcurrentSeen.Load()
		if cur <= prev {
			return
		}
		if b.MaxConcurrentSeen.CompareAndSwap(prev, cur) {
			return
		}
	}
}

func (b *SimBackend) notifyScrape() {
	b.MetricsScrapes.Add(1)
	b.scrapeCondMu.Lock()
	close(b.scrapeNotify)
	b.scrapeNotify = make(chan struct{})
	b.scrapeCondMu.Unlock()
}

func (b *SimBackend) setIdentityHeaders(w http.ResponseWriter, knobs SimKnobs) {
	if knobs.NodeID != "" {
		w.Header().Set("X-Sim-Node-ID", knobs.NodeID)
	}
	if knobs.Vendor != "" {
		w.Header().Set("X-Sim-Vendor", knobs.Vendor)
	}
}

func (b *SimBackend) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	b.HealthChecks.Add(1)
	knobs := b.snapshotKnobs()
	b.setIdentityHeaders(w, knobs)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = io.WriteString(w, `{"status":"ok"}`+"\n")
	}
}

func (b *SimBackend) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	knobs := b.snapshotKnobs()
	b.setIdentityHeaders(w, knobs)

	modelID := knobs.ModelName
	if modelID == "" {
		modelID = defaultModelName
	}
	owner := knobs.Vendor
	if owner == "" {
		owner = "sim"
	}

	payload := map[string]any{
		"object": "list",
		"data": []map[string]any{
			{
				"id":       modelID,
				"object":   "model",
				"created":  1700000000,
				"owned_by": owner,
			},
		},
	}
	writeJSON(w, http.StatusOK, payload)
}

func (b *SimBackend) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	defer b.notifyScrape()

	knobs := b.snapshotKnobs()
	b.setIdentityHeaders(w, knobs)

	if knobs.MetricsRedirectURL != "" {
		w.Header().Set("Location", knobs.MetricsRedirectURL)
		w.WriteHeader(http.StatusFound)
		return
	}

	if knobs.MetricsMode == MetricsGeneric404 {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, "metrics endpoint not enabled\n")
		return
	}

	active := float64(b.ActiveRequests.Load())
	waiting := knobs.InjectedWaitingReqs
	kv := knobs.InjectedKVUsage
	totalReqs := b.TotalRequests.Load()
	model := escapePromLabel(effectiveModelName(knobs.ModelName))
	hitRate := 0.0
	if totalReqs > 0 {
		hitRate = 0.5
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")

	if knobs.MetricsMode == MetricsPoisoned {
		b.writePoisonedMetrics(r.Context(), w, model, knobs.PoisonBodyBytes)
		return
	}

	var sb strings.Builder
	switch knobs.MetricsMode {
	case MetricsSGLang, MetricsSGLangUnderscore:
		prefix := "sglang:"
		if knobs.MetricsMode == MetricsSGLangUnderscore {
			prefix = "sglang_"
		}
		writeSGLangMetrics(&sb, prefix, model, active, waiting, kv, hitRate, totalReqs, knobs.InjectedTPRanks, knobs.InjectedDPRanks)
	case MetricsVLLMV1:
		writeVLLMV1Metrics(&sb, model, active, waiting, kv, totalReqs, knobs.InjectedDPRanks)
	case MetricsVLLMV0:
		writeVLLMV0Metrics(&sb, model, active, waiting, kv, hitRate)
	case MetricsVLLMNeuron:
		writeVLLMV1Metrics(&sb, model, active, waiting, kv, totalReqs, knobs.InjectedDPRanks)
		writeVLLMNeuronMetrics(&sb, model, totalReqs)
	case MetricsNKIGateway:
		writeNKIGatewayMetrics(&sb, model, active, waiting, kv, totalReqs)
	default:
		writeSGLangMetrics(&sb, "sglang:", model, active, waiting, kv, hitRate, totalReqs, knobs.InjectedTPRanks, knobs.InjectedDPRanks)
	}

	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, sb.String())
}

func (b *SimBackend) writePoisonedMetrics(ctx context.Context, w http.ResponseWriter, model string, minBytes int) {
	header := fmt.Sprintf(
		"# HELP sglang:num_running_reqs Poisoned metrics payload.\n"+
			"# TYPE sglang:num_running_reqs gauge\n"+
			"sglang:num_running_reqs{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\"} NaN\n"+
			"sglang:num_queue_reqs{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\"} +Inf\n"+
			"sglang:token_usage{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\"} -Inf\n"+
			"sglang:num_running_reqs{model_name=\"%s\",tp_rank=\"1\",dp_rank=\"0\"} -5\n"+
			"sglang:num_running_reqs{model_name=\"unclosed_quote} 12\n"+
			"vllm:num_requests_running{model_name=\"%s\",engine=\"0\"} NaN\n"+
			"vllm:num_requests_waiting{model_name=\"%s\",engine=\"0\"} +Inf\n"+
			"vllm:kv_cache_usage_perc{model_name=\"%s\",engine=\"0\"} -Inf\n"+
			"vllm:num_requests_running{model_name=\"%s\",engine=\"1\"} -5\n"+
			"vllm:num_requests_waiting{model_name=\"unclosed_quote} 7\n",
		model, model, model, model, model, model, model, model,
	)

	w.WriteHeader(http.StatusOK)
	written, err := io.WriteString(w, header)
	if err != nil || minBytes <= written {
		return
	}

	padLine := "# poison_padding_line_" + strings.Repeat("x", 96) + "\n"
	padChunk := strings.Repeat(padLine, 32)
	for written < minBytes {
		select {
		case <-ctx.Done():
			return
		case <-b.doneCh:
			return
		default:
		}

		remaining := minBytes - written
		chunk := padChunk
		if remaining < len(chunk) {
			if remaining <= len(padLine) {
				chunk = padLine
			} else {
				lines := (remaining + len(padLine) - 1) / len(padLine)
				chunk = strings.Repeat(padLine, lines)
			}
		}
		n, writeErr := io.WriteString(w, chunk)
		written += n
		if writeErr != nil {
			return
		}
	}
}

func (b *SimBackend) beginInference(w http.ResponseWriter, r *http.Request) (SimKnobs, simInferenceRequest, int64, func(), bool) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return SimKnobs{}, simInferenceRequest{}, 0, nil, false
	}

	seq := b.TotalRequests.Add(1)
	cur := b.ActiveRequests.Add(1)
	b.recordMaxConcurrent(cur)
	release := func() {
		b.ActiveRequests.Add(-1)
	}

	knobs := b.snapshotKnobs()
	b.setIdentityHeaders(w, knobs)

	body, readErr := io.ReadAll(io.LimitReader(r.Body, maxSimReqBodyBytes))
	if readErr != nil {
		release()
		writeJSONError(w, http.StatusBadRequest, "failed to read request body", "invalid_request_error")
		return SimKnobs{}, simInferenceRequest{}, 0, nil, false
	}

	var req simInferenceRequest
	if len(strings.TrimSpace(string(body))) > 0 {
		if unmarshalErr := json.Unmarshal(body, &req); unmarshalErr != nil {
			b.recordIncomingRequest("", r.Header)
			release()
			writeJSONError(w, http.StatusBadRequest, "invalid json request body", "invalid_request_error")
			return SimKnobs{}, simInferenceRequest{}, 0, nil, false
		}
	}

	b.recordIncomingRequest(req.Model, r.Header)

	if knobs.HTTPStatusOverride != 0 && knobs.HTTPStatusOverride != http.StatusOK {
		release()
		writeJSONError(w, knobs.HTTPStatusOverride, "simulated status override", "sim_status_override")
		return SimKnobs{}, simInferenceRequest{}, 0, nil, false
	}

	if knobs.PatchFaultEnabled {
		release()
		writeJSONError(w, http.StatusInternalServerError, "simulated surgical patch fault", "patch_fault")
		return SimKnobs{}, simInferenceRequest{}, 0, nil, false
	}

	return knobs, req, seq, release, true
}

func (b *SimBackend) recordIncomingRequest(model string, headers http.Header) {
	cloned := headers.Clone()
	b.mu.Lock()
	b.lastModel = model
	b.receivedModels = append(b.receivedModels, model)
	b.lastHeaders = cloned
	b.mu.Unlock()
}

func (b *SimBackend) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	knobs, req, seq, release, ok := b.beginInference(w, r)
	if !ok {
		return
	}
	defer release()

	model := req.Model
	if model == "" {
		model = effectiveModelName(knobs.ModelName)
	}
	tokenCount := resolveTokenCount(knobs.TokensPerResp, req.MaxTokens)
	reqTag := formatRequestTag(r.Header.Get("X-Test-Req-ID"), seq)

	if !req.Stream {
		if !b.waitPreFirstToken(r.Context(), knobs) {
			return
		}
		joined := buildJoinedTokens(reqTag, tokenCount, knobs.DripByteByByte)
		msg := map[string]any{
			"role":    "assistant",
			"content": joined,
		}
		if knobs.ReasoningOnlyMode {
			msg["content"] = ""
			msg["reasoning_content"] = joined
		}
		resp := map[string]any{
			"id":      fmt.Sprintf("chatcmpl-%s", reqTag),
			"object":  "chat.completion",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"message":       msg,
					"finish_reason": "stop",
				},
			},
			"usage": map[string]any{
				"prompt_tokens":     16,
				"completion_tokens": tokenCount,
				"total_tokens":      16 + tokenCount,
			},
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	b.streamOpenAIChat(r.Context(), w, knobs, model, reqTag, tokenCount)
}

func (b *SimBackend) streamOpenAIChat(
	ctx context.Context,
	w http.ResponseWriter,
	knobs SimKnobs,
	model string,
	reqTag string,
	tokenCount int,
) {
	flusher := startSSEResponse(w)
	if !b.waitPreFirstToken(ctx, knobs) {
		return
	}

	if knobs.StallBeforeFirstToken {
		if !b.waitStall(ctx, w, flusher, knobs) {
			return
		}
	}

	chunkID := fmt.Sprintf("chatcmpl-%s", reqTag)

	if knobs.LargeToolCallBytes > 0 {
		argsJSON := buildLargeToolArguments(knobs.LargeToolCallBytes)
		chunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index": 0,
					"delta": map[string]any{
						"tool_calls": []map[string]any{
							{
								"index": 0,
								"id":    fmt.Sprintf("call_%s_0", reqTag),
								"type":  "function",
								"function": map[string]any{
									"name":      "sim_large_tool",
									"arguments": argsJSON,
								},
							},
						},
					},
					"finish_reason": nil,
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", chunk, knobs.DripByteByByte) {
			return
		}
		if knobs.HijackCloseAfterToken == 1 {
			hijackAndClose(w)
			return
		}
		if knobs.StallAfterToken == 1 {
			if !b.waitStall(ctx, w, flusher, knobs) {
				return
			}
		}
		stopChunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         map[string]any{},
					"finish_reason": "tool_calls",
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", stopChunk, knobs.DripByteByByte) {
			return
		}
		b.writeSSEFrame(ctx, w, flusher, []string{"data: [DONE]"}, knobs.DripByteByByte)
		return
	}

	singleImmediateFinish := tokenCount == 1 && knobs.StallAfterToken != 1 && knobs.HijackCloseAfterToken != 1
	for i := range tokenCount {
		if i > 0 && knobs.TokenInterval > 0 {
			if !b.sleepWithCancel(ctx, knobs.TokenInterval) {
				return
			}
		}
		tokText := formatTokenPayload(reqTag, i, knobs.DripByteByByte)
		delta := map[string]any{"content": tokText}
		if knobs.ReasoningOnlyMode {
			delta = map[string]any{"reasoning_content": tokText}
		}
		var finishReason any
		if singleImmediateFinish {
			finishReason = "stop"
		}
		chunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", chunk, knobs.DripByteByByte) {
			return
		}

		tokenNum := i + 1
		if knobs.HijackCloseAfterToken > 0 && tokenNum == knobs.HijackCloseAfterToken {
			hijackAndClose(w)
			return
		}
		if knobs.StallAfterToken > 0 && tokenNum == knobs.StallAfterToken {
			if !b.waitStall(ctx, w, flusher, knobs) {
				return
			}
		}
	}

	if !singleImmediateFinish {
		stopChunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         map[string]any{},
					"finish_reason": "stop",
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", stopChunk, knobs.DripByteByByte) {
			return
		}
	}
	b.writeSSEFrame(ctx, w, flusher, []string{"data: [DONE]"}, knobs.DripByteByByte)
}

func (b *SimBackend) handleCompletions(w http.ResponseWriter, r *http.Request) {
	knobs, req, seq, release, ok := b.beginInference(w, r)
	if !ok {
		return
	}
	defer release()

	model := req.Model
	if model == "" {
		model = effectiveModelName(knobs.ModelName)
	}
	tokenCount := resolveTokenCount(knobs.TokensPerResp, req.MaxTokens)
	reqTag := formatRequestTag(r.Header.Get("X-Test-Req-ID"), seq)

	if !req.Stream {
		if !b.waitPreFirstToken(r.Context(), knobs) {
			return
		}
		joined := buildJoinedTokens(reqTag, tokenCount, knobs.DripByteByByte)
		resp := map[string]any{
			"id":      fmt.Sprintf("cmpl-%s", reqTag),
			"object":  "text_completion",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"text":          joined,
					"finish_reason": "stop",
				},
			},
			"usage": map[string]any{
				"prompt_tokens":     16,
				"completion_tokens": tokenCount,
				"total_tokens":      16 + tokenCount,
			},
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	b.streamOpenAICompletions(r.Context(), w, knobs, model, reqTag, tokenCount)
}

func (b *SimBackend) streamOpenAICompletions(
	ctx context.Context,
	w http.ResponseWriter,
	knobs SimKnobs,
	model string,
	reqTag string,
	tokenCount int,
) {
	flusher := startSSEResponse(w)
	if !b.waitPreFirstToken(ctx, knobs) {
		return
	}

	if knobs.StallBeforeFirstToken {
		if !b.waitStall(ctx, w, flusher, knobs) {
			return
		}
	}

	chunkID := fmt.Sprintf("cmpl-%s", reqTag)
	singleImmediateFinish := tokenCount == 1 && knobs.StallAfterToken != 1 && knobs.HijackCloseAfterToken != 1

	for i := range tokenCount {
		if i > 0 && knobs.TokenInterval > 0 {
			if !b.sleepWithCancel(ctx, knobs.TokenInterval) {
				return
			}
		}
		tokText := formatTokenPayload(reqTag, i, knobs.DripByteByByte)
		var finishReason any
		if singleImmediateFinish {
			finishReason = "stop"
		}
		chunk := map[string]any{
			"id":      chunkID,
			"object":  "text_completion",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"text":          tokText,
					"finish_reason": finishReason,
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", chunk, knobs.DripByteByByte) {
			return
		}

		tokenNum := i + 1
		if knobs.HijackCloseAfterToken > 0 && tokenNum == knobs.HijackCloseAfterToken {
			hijackAndClose(w)
			return
		}
		if knobs.StallAfterToken > 0 && tokenNum == knobs.StallAfterToken {
			if !b.waitStall(ctx, w, flusher, knobs) {
				return
			}
		}
	}

	if !singleImmediateFinish {
		stopChunk := map[string]any{
			"id":      chunkID,
			"object":  "text_completion",
			"created": 1700000000,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"text":          "",
					"finish_reason": "stop",
				},
			},
		}
		if !b.writeJSONSSE(ctx, w, flusher, "", stopChunk, knobs.DripByteByByte) {
			return
		}
	}
	b.writeSSEFrame(ctx, w, flusher, []string{"data: [DONE]"}, knobs.DripByteByByte)
}

func (b *SimBackend) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	knobs, req, _, release, ok := b.beginInference(w, r)
	if !ok {
		return
	}
	defer release()

	if !b.waitPreFirstToken(r.Context(), knobs) {
		return
	}

	model := req.Model
	if model == "" {
		model = effectiveModelName(knobs.ModelName)
	}
	resp := map[string]any{
		"object": "list",
		"model":  model,
		"data": []map[string]any{
			{
				"object":    "embedding",
				"index":     0,
				"embedding": []float64{0.1, 0.2, 0.3, 0.4},
			},
		},
		"usage": map[string]any{
			"prompt_tokens": 8,
			"total_tokens":  8,
		},
	}
	writeJSON(w, http.StatusOK, resp)
}

func (b *SimBackend) handleMessages(w http.ResponseWriter, r *http.Request) {
	knobs, req, seq, release, ok := b.beginInference(w, r)
	if !ok {
		return
	}
	defer release()

	model := req.Model
	if model == "" {
		model = effectiveModelName(knobs.ModelName)
	}
	tokenCount := resolveTokenCount(knobs.TokensPerResp, req.MaxTokens)
	reqTag := formatRequestTag(r.Header.Get("X-Test-Req-ID"), seq)
	msgID := fmt.Sprintf("msg_%s", reqTag)

	if !req.Stream {
		if !b.waitPreFirstToken(r.Context(), knobs) {
			return
		}
		joined := buildJoinedTokens(reqTag, tokenCount, knobs.DripByteByByte)
		resp := map[string]any{
			"id":          msgID,
			"type":        "message",
			"role":        "assistant",
			"model":       model,
			"stop_reason": "end_turn",
			"content": []map[string]any{
				{
					"type": "text",
					"text": joined,
				},
			},
			"usage": map[string]any{
				"input_tokens":  16,
				"output_tokens": tokenCount,
			},
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	b.streamAnthropicMessages(r.Context(), w, knobs, model, reqTag, msgID, tokenCount)
}

func (b *SimBackend) streamAnthropicMessages(
	ctx context.Context,
	w http.ResponseWriter,
	knobs SimKnobs,
	model string,
	reqTag string,
	msgID string,
	tokenCount int,
) {
	flusher := startSSEResponse(w)
	if !b.waitPreFirstToken(ctx, knobs) {
		return
	}

	if knobs.StallBeforeFirstToken {
		if !b.waitStall(ctx, w, flusher, knobs) {
			return
		}
	}

	msgStart := map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":          msgID,
			"type":        "message",
			"role":        "assistant",
			"model":       model,
			"content":     []any{},
			"stop_reason": nil,
		},
	}
	if !b.writeJSONSSE(ctx, w, flusher, "message_start", msgStart, knobs.DripByteByByte) {
		return
	}

	blockStart := map[string]any{
		"type":  "content_block_start",
		"index": 0,
		"content_block": map[string]any{
			"type": "text",
			"text": "",
		},
	}
	if !b.writeJSONSSE(ctx, w, flusher, "content_block_start", blockStart, knobs.DripByteByByte) {
		return
	}

	for i := range tokenCount {
		if i > 0 && knobs.TokenInterval > 0 {
			if !b.sleepWithCancel(ctx, knobs.TokenInterval) {
				return
			}
		}
		tokText := formatTokenPayload(reqTag, i, knobs.DripByteByByte)
		delta := map[string]any{
			"type": "text_delta",
			"text": tokText,
		}
		if knobs.ReasoningOnlyMode {
			delta = map[string]any{
				"type":     "thinking_delta",
				"thinking": tokText,
			}
		}
		deltaEvt := map[string]any{
			"type":  "content_block_delta",
			"index": 0,
			"delta": delta,
		}
		if !b.writeJSONSSE(ctx, w, flusher, "content_block_delta", deltaEvt, knobs.DripByteByByte) {
			return
		}

		tokenNum := i + 1
		if knobs.HijackCloseAfterToken > 0 && tokenNum == knobs.HijackCloseAfterToken {
			hijackAndClose(w)
			return
		}
		if knobs.StallAfterToken > 0 && tokenNum == knobs.StallAfterToken {
			if !b.waitStall(ctx, w, flusher, knobs) {
				return
			}
		}
	}

	blockStop := map[string]any{
		"type":  "content_block_stop",
		"index": 0,
	}
	if !b.writeJSONSSE(ctx, w, flusher, "content_block_stop", blockStop, knobs.DripByteByByte) {
		return
	}

	msgDelta := map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason":   "end_turn",
			"stop_sequence": nil,
		},
		"usage": map[string]any{
			"output_tokens": tokenCount,
		},
	}
	if !b.writeJSONSSE(ctx, w, flusher, "message_delta", msgDelta, knobs.DripByteByByte) {
		return
	}

	msgStop := map[string]any{
		"type": "message_stop",
	}
	b.writeJSONSSE(ctx, w, flusher, "message_stop", msgStop, knobs.DripByteByByte)
}

func (b *SimBackend) waitPreFirstToken(ctx context.Context, knobs SimKnobs) bool {
	if knobs.TTFTDelay > 0 {
		if !b.sleepWithCancel(ctx, knobs.TTFTDelay) {
			return false
		}
	}
	if knobs.TokenGate != nil {
		select {
		case <-knobs.TokenGate:
		case <-ctx.Done():
			return false
		case <-b.doneCh:
			return false
		}
	}
	return true
}

func (b *SimBackend) waitStall(
	ctx context.Context,
	w http.ResponseWriter,
	flusher http.Flusher,
	knobs SimKnobs,
) bool {
	notified := knobs.StallEnteredCh == nil
	if !notified && cap(knobs.StallEnteredCh) > 0 {
		select {
		case knobs.StallEnteredCh <- struct{}{}:
		default:
		}
		notified = true
	}

	var ticker *time.Ticker
	var tickCh <-chan time.Time
	if knobs.EmitKeepaliveComment {
		if !b.writeSSEFrame(ctx, w, flusher, []string{": keep-alive"}, knobs.DripByteByByte) {
			return false
		}
		ticker = time.NewTicker(keepaliveTickPeriod)
		defer ticker.Stop()
		tickCh = ticker.C
	}

	for {
		var notifyCh chan struct{}
		if !notified {
			notifyCh = knobs.StallEnteredCh
		}

		select {
		case notifyCh <- struct{}{}:
			notified = true
		case <-ctx.Done():
			return false
		case <-b.doneCh:
			return false
		case <-knobs.ReleaseStallCh:
			return true
		case <-tickCh:
			if !b.writeSSEFrame(ctx, w, flusher, []string{": keep-alive"}, knobs.DripByteByByte) {
				return false
			}
		}
	}
}

func (b *SimBackend) sleepWithCancel(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()

	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	case <-b.doneCh:
		return false
	}
}

func (b *SimBackend) writeJSONSSE(
	ctx context.Context,
	w http.ResponseWriter,
	flusher http.Flusher,
	eventName string,
	payload any,
	drip bool,
) bool {
	raw, err := json.Marshal(payload)
	if err != nil {
		return false
	}
	lines := make([]string, 0, 2)
	if eventName != "" {
		lines = append(lines, "event: "+eventName)
	}
	lines = append(lines, "data: "+string(raw))
	return b.writeSSEFrame(ctx, w, flusher, lines, drip)
}

func (b *SimBackend) writeSSEFrame(
	ctx context.Context,
	w http.ResponseWriter,
	flusher http.Flusher,
	lines []string,
	drip bool,
) bool {
	eol := "\n"
	if drip {
		eol = "\r\n"
	}
	frame := strings.Join(lines, eol) + eol + eol

	if !drip {
		if _, err := io.WriteString(w, frame); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}

	raw := []byte(frame)
	for i := range raw {
		select {
		case <-ctx.Done():
			return false
		case <-b.doneCh:
			return false
		default:
		}
		if _, err := w.Write(raw[i : i+1]); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
	}
	return true
}

func startSSEResponse(w http.ResponseWriter) http.Flusher {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	if flusher != nil {
		flusher.Flush()
	}
	return flusher
}

func hijackAndClose(w http.ResponseWriter) {
	rc := http.NewResponseController(w)
	conn, rw, err := rc.Hijack()
	if err != nil {
		return
	}
	if rw != nil {
		_ = rw.Flush()
	}
	_ = conn.Close()
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"marshal error","type":"server_error"}}`+"\n")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(raw)
	_, _ = io.WriteString(w, "\n")
}

func writeJSONError(w http.ResponseWriter, status int, msg, code string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "sim_backend_error",
			"code":    code,
		},
	})
}

func effectiveModelName(model string) string {
	if model == "" {
		return defaultModelName
	}
	return model
}

func resolveTokenCount(knobsCount, reqMaxTokens int) int {
	n := knobsCount
	if n <= 0 {
		n = defaultTokensPerResp
	}
	if reqMaxTokens > 0 && reqMaxTokens < n {
		n = reqMaxTokens
	}
	return n
}

func formatRequestTag(headerReqID string, seq int64) string {
	id := strings.TrimSpace(headerReqID)
	if id == "" {
		return fmt.Sprintf("req-%d", seq)
	}
	if strings.HasPrefix(id, "req-") {
		return id
	}
	return "req-" + id
}

func formatTokenPayload(reqTag string, idx int, includeEmoji bool) string {
	if includeEmoji {
		return fmt.Sprintf("%s-tok-%02d 🚀", reqTag, idx)
	}
	return fmt.Sprintf("%s-tok-%02d", reqTag, idx)
}

func buildJoinedTokens(reqTag string, count int, includeEmoji bool) string {
	parts := make([]string, count)
	for i := range count {
		parts[i] = formatTokenPayload(reqTag, i, includeEmoji)
	}
	return strings.Join(parts, " ")
}

func buildLargeToolArguments(targetBytes int) string {
	const prefix = `{"payload":"`
	const suffix = `"}`
	if targetBytes <= len(prefix)+len(suffix) {
		return strings.Repeat("x", targetBytes)
	}
	return prefix + strings.Repeat("x", targetBytes-len(prefix)-len(suffix)) + suffix
}

func escapePromLabel(v string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	return r.Replace(v)
}

func writeSGLangMetrics(
	sb *strings.Builder,
	prefix string,
	model string,
	active float64,
	waiting float64,
	kv float64,
	hitRate float64,
	totalReqs int64,
	tpRanks int,
	dpRanks int,
) {
	fmt.Fprintf(sb, "# HELP %snum_running_reqs Number of running requests.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %snum_running_reqs gauge\n", prefix)
	for dp := range dpRanks {
		for tp := range tpRanks {
			fmt.Fprintf(sb, "%snum_running_reqs{model_name=\"%s\",tp_rank=\"%d\",dp_rank=\"%d\"} %s\n",
				prefix, model, tp, dp, formatPromFloat(active))
		}
	}

	fmt.Fprintf(sb, "# HELP %snum_queue_reqs Number of queued requests.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %snum_queue_reqs gauge\n", prefix)
	for dp := range dpRanks {
		for tp := range tpRanks {
			fmt.Fprintf(sb, "%snum_queue_reqs{model_name=\"%s\",tp_rank=\"%d\",dp_rank=\"%d\"} %s\n",
				prefix, model, tp, dp, formatPromFloat(waiting))
		}
	}

	fmt.Fprintf(sb, "# HELP %stoken_usage Fraction of KV token pool in use.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %stoken_usage gauge\n", prefix)
	for dp := range dpRanks {
		for tp := range tpRanks {
			fmt.Fprintf(sb, "%stoken_usage{model_name=\"%s\",tp_rank=\"%d\",dp_rank=\"%d\"} %s\n",
				prefix, model, tp, dp, formatPromFloat(kv))
		}
	}

	fmt.Fprintf(sb, "# HELP %scache_hit_rate Prefix cache hit ratio.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %scache_hit_rate gauge\n", prefix)
	fmt.Fprintf(sb, "%scache_hit_rate{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\"} %s\n",
		prefix, model, formatPromFloat(hitRate))

	fmt.Fprintf(sb, "# HELP %scached_tokens_total Cumulative cached prompt tokens.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %scached_tokens_total counter\n", prefix)
	fmt.Fprintf(sb, "%scached_tokens_total{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\",cache_source=\"device\"} %d\n",
		prefix, model, totalReqs*64)

	fmt.Fprintf(sb, "# HELP %sprompt_tokens_total Cumulative prompt tokens.\n", prefix)
	fmt.Fprintf(sb, "# TYPE %sprompt_tokens_total counter\n", prefix)
	fmt.Fprintf(sb, "%sprompt_tokens_total{model_name=\"%s\",tp_rank=\"0\",dp_rank=\"0\"} %d\n",
		prefix, model, totalReqs*128)
}

func writeVLLMV1Metrics(
	sb *strings.Builder,
	model string,
	active float64,
	waiting float64,
	kv float64,
	totalReqs int64,
	engines int,
) {
	sb.WriteString("# HELP vllm:num_requests_running Number of requests currently running.\n")
	sb.WriteString("# TYPE vllm:num_requests_running gauge\n")
	for eng := range engines {
		fmt.Fprintf(sb, "vllm:num_requests_running{model_name=\"%s\",engine=\"%d\"} %s\n",
			model, eng, formatPromFloat(active))
	}

	sb.WriteString("# HELP vllm:num_requests_waiting Number of requests waiting in queue.\n")
	sb.WriteString("# TYPE vllm:num_requests_waiting gauge\n")
	for eng := range engines {
		fmt.Fprintf(sb, "vllm:num_requests_waiting{model_name=\"%s\",engine=\"%d\"} %s\n",
			model, eng, formatPromFloat(waiting))
	}

	sb.WriteString("# HELP vllm:kv_cache_usage_perc KV cache usage fraction in [0, 1].\n")
	sb.WriteString("# TYPE vllm:kv_cache_usage_perc gauge\n")
	for eng := range engines {
		fmt.Fprintf(sb, "vllm:kv_cache_usage_perc{model_name=\"%s\",engine=\"%d\"} %s\n",
			model, eng, formatPromFloat(kv))
	}

	sb.WriteString("# HELP vllm:prefix_cache_hits_total Cumulative prefix cache token hits.\n")
	sb.WriteString("# TYPE vllm:prefix_cache_hits_total counter\n")
	for eng := range engines {
		fmt.Fprintf(sb, "vllm:prefix_cache_hits_total{model_name=\"%s\",engine=\"%d\"} %d\n",
			model, eng, totalReqs*64)
	}

	sb.WriteString("# HELP vllm:prefix_cache_queries_total Cumulative prefix cache token queries.\n")
	sb.WriteString("# TYPE vllm:prefix_cache_queries_total counter\n")
	for eng := range engines {
		fmt.Fprintf(sb, "vllm:prefix_cache_queries_total{model_name=\"%s\",engine=\"%d\"} %d\n",
			model, eng, totalReqs*128)
	}
}

func writeVLLMV0Metrics(
	sb *strings.Builder,
	model string,
	active float64,
	waiting float64,
	kv float64,
	hitRate float64,
) {
	sb.WriteString("# HELP vllm:num_requests_running Number of requests currently running.\n")
	sb.WriteString("# TYPE vllm:num_requests_running gauge\n")
	fmt.Fprintf(sb, "vllm:num_requests_running{model_name=\"%s\"} %s\n", model, formatPromFloat(active))

	sb.WriteString("# HELP vllm:num_requests_waiting Number of requests waiting in queue.\n")
	sb.WriteString("# TYPE vllm:num_requests_waiting gauge\n")
	fmt.Fprintf(sb, "vllm:num_requests_waiting{model_name=\"%s\"} %s\n", model, formatPromFloat(waiting))

	sb.WriteString("# HELP vllm:num_requests_swapped Number of swapped requests.\n")
	sb.WriteString("# TYPE vllm:num_requests_swapped gauge\n")
	fmt.Fprintf(sb, "vllm:num_requests_swapped{model_name=\"%s\"} 0\n", model)

	sb.WriteString("# HELP vllm:gpu_cache_usage_perc Legacy GPU KV cache usage fraction in [0, 1].\n")
	sb.WriteString("# TYPE vllm:gpu_cache_usage_perc gauge\n")
	fmt.Fprintf(sb, "vllm:gpu_cache_usage_perc{model_name=\"%s\"} %s\n", model, formatPromFloat(kv))

	sb.WriteString("# HELP vllm:gpu_prefix_cache_hit_rate Legacy prefix cache hit ratio.\n")
	sb.WriteString("# TYPE vllm:gpu_prefix_cache_hit_rate gauge\n")
	fmt.Fprintf(sb, "vllm:gpu_prefix_cache_hit_rate{model_name=\"%s\"} %s\n", model, formatPromFloat(hitRate))
}

func writeVLLMNeuronMetrics(sb *strings.Builder, model string, totalReqs int64) {
	sb.WriteString("# HELP vllm_neuron:neff_execution_count Total compiled NEFF executions.\n")
	sb.WriteString("# TYPE vllm_neuron:neff_execution_count counter\n")
	fmt.Fprintf(sb, "vllm_neuron:neff_execution_count{model_name=\"%s\",bucket_name=\"b1_s1024\"} %d\n", model, totalReqs)

	sb.WriteString("# HELP vllm_neuron:num_seqs_padding_count Total padded sequence observations.\n")
	sb.WriteString("# TYPE vllm_neuron:num_seqs_padding_count counter\n")
	fmt.Fprintf(sb, "vllm_neuron:num_seqs_padding_count{model_name=\"%s\",bucket_name=\"b1_s1024\"} %d\n", model, totalReqs)
}

func writeNKIGatewayMetrics(
	sb *strings.Builder,
	model string,
	active float64,
	waiting float64,
	kv float64,
	totalReqs int64,
) {
	sb.WriteString("# HELP nki_box_inflight_requests In-flight requests on NKI gateway.\n")
	sb.WriteString("# TYPE nki_box_inflight_requests gauge\n")
	fmt.Fprintf(sb, "nki_box_inflight_requests{model_name=\"%s\"} %s\n", model, formatPromFloat(active))

	sb.WriteString("# HELP nki_box_queue_depth Queued requests on NKI gateway.\n")
	sb.WriteString("# TYPE nki_box_queue_depth gauge\n")
	fmt.Fprintf(sb, "nki_box_queue_depth{model_name=\"%s\"} %s\n", model, formatPromFloat(waiting))

	sb.WriteString("# HELP nki_box_kv_cache_utilization KV cache utilization ratio in [0, 1].\n")
	sb.WriteString("# TYPE nki_box_kv_cache_utilization gauge\n")
	fmt.Fprintf(sb, "nki_box_kv_cache_utilization{model_name=\"%s\"} %s\n", model, formatPromFloat(kv))

	sb.WriteString("# HELP nki_box_requests_total Cumulative requests served by NKI gateway.\n")
	sb.WriteString("# TYPE nki_box_requests_total counter\n")
	fmt.Fprintf(sb, "nki_box_requests_total{model_name=\"%s\"} %d\n", model, totalReqs)
}

func formatPromFloat(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}
