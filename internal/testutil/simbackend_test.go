// SPDX-License-Identifier: Apache-2.0

package testutil

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

func doReq(t *testing.T, ctx context.Context, client *http.Client, method, url string, headers map[string]string, body string) *http.Response {
	t.Helper()
	var r io.Reader
	if body != "" {
		r = strings.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, r)
	if err != nil {
		t.Fatalf("new request %s %s: %v", method, url, err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("do request %s %s: %v", method, url, err)
	}
	return resp
}

func TestSimBackend_ChatCompletionsStreamingAndMetadata(t *testing.T) {
	b := NewSimBackend(SimKnobs{
		NodeID:        "node-sglang-1",
		Vendor:        "nvidia",
		ModelName:     "deepseek-v4",
		TokensPerResp: 4,
	})
	defer b.Close()

	client := b.Server.Client()
	resp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/chat/completions", map[string]string{
		"X-Test-Req-ID":       "007",
		"X-MagicBox-Trace-ID": "trace-abc",
	}, `{"model":"deepseek-v4-upstream","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}
	if got := resp.Header.Get("X-Sim-Node-ID"); got != "node-sglang-1" {
		t.Fatalf("X-Sim-Node-ID = %q, want node-sglang-1", got)
	}
	if got := resp.Header.Get("X-Sim-Vendor"); got != "nvidia" {
		t.Fatalf("X-Sim-Vendor = %q, want nvidia", got)
	}

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	bodyStr := string(raw)
	for _, want := range []string{
		"req-007-tok-00",
		"req-007-tok-01",
		"req-007-tok-02",
		"req-007-tok-03",
		`"finish_reason":"stop"`,
		"data: [DONE]",
	} {
		if !strings.Contains(bodyStr, want) {
			t.Fatalf("SSE body missing %q:\n%s", want, bodyStr)
		}
	}

	if got := b.LastReceivedModel(); got != "deepseek-v4-upstream" {
		t.Fatalf("LastReceivedModel = %q, want deepseek-v4-upstream", got)
	}
	if got := b.LastReceivedHeader("X-MagicBox-Trace-ID"); got != "trace-abc" {
		t.Fatalf("LastReceivedHeader = %q, want trace-abc", got)
	}
	models := b.ReceivedModels()
	if len(models) != 1 || models[0] != "deepseek-v4-upstream" {
		t.Fatalf("ReceivedModels = %v, want [deepseek-v4-upstream]", models)
	}
	if got := b.TotalRequests.Load(); got != 1 {
		t.Fatalf("TotalRequests = %d, want 1", got)
	}
	if got := b.ActiveRequests.Load(); got != 0 {
		t.Fatalf("ActiveRequests = %d, want 0", got)
	}
}

func TestSimBackend_NonStreamingCompletionsModelsAndEmbeddings(t *testing.T) {
	b := NewSimBackend(SimKnobs{
		NodeID:        "node-vllm-1",
		Vendor:        "amd",
		ModelName:     "llama-3.3-70b",
		TokensPerResp: 3,
	})
	defer b.Close()

	client := b.Server.Client()

	// GET /v1/models
	mResp := doReq(t, t.Context(), client, http.MethodGet, b.URL()+"/v1/models", nil, "")
	defer mResp.Body.Close()
	if mResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status = %d, want 200", mResp.StatusCode)
	}
	var modelsList struct {
		Object string `json:"object"`
		Data   []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(mResp.Body).Decode(&modelsList); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	if modelsList.Object != "list" || len(modelsList.Data) != 1 || modelsList.Data[0].ID != "llama-3.3-70b" {
		t.Fatalf("unexpected /v1/models response: %+v", modelsList)
	}

	// POST /v1/completions (non-streaming)
	cResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/completions", map[string]string{
		"X-Test-Req-ID": "comp1",
	}, `{"model":"llama-3.3-70b","stream":false,"prompt":"hello"}`)
	defer cResp.Body.Close()
	if cResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/completions status = %d, want 200", cResp.StatusCode)
	}
	var compOut struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(cResp.Body).Decode(&compOut); err != nil {
		t.Fatalf("decode /v1/completions: %v", err)
	}
	if compOut.Object != "text_completion" || len(compOut.Choices) != 1 {
		t.Fatalf("unexpected completions response: %+v", compOut)
	}
	if compOut.Choices[0].Text != "req-comp1-tok-00 req-comp1-tok-01 req-comp1-tok-02" {
		t.Fatalf("completions text = %q", compOut.Choices[0].Text)
	}

	// POST /v1/embeddings
	eResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/embeddings", nil, `{"model":"llama-3.3-70b","input":"abc"}`)
	defer eResp.Body.Close()
	if eResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/embeddings status = %d, want 200", eResp.StatusCode)
	}
	var embOut struct {
		Object string `json:"object"`
		Data   []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(eResp.Body).Decode(&embOut); err != nil {
		t.Fatalf("decode /v1/embeddings: %v", err)
	}
	if embOut.Object != "list" || len(embOut.Data) != 1 || len(embOut.Data[0].Embedding) == 0 {
		t.Fatalf("unexpected embeddings response: %+v", embOut)
	}
}

func TestSimBackend_AnthropicMessagesStreamingAndNonStreaming(t *testing.T) {
	b := NewSimBackend(SimKnobs{
		NodeID:        "node-anth-1",
		Vendor:        "nvidia",
		ModelName:     "claude-compat",
		TokensPerResp: 3,
	})
	defer b.Close()

	client := b.Server.Client()

	// Streaming /v1/messages
	sResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/messages", map[string]string{
		"X-Test-Req-ID": "anth1",
	}, `{"model":"claude-compat","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`)
	defer sResp.Body.Close()

	if sResp.StatusCode != http.StatusOK {
		t.Fatalf("streaming /v1/messages status = %d, want 200", sResp.StatusCode)
	}
	raw, err := io.ReadAll(sResp.Body)
	if err != nil {
		t.Fatalf("read streaming /v1/messages: %v", err)
	}
	body := string(raw)
	for _, want := range []string{
		"event: message_start",
		"event: content_block_delta",
		`"type":"content_block_delta"`,
		"req-anth1-tok-00",
		"req-anth1-tok-01",
		"req-anth1-tok-02",
		"event: message_stop",
		`"type":"message_stop"`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("anthropic SSE missing %q:\n%s", want, body)
		}
	}

	// Non-streaming /v1/messages
	jResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/messages", map[string]string{
		"X-Test-Req-ID": "anth2",
	}, `{"model":"claude-compat","stream":false,"max_tokens":2,"messages":[{"role":"user","content":"hi"}]}`)
	defer jResp.Body.Close()

	if jResp.StatusCode != http.StatusOK {
		t.Fatalf("non-streaming /v1/messages status = %d, want 200", jResp.StatusCode)
	}
	var msgOut struct {
		Type    string `json:"type"`
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.NewDecoder(jResp.Body).Decode(&msgOut); err != nil {
		t.Fatalf("decode non-streaming /v1/messages: %v", err)
	}
	if msgOut.Type != "message" || len(msgOut.Content) != 1 || msgOut.Content[0].Text != "req-anth2-tok-00 req-anth2-tok-01" {
		t.Fatalf("unexpected non-streaming /v1/messages: %+v", msgOut)
	}
}

func TestSimBackend_MetricsModesAndWaitForScrapes(t *testing.T) {
	cases := []struct {
		name      string
		knobs     SimKnobs
		wantCode  int
		wantLines []string
	}{
		{
			name: "sglang_multi_rank",
			knobs: SimKnobs{
				ModelName:           "deepseek-v4",
				MetricsMode:         MetricsSGLang,
				InjectedWaitingReqs: 4,
				InjectedKVUsage:     0.65,
				InjectedTPRanks:     2,
				InjectedDPRanks:     2,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`sglang:num_running_reqs{model_name="deepseek-v4",tp_rank="1",dp_rank="1"} 0`,
				`sglang:num_queue_reqs{model_name="deepseek-v4",tp_rank="0",dp_rank="1"} 4`,
				`sglang:token_usage{model_name="deepseek-v4",tp_rank="1",dp_rank="0"} 0.65`,
			},
		},
		{
			name: "sglang_underscore",
			knobs: SimKnobs{
				ModelName:           "deepseek-v4",
				MetricsMode:         MetricsSGLangUnderscore,
				InjectedWaitingReqs: 2,
				InjectedKVUsage:     0.42,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`sglang_num_running_reqs{model_name="deepseek-v4",tp_rank="0",dp_rank="0"} 0`,
				`sglang_num_queue_reqs{model_name="deepseek-v4",tp_rank="0",dp_rank="0"} 2`,
				`sglang_token_usage{model_name="deepseek-v4",tp_rank="0",dp_rank="0"} 0.42`,
			},
		},
		{
			name: "vllm_v1",
			knobs: SimKnobs{
				ModelName:           "qwen-2.5",
				MetricsMode:         MetricsVLLMV1,
				InjectedWaitingReqs: 7,
				InjectedKVUsage:     0.91,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`vllm:num_requests_running{model_name="qwen-2.5",engine="0"} 0`,
				`vllm:num_requests_waiting{model_name="qwen-2.5",engine="0"} 7`,
				`vllm:kv_cache_usage_perc{model_name="qwen-2.5",engine="0"} 0.91`,
			},
		},
		{
			name: "vllm_v0",
			knobs: SimKnobs{
				ModelName:           "llama-v0",
				MetricsMode:         MetricsVLLMV0,
				InjectedWaitingReqs: 3,
				InjectedKVUsage:     0.77,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`vllm:num_requests_waiting{model_name="llama-v0"} 3`,
				`vllm:gpu_cache_usage_perc{model_name="llama-v0"} 0.77`,
			},
		},
		{
			name: "vllm_neuron",
			knobs: SimKnobs{
				ModelName:           "trn2-model",
				MetricsMode:         MetricsVLLMNeuron,
				InjectedWaitingReqs: 1,
				InjectedKVUsage:     0.33,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`vllm:kv_cache_usage_perc{model_name="trn2-model",engine="0"} 0.33`,
				`vllm_neuron:neff_execution_count{model_name="trn2-model",bucket_name="b1_s1024"} 0`,
			},
		},
		{
			name: "nki_gateway",
			knobs: SimKnobs{
				ModelName:           "trn2-nki",
				MetricsMode:         MetricsNKIGateway,
				InjectedWaitingReqs: 5,
				InjectedKVUsage:     0.55,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				`nki_box_inflight_requests{model_name="trn2-nki"} 0`,
				`nki_box_queue_depth{model_name="trn2-nki"} 5`,
				`nki_box_kv_cache_utilization{model_name="trn2-nki"} 0.55`,
			},
		},
		{
			name: "generic_404",
			knobs: SimKnobs{
				MetricsMode: MetricsGeneric404,
			},
			wantCode: http.StatusNotFound,
		},
		{
			name: "poisoned_oversized",
			knobs: SimKnobs{
				ModelName:       "poison-model",
				MetricsMode:     MetricsPoisoned,
				PoisonBodyBytes: 8192,
			},
			wantCode: http.StatusOK,
			wantLines: []string{
				"NaN",
				"+Inf",
				"-Inf",
				"-5",
				`unclosed_quote}`,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := NewSimBackend(tc.knobs)
			defer b.Close()

			resp := doReq(t, t.Context(), b.Server.Client(), http.MethodGet, b.URL()+"/metrics", nil, "")
			defer resp.Body.Close()

			if resp.StatusCode != tc.wantCode {
				t.Fatalf("status = %d, want %d", resp.StatusCode, tc.wantCode)
			}
			raw, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatalf("read /metrics: %v", err)
			}
			if tc.knobs.PoisonBodyBytes > 0 && len(raw) < tc.knobs.PoisonBodyBytes {
				t.Fatalf("poison body len = %d, want >= %d", len(raw), tc.knobs.PoisonBodyBytes)
			}
			body := string(raw)
			for _, want := range tc.wantLines {
				if !strings.Contains(body, want) {
					t.Fatalf("metrics body missing %q:\n%s", want, body)
				}
			}
			if !b.WaitForScrapes(1, time.Second) {
				t.Fatalf("WaitForScrapes(1) returned false")
			}
		})
	}
}

func TestSimBackend_MetricsRedirectAndFaultOverrides(t *testing.T) {
	b := NewSimBackend(SimKnobs{
		ModelName:          "redirect-model",
		MetricsRedirectURL: "http://169.254.169.254/latest/meta-data/",
		PatchFaultEnabled:  true,
	})
	defer b.Close()

	client := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	// Verify /metrics returns 302 with Location header.
	mResp := doReq(t, t.Context(), client, http.MethodGet, b.URL()+"/metrics", nil, "")
	defer mResp.Body.Close()
	if mResp.StatusCode != http.StatusFound {
		t.Fatalf("/metrics status = %d, want 302", mResp.StatusCode)
	}
	if got := mResp.Header.Get("Location"); got != "http://169.254.169.254/latest/meta-data/" {
		t.Fatalf("Location = %q", got)
	}

	// Verify PatchFaultEnabled returns 500 AND still records LastReceivedModel.
	pResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/chat/completions", nil, `{"model":"patch-target","stream":true}`)
	defer pResp.Body.Close()
	if pResp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("patch fault status = %d, want 500", pResp.StatusCode)
	}
	if got := b.LastReceivedModel(); got != "patch-target" {
		t.Fatalf("LastReceivedModel on 500 = %q, want patch-target", got)
	}

	// Verify HTTPStatusOverride takes precedence.
	b.UpdateKnobs(func(k *SimKnobs) {
		k.HTTPStatusOverride = http.StatusServiceUnavailable
	})
	oResp := doReq(t, t.Context(), client, http.MethodPost, b.URL()+"/v1/chat/completions", nil, `{"model":"override-target","stream":false}`)
	defer oResp.Body.Close()
	if oResp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("override status = %d, want 503", oResp.StatusCode)
	}
	if got := b.LastReceivedModel(); got != "override-target" {
		t.Fatalf("LastReceivedModel on 503 = %q, want override-target", got)
	}
}

func TestSimBackend_StallAfterTokenKeepaliveAndHealthOK(t *testing.T) {
	stallEntered := make(chan struct{}, 1)
	releaseStall := make(chan struct{})

	b := NewSimBackend(SimKnobs{
		NodeID:               "zombie-gpu-0",
		Vendor:               "nvidia",
		ModelName:            "zombie-model",
		TokensPerResp:        4,
		StallAfterToken:      2,
		EmitKeepaliveComment: true,
		StallEnteredCh:       stallEntered,
		ReleaseStallCh:       releaseStall,
	})
	defer b.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	resp := doReq(t, ctx, b.Server.Client(), http.MethodPost, b.URL()+"/v1/chat/completions", map[string]string{
		"X-Test-Req-ID": "z1",
	}, `{"model":"zombie-model","stream":true}`)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	reader := bufio.NewReader(resp.Body)
	var seenTokens []string
	var seenKeepalives int

	// Read until we see token 2 and at least one keep-alive comment while stalled.
	for seenKeepalives < 2 {
		line, err := reader.ReadString('\n')
		if err != nil {
			t.Fatalf("read SSE before keepalive: %v", err)
		}
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "data: ") && strings.Contains(trimmed, "req-z1-tok-") {
			seenTokens = append(seenTokens, trimmed)
		}
		if trimmed == ": keep-alive" {
			seenKeepalives++
		}
	}

	if len(seenTokens) != 2 {
		t.Fatalf("tokens before stall = %d, want 2", len(seenTokens))
	}

	select {
	case <-stallEntered:
	case <-time.After(time.Second):
		t.Fatal("StallEnteredCh was not signaled")
	}

	// Verify /health and /readyz STILL return 200 OK while stalled (authentic Zombie-GPU behavior).
	for _, path := range []string{"/health", "/readyz"} {
		hResp := doReq(t, ctx, b.Server.Client(), http.MethodGet, b.URL()+path, nil, "")
		hBody, _ := io.ReadAll(hResp.Body)
		hResp.Body.Close()
		if hResp.StatusCode != http.StatusOK || !strings.Contains(string(hBody), `"ok"`) {
			t.Fatalf("%s during stall = %d %q, want 200 ok", path, hResp.StatusCode, string(hBody))
		}
	}
	if b.HealthChecks.Load() < 2 {
		t.Fatalf("HealthChecks = %d, want >= 2", b.HealthChecks.Load())
	}

	// Release stall and verify remaining tokens and [DONE] arrive.
	close(releaseStall)
	rest, err := io.ReadAll(reader)
	if err != nil {
		t.Fatalf("read remainder after release: %v", err)
	}
	restStr := string(rest)
	for _, want := range []string{"req-z1-tok-02", "req-z1-tok-03", "data: [DONE]"} {
		if !strings.Contains(restStr, want) {
			t.Fatalf("remainder missing %q:\n%s", want, restStr)
		}
	}
}

func TestSimBackend_SpecialModesReasoningLargeToolDripAndHijack(t *testing.T) {
	t.Run("reasoning_only", func(t *testing.T) {
		b := NewSimBackend(SimKnobs{
			ModelName:         "deepseek-r1",
			TokensPerResp:     2,
			ReasoningOnlyMode: true,
		})
		defer b.Close()

		resp := doReq(t, t.Context(), b.Server.Client(), http.MethodPost, b.URL()+"/v1/chat/completions", map[string]string{
			"X-Test-Req-ID": "r1",
		}, `{"model":"deepseek-r1","stream":true}`)
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read reasoning stream: %v", err)
		}
		s := string(raw)
		if !strings.Contains(s, `"reasoning_content":"req-r1-tok-00"`) {
			t.Fatalf("missing reasoning_content:\n%s", s)
		}
		if strings.Contains(s, `"content":`) {
			t.Fatalf("unexpected delta.content in reasoning-only mode:\n%s", s)
		}
	})

	t.Run("large_tool_call_128kib", func(t *testing.T) {
		const size = 128 << 10
		b := NewSimBackend(SimKnobs{
			ModelName:          "coder-model",
			LargeToolCallBytes: size,
		})
		defer b.Close()

		resp := doReq(t, t.Context(), b.Server.Client(), http.MethodPost, b.URL()+"/v1/chat/completions", nil, `{"model":"coder-model","stream":true}`)
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read large tool call: %v", err)
		}
		if len(raw) <= size {
			t.Fatalf("large tool payload len = %d, want > %d", len(raw), size)
		}
		if !bytes.Contains(raw, []byte(`"tool_calls"`)) || !bytes.Contains(raw, []byte("data: [DONE]")) {
			t.Fatalf("large tool call missing expected markers")
		}
	})

	t.Run("drip_byte_by_byte_crlf_emoji", func(t *testing.T) {
		b := NewSimBackend(SimKnobs{
			ModelName:      "drip-model",
			TokensPerResp:  2,
			DripByteByByte: true,
		})
		defer b.Close()

		resp := doReq(t, t.Context(), b.Server.Client(), http.MethodPost, b.URL()+"/v1/chat/completions", map[string]string{
			"X-Test-Req-ID": "d1",
		}, `{"model":"drip-model","stream":true}`)
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read drip stream: %v", err)
		}
		s := string(raw)
		if !strings.Contains(s, "\r\n\r\n") {
			t.Fatalf("drip mode missing CRLF frame delimiters")
		}
		if !strings.Contains(s, "req-d1-tok-00 🚀") || !strings.Contains(s, "data: [DONE]\r\n\r\n") {
			t.Fatalf("drip mode missing emoji token or DONE:\n%s", s)
		}
	})

	t.Run("hijack_close_after_token", func(t *testing.T) {
		b := NewSimBackend(SimKnobs{
			ModelName:             "hijack-model",
			TokensPerResp:         5,
			HijackCloseAfterToken: 2,
		})
		defer b.Close()

		resp := doReq(t, t.Context(), b.Server.Client(), http.MethodPost, b.URL()+"/v1/chat/completions", map[string]string{
			"X-Test-Req-ID": "h1",
		}, `{"model":"hijack-model","stream":true}`)
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		s := string(raw)
		if !strings.Contains(s, "req-h1-tok-00") || !strings.Contains(s, "req-h1-tok-01") {
			t.Fatalf("expected first 2 tokens before hijack close, got:\n%s", s)
		}
		if strings.Contains(s, "req-h1-tok-02") || strings.Contains(s, "[DONE]") {
			t.Fatalf("unexpected data after hijack close:\n%s", s)
		}
	})
}

func TestSimBackend_ZeroGoroutineLeakOnCloseUnderRace(t *testing.T) {
	// Warm up runtime and settle baseline goroutines.
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	baseGoroutines := runtime.NumGoroutine()

	stallEntered := make(chan struct{}, 4)
	tokenGate := make(chan struct{})

	b := NewSimBackend(SimKnobs{
		NodeID:                "leak-check-node",
		ModelName:             "leak-model",
		StallBeforeFirstToken: true,
		EmitKeepaliveComment:  true,
		StallEnteredCh:        stallEntered,
		TokenGate:             tokenGate,
	})

	// Launch 4 concurrent clients that will block on TokenGate / StallBeforeFirstToken.
	var wg sync.WaitGroup
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.URL()+"/v1/chat/completions", strings.NewReader(`{"model":"leak-model","stream":true}`))
			if err != nil {
				return
			}
			resp, err := b.Server.Client().Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			_, _ = io.Copy(io.Discard, resp.Body)
		}()
	}

	// Wait until all 4 requests are active on the server.
	deadline := time.Now().Add(2 * time.Second)
	for b.ActiveRequests.Load() < 4 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := b.MaxConcurrentSeen.Load(); got < 4 {
		t.Fatalf("MaxConcurrentSeen = %d, want >= 4", got)
	}

	// Release gate so requests enter StallBeforeFirstToken, then cancel + Close().
	close(tokenGate)
	select {
	case <-stallEntered:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for stall entry")
	}

	cancel()
	b.Close()
	wg.Wait()

	// Wait briefly for server & client transport goroutines to exit cleanly.
	settleDeadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(settleDeadline) {
		if b.ActiveRequests.Load() == 0 && runtime.NumGoroutine() <= baseGoroutines+4 {
			break
		}
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
	}

	if got := b.ActiveRequests.Load(); got != 0 {
		t.Fatalf("ActiveRequests after Close = %d, want 0", got)
	}
	if got := runtime.NumGoroutine(); got > baseGoroutines+4 {
		t.Fatalf("goroutine leak detected: base=%d, after=%d", baseGoroutines, got)
	}
}

func TestSimBackend_StreamingCompletionsSingleTokenAndUnbufferedStall(t *testing.T) {
	t.Run("streaming_completions_and_max_tokens_cap", func(t *testing.T) {
		b := NewSimBackend(SimKnobs{
			ModelName:     "comp-stream-model",
			TokensPerResp: 6,
		})
		defer b.Close()

		resp := doReq(t, t.Context(), b.Server.Client(), http.MethodPost, b.URL()+"/v1/completions", map[string]string{
			"X-Test-Req-ID": "req-single",
		}, `{"model":"comp-stream-model","stream":true,"max_tokens":1,"prompt":"ping"}`)
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read streaming completions: %v", err)
		}
		body := string(raw)
		if !strings.Contains(body, `"text":"req-single-tok-00"`) {
			t.Fatalf("missing token 0:\n%s", body)
		}
		if strings.Contains(body, "req-single-tok-01") {
			t.Fatalf("max_tokens=1 emitted extra token:\n%s", body)
		}
		if !strings.Contains(body, `"finish_reason":"stop"`) || !strings.Contains(body, "data: [DONE]") {
			t.Fatalf("missing immediate finish_reason or DONE:\n%s", body)
		}
	})

	t.Run("unbuffered_stall_entered_and_async_wait_for_scrapes", func(t *testing.T) {
		stallEntered := make(chan struct{})
		b := NewSimBackend(SimKnobs{
			ModelName:             "stall-first-model",
			StallBeforeFirstToken: true,
			EmitKeepaliveComment:  true,
			StallEnteredCh:        stallEntered,
		})

		waitDone := make(chan bool, 1)
		go func() {
			waitDone <- b.WaitForScrapes(2, 2*time.Second)
		}()

		for range 2 {
			mResp := doReq(t, t.Context(), b.Server.Client(), http.MethodGet, b.URL()+"/metrics", nil, "")
			_, _ = io.Copy(io.Discard, mResp.Body)
			mResp.Body.Close()
		}
		if !<-waitDone {
			t.Fatal("WaitForScrapes(2) returned false")
		}
		if b.WaitForScrapes(99, 10*time.Millisecond) {
			t.Fatal("WaitForScrapes(99) unexpectedly returned true")
		}

		// Start stalled stream without cancelling client context first; b.Close() must unblock it promptly.
		reqDone := make(chan struct{})
		go func() {
			defer close(reqDone)
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, b.URL()+"/v1/chat/completions", strings.NewReader(`{"model":"stall-first-model","stream":true}`))
			if err != nil {
				return
			}
			resp, err := b.Server.Client().Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			_, _ = io.Copy(io.Discard, resp.Body)
		}()

		select {
		case <-stallEntered:
		case <-time.After(2 * time.Second):
			t.Fatal("unbuffered StallEnteredCh was not signaled")
		}

		b.Close()

		select {
		case <-reqDone:
		case <-time.After(2 * time.Second):
			t.Fatal("client request did not exit after SimBackend.Close()")
		}
	})
}
