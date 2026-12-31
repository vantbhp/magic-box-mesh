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
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestE2E_100StreamSSEIntegrity(t *testing.T) {
	const (
		modelID           = "e2e-sse100-70b"
		fullStreams       = 90
		cancelStreams     = 10
		totalStreams      = fullStreams + cancelStreams
		tokensPerResp     = 6
		tokenInterval     = 12 * time.Millisecond
		maxGoroutineDelta = 6
	)

	bSGLang := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-sglang",
		Vendor:        string(planner.VendorNVIDIA),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsSGLang,
		TokensPerResp: tokensPerResp,
		TokenInterval: tokenInterval,
	})
	bVLLM := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-vllm",
		Vendor:        string(planner.VendorAMD),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsVLLMV1,
		TokensPerResp: tokensPerResp,
		TokenInterval: tokenInterval,
	})
	bNeuron := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:        "node-neuron",
		Vendor:        string(planner.VendorAWSNeuron),
		ModelName:     modelID,
		MetricsMode:   testutil.MetricsVLLMNeuron,
		TokensPerResp: tokensPerResp,
		TokenInterval: tokenInterval,
	})

	cfg := baseLoopbackMeshConfig("e2e-sse-100")
	cfg.CircuitBreaker.TTFTTimeoutMs = 5000
	cfg.CircuitBreaker.MaxTBTStallMs = 2000
	cfg.CircuitBreaker.ConsecutiveStallsToTrip = 2

	cfg.FabricDomains = []planner.FabricDomainConfig{
		{
			DomainID:         "fabric-nv",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvswitch_4",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-sglang"},
		},
		{
			DomainID:         "fabric-amd",
			Vendor:           planner.VendorAMD,
			InterconnectKind: "xgmi_full_8",
			CollectiveStack:  "rccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-vllm"},
		},
		{
			DomainID:         "fabric-trn",
			Vendor:           planner.VendorAWSNeuron,
			InterconnectKind: "neuronlink_v3_torus_4x4",
			CollectiveStack:  "ncc_neuronlink",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-neuron"},
		},
	}
	cfg.Nodes = []planner.NodeConfig{
		makeLoopbackNode("node-sglang", planner.VendorNVIDIA, "H100_SXM", "sm_90", "fabric-nv", planner.HypervisorCUDA, planner.CostWorkhorse),
		makeLoopbackNode("node-vllm", planner.VendorAMD, "MI355X", "gfx950", "fabric-amd", planner.HypervisorROCm, planner.CostWorkhorse),
		makeLoopbackNode("node-neuron", planner.VendorAWSNeuron, "trn2.48xlarge", "trn2", "fabric-trn", planner.HypervisorNKI, planner.CostWorkhorse),
	}
	cfg.Pools = []planner.PoolConfig{
		{
			PoolID:          "pool-sglang",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "general",
			SLATier:         planner.SLAStandard,
			Vendor:          planner.VendorNVIDIA,
			FabricDomainID:  "fabric-nv",
			WeightDType:     planner.QuantFP8E4M3,
			Engine:          "sglang",
			PatchMode:       planner.PatchVanilla,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-sglang", "node-sglang", bSGLang.URL(), planner.AdapterSGLang, 16, false),
			},
		},
		{
			PoolID:          "pool-vllm",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "general",
			SLATier:         planner.SLAStandard,
			Vendor:          planner.VendorAMD,
			FabricDomainID:  "fabric-amd",
			WeightDType:     planner.QuantMXFP4,
			Engine:          "vllm",
			PatchMode:       planner.PatchVanilla,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-vllm", "node-vllm", bVLLM.URL(), planner.AdapterVLLM, 16, false),
			},
		},
		{
			PoolID:          "pool-neuron",
			ModelID:         modelID,
			UpstreamModelID: modelID,
			Role:            "general",
			SLATier:         planner.SLAStandard,
			Vendor:          planner.VendorAWSNeuron,
			FabricDomainID:  "fabric-trn",
			WeightDType:     planner.QuantBF16,
			Engine:          "vllm-neuron",
			PatchMode:       planner.PatchVanilla,
			CostTier:        planner.CostWorkhorse,
			Priority:        10,
			Slices: []planner.SliceConfig{
				makeLoopbackSlice("slice-neuron", "node-neuron", bNeuron.URL(), planner.AdapterVLLMNeuron, 16, false),
			},
		},
	}
	cfg.Models = []planner.ModelConfig{
		{
			ModelID:        modelID,
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-sglang", "pool-vllm", "pool-neuron"},
		},
	}

	backends := map[string]*testutil.SimBackend{
		"node-sglang": bSGLang,
		"node-vllm":   bVLLM,
		"node-neuron": bNeuron,
	}
	mesh := newE2EMesh(t, cfg, backends, []*testutil.SimBackend{bSGLang, bVLLM, bNeuron}, e2eMeshOptions{
		startScraper: true,
	})

	// Record baseline goroutine count after mesh and SimBackends are live.
	runtime.GC()
	baseGoroutines := runtime.NumGoroutine()

	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
	defer cancel()

	// Concurrent admin /metrics and /admin/v1/state poller to stress lock-free snapshots under -race.
	pollCtx, stopPoll := context.WithCancel(ctx)
	var (
		metricsPolls atomic.Int64
		statePolls   atomic.Int64
		pollErrMu    sync.Mutex
		pollErrs     []string
		pollWG       sync.WaitGroup
	)
	recordPollErr := func(msg string) {
		pollErrMu.Lock()
		pollErrs = append(pollErrs, msg)
		pollErrMu.Unlock()
	}

	pollWG.Add(1)
	go func() {
		defer pollWG.Done()
		ticker := time.NewTicker(15 * time.Millisecond)
		defer ticker.Stop()

		pollOnce := func() {
			mReq, reqErr := http.NewRequestWithContext(pollCtx, http.MethodGet, mesh.adminSrv.URL+"/metrics", nil)
			if reqErr == nil {
				mResp, doErr := mesh.client.Do(mReq)
				if doErr == nil {
					body, _ := io.ReadAll(io.LimitReader(mResp.Body, 256<<10))
					_ = mResp.Body.Close()
					if mResp.StatusCode != http.StatusOK || !strings.Contains(string(body), "magic_box_mesh_requests_total") {
						recordPollErr(fmt.Sprintf("/metrics status=%d", mResp.StatusCode))
					} else {
						metricsPolls.Add(1)
					}
				} else if pollCtx.Err() == nil {
					recordPollErr(fmt.Sprintf("/metrics err=%v", doErr))
				}
			}

			sReq, reqErr := http.NewRequestWithContext(pollCtx, http.MethodGet, mesh.adminSrv.URL+"/admin/v1/state", nil)
			if reqErr == nil {
				sResp, doErr := mesh.client.Do(sReq)
				if doErr == nil {
					body, _ := io.ReadAll(io.LimitReader(sResp.Body, 256<<10))
					_ = sResp.Body.Close()
					var parsed map[string]any
					if sResp.StatusCode != http.StatusOK || json.Unmarshal(body, &parsed) != nil {
						recordPollErr(fmt.Sprintf("/admin/v1/state status=%d", sResp.StatusCode))
					} else {
						statePolls.Add(1)
					}
				} else if pollCtx.Err() == nil {
					recordPollErr(fmt.Sprintf("/admin/v1/state err=%v", doErr))
				}
			}
		}

		pollOnce()
		for {
			select {
			case <-pollCtx.Done():
				return
			case <-ticker.C:
				pollOnce()
			}
		}
	}()

	// Launch 100 concurrent SSE streams (90 full + 10 mid-flight client cancels).
	startCh := make(chan struct{})
	errCh := make(chan string, totalStreams)
	var wg sync.WaitGroup

	for i := range totalStreams {
		wg.Add(1)
		isCancelStream := i >= fullStreams
		reqTag := fmt.Sprintf("req-%03d", i)
		reqBody := buildChatRequestBody(
			t,
			modelID,
			"Concurrent SSE integrity test prompt",
			fmt.Sprintf("Stream payload for %s", reqTag),
			nil,
			true,
			0,
		)

		go func(tag string, body []byte, cancelMidFlight bool) {
			defer wg.Done()
			<-startCh

			if !cancelMidFlight {
				res, reqErr := doChatSSE(ctx, mesh.client, mesh.dataSrv.URL, body, map[string]string{
					"X-Test-Req-ID": tag,
				})
				if reqErr != nil {
					errCh <- fmt.Sprintf("%s: request error: %v", tag, reqErr)
					return
				}
				if res.StatusCode != http.StatusOK {
					errCh <- fmt.Sprintf("%s: status=%d want 200 (body=%s)", tag, res.StatusCode, res.RawBody)
					return
				}
				if !strings.Contains(res.ContentType, "text/event-stream") {
					errCh <- fmt.Sprintf("%s: content-type=%q want text/event-stream", tag, res.ContentType)
					return
				}
				if !res.SawDone {
					errCh <- fmt.Sprintf("%s: missing [DONE] sentinel", tag)
					return
				}
				if len(res.ContentTokens) != tokensPerResp {
					errCh <- fmt.Sprintf("%s: got %d tokens, want %d (%v)", tag, len(res.ContentTokens), tokensPerResp, res.ContentTokens)
					return
				}
				for tokIdx := range tokensPerResp {
					want := fmt.Sprintf("%s-tok-%02d", tag, tokIdx)
					if res.ContentTokens[tokIdx] != want {
						errCh <- fmt.Sprintf("%s: token[%d]=%q want %q (cross-stream bleed or reorder)", tag, tokIdx, res.ContentTokens[tokIdx], want)
						return
					}
				}
				return
			}

			// Mid-flight cancel stream: read first semantic token chunk, then cancel immediately.
			streamCtx, streamCancel := context.WithCancel(ctx)
			defer streamCancel()

			req, reqErr := http.NewRequestWithContext(streamCtx, http.MethodPost, mesh.dataSrv.URL+"/v1/chat/completions", bytes.NewReader(body))
			if reqErr != nil {
				errCh <- fmt.Sprintf("%s: build cancel req: %v", tag, reqErr)
				return
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("X-Test-Req-ID", tag)

			resp, doErr := mesh.client.Do(req)
			if doErr != nil {
				errCh <- fmt.Sprintf("%s: do cancel req: %v", tag, doErr)
				return
			}
			defer func() {
				_ = resp.Body.Close()
			}()

			if resp.StatusCode != http.StatusOK {
				errCh <- fmt.Sprintf("%s: cancel stream status=%d want 200", tag, resp.StatusCode)
				return
			}

			reader := bufio.NewReaderSize(resp.Body, 16*1024)
			firstTokWant := tag + "-tok-00"
			sawFirst := false
			for {
				line, readErr := reader.ReadString('\n')
				if strings.HasPrefix(line, "data:") {
					payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
					if payload != "" && payload != "[DONE]" {
						var chunk chatSSEChunk
						if jErr := json.Unmarshal([]byte(payload), &chunk); jErr == nil && len(chunk.Choices) > 0 {
							tok := chunk.Choices[0].Delta.Content
							if tok != "" {
								if tok != firstTokWant {
									errCh <- fmt.Sprintf("%s: first token=%q want %q", tag, tok, firstTokWant)
									return
								}
								sawFirst = true
								streamCancel()
								return
							}
						}
					}
				}
				if readErr != nil {
					if !sawFirst && !errors.Is(readErr, context.Canceled) {
						errCh <- fmt.Sprintf("%s: read before first token: %v", tag, readErr)
					}
					return
				}
			}
		}(reqTag, reqBody, isCancelStream)
	}

	close(startCh)
	wg.Wait()
	close(errCh)

	stopPoll()
	pollWG.Wait()

	var streamErrs []string
	for msg := range errCh {
		streamErrs = append(streamErrs, msg)
	}
	if len(streamErrs) > 0 {
		t.Fatalf("100-stream SSE integrity failures (%d): %s", len(streamErrs), strings.Join(streamErrs[:min(len(streamErrs), 5)], "; "))
	}

	pollErrMu.Lock()
	if len(pollErrs) > 0 {
		t.Fatalf("concurrent admin polling errors (%d): %s", len(pollErrs), strings.Join(pollErrs[:min(len(pollErrs), 5)], "; "))
	}
	pollErrMu.Unlock()
	if metricsPolls.Load() == 0 || statePolls.Load() == 0 {
		t.Fatalf("expected concurrent admin polls > 0, got metrics=%d state=%d", metricsPolls.Load(), statePolls.Load())
	}

	// Wait for all in-flight counters across slices and backends to settle to 0.
	allSlices := []string{"slice-sglang", "slice-vllm", "slice-neuron"}
	settled := waitUntil(3*time.Second, 10*time.Millisecond, func() bool {
		for _, sid := range allSlices {
			if mesh.scraper.LocalInFlight(sid) != 0 {
				return false
			}
		}
		for _, b := range []*testutil.SimBackend{bSGLang, bVLLM, bNeuron} {
			if b.ActiveRequests.Load() != 0 {
				return false
			}
		}
		return mesh.router.Stats().ActiveStreams == 0
	})
	if !settled {
		t.Fatalf("in-flight counters did not settle to 0 (slices: sglang=%d vllm=%d neuron=%d, activeStreams=%d)",
			mesh.scraper.LocalInFlight("slice-sglang"),
			mesh.scraper.LocalInFlight("slice-vllm"),
			mesh.scraper.LocalInFlight("slice-neuron"),
			mesh.router.Stats().ActiveStreams)
	}

	// Assert 0 breaker trips across all 3 slices despite 10 client mid-flight cancellations.
	for _, sid := range allSlices {
		st, ok := mesh.breakers.Status(sid)
		if !ok {
			t.Fatalf("missing breaker status for %q", sid)
		}
		if st.State != breaker.StateClosed || st.TripCount != 0 || st.ConsecutiveZombies != 0 || st.WindowZombies != 0 {
			t.Fatalf("slice %q breaker penalized by client cancels: %+v", sid, st)
		}
	}

	// Cleanly close mesh and verify zero goroutine leaks (final <= base + 6).
	mesh.Close()

	finalGoroutines := runtime.NumGoroutine()
	noLeak := waitUntil(2500*time.Millisecond, 25*time.Millisecond, func() bool {
		runtime.Gosched()
		runtime.GC()
		finalGoroutines = runtime.NumGoroutine()
		return finalGoroutines <= baseGoroutines+maxGoroutineDelta
	})
	if !noLeak {
		t.Fatalf("goroutine leak after clean Close(): base=%d final=%d (max allowed=%d)",
			baseGoroutines, finalGoroutines, baseGoroutines+maxGoroutineDelta)
	}
}
