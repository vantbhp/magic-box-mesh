// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

func makeV015ValidConfig(endpoint string, scrapeIntervalMs, scrapeTimeoutMs, staleAfterMs, respHeaderMs, sliceTTFTMs int) *planner.MeshConfig {
	cfg := &planner.MeshConfig{
		APIVersion: planner.CanonicalAPIVersion,
		Kind:       planner.CanonicalKind,
		Metadata: planner.MetadataConfig{
			Name:        "v015-gate1-mesh",
			ClusterID:   "v015-cluster-01",
			Environment: "gate1_mock",
		},
		Network: planner.NetworkConfig{
			Mode:               planner.NetworkLoopbackMock,
			ListenDataPlane:    "127.0.0.1:8080",
			ListenAdmin:        "127.0.0.1:9090",
			RequirePrivateBind: planner.BoolPtr(true),
			AllowedCIDRs:       []string{"127.0.0.0/8"},
		},
		Routing: planner.RoutingConfig{
			Algorithm:                       "composite_kv_queue_cost",
			Weights:                         planner.ScoreWeights{WCache: 0.35, WQueue: 0.55, WCost: 0.10},
			UpstreamConnectTimeoutMs:        1000,
			UpstreamResponseHeaderTimeoutMs: respHeaderMs,
			DownstreamWriteTimeoutMs:        5000,
			ShutdownDrainTimeoutMs:          3000,
			MaxPreFirstByteRetries:          planner.IntPtr(0),
			Normalization: planner.NormalizationConfig{
				PrefixBlockBytes:    128,
				PrefixMaxBlocks:     64,
				PrefixMinBlocks:     1,
				PrefixCacheCapacity: 256,
				PrefixCacheTTLSec:   60,
				MaxQueueRef:         16,
				KVSoftCap:           0.80,
				KVHardCap:           0.95,
			},
		},
		Telemetry: planner.TelemetryConfig{
			Enabled:          planner.BoolPtr(true),
			ScrapeIntervalMs: scrapeIntervalMs,
			ScrapeTimeoutMs:  scrapeTimeoutMs,
			StaleAfterMs:     staleAfterMs,
			ConcurrencyLimit: 4,
		},
		CircuitBreaker: planner.CircuitBreakerConfig{
			Enabled:                 planner.BoolPtr(true),
			TTFTTimeoutMs:           5000,
			MaxTBTStallMs:           2000,
			ConsecutiveStallsToTrip: 3,
			Consecutive5xxToTrip:    3,
			OpenCooldownMs:          5000,
			MaxCooldownMs:           15000,
			HalfOpenProbe:           planner.HalfOpenProbeConfig{Enabled: planner.BoolPtr(false)},
			EjectScope:              "slice",
			NoHealthyBackendsMode:   "fail_closed",
		},
		FabricDomains: []planner.FabricDomainConfig{{
			DomainID:         "fabric-a100",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvlink_3",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"node-a100"},
		}},
		Nodes: []planner.NodeConfig{{
			NodeID:          "node-a100",
			DisplayName:     "A100 80G Node",
			Provider:        "bare_metal",
			Region:          "local",
			Vendor:          planner.VendorNVIDIA,
			SKU:             "A100_SXM4_80G",
			Arch:            "sm_80",
			DeviceCount:     1,
			HBMGiBPerDevice: 79.25,
			FabricDomainID:  "fabric-a100",
			Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorCUDA},
			Cost:            planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		}},
		Pools: []planner.PoolConfig{{
			PoolID:             "pool-a100",
			ModelID:            "v015-model",
			UpstreamModelID:    "v015-model",
			Role:               "workhorse",
			SLATier:            planner.SLAStandard,
			Vendor:             planner.VendorNVIDIA,
			FabricDomainID:     "fabric-a100",
			WeightDType:        planner.QuantBF16,
			RequireNativeQuant: true,
			Engine:             "sglang",
			PatchMode:          planner.PatchVanilla,
			CostTier:           planner.CostWorkhorse,
			Priority:           10,
			Slices: []planner.SliceConfig{{
				SliceID:          "sl-a100",
				NodeID:           "node-a100",
				Endpoint:         endpoint,
				HealthPath:       "/health",
				MetricsPath:      "/metrics",
				TelemetryAdapter: planner.AdapterSGLang,
				HBMBudgetGiB:     75.0,
				MaxContextTokens: 32768,
				TTFTTimeoutMs:    sliceTTFTMs,
				Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
				HardwareSlice:    planner.HardwareSliceConfig{Kind: "nvidia_exclusive", GPUIndices: []int{0}},
			}},
		}},
		Models: []planner.ModelConfig{{
			ModelID:        "v015-model",
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-a100"},
			APIProtocols:   []string{"openai_chat"},
		}},
	}
	planner.ApplyDefaults(cfg)
	return cfg
}

func TestV015_RouterReloadHotReconfiguresLiveScraper(t *testing.T) {
	slowMetricsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(120 * time.Millisecond):
		case <-r.Context().Done():
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		_, _ = w.Write([]byte("sglang:num_running_reqs 1\nsglang:num_queue_reqs 0\nsglang:token_usage 0.25\n"))
	}))
	defer slowMetricsSrv.Close()

	// Tight timeout (50ms) against 120ms slow metrics server -> scrape_ok=false initially.
	cfgTight := makeV015ValidConfig(slowMetricsSrv.URL, 250, 50, 750, 5000, 5000)
	if vs := planner.Validate(cfgTight); len(vs) > 0 {
		for _, v := range vs {
			if v.Severity == planner.SeverityError {
				t.Fatalf("cfgTight invalid: %+v", v)
			}
		}
	}

	sc := telemetry.NewScraper(cfgTight.Telemetry, cfgTight.Pools)
	defer func() { _ = sc.Close() }()

	rt, err := NewRouter(Dependencies{
		Config:  cfgTight,
		Metrics: sc,
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	sc.Start(ctx)
	rt.Start(ctx)
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	adminSrv := httptest.NewServer(rt.AdminHandler())
	defer adminSrv.Close()

	fetchSliceScrapeOK := func() (seq uint64, ok bool) {
		t.Helper()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminSrv.URL+"/admin/v1/state", nil)
		resp, reqErr := adminSrv.Client().Do(req)
		if reqErr != nil {
			t.Fatalf("GET /admin/v1/state: %v", reqErr)
		}
		defer func() { _ = resp.Body.Close() }()
		var payload struct {
			Slices map[string]telemetry.SliceMetricsSnapshot `json:"slices"`
		}
		if decErr := json.NewDecoder(resp.Body).Decode(&payload); decErr != nil {
			t.Fatalf("decode state: %v", decErr)
		}
		sl := payload.Slices["sl-a100"]
		return sl.ScrapeSeq, sl.ScrapeOK
	}

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		seq, ok := fetchSliceScrapeOK()
		if seq > 0 && !ok {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	seqBefore, okBefore := fetchSliceScrapeOK()
	if seqBefore == 0 || okBefore {
		t.Fatalf("expected scrape_ok=false before reload, got seq=%d scrape_ok=%t", seqBefore, okBefore)
	}

	// Reload via router.Reload() with relaxed 500ms timeout / 600ms interval -> scrape_ok flips false -> true live!
	cfgRelaxed := makeV015ValidConfig(slowMetricsSrv.URL, 600, 500, 1800, 5000, 5000)
	if reloadErr := rt.Reload(cfgRelaxed); reloadErr != nil {
		t.Fatalf("Reload(cfgRelaxed): %v", reloadErr)
	}

	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		seq, ok := fetchSliceScrapeOK()
		if seq > seqBefore && ok {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	seqAfter, okAfter := fetchSliceScrapeOK()
	t.Fatalf("expected scrape_ok=true after hot reload without restart, got seq=%d scrape_ok=%t", seqAfter, okAfter)
}

func TestV015_ResponseHeaderTimeoutSyncForServerlessColdStart(t *testing.T) {
	t.Run("cap_at_300s_upper_bound", func(t *testing.T) {
		cfg := makeV015ValidConfig("http://127.0.0.1:18080", 500, 300, 1500, 15000, 500000)
		if got := effectiveResponseHeaderTimeout(cfg); got != 300*time.Second {
			t.Fatalf("effectiveResponseHeaderTimeout = %v, want 300s cap", got)
		}
	})

	t.Run("slice_ttft_2000ms_overrides_200ms_global_header_timeout_for_400ms_cold_start", func(t *testing.T) {
		coldStartSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-time.After(400 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"id":"cold-ok","choices":[{"index":0,"message":{"role":"assistant","content":"warmed"},"finish_reason":"stop"}]}`))
		}))
		defer coldStartSrv.Close()

		// Global upstream_response_header_timeout_ms=200ms is smaller than 400ms header delay,
		// while slice ttft_timeout_ms=2000ms lifts the transport ResponseHeaderTimeout to 2000ms.
		cfg := makeV015ValidConfig(coldStartSrv.URL, 500, 300, 1500, 200, 2000)
		cfg.Telemetry.Enabled = planner.BoolPtr(false)
		cfg.Pools[0].Slices[0].TelemetryAdapter = planner.AdapterPassiveOnly

		rt, err := NewRouter(Dependencies{Config: cfg})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"v015-model","stream":false,"messages":[{"role":"user","content":"wake gpu"}]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, doErr := dataSrv.Client().Do(req)
		if doErr != nil {
			t.Fatalf("POST failed: %v", doErr)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "warmed") {
			t.Fatalf("cold-start request failed: status=%d body=%s", resp.StatusCode, string(body))
		}
	})

	t.Run("fast_slice_still_trips_its_own_ttft_when_sibling_slice_is_120s", func(t *testing.T) {
		stalledFastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-time.After(2 * time.Second):
			case <-r.Context().Done():
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer stalledFastSrv.Close()

		cfg := makeV015ValidConfig(stalledFastSrv.URL, 500, 300, 1500, 15000, 150)
		cfg.Telemetry.Enabled = planner.BoolPtr(false)
		cfg.Pools[0].Slices[0].TelemetryAdapter = planner.AdapterPassiveOnly
		// Add a second pool/slice with 120s serverless cold-start timeout to lift shared Transport timeout to 120s.
		cfg.Pools = append(cfg.Pools, planner.PoolConfig{
			PoolID: "pool-serverless", ModelID: "v015-model", UpstreamModelID: "v015-model",
			Role: "serverless", SLATier: planner.SLABatch, Vendor: planner.VendorNVIDIA,
			FabricDomainID: "fabric-a100", WeightDType: planner.QuantBF16, RequireNativeQuant: true,
			Engine: "sglang", PatchMode: planner.PatchVanilla, CostTier: planner.CostFlagship, Priority: 90,
			Slices: []planner.SliceConfig{{
				SliceID: "sl-serverless", NodeID: "node-a100", Endpoint: "http://127.0.0.1:19999",
				TelemetryAdapter: planner.AdapterPassiveOnly, HBMBudgetGiB: 10.0, MaxContextTokens: 8192,
				TTFTTimeoutMs: 120000,
			}},
		})
		cfg.Routing.Algorithm = "strict_priority"
		cfg.Routing.Normalization.EpsilonTieBand = planner.Float64Ptr(0.0)
		if got := effectiveResponseHeaderTimeout(cfg); got != 120*time.Second {
			t.Fatalf("effectiveResponseHeaderTimeout = %v, want 120s", got)
		}

		rt, err := NewRouter(Dependencies{Config: cfg})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		start := time.Now()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"v015-model","stream":false,"messages":[{"role":"user","content":"fast"}]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, doErr := dataSrv.Client().Do(req)
		if doErr != nil {
			t.Fatalf("POST failed: %v", doErr)
		}
		_ = resp.Body.Close()
		elapsed := time.Since(start)
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("expected 503 after fast slice TTFT timeout, got %d", resp.StatusCode)
		}
		if elapsed > 1200*time.Millisecond {
			t.Fatalf("fast slice waited %v instead of tripping near its 150ms TTFT budget", elapsed)
		}
	})

	t.Run("reload_raises_response_header_timeout_without_breaking_active_stream", func(t *testing.T) {
		streamStarted := make(chan struct{})
		releaseStream := make(chan struct{})
		var reqNum atomic.Int32

		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := reqNum.Add(1)
			if n == 1 {
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				fl, _ := w.(http.Flusher)
				_, _ = fmt.Fprint(w, "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"part1\"},\"finish_reason\":null}]}\n\n")
				if fl != nil {
					fl.Flush()
				}
				close(streamStarted)
				select {
				case <-releaseStream:
				case <-r.Context().Done():
					return
				}
				_, _ = fmt.Fprint(w, "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"part2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				if fl != nil {
					fl.Flush()
				}
				return
			}
			// Request 2 delays headers by 350ms (would fail under initial 150ms timeout, succeeds after reload to 2000ms).
			select {
			case <-time.After(350 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"id":"s2","choices":[{"index":0,"message":{"role":"assistant","content":"reloaded_ok"},"finish_reason":"stop"}]}`))
		}))
		defer backend.Close()

		cfgInit := makeV015ValidConfig(backend.URL, 500, 300, 1500, 150, 0)
		cfgInit.Telemetry.Enabled = planner.BoolPtr(false)
		cfgInit.Pools[0].Slices[0].TelemetryAdapter = planner.AdapterPassiveOnly
		cfgInit.CircuitBreaker.TTFTTimeoutMs = 5000

		rt, err := NewRouter(Dependencies{Config: cfgInit})
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close() }()
		rt.MarkReady()

		dataSrv := httptest.NewServer(rt.DataHandler())
		defer dataSrv.Close()

		var wg sync.WaitGroup
		streamBodyCh := make(chan string, 1)
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
				strings.NewReader(`{"model":"v015-model","stream":true,"messages":[{"role":"user","content":"stream"}]}`))
			req.Header.Set("Content-Type", "application/json")
			resp, doErr := dataSrv.Client().Do(req)
			if doErr != nil {
				streamBodyCh <- "ERR:" + doErr.Error()
				return
			}
			raw, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			streamBodyCh <- string(raw)
		}()

		<-streamStarted

		// Reload raising slice ttft_timeout_ms to 2000ms while SSE stream 1 is active!
		cfgReloaded := makeV015ValidConfig(backend.URL, 500, 300, 1500, 150, 2000)
		cfgReloaded.Telemetry.Enabled = planner.BoolPtr(false)
		cfgReloaded.Pools[0].Slices[0].TelemetryAdapter = planner.AdapterPassiveOnly
		if reloadErr := rt.Reload(cfgReloaded); reloadErr != nil {
			close(releaseStream)
			t.Fatalf("Reload: %v", reloadErr)
		}

		// Request 2 immediately uses the new 2000ms transport ResponseHeaderTimeout and succeeds after 350ms header delay.
		req2, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"v015-model","stream":false,"messages":[{"role":"user","content":"cold"}]}`))
		req2.Header.Set("Content-Type", "application/json")
		resp2, doErr := dataSrv.Client().Do(req2)
		if doErr != nil {
			close(releaseStream)
			t.Fatalf("req2 failed: %v", doErr)
		}
		body2, _ := io.ReadAll(resp2.Body)
		_ = resp2.Body.Close()
		if resp2.StatusCode != http.StatusOK || !strings.Contains(string(body2), "reloaded_ok") {
			close(releaseStream)
			t.Fatalf("req2 after reload failed: status=%d body=%s", resp2.StatusCode, string(body2))
		}

		close(releaseStream)
		body1 := <-streamBodyCh
		wg.Wait()
		if !strings.Contains(body1, "part1") || !strings.Contains(body1, "part2") || !strings.Contains(body1, "[DONE]") {
			t.Fatalf("active stream 1 interrupted by transport reload: %q", body1)
		}
	})
}

func makeSelfSignedTLSCert(t *testing.T, dnsName string) (tls.Certificate, *x509.CertPool) {
	t.Helper()
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("GenerateKey: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: dnsName},
		DNSNames:     []string{dnsName},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		t.Fatalf("CreateCertificate: %v", err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("ParseCertificate: %v", err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(cert)
	return tls.Certificate{
		Certificate: [][]byte{der},
		PrivateKey:  priv,
		Leaf:        cert,
	}, pool
}

func TestV015_RouterSafeDialerDNSRebindingAndTLSSNIPreservation(t *testing.T) {
	const egressHost = "egress.example.com"
	tlsCert, rootPool := makeSelfSignedTLSCert(t, egressHost)

	var seenSNI atomic.Value
	tlsSrv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS != nil {
			seenSNI.Store(r.TLS.ServerName)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"sni-ok","choices":[{"index":0,"message":{"role":"assistant","content":"egress_verified"},"finish_reason":"stop"}]}`))
	}))
	tlsSrv.TLS = &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{tlsCert},
	}
	tlsSrv.StartTLS()
	defer tlsSrv.Close()

	_, port, err := net.SplitHostPort(tlsSrv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("SplitHostPort: %v", err)
	}
	egressEndpoint := fmt.Sprintf("https://%s:%s", egressHost, port)

	var resolvedIP atomic.Value
	resolvedIP.Store("169.254.169.254")

	cfg := makeV015ValidConfig(egressEndpoint, 500, 300, 1500, 5000, 5000)
	cfg.Telemetry.Enabled = planner.BoolPtr(false)
	cfg.Pools[0].Slices[0].TelemetryAdapter = planner.AdapterPassiveOnly
	cfg.Network.AllowedEgressDomains = []string{egressHost}
	cfg.Network.AllowedCIDRs = []string{"127.0.0.0/8"}

	if vs := planner.Validate(cfg); len(vs) > 0 {
		for _, v := range vs {
			if v.Severity == planner.SeverityError {
				t.Fatalf("egress config failed Validate: %+v", v)
			}
		}
	}

	rt, err := NewRouter(Dependencies{
		Config: cfg,
		// Pass TLS trust pool ONLY (DialContext left nil so router attaches SafeDialContext!).
		Transport: &http.Transport{
			TLSClientConfig: &tls.Config{
				MinVersion: tls.VersionTLS12,
				RootCAs:    rootPool,
			},
		},
		LookupIPAddr: func(_ context.Context, _ string) ([]net.IPAddr, error) {
			ipStr, _ := resolvedIP.Load().(string)
			return []net.IPAddr{{IP: net.ParseIP(ipStr)}}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	defer func() { _ = rt.Close() }()
	rt.MarkReady()

	dataSrv := httptest.NewServer(rt.DataHandler())
	defer dataSrv.Close()

	postInfer := func() (int, string) {
		t.Helper()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, dataSrv.URL+"/v1/chat/completions",
			bytes.NewReader([]byte(`{"model":"v015-model","stream":false,"messages":[{"role":"user","content":"ping"}]}`)))
		req.Header.Set("Content-Type", "application/json")
		resp, doErr := dataSrv.Client().Do(req)
		if doErr != nil {
			t.Fatalf("POST inference: %v", doErr)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode, string(raw)
	}

	// 1. DNS resolves to AWS/cloud IMDS 169.254.169.254 -> MUST fail closed with 503!
	if code, body := postInfer(); code != http.StatusServiceUnavailable {
		t.Fatalf("IMDS DNS rebinding must fail closed with 503, got %d (%s)", code, body)
	}

	// 2. DNS resolves to public IP outside allowed_cidrs (127.0.0.0/8) -> MUST fail closed with 503!
	resolvedIP.Store("203.0.113.42")
	if code, body := postInfer(); code != http.StatusServiceUnavailable {
		t.Fatalf("IP outside allowed_cidrs must fail closed with 503, got %d (%s)", code, body)
	}

	// 3. DNS resolves to verified 127.0.0.1 inside allowed_cidrs -> dials 127.0.0.1 directly while preserving TLS SNI!
	resolvedIP.Store("127.0.0.1")
	code, body := postInfer()
	if code != http.StatusOK || !strings.Contains(body, "egress_verified") {
		t.Fatalf("verified egress IP failed: status=%d body=%s", code, body)
	}
	if sni, _ := seenSNI.Load().(string); sni != egressHost {
		t.Fatalf("TLS SNI ServerName = %q, want %q", sni, egressHost)
	}
}
