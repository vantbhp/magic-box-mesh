// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestCLI_ServeWarmupReadinessGateAndHealthcheckBearer(t *testing.T) {
	t.Run("warmup_0_healthy_slices_stays_503_until_background_scrape_succeeds", func(t *testing.T) {
		var metricsHealthy atomic.Bool
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/metrics" {
				if !metricsHealthy.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				w.Header().Set("Content-Type", "text/plain; version=0.0.4")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("sglang:num_running_reqs 1\nsglang:num_queue_reqs 0\nsglang:token_usage 0.25\n"))
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		cfgPath := writeLoopbackTestMeshYAML(t, t.TempDir(), srv.URL, "127.0.0.1:18080", "127.0.0.1:19090", true, false)

		serveCtx, cancelServe := context.WithCancel(t.Context())
		defer cancelServe()

		type boundAddrs struct {
			dataAddr  string
			adminAddr string
		}
		readyCh := make(chan boundAddrs, 1)
		doneCh := make(chan int, 1)

		var stdout, stderr bytes.Buffer
		go func() {
			code := runServe(
				serveCtx,
				[]string{
					cfgPath,
					"--listen", "127.0.0.1:0",
					"--admin-listen", "127.0.0.1:0",
					"--log-format", "json",
				},
				&stdout,
				&stderr,
				&serveHooks{
					onReady: func(dataAddr, adminAddr string) {
						readyCh <- boundAddrs{dataAddr: dataAddr, adminAddr: adminAddr}
					},
				},
			)
			doneCh <- code
		}()

		var addrs boundAddrs
		select {
		case addrs = <-readyCh:
		case code := <-doneCh:
			t.Fatalf("serve exited early with code %d (stderr=%s)", code, stderr.String())
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for serve listener binding")
		}

		client := &http.Client{Timeout: 2 * time.Second}
		getStatus := func(url string) int {
			t.Helper()
			req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, url, nil)
			if err != nil {
				t.Fatalf("NewRequestWithContext: %v", err)
			}
			resp, err := client.Do(req)
			if err != nil {
				t.Fatalf("GET %s failed: %v", url, err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			return resp.StatusCode
		}

		// With 0 healthy slices during warmup, /readyz MUST stay 503 (LOADING).
		if st := getStatus("http://" + addrs.adminAddr + "/readyz"); st != http.StatusServiceUnavailable {
			t.Fatalf("/readyz with 0 healthy warmup slices = %d, want 503", st)
		}

		// Flip upstream metrics healthy -> background scraper MUST transition router to 200 STEADY.
		metricsHealthy.Store(true)
		deadline := time.Now().Add(4 * time.Second)
		ready := false
		for time.Now().Before(deadline) {
			if getStatus("http://"+addrs.adminAddr+"/readyz") == http.StatusOK {
				ready = true
				break
			}
			time.Sleep(50 * time.Millisecond)
		}
		if !ready {
			t.Fatalf("/readyz never transitioned to 200 after upstream metrics became healthy")
		}

		cancelServe()
		select {
		case code := <-doneCh:
			if code != exitOK {
				t.Fatalf("serve shutdown exit = %d, want 0 (stderr=%s)", code, stderr.String())
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for serve graceful shutdown")
		}
	})

	t.Run("healthcheck_bearer_env_sends_authorization_header", func(t *testing.T) {
		const envName = "MBM_HC_BEARER_TEST"
		t.Setenv(envName, "hc-secret-token")

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer hc-secret-token" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		codeNoAuth, _, _ := runCLI(t.Context(), "healthcheck", "--url", srv.URL+"/health", "--timeout", "2s")
		if codeNoAuth == exitOK {
			t.Fatalf("healthcheck without --bearer-env unexpectedly succeeded against auth-protected endpoint")
		}

		codeAuth, _, errOut := runCLI(t.Context(), "healthcheck", "--url", srv.URL+"/health", "--bearer-env", envName, "--timeout", "2s")
		if codeAuth != exitOK {
			t.Fatalf("healthcheck with --bearer-env exit = %d, want 0 (stderr=%s)", codeAuth, errOut)
		}
	})
}
