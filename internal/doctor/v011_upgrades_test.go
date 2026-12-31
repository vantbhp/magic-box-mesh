// SPDX-License-Identifier: Apache-2.0

package doctor_test

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/doctor"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestDoctor_Check07InvokesParsePrometheusStreamAndRejectsZeroSeries(t *testing.T) {
	fullEnv := func(key string) (string, bool) {
		return "test-runtime-value", true
	}

	t.Run("zero_matched_series_fails_MESH_DOC_07", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				w.WriteHeader(http.StatusOK)
			case "/metrics":
				w.Header().Set("Content-Type", "text/plain; version=0.0.4")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("go_goroutines 42\nprocess_open_fds 12\n"))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		cfg := validLoopbackConfig(t, srv.URL, planner.AdapterSGLang)
		report, err := doctor.Run(t.Context(), cfg, doctor.Options{
			ProbeTimeout: 2 * time.Second,
			EnvLookup:    fullEnv,
		})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		mCheck := checkByID(t, report, doctor.CheckIDSliceMetrics)
		if mCheck.Status != doctor.StatusFail || !strings.Contains(mCheck.Detail, "matched 0") {
			t.Fatalf("MESH-DOC-07 = %s (%q), want FAIL mentioning matched 0 series", mCheck.Status, mCheck.Detail)
		}
	})

	t.Run("nki_gateway_prometheus_matched_series_passes_MESH_DOC_07", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				w.WriteHeader(http.StatusOK)
			case "/metrics":
				w.Header().Set("Content-Type", "text/plain; version=0.0.4")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(
					"nki_box_inflight_requests{model_name=\"flamo-deepseek-750b\"} 2\n" +
						"nki_box_queue_depth{model_name=\"flamo-deepseek-750b\"} 1\n" +
						"nki_box_kv_cache_utilization{model_name=\"flamo-deepseek-750b\"} 0.35\n" +
						"nki_box_prefix_cache_hit_rate{model_name=\"flamo-deepseek-750b\"} 0.80\n",
				))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		cfg := validLoopbackConfig(t, srv.URL, planner.AdapterNKIGateway)
		report, err := doctor.Run(t.Context(), cfg, doctor.Options{
			ProbeTimeout: 2 * time.Second,
			EnvLookup:    fullEnv,
		})
		if err != nil {
			t.Fatalf("doctor.Run error: %v", err)
		}
		mCheck := checkByID(t, report, doctor.CheckIDSliceMetrics)
		if mCheck.Status != doctor.StatusPass {
			t.Fatalf("MESH-DOC-07 = %s (%q), want PASS for valid nki_box_* metrics", mCheck.Status, mCheck.Detail)
		}
	})
}
