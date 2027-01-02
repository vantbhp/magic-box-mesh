// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestV013_TopOnceJSONAndInteractiveHotkeys(t *testing.T) {
	const testKey = "top-admin-secret-key"
	t.Setenv("TEST_TOP_ADMIN_KEY", testKey)

	var actionsMu sync.Mutex
	var recordedActions []string

	mockAdmin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Admin-API-Key") != testKey {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"code":"invalid_admin_api_key"}}`))
			return
		}
		if r.Method == http.MethodGet && r.URL.Path == "/admin/v1/state" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"mesh_name": "h100-vmotion-mesh",
				"cluster_id": "h100-01",
				"operational_state": "STEADY",
				"draining": false,
				"reload_count": 2,
				"stats": {
					"total_requests": 42,
					"active_streams": 3,
					"rejected_429": 5,
					"rejected_503": 1,
					"model_fallbacks": 2,
					"priority_shed_429": {"realtime": 0, "standard": 1, "batch": 4}
				},
				"prefix_cache_blocks": 128,
				"slices": {
					"sl-a": {"slice_id":"sl-a","local_in_flight":2,"local_prefill_tokens_in_flight":4096,"kv_usage":0.42,"has_kv_usage":true,"observed_ttft_ms":125.5,"observed_tbt_ms":14.2},
					"sl-b": {"slice_id":"sl-b","local_in_flight":0,"local_prefill_tokens_in_flight":0,"kv_usage":-1,"has_kv_usage":false}
				},
				"breakers": {
					"sl-a": {"slice_id":"sl-a","state":"CLOSED"},
					"sl-b": {"slice_id":"sl-b","state":"OPEN"}
				},
				"residency": {
					"sl-a": {"slice_id":"sl-a","state":"ACTIVE"},
					"sl-b": {"slice_id":"sl-b","state":"SLEEPING_L1","sleep_level":1}
				},
				"timestamp_utc": "2027-01-02T17:00:00Z"
			}`))
			return
		}

		actionsMu.Lock()
		recordedActions = append(recordedActions, r.Method+" "+r.URL.Path)
		actionsMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	}))
	defer mockAdmin.Close()

	t.Run("once_text_table", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code := runTop(t.Context(), []string{
			"--admin-url", mockAdmin.URL,
			"--admin-key-env", "TEST_TOP_ADMIN_KEY",
			"--once",
		}, nil, &out, &errBuf)
		if code != exitOK {
			t.Fatalf("top --once exit=%d want 0 (stderr=%s)", code, errBuf.String())
		}
		text := out.String()
		for _, want := range []string{
			"mesh=h100-vmotion-mesh",
			"state=STEADY",
			"429=5",
			"503=1",
			"fallbacks=2",
			"SLICE",
			"RESIDENCY",
			"BREAKER",
			"IN_FLIGHT",
			"PREFILL_TOK",
			"KV%",
			"TTFT_MS",
			"TBT_MS",
			"sl-a",
			"ACTIVE",
			"4096",
			"42.0%",
			"sl-b",
			"SLEEPING_L1",
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("top --once output missing %q:\n%s", want, text)
			}
		}
	})

	t.Run("once_json_envelope", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code := runTop(t.Context(), []string{
			"--admin-url", mockAdmin.URL,
			"--admin-key-env", "TEST_TOP_ADMIN_KEY",
			"--once",
			"--json",
		}, nil, &out, &errBuf)
		if code != exitOK {
			t.Fatalf("top --once --json exit=%d want 0 (stderr=%s)", code, errBuf.String())
		}
		var env struct {
			Command  string `json:"command"`
			Status   string `json:"status"`
			MeshName string `json:"mesh_name"`
			Data     struct {
				OperationalState string `json:"operational_state"`
				Stats            struct {
					ModelFallbacks int64 `json:"model_fallbacks"`
				} `json:"stats"`
			} `json:"data"`
		}
		if err := json.Unmarshal(out.Bytes(), &env); err != nil {
			t.Fatalf("decode top JSON envelope: %v (%s)", err, out.String())
		}
		if env.Command != "top" || env.Status != "PASS" || env.MeshName != "h100-vmotion-mesh" || env.Data.Stats.ModelFallbacks != 2 {
			t.Fatalf("unexpected top JSON envelope: %+v", env)
		}
	})

	t.Run("rejects_invalid_admin_key_env_and_raw_key_flag", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code := runTop(t.Context(), []string{
			"--admin-url", mockAdmin.URL,
			"--admin-key-env", "raw-secret-lowercase",
			"--once",
		}, nil, &out, &errBuf)
		if code != exitError {
			t.Fatalf("expected invalid --admin-key-env to fail, got code=%d", code)
		}

		out.Reset()
		errBuf.Reset()
		codeRaw := runTop(t.Context(), []string{
			"--admin-url", mockAdmin.URL,
			"--admin-key", "raw-secret",
			"--once",
		}, nil, &out, &errBuf)
		if codeRaw != exitError {
			t.Fatalf("expected raw --admin-key flag rejection, got code=%d", codeRaw)
		}
	})

	t.Run("interactive_hotkeys_select_drain_reset_reload_quit", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		// j selects sl-b (index 1), d drains sl-b, r resets sl-b breaker, R reloads config, q quits.
		code := runTop(t.Context(), []string{
			"--admin-url", mockAdmin.URL,
			"--admin-key-env", "TEST_TOP_ADMIN_KEY",
			"--interval", "10s",
		}, strings.NewReader("jdrRq"), &out, &errBuf)
		if code != exitOK {
			t.Fatalf("interactive top exit=%d want 0 (stderr=%s)", code, errBuf.String())
		}

		actionsMu.Lock()
		got := append([]string(nil), recordedActions...)
		actionsMu.Unlock()

		want := []string{
			"POST /admin/v1/slice/sl-b/drain",
			"POST /admin/v1/breaker/sl-b/reset",
			"POST /admin/v1/reload",
		}
		if len(got) != len(want) {
			t.Fatalf("recorded interactive actions = %v, want %v", got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("action[%d] = %q, want %q", i, got[i], want[i])
			}
		}
	})
}
