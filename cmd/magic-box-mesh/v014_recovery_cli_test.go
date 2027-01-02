// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/testutil"
)

func TestV014_RecoveryCLISnapshotVerifyAndRollback(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()

	meshPath := writeLoopbackTestMeshYAML(t, tmpDir, "http://127.0.0.1:18889", "127.0.0.1:18080", "127.0.0.1:19090", true, false)
	vaultPath := filepath.Join(tmpDir, "golden.vault.json")
	artifactsPath := filepath.Join(tmpDir, "artifacts.json")
	if err := os.WriteFile(artifactsPath, []byte(`[
		{
			"model_id": "cli-smoke-model",
			"hf_repo": "vantbhp/VAegis-4B-Looped",
			"hf_revision": "main",
			"weights_sha256": "ef05eb4710c77b33383276e2257e31080af49acb64b3d007e313526668c39bb2"
		}
	]`), 0o600); err != nil {
		t.Fatalf("write artifacts.json: %v", err)
	}

	// 1. recovery snapshot --mesh ... --artifacts ... --out ... --json -> exit 0
	code, out, errOut := runCLI(ctx,
		"recovery", "snapshot",
		"--mesh", meshPath,
		"--artifacts", artifactsPath,
		"--out", vaultPath,
		"--json",
	)
	if code != exitOK {
		t.Fatalf("recovery snapshot exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
	}
	snapEnv := decodeJSONEnvelope(t, out)
	if snapEnv.Command != "recovery snapshot" || snapEnv.Status != statusPass {
		t.Fatalf("unexpected snapshot envelope: %+v", snapEnv)
	}

	// 2. recovery verify --vault ... --mesh ... --json -> exit 0 (PASS, zero drift)
	code, out, errOut = runCLI(ctx,
		"recovery", "verify",
		"--vault", vaultPath,
		"--mesh", meshPath,
		"--json",
	)
	if code != exitOK {
		t.Fatalf("recovery verify exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
	}
	verEnv := decodeJSONEnvelope(t, out)
	if verEnv.Command != "recovery verify" || verEnv.Status != statusPass {
		t.Fatalf("unexpected verify envelope: %+v", verEnv)
	}
	var verData recovery.VerifyResult
	if err := json.Unmarshal(verEnv.Data, &verData); err != nil {
		t.Fatalf("unmarshal verify data: %v", err)
	}
	if !verData.Valid || verData.Tampered || verData.ConfigDrift {
		t.Fatalf("expected clean verify result, got %+v", verData)
	}

	// 3. Drift detection: mutate live mesh.yaml -> recovery verify MUST exit 1 with config_drift=true!
	driftedMeshPath := filepath.Join(tmpDir, "drifted_mesh.yaml")
	rawMesh, err := os.ReadFile(meshPath)
	if err != nil {
		t.Fatalf("read meshPath: %v", err)
	}
	mutated := strings.Replace(string(rawMesh), "priority: 10", "priority: 99", 1)
	if err := os.WriteFile(driftedMeshPath, []byte(mutated), 0o600); err != nil {
		t.Fatalf("write drifted_mesh.yaml: %v", err)
	}
	code, out, _ = runCLI(ctx,
		"recovery", "verify",
		"--vault", vaultPath,
		"--mesh", driftedMeshPath,
		"--json",
	)
	if code != exitError {
		t.Fatalf("recovery verify on drifted mesh exit = %d, want 1 (stdout=%s)", code, out)
	}
	driftEnv := decodeJSONEnvelope(t, out)
	if driftEnv.Status != statusFail {
		t.Fatalf("drifted verify status = %q, want FAIL", driftEnv.Status)
	}
	var driftData recovery.VerifyResult
	if err := json.Unmarshal(driftEnv.Data, &driftData); err != nil {
		t.Fatalf("unmarshal drift data: %v", err)
	}
	if driftData.Valid || !driftData.ConfigDrift || driftData.Tampered {
		t.Fatalf("expected ConfigDrift=true Tampered=false, got %+v", driftData)
	}

	// 4. Tamper detection: mutate vault.json -> recovery verify MUST exit 1 with tampered=true!
	tamperedVaultPath := filepath.Join(tmpDir, "tampered.vault.json")
	rawVault, err := os.ReadFile(vaultPath)
	if err != nil {
		t.Fatalf("read vaultPath: %v", err)
	}
	tamperedText := strings.Replace(string(rawVault), `"cli-smoke-model"`, `"evil-model"`, 1)
	if err := os.WriteFile(tamperedVaultPath, []byte(tamperedText), 0o600); err != nil {
		t.Fatalf("write tampered vault: %v", err)
	}
	code, out, _ = runCLI(ctx,
		"recovery", "verify",
		"--vault", tamperedVaultPath,
		"--json",
	)
	if code != exitError {
		t.Fatalf("recovery verify on tampered vault exit = %d, want 1 (stdout=%s)", code, out)
	}
	tamperEnv := decodeJSONEnvelope(t, out)
	var tamperData recovery.VerifyResult
	if err := json.Unmarshal(tamperEnv.Data, &tamperData); err != nil {
		t.Fatalf("unmarshal tamper data: %v", err)
	}
	if tamperData.Valid || !tamperData.Tampered {
		t.Fatalf("expected Tampered=true Valid=false, got %+v", tamperData)
	}

	// 5. recovery rollback against mock httptest Admin API server.
	const testKey = "cli-recovery-admin-secret"
	t.Setenv("TEST_CLI_RECOVERY_KEY", testKey)

	var serverCalls atomic.Int32
	mockAdmin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serverCalls.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/admin/v1/recovery/rollback" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.Header.Get("X-Admin-API-Key") != testKey {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"code":"invalid_admin_api_key"}}`))
			return
		}
		body, _ := io.ReadAll(r.Body)
		vault, parseErr := recovery.ParseGoldenVault(body)
		if parseErr != nil {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":"invalid_vault_json"}}`))
			return
		}
		if _, _, decErr := recovery.DecodeAndValidateMesh(vault); decErr != nil {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":"vault_tampered"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"rolled_back","rollback_count":1,"mesh_name":"cli-serve-smoke"}`))
	}))
	defer mockAdmin.Close()

	// 5a. Tampered vault MUST abort locally before making any HTTP call!
	code, out, _ = runCLI(ctx,
		"recovery", "rollback",
		"--admin-url", mockAdmin.URL,
		"--admin-key-env", "TEST_CLI_RECOVERY_KEY",
		"--vault", tamperedVaultPath,
		"--json",
	)
	if code != exitError {
		t.Fatalf("rollback with tampered vault exit = %d, want 1 (stdout=%s)", code, out)
	}
	if serverCalls.Load() != 0 {
		t.Fatalf("tampered vault must fail locally with 0 HTTP calls, got %d", serverCalls.Load())
	}

	// 5b. Missing admin key -> HTTP 401 -> exit 1!
	code, _, _ = runCLI(ctx,
		"recovery", "rollback",
		"--admin-url", mockAdmin.URL,
		"--admin-key-env", "UNSET_RECOVERY_KEY_ENV",
		"--vault", vaultPath,
		"--json",
	)
	if code != exitError {
		t.Fatalf("rollback without valid admin key exit = %d, want 1", code)
	}

	// 5c. Valid vault + valid admin key -> HTTP 200 -> exit 0!
	code, out, errOut = runCLI(ctx,
		"recovery", "rollback",
		"--admin-url", mockAdmin.URL,
		"--admin-key-env", "TEST_CLI_RECOVERY_KEY",
		"--vault", vaultPath,
		"--reason", "cli_rollback_test",
		"--json",
	)
	if code != exitOK {
		t.Fatalf("valid recovery rollback exit = %d, want 0 (stdout=%s stderr=%s)", code, out, errOut)
	}
	rbEnv := decodeJSONEnvelope(t, out)
	if rbEnv.Command != "recovery rollback" || rbEnv.Status != statusPass {
		t.Fatalf("unexpected rollback envelope: %+v", rbEnv)
	}
}

func TestV015_ServeWithGoldenVaultBaselineBootAndRollback(t *testing.T) {
	ctx := context.Background()
	sim := testutil.NewSimBackend(testutil.SimKnobs{
		NodeID:      "node-sim-b300",
		Vendor:      "nvidia",
		ModelName:   "cli-smoke-model",
		MetricsMode: testutil.MetricsSGLang,
	})
	defer sim.Close()

	tmpDir := t.TempDir()
	meshPath := writeLoopbackTestMeshYAML(t, tmpDir, sim.URL(), "127.0.0.1:18080", "127.0.0.1:19090", true, false)
	vaultPath := filepath.Join(tmpDir, "boot.vault.json")

	// Seal Golden Vault matching meshPath.
	code, out, errOut := runCLI(ctx, "recovery", "snapshot", "--mesh", meshPath, "--out", vaultPath, "--json")
	if code != exitOK {
		t.Fatalf("recovery snapshot failed: exit=%d out=%s err=%s", code, out, errOut)
	}
	bootVault, err := recovery.LoadGoldenVault(vaultPath)
	if err != nil {
		t.Fatalf("LoadGoldenVault: %v", err)
	}

	// 1. Tampered --vault MUST fail closed at boot (exit 1).
	tamperedPath := filepath.Join(tmpDir, "tampered.vault.json")
	rawVault, _ := os.ReadFile(vaultPath)
	_ = os.WriteFile(tamperedPath, []byte(strings.Replace(string(rawVault), "cli-serve-smoke-01", "evil-cluster", 1)), 0o600)
	if exitCode, _, stderrStr := runCLI(ctx, "serve", "--mesh", meshPath, "--vault", tamperedPath, "--listen", "127.0.0.1:0", "--admin-listen", "127.0.0.1:0"); exitCode != exitError {
		t.Fatalf("serve with tampered --vault exit = %d, want 1 (stderr=%s)", exitCode, stderrStr)
	}

	// 2. Mismatched mesh_config_sha256 (valid vault from a different mesh.yaml) MUST fail closed at boot (exit 1).
	otherDir := t.TempDir()
	otherMeshPath := writeLoopbackTestMeshYAML(t, otherDir, sim.URL(), "127.0.0.1:18080", "127.0.0.1:19090", true, false)
	rawOther, _ := os.ReadFile(otherMeshPath)
	_ = os.WriteFile(otherMeshPath, []byte(strings.Replace(string(rawOther), "priority: 10", "priority: 25", 1)), 0o600)
	otherVaultPath := filepath.Join(otherDir, "other.vault.json")
	if snapCode, _, snapErr := runCLI(ctx, "recovery", "snapshot", "--mesh", otherMeshPath, "--out", otherVaultPath, "--json"); snapCode != exitOK {
		t.Fatalf("snapshot otherMesh failed: %s", snapErr)
	}
	otherVault, err := recovery.LoadGoldenVault(otherVaultPath)
	if err != nil {
		t.Fatalf("LoadGoldenVault(other): %v", err)
	}
	if exitCode, _, stderrStr := runCLI(ctx, "serve", "--mesh", meshPath, "--vault", otherVaultPath, "--listen", "127.0.0.1:0", "--admin-listen", "127.0.0.1:0"); exitCode != exitError {
		t.Fatalf("serve with mismatched --vault exit = %d, want 1 (stderr=%s)", exitCode, stderrStr)
	}

	// 3. Valid --vault boots cleanly and immediately exposes active_vault_sha256 on /admin/v1/recovery/status and /admin/v1/state.
	serveCtx, cancelServe := context.WithCancel(context.Background())
	defer cancelServe()

	type boundAddrs struct{ dataAddr, adminAddr string }
	readyCh := make(chan boundAddrs, 1)
	doneCh := make(chan int, 1)
	var stdoutBuf, stderrBuf bytes.Buffer
	go func() {
		doneCh <- runServe(
			serveCtx,
			[]string{
				"--mesh", meshPath,
				"--vault", vaultPath,
				"--listen", "127.0.0.1:0",
				"--admin-listen", "127.0.0.1:0",
				"--log-format", "json",
			},
			&stdoutBuf,
			&stderrBuf,
			&serveHooks{
				onReady: func(dataAddr, adminAddr string) {
					readyCh <- boundAddrs{dataAddr: dataAddr, adminAddr: adminAddr}
				},
			},
		)
	}()

	var addrs boundAddrs
	select {
	case addrs = <-readyCh:
	case exitCode := <-doneCh:
		t.Fatalf("serve --vault exited prematurely: code=%d stderr=%s", exitCode, stderrBuf.String())
	case <-time.After(5 * time.Second):
		cancelServe()
		t.Fatalf("timed out waiting for serve --vault readiness: stderr=%s", stderrBuf.String())
	}

	adminBase := "http://" + addrs.adminAddr
	client := &http.Client{Timeout: 3 * time.Second}

	getRecoveryStatus := func() recovery.RecoveryStatusSnapshot {
		t.Helper()
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminBase+"/admin/v1/recovery/status", nil)
		resp, reqErr := client.Do(req)
		if reqErr != nil {
			t.Fatalf("GET /admin/v1/recovery/status: %v", reqErr)
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET /admin/v1/recovery/status = %d, want 200", resp.StatusCode)
		}
		var snap recovery.RecoveryStatusSnapshot
		if decErr := json.NewDecoder(resp.Body).Decode(&snap); decErr != nil {
			t.Fatalf("decode recovery status: %v", decErr)
		}
		return snap
	}

	bootStatus := getRecoveryStatus()
	if bootStatus.ActiveVaultSHA256 != bootVault.VaultSHA256 {
		cancelServe()
		<-doneCh
		t.Fatalf("boot active_vault_sha256 = %q, want %q", bootStatus.ActiveVaultSHA256, bootVault.VaultSHA256)
	}
	if bootStatus.MeshConfigSHA256 != bootVault.MeshConfigSHA256 {
		cancelServe()
		<-doneCh
		t.Fatalf("boot mesh_config_sha256 = %q, want %q", bootStatus.MeshConfigSHA256, bootVault.MeshConfigSHA256)
	}

	// Verify /admin/v1/state embeds active_vault_sha256 cleanly.
	stReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, adminBase+"/admin/v1/state", nil)
	stResp, err := client.Do(stReq)
	if err != nil {
		cancelServe()
		<-doneCh
		t.Fatalf("GET /admin/v1/state: %v", err)
	}
	var stateResp struct {
		Recovery *recovery.RecoveryStatusSnapshot `json:"recovery"`
	}
	_ = json.NewDecoder(stResp.Body).Decode(&stateResp)
	_ = stResp.Body.Close()
	if stateResp.Recovery == nil || stateResp.Recovery.ActiveVaultSHA256 != bootVault.VaultSHA256 {
		cancelServe()
		<-doneCh
		t.Fatalf("GET /admin/v1/state recovery.active_vault_sha256 = %+v, want %q", stateResp.Recovery, bootVault.VaultSHA256)
	}

	// 4. POST /admin/v1/recovery/rollback to otherVault atomically updates active_vault_sha256!
	otherVaultBytes, _ := os.ReadFile(otherVaultPath)
	rbReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, adminBase+"/admin/v1/recovery/rollback", bytes.NewReader(otherVaultBytes))
	rbReq.Header.Set("Content-Type", "application/json")
	rbResp, err := client.Do(rbReq)
	if err != nil {
		cancelServe()
		<-doneCh
		t.Fatalf("POST /admin/v1/recovery/rollback: %v", err)
	}
	rbBody, _ := io.ReadAll(rbResp.Body)
	_ = rbResp.Body.Close()
	if rbResp.StatusCode != http.StatusOK {
		cancelServe()
		<-doneCh
		t.Fatalf("POST /admin/v1/recovery/rollback = %d (%s), want 200", rbResp.StatusCode, string(rbBody))
	}

	afterStatus := getRecoveryStatus()
	if afterStatus.ActiveVaultSHA256 != otherVault.VaultSHA256 {
		cancelServe()
		<-doneCh
		t.Fatalf("post-rollback active_vault_sha256 = %q, want %q", afterStatus.ActiveVaultSHA256, otherVault.VaultSHA256)
	}
	if afterStatus.RollbackCount != 1 {
		cancelServe()
		<-doneCh
		t.Fatalf("post-rollback rollback_count = %d, want 1", afterStatus.RollbackCount)
	}

	cancelServe()
	if exitCode := <-doneCh; exitCode != exitOK {
		t.Fatalf("serve --vault graceful shutdown exit = %d, want 0 (stderr=%s)", exitCode, stderrBuf.String())
	}
}
