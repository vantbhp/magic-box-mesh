// SPDX-License-Identifier: Apache-2.0

package emitter_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/emitter"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"go.yaml.in/yaml/v3"
)

func TestEmitter_ComposeNoImpossibleContainerBindAndVerifyMeshAuth(t *testing.T) {
	cfg, plan := mustBuildPlan(t, multiVendorValidYAML())
	outDir := filepath.Join(t.TempDir(), "v011-emit")

	if _, err := emitter.Emit(cfg, plan, emitter.EmitOptions{
		OutDir: outDir,
		Format: emitter.FormatAll,
	}); err != nil {
		t.Fatalf("Emit failed: %v", err)
	}

	composeRaw, err := os.ReadFile(filepath.Join(outDir, "docker-compose.mesh.yml"))
	if err != nil {
		t.Fatalf("read compose: %v", err)
	}
	var doc struct {
		Services map[string]struct {
			NetworkMode string   `yaml:"network_mode"`
			Ports       []string `yaml:"ports"`
			Command     []string `yaml:"command"`
		} `yaml:"services"`
	}
	if err := yaml.Unmarshal(composeRaw, &doc); err != nil {
		t.Fatalf("unmarshal compose YAML: %v", err)
	}
	svc := doc.Services["magic-box-mesh"]

	// A container binding host Tailscale IP 100.64.0.10:8080 inside bridge mode without
	// --listen 0.0.0.0 crashes with EADDRNOTAVAIL. Verify network_mode: host is used!
	if svc.NetworkMode != "host" {
		t.Fatalf("expected network_mode: host for non-loopback listen_data_plane, got %q (ports=%v)", svc.NetworkMode, svc.Ports)
	}
	if len(svc.Ports) != 0 {
		t.Fatalf("expected zero ports entries in network_mode: host, got %v", svc.Ports)
	}

	// verify_mesh.sh must pass --bearer-env and Authorization header for authenticated slices.
	verifyRaw, err := os.ReadFile(filepath.Join(outDir, "verify_mesh.sh"))
	if err != nil {
		t.Fatalf("read verify_mesh.sh: %v", err)
	}
	verifyStr := string(verifyRaw)
	for _, want := range []string{
		"--bearer-env",
		"Authorization: Bearer",
		"'SGLANG_UPSTREAM_KEY'",
		"'VLLM_AMD_KEY'",
	} {
		if !strings.Contains(verifyStr, want) {
			t.Fatalf("verify_mesh.sh missing expected auth probe directive %q", want)
		}
	}

	// Also verify all 3 flagship presets under configs/meshes/*.yaml emit without impossible binds.
	presets, err := filepath.Glob(filepath.Join("..", "..", "configs", "meshes", "*.yaml"))
	if err != nil || len(presets) == 0 {
		t.Fatalf("glob presets failed: err=%v count=%d", err, len(presets))
	}
	for _, p := range presets {
		pCfg, loadErr := planner.LoadConfig(p)
		if loadErr != nil {
			t.Fatalf("LoadConfig(%s): %v", p, loadErr)
		}
		pPlan, planErr := planner.Plan(pCfg)
		if planErr != nil || !pPlan.Feasible {
			t.Fatalf("Plan(%s): err=%v feasible=%v violations=%+v", p, planErr, pPlan != nil && pPlan.Feasible, pPlan.Violations)
		}
		dir := filepath.Join(t.TempDir(), filepath.Base(p))
		if _, emitErr := emitter.Emit(pCfg, pPlan, emitter.EmitOptions{OutDir: dir, Format: emitter.FormatCompose}); emitErr != nil {
			t.Fatalf("Emit(%s): %v", p, emitErr)
		}
		raw, readErr := os.ReadFile(filepath.Join(dir, "docker-compose.mesh.yml"))
		if readErr != nil {
			t.Fatalf("read compose for %s: %v", p, readErr)
		}
		if !strings.Contains(string(raw), "network_mode: host") {
			t.Fatalf("%s compose missing network_mode: host", p)
		}
	}
}
