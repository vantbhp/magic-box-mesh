// SPDX-License-Identifier: Apache-2.0

package emitter_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/emitter"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"go.yaml.in/yaml/v3"
)

func multiVendorValidYAML() string {
	return `
apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: flamo-prod-mesh
  cluster_id: flamo-cluster-01
  environment: production
  labels:
    tier: flagship
    region: multi-cloud
network:
  mode: tailscale
  listen_data_plane: "100.64.0.10:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  allowed_cidrs:
    - "100.64.0.0/10"
    - "127.0.0.0/8"
  tailscale:
    tailnet_cidr: "100.64.0.0/10"
    magic_dns_suffix: "tail1234.ts.net"
    router_acl_tag: "tag:magic-box-mesh"
    worker_acl_tag: "tag:magic-box-worker"
    enforce_acl_tags: true
    use_tailscale_ssh: false
  ssh:
    default_user: ops
    port: 2222
    identity_file_env: MAGIC_BOX_SSH_KEY
    strict_host_key: accept-new
  auth:
    data_plane_bearer_env: MESH_DATA_BEARER
    admin_bearer_env: MESH_ADMIN_BEARER
    admin_api_key_env: MESH_ADMIN_API_KEY
routing:
  algorithm: composite_kv_queue_cost
  weights:
    w_cache: 0.35
    w_queue: 0.55
    w_cost: 0.10
  normalization:
    prefix_block_bytes: 128
    prefix_max_blocks: 256
    prefix_min_blocks: 1
    prefix_cache_capacity: 65536
    prefix_cache_ttl_sec: 300
    max_queue_ref: 16
    kv_soft_cap: 0.80
    kv_hard_cap: 0.95
    epsilon_tie_band: 0.02
telemetry:
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
  concurrency_limit: 16
fabric_domains:
  - domain_id: fabric-nvidia-b300
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [node-z-nvidia]
  - domain_id: fabric-amd-mi355x
    vendor: amd
    interconnect_kind: xgmi_full_8
    collective_stack: rccl
    scope: intra_node
    node_ids: [node-a-amd]
  - domain_id: fabric-aws-trn2
    vendor: aws_neuron
    interconnect_kind: neuronlink_v3_torus_4x4
    collective_stack: ncc_neuronlink
    scope: intra_node
    node_ids: [node-m-trn2]
nodes:
  - node_id: node-z-nvidia
    display_name: "NVIDIA B300 Island"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-nvidia-b300
    tailscale_ip: "100.64.10.1"
    ssh_host: "100.64.10.1"
    hypervisor:
      kind: cuda-magic-box
      stack_config_ref: "/etc/cuda-magic-box/b300_stack.yaml"
    cost:
      cost_tier: flagship
  - node_id: node-a-amd
    display_name: "AMD MI355X Island"
    provider: vultr_baremetal
    region: us-east
    vendor: amd
    sku: MI355X
    arch: gfx950
    device_count: 8
    hbm_gib_per_device: 288.0
    fabric_domain_id: fabric-amd-mi355x
    tailscale_ip: "100.64.20.1"
    hypervisor:
      kind: rocm-magic-box
      stack_config_ref: "/etc/rocm-magic-box/mi355x_stack.yaml"
    cost:
      cost_tier: workhorse
  - node_id: node-m-trn2
    display_name: "AWS Trainium2 Island"
    provider: aws_ec2
    region: us-east-2
    vendor: aws_neuron
    sku: trn2.48xlarge
    arch: trn2_ncv3
    device_count: 16
    hbm_gib_per_device: 96.0
    fabric_domain_id: fabric-aws-trn2
    tailscale_ip: "100.64.30.1"
    hypervisor:
      kind: nki-magic-box
      stack_config_ref: "/etc/nki-magic-box/trn2_stack.yaml"
    cost:
      cost_tier: economy
pools:
  - pool_id: pool-nvidia-surgical
    model_id: flamo-deepseek-750b
    upstream_model_id: flamo-deepseek-engram-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-nvidia-b300
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: surgical
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: slice-nvidia-0
        node_id: node-z-nvidia
        endpoint: "http://100.64.10.1:8001"
        health_path: "/health"
        telemetry_adapter: sglang_prometheus
        api_key_env: SGLANG_UPSTREAM_KEY
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0, 1, 2, 3]
  - pool_id: pool-amd-vanilla
    model_id: flamo-deepseek-750b
    upstream_model_id: deepseek-v4-rocm
    role: workhorse_fallback
    sla_tier: standard
    vendor: amd
    fabric_domain_id: fabric-amd-mi355x
    weight_dtype: mxfp4
    require_native_quant: true
    engine: vllm
    patch_mode: vanilla
    patch_env_var: ROCM_BOX_USE_PATCH
    cost_tier: workhorse
    priority: 20
    slices:
      - slice_id: slice-amd-0
        node_id: node-a-amd
        endpoint: "http://100.64.20.1:8002"
        telemetry_adapter: vllm_prometheus
        api_key_env: VLLM_AMD_KEY
        hbm_budget_gib: 1152.0
        max_context_tokens: 65536
        use_patch: false
        parallelism: { tp: 4, pp: 1, ep: 1, dp: 1 }
        hardware_slice:
          kind: amd_spx
          gpu_indices: [0, 1, 2, 3]
          compute_mode: SPX
          memory_mode: NPS1
  - pool_id: pool-trn2-surgical
    model_id: flamo-deepseek-750b
    upstream_model_id: deepseek-v4-trn2
    role: economy_burst
    sla_tier: batch
    vendor: aws_neuron
    fabric_domain_id: fabric-aws-trn2
    weight_dtype: mxfp4
    require_native_quant: false
    engine: vllm-neuron
    patch_mode: surgical
    cost_tier: economy
    priority: 30
    slices:
      - slice_id: slice-trn2-0
        node_id: node-m-trn2
        endpoint: "http://100.64.30.1:8000"
        telemetry_adapter: vllm_neuron_prometheus
        hbm_budget_gib: 768.0
        max_context_tokens: 32768
        use_patch: true
        parallelism: { tp: 32, pp: 1, ep: 1, dp: 1 }
        hardware_slice:
          kind: aws_trn2_lnc
          chips: 8
          lnc_config: 2
          visible_lnc_cores: "0-31"
models:
  - model_id: flamo-deepseek-750b
    default_sla_tier: realtime
    pool_ids: [pool-nvidia-surgical, pool-amd-vanilla, pool-trn2-surgical]
    api_protocols: [openai_chat, openai_completions]
`
}

func mustBuildPlan(t *testing.T, rawYAML string) (*planner.MeshConfig, *planner.PlanReport) {
	t.Helper()
	cfg, err := planner.ParseConfig([]byte(rawYAML))
	if err != nil {
		t.Fatalf("ParseConfig failed: %v", err)
	}
	plan, err := planner.Plan(cfg)
	if err != nil {
		t.Fatalf("Plan failed: %v", err)
	}
	if !plan.Feasible {
		t.Fatalf("expected feasible plan, got violations: %+v", plan.Violations)
	}
	return cfg, plan
}

func TestEmitter_ComposeUsesDistrolessHealthcheck(t *testing.T) {
	cfg, plan := mustBuildPlan(t, multiVendorValidYAML())
	outDir := filepath.Join(t.TempDir(), "compose-out")

	res, err := emitter.Emit(cfg, plan, emitter.EmitOptions{
		OutDir: outDir,
		Format: emitter.FormatCompose,
	})
	if err != nil {
		t.Fatalf("Emit(FormatCompose) failed: %v", err)
	}
	if res.Format != emitter.FormatCompose {
		t.Fatalf("expected FormatCompose, got %q", res.Format)
	}

	composePath := filepath.Join(outDir, "docker-compose.mesh.yml")
	composeRaw, err := os.ReadFile(composePath)
	if err != nil {
		t.Fatalf("read docker-compose.mesh.yml: %v", err)
	}
	composeStr := string(composeRaw)

	// SPDX header on line 1.
	if !strings.HasPrefix(composeStr, "# SPDX-License-Identifier: Apache-2.0\n") {
		t.Fatalf("docker-compose.mesh.yml missing Apache-2.0 SPDX line 1")
	}

	// TRAP-14 & TRAP-08 string bans.
	for _, forbidden := range []string{"CMD-SHELL", "curl", "wget", `"8080:8080"`, "0.0.0.0"} {
		if strings.Contains(composeStr, forbidden) {
			t.Fatalf("docker-compose.mesh.yml must NOT contain %q; got:\n%s", forbidden, composeStr)
		}
	}

	// Parse Compose YAML structurally to verify security hardening, host networking (no impossible
	// Tailscale bridge container binds), and distroless exec-form healthcheck.
	var parsed struct {
		Services map[string]struct {
			Image       string   `yaml:"image"`
			NetworkMode string   `yaml:"network_mode"`
			User        string   `yaml:"user"`
			ReadOnly    bool     `yaml:"read_only"`
			CapDrop     []string `yaml:"cap_drop"`
			SecurityOpt []string `yaml:"security_opt"`
			Ports       []string `yaml:"ports"`
			Environment []string `yaml:"environment"`
			Healthcheck struct {
				Test []string `yaml:"test"`
			} `yaml:"healthcheck"`
		} `yaml:"services"`
	}
	if err := yaml.Unmarshal(composeRaw, &parsed); err != nil {
		t.Fatalf("docker-compose.mesh.yml is not valid YAML: %v", err)
	}

	svc, ok := parsed.Services["magic-box-mesh"]
	if !ok {
		t.Fatalf("missing service 'magic-box-mesh' in Compose YAML")
	}
	if svc.NetworkMode != "host" {
		t.Fatalf("expected network_mode: host to avoid impossible non-loopback container bind, got %q", svc.NetworkMode)
	}
	if len(svc.Ports) != 0 {
		t.Fatalf("expected empty ports list with network_mode: host, got %v", svc.Ports)
	}
	if svc.User != "65532:65532" {
		t.Fatalf("expected non-root user 65532:65532, got %q", svc.User)
	}
	if !svc.ReadOnly {
		t.Fatalf("expected read_only: true")
	}
	if !reflect.DeepEqual(svc.CapDrop, []string{"ALL"}) {
		t.Fatalf("expected cap_drop: [ALL], got %v", svc.CapDrop)
	}
	if !reflect.DeepEqual(svc.SecurityOpt, []string{"no-new-privileges:true"}) {
		t.Fatalf("expected security_opt: [no-new-privileges:true], got %v", svc.SecurityOpt)
	}

	wantHealth := []string{"CMD", "/usr/local/bin/magic-box-mesh", "healthcheck", "--url", "http://127.0.0.1:9090/healthz"}
	if !reflect.DeepEqual(svc.Healthcheck.Test, wantHealth) {
		t.Fatalf("expected distroless exec-form healthcheck %v, got %v", wantHealth, svc.Healthcheck.Test)
	}

	// Verify all configured auth and slice API key env vars appear as required placeholders.
	for _, wantEnv := range []string{
		"MESH_ADMIN_API_KEY=${MESH_ADMIN_API_KEY:?set in .env.mesh}",
		"MESH_ADMIN_BEARER=${MESH_ADMIN_BEARER:?set in .env.mesh}",
		"MESH_DATA_BEARER=${MESH_DATA_BEARER:?set in .env.mesh}",
		"SGLANG_UPSTREAM_KEY=${SGLANG_UPSTREAM_KEY:?set in .env.mesh}",
		"VLLM_AMD_KEY=${VLLM_AMD_KEY:?set in .env.mesh}",
	} {
		found := false
		for _, got := range svc.Environment {
			if got == wantEnv {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("expected environment entry %q in %v", wantEnv, svc.Environment)
		}
	}

	// Verify .env.mesh.example instructions and SPDX header.
	envRaw, err := os.ReadFile(filepath.Join(outDir, ".env.mesh.example"))
	if err != nil {
		t.Fatalf("read .env.mesh.example: %v", err)
	}
	envStr := string(envRaw)
	if !strings.HasPrefix(envStr, "# SPDX-License-Identifier: Apache-2.0\n") {
		t.Fatalf(".env.mesh.example missing SPDX header")
	}
	if !strings.Contains(envStr, "chmod 0600 .env.mesh") {
		t.Fatalf(".env.mesh.example missing chmod 0600 guidance")
	}
	for _, v := range []string{"MESH_ADMIN_API_KEY=", "MESH_ADMIN_BEARER=", "MESH_DATA_BEARER=", "SGLANG_UPSTREAM_KEY=", "VLLM_AMD_KEY=", "MAGIC_BOX_SSH_KEY="} {
		if !strings.Contains(envStr, v) {
			t.Fatalf(".env.mesh.example missing %q", v)
		}
	}

	// Verify emitted mesh.yaml has SPDX header and round-trips strictly through planner.ParseConfig.
	meshRaw, err := os.ReadFile(filepath.Join(outDir, "mesh.yaml"))
	if err != nil {
		t.Fatalf("read emitted mesh.yaml: %v", err)
	}
	if !strings.HasPrefix(string(meshRaw), "# SPDX-License-Identifier: Apache-2.0\n") {
		t.Fatalf("emitted mesh.yaml missing SPDX header")
	}
	if _, err := planner.ParseConfig(meshRaw); err != nil {
		t.Fatalf("emitted mesh.yaml failed strict ParseConfig round-trip: %v", err)
	}
}

func TestEmitter_SSHAndTailscaleNoInsecureOptions(t *testing.T) {
	cfg, plan := mustBuildPlan(t, multiVendorValidYAML())

	dir1 := filepath.Join(t.TempDir(), "run1")
	dir2 := filepath.Join(t.TempDir(), "run2")

	res1, err := emitter.Emit(cfg, plan, emitter.EmitOptions{OutDir: dir1, Format: emitter.FormatAll})
	if err != nil {
		t.Fatalf("Emit run1 failed: %v", err)
	}
	res2, err := emitter.Emit(cfg, plan, emitter.EmitOptions{OutDir: dir2, Format: emitter.FormatAll})
	if err != nil {
		t.Fatalf("Emit run2 failed: %v", err)
	}

	// Deterministic file lists and byte-for-byte reproducibility across 2 runs.
	if !reflect.DeepEqual(res1.Files, res2.Files) {
		t.Fatalf("EmitResult.Files differ between run1 and run2:\nrun1=%+v\nrun2=%+v", res1.Files, res2.Files)
	}

	expectedFiles := []string{
		".env.mesh.example",
		"deploy_ssh.sh",
		"docker-compose.mesh.yml",
		"emit_manifest.json",
		"magic-box-mesh.service",
		"mesh.yaml",
		"tailscale_acl_snippet.json",
		"tailscale_up.sh",
		"verify_mesh.sh",
	}
	gotNames := make([]string, len(res1.Files))
	for i, f := range res1.Files {
		gotNames[i] = f.Path
	}
	if !reflect.DeepEqual(gotNames, expectedFiles) {
		t.Fatalf("expected deterministic sorted files %v, got %v", expectedFiles, gotNames)
	}

	for _, f := range res1.Files {
		b1, err1 := os.ReadFile(filepath.Join(dir1, f.Path))
		b2, err2 := os.ReadFile(filepath.Join(dir2, f.Path))
		if err1 != nil || err2 != nil {
			t.Fatalf("read %q failed: err1=%v err2=%v", f.Path, err1, err2)
		}
		if !bytes.Equal(b1, b2) {
			t.Fatalf("non-deterministic output for %q across 2 runs", f.Path)
		}
		if len(b1) != f.Bytes {
			t.Fatalf("byte length mismatch for %q: manifest=%d actual=%d", f.Path, f.Bytes, len(b1))
		}
		sum := sha256.Sum256(b1)
		if gotHex := hex.EncodeToString(sum[:]); gotHex != f.SHA256 {
			t.Fatalf("sha256 mismatch for %q: result=%s actual=%s", f.Path, f.SHA256, gotHex)
		}

		// Verify POSIX file modes.
		fi, statErr := os.Stat(filepath.Join(dir1, f.Path))
		if statErr != nil {
			t.Fatalf("stat %q: %v", f.Path, statErr)
		}
		wantMode := os.FileMode(0o644)
		if strings.HasSuffix(f.Path, ".sh") {
			wantMode = 0o755
		}
		if fi.Mode().Perm() != wantMode {
			t.Fatalf("mode mismatch for %q: got %04o want %04o", f.Path, fi.Mode().Perm(), wantMode)
		}
	}

	// Inspect SSH and Tailscale scripts for zero insecure options, SPDX headers, and bash syntax.
	bashBin, bashErr := exec.LookPath("bash")
	for _, scriptName := range []string{"deploy_ssh.sh", "verify_mesh.sh", "tailscale_up.sh"} {
		scriptPath := filepath.Join(dir1, scriptName)
		raw, err := os.ReadFile(scriptPath)
		if err != nil {
			t.Fatalf("read %s: %v", scriptName, err)
		}
		text := string(raw)
		if !strings.HasPrefix(text, "#!/usr/bin/env bash\n# SPDX-License-Identifier: Apache-2.0\n") {
			t.Fatalf("%s missing bash shebang + Apache-2.0 SPDX header", scriptName)
		}
		if !strings.Contains(text, "set -euo pipefail") {
			t.Fatalf("%s missing 'set -euo pipefail'", scriptName)
		}
		for _, forbidden := range []string{"StrictHostKeyChecking=no", "UserKnownHostsFile=/dev/null", "/dev/null"} {
			if strings.Contains(text, forbidden) {
				t.Fatalf("%s contains forbidden insecure option %q", scriptName, forbidden)
			}
		}
		if bashErr == nil {
			if out, err := exec.CommandContext(t.Context(), bashBin, "-n", scriptPath).CombinedOutput(); err != nil {
				t.Fatalf("bash -n %s failed: %v\n%s", scriptName, err, string(out))
			}
		}
	}

	// Verify deploy_ssh.sh enforces accept-new, references key via env placeholder,
	// orders nodes deterministically by node_id, checks hypervisors, and exports USE_PATCH=1/0.
	deployRaw, _ := os.ReadFile(filepath.Join(dir1, "deploy_ssh.sh"))
	deployStr := string(deployRaw)
	for _, want := range []string{
		"StrictHostKeyChecking=accept-new",
		"${MAGIC_BOX_SSH_KEY:?",
		"cuda-magic-box",
		"rocm-magic-box",
		"nki-magic-box",
		"CUDA_BOX_USE_PATCH=1",
		"ROCM_BOX_USE_PATCH=0",
		"NKI_KERNEL_POLICY=nki_first",
	} {
		if !strings.Contains(deployStr, want) {
			t.Fatalf("deploy_ssh.sh missing expected directive %q", want)
		}
	}
	idxA := strings.Index(deployStr, "run_remote_preflight 'node-a-amd'")
	idxM := strings.Index(deployStr, "run_remote_preflight 'node-m-trn2'")
	idxZ := strings.Index(deployStr, "run_remote_preflight 'node-z-nvidia'")
	if idxA <= 0 || idxM <= idxA || idxZ <= idxM {
		t.Fatalf("deploy_ssh.sh nodes not sorted deterministically by node_id (idxA=%d idxM=%d idxZ=%d)", idxA, idxM, idxZ)
	}

	// Verify magic-box-mesh.service contains SPDX and systemd hardening.
	unitRaw, err := os.ReadFile(filepath.Join(dir1, "magic-box-mesh.service"))
	if err != nil {
		t.Fatalf("read magic-box-mesh.service: %v", err)
	}
	unitStr := string(unitRaw)
	if !strings.HasPrefix(unitStr, "# SPDX-License-Identifier: Apache-2.0\n") {
		t.Fatalf("magic-box-mesh.service missing SPDX header")
	}
	if !strings.Contains(unitStr, "NoNewPrivileges=true") || !strings.Contains(unitStr, "ExecStart=/usr/local/bin/magic-box-mesh serve") {
		t.Fatalf("magic-box-mesh.service missing expected ExecStart or hardening directives")
	}

	// Verify tailscale_up.sh uses TS_AUTHKEY placeholder and chmod 0600 guidance.
	tsUpRaw, _ := os.ReadFile(filepath.Join(dir1, "tailscale_up.sh"))
	tsUpStr := string(tsUpRaw)
	if !strings.Contains(tsUpStr, "${TS_AUTHKEY:?") || !strings.Contains(tsUpStr, "chmod 0600") {
		t.Fatalf("tailscale_up.sh missing TS_AUTHKEY placeholder or chmod 0600 reminder")
	}

	// Verify tailscale_acl_snippet.json is valid strict JSON with least-privilege sorted ports.
	aclRaw, err := os.ReadFile(filepath.Join(dir1, "tailscale_acl_snippet.json"))
	if err != nil {
		t.Fatalf("read tailscale_acl_snippet.json: %v", err)
	}
	var acl struct {
		TagOwners map[string][]string `json:"tagOwners"`
		ACLs      []struct {
			Action string   `json:"action"`
			Src    []string `json:"src"`
			Dst    []string `json:"dst"`
		} `json:"acls"`
	}
	if err := json.Unmarshal(aclRaw, &acl); err != nil {
		t.Fatalf("tailscale_acl_snippet.json is not valid JSON: %v", err)
	}
	if len(acl.ACLs) != 1 {
		t.Fatalf("expected 1 least-privilege ACL rule, got %d", len(acl.ACLs))
	}
	if !reflect.DeepEqual(acl.ACLs[0].Src, []string{"tag:magic-box-mesh"}) {
		t.Fatalf("unexpected ACL src: %v", acl.ACLs[0].Src)
	}
	wantDst := []string{
		"tag:magic-box-worker:8000",
		"tag:magic-box-worker:8001",
		"tag:magic-box-worker:8002",
	}
	if !reflect.DeepEqual(acl.ACLs[0].Dst, wantDst) {
		t.Fatalf("expected least-privilege sorted ACL dst %v, got %v", wantDst, acl.ACLs[0].Dst)
	}

	// Verify emit_manifest.json is valid strict JSON matching every non-manifest artifact digest.
	manifestRaw, err := os.ReadFile(filepath.Join(dir1, "emit_manifest.json"))
	if err != nil {
		t.Fatalf("read emit_manifest.json: %v", err)
	}
	var manifest struct {
		SchemaVersion string                `json:"schema_version"`
		SPDXLicense   string                `json:"spdx_license"`
		MeshName      string                `json:"mesh_name"`
		ClusterID     string                `json:"cluster_id"`
		Format        emitter.EmitFormat    `json:"format"`
		Files         []emitter.EmittedFile `json:"files"`
	}
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		t.Fatalf("emit_manifest.json is not valid JSON: %v", err)
	}
	if manifest.SPDXLicense != "Apache-2.0" {
		t.Fatalf("expected manifest spdx_license Apache-2.0, got %q", manifest.SPDXLicense)
	}
	if len(manifest.Files) != len(expectedFiles)-1 {
		t.Fatalf("expected %d files in emit_manifest.json, got %d", len(expectedFiles)-1, len(manifest.Files))
	}
	for _, mf := range manifest.Files {
		diskBytes, err := os.ReadFile(filepath.Join(dir1, mf.Path))
		if err != nil {
			t.Fatalf("manifest references missing file %q: %v", mf.Path, err)
		}
		sum := sha256.Sum256(diskBytes)
		if hex.EncodeToString(sum[:]) != mf.SHA256 || len(diskBytes) != mf.Bytes {
			t.Fatalf("manifest digest/size mismatch for %q", mf.Path)
		}
	}
}

func TestEmitter_RefusesInfeasiblePlan(t *testing.T) {
	cfg, validPlan := mustBuildPlan(t, multiVendorValidYAML())

	assertNoFilesWritten := func(t *testing.T, dir string) {
		t.Helper()
		entries, err := os.ReadDir(dir)
		if err != nil {
			if os.IsNotExist(err) {
				return
			}
			t.Fatalf("ReadDir(%q): %v", dir, err)
		}
		if len(entries) != 0 {
			t.Fatalf("expected zero files written in %q, found %d entries", dir, len(entries))
		}
	}

	t.Run("infeasible_plan_writes_zero_files", func(t *testing.T) {
		outDir := filepath.Join(t.TempDir(), "should-not-exist")
		infeasible := *validPlan
		infeasible.Feasible = false

		res, err := emitter.Emit(cfg, &infeasible, emitter.EmitOptions{OutDir: outDir})
		if err == nil {
			t.Fatalf("expected error for infeasible plan, got result: %+v", res)
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("nil_cfg_or_nil_plan", func(t *testing.T) {
		outDir := filepath.Join(t.TempDir(), "nil-check")
		if _, err := emitter.Emit(nil, validPlan, emitter.EmitOptions{OutDir: outDir}); err == nil {
			t.Fatal("expected error for nil cfg")
		}
		if _, err := emitter.Emit(cfg, nil, emitter.EmitOptions{OutDir: outDir}); err == nil {
			t.Fatal("expected error for nil plan")
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("forged_feasible_plan_with_public_bind_violation", func(t *testing.T) {
		badCfg, err := planner.ParseConfig([]byte(multiVendorValidYAML()))
		if err != nil {
			t.Fatalf("ParseConfig: %v", err)
		}
		badCfg.Network.ListenDataPlane = "0.0.0.0:8080"
		outDir := filepath.Join(t.TempDir(), "bad-bind")

		if _, err := emitter.Emit(badCfg, validPlan, emitter.EmitOptions{OutDir: outDir}); err == nil {
			t.Fatal("expected error when cfg has unsafe wildcard bind even if plan.Feasible is forged true")
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("forged_feasible_plan_with_secret_leak_in_env_field", func(t *testing.T) {
		badCfg, err := planner.ParseConfig([]byte(multiVendorValidYAML()))
		if err != nil {
			t.Fatalf("ParseConfig: %v", err)
		}
		// Construct test marker without embedding literal secret prefix.
		badCfg.Pools[0].Slices[0].APIKeyEnv = "sk" + "-live-forbidden-value"
		outDir := filepath.Join(t.TempDir(), "secret-leak")

		if _, err := emitter.Emit(badCfg, validPlan, emitter.EmitOptions{OutDir: outDir}); err == nil {
			t.Fatal("expected error when cfg contains raw secret in api_key_env")
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("refuses_insecure_strict_host_key_no", func(t *testing.T) {
		badCfg, err := planner.ParseConfig([]byte(multiVendorValidYAML()))
		if err != nil {
			t.Fatalf("ParseConfig: %v", err)
		}
		badCfg.Network.SSH.StrictHostKey = "no"
		outDir := filepath.Join(t.TempDir(), "bad-ssh")

		if _, err := emitter.Emit(badCfg, validPlan, emitter.EmitOptions{OutDir: outDir, Format: emitter.FormatSSH}); err == nil {
			t.Fatal("expected error when ssh.strict_host_key is 'no'")
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("refuses_wildcard_even_if_allow_public_bind_true", func(t *testing.T) {
		pubCfg, err := planner.ParseConfig([]byte(multiVendorValidYAML()))
		if err != nil {
			t.Fatalf("ParseConfig: %v", err)
		}
		pubCfg.Network.RequirePrivateBind = planner.BoolPtr(false)
		pubCfg.Network.AllowPublicBind = true
		pubCfg.Network.ListenDataPlane = "0.0.0.0:8080"
		pubPlan, err := planner.Plan(pubCfg)
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		outDir := filepath.Join(t.TempDir(), "wildcard-compose")

		if _, err := emitter.Emit(pubCfg, pubPlan, emitter.EmitOptions{OutDir: outDir, Format: emitter.FormatCompose}); err == nil {
			t.Fatal("expected compose emitter to refuse wildcard 0.0.0.0 binding")
		}
		assertNoFilesWritten(t, outDir)
	})

	t.Run("refuses_invalid_format_and_unsafe_image_ref", func(t *testing.T) {
		outDir := filepath.Join(t.TempDir(), "bad-opts")
		if _, err := emitter.Emit(cfg, validPlan, emitter.EmitOptions{OutDir: outDir, Format: "kubernetes"}); err == nil {
			t.Fatal("expected error for unsupported format")
		}
		if _, err := emitter.Emit(cfg, validPlan, emitter.EmitOptions{OutDir: outDir, ImageRef: "evil;rm -rf /"}); err == nil {
			t.Fatal("expected error for unsafe image_ref")
		}
		if _, err := emitter.Emit(cfg, validPlan, emitter.EmitOptions{OutDir: "   "}); err == nil {
			t.Fatal("expected error for empty out_dir")
		}
		assertNoFilesWritten(t, outDir)
	})
}

func TestEmitter_FormatSelectionAndStrictHostKeyYes(t *testing.T) {
	cfg, plan := mustBuildPlan(t, multiVendorValidYAML())
	cfg.Network.SSH.StrictHostKey = "yes"
	cfg.Network.Tailscale.UseTailscaleSSH = true

	sshDir := filepath.Join(t.TempDir(), "ssh-only")
	sshRes, err := emitter.Emit(cfg, plan, emitter.EmitOptions{
		OutDir:   sshDir,
		Format:   emitter.FormatSSH,
		ImageRef: "ghcr.io/vantbhp/magic-box-mesh:v0.1.0-custom",
	})
	if err != nil {
		t.Fatalf("Emit(FormatSSH) failed: %v", err)
	}
	wantSSH := []string{"deploy_ssh.sh", "emit_manifest.json", "magic-box-mesh.service", "verify_mesh.sh"}
	gotSSH := make([]string, len(sshRes.Files))
	for i, f := range sshRes.Files {
		gotSSH[i] = f.Path
	}
	if !reflect.DeepEqual(gotSSH, wantSSH) {
		t.Fatalf("FormatSSH files mismatch: got %v want %v", gotSSH, wantSSH)
	}
	deployBytes, err := os.ReadFile(filepath.Join(sshDir, "deploy_ssh.sh"))
	if err != nil {
		t.Fatalf("read deploy_ssh.sh: %v", err)
	}
	if !strings.Contains(string(deployBytes), "StrictHostKeyChecking=yes") {
		t.Fatalf("expected StrictHostKeyChecking=yes in deploy_ssh.sh")
	}
	if !strings.Contains(string(deployBytes), "ghcr.io/vantbhp/magic-box-mesh:v0.1.0-custom") {
		t.Fatalf("expected custom image ref in deploy_ssh.sh")
	}

	tsDir := filepath.Join(t.TempDir(), "ts-only")
	tsRes, err := emitter.Emit(cfg, plan, emitter.EmitOptions{
		OutDir: tsDir,
		Format: emitter.FormatTailscale,
	})
	if err != nil {
		t.Fatalf("Emit(FormatTailscale) failed: %v", err)
	}
	wantTS := []string{"emit_manifest.json", "tailscale_acl_snippet.json", "tailscale_up.sh"}
	gotTS := make([]string, len(tsRes.Files))
	for i, f := range tsRes.Files {
		gotTS[i] = f.Path
	}
	if !reflect.DeepEqual(gotTS, wantTS) {
		t.Fatalf("FormatTailscale files mismatch: got %v want %v", gotTS, wantTS)
	}
	aclBytes, err := os.ReadFile(filepath.Join(tsDir, "tailscale_acl_snippet.json"))
	if err != nil {
		t.Fatalf("read tailscale_acl_snippet.json: %v", err)
	}
	var aclWithSSH struct {
		SSH []struct {
			Action string   `json:"action"`
			Src    []string `json:"src"`
			Dst    []string `json:"dst"`
			Users  []string `json:"users"`
		} `json:"ssh"`
	}
	if err := json.Unmarshal(aclBytes, &aclWithSSH); err != nil {
		t.Fatalf("parse tailscale_acl_snippet.json: %v", err)
	}
	if len(aclWithSSH.SSH) != 1 || aclWithSSH.SSH[0].Action != "check" || !reflect.DeepEqual(aclWithSSH.SSH[0].Users, []string{"ops"}) {
		t.Fatalf("unexpected tailscale SSH ACL rule: %+v", aclWithSSH.SSH)
	}
}
