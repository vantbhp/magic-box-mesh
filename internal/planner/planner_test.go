// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/version"
)

func baseValidYAML() string {
	return `
apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: test-mesh
  cluster_id: test-cluster-01
  environment: production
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
    router_acl_tag: "tag:magic-box-mesh"
    worker_acl_tag: "tag:magic-box-worker"
    enforce_acl_tags: true
  auth:
    data_plane_bearer_env: MESH_API_KEY
    admin_bearer_env: MESH_ADMIN_TOKEN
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
  - domain_id: fabric-b300-01
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [brev-b300-01]
nodes:
  - node_id: brev-b300-01
    display_name: "Brev 8x B300"
    provider: nvidia_brev
    region: brev-us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-b300-01
    tailscale_ip: "100.64.10.1"
    hypervisor:
      kind: cuda-magic-box
    cost:
      cost_tier: flagship
pools:
  - pool_id: pool-b300-deepseek
    model_id: flamo-deepseek-750b
    upstream_model_id: flamo-deepseek-engram-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-b300-01
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: surgical
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: brev-b300-01-deepseek
        node_id: brev-b300-01
        endpoint: "http://100.64.10.1:8000"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice:
          kind: nvidia_exclusive
          gpu_indices: [0, 1, 2, 3]
models:
  - model_id: flamo-deepseek-750b
    default_sla_tier: realtime
    pool_ids: [pool-b300-deepseek]
    api_protocols: [openai_chat, openai_completions, anthropic_messages]
`
}

func mustParseValid(t *testing.T) *planner.MeshConfig {
	t.Helper()
	cfg, err := planner.ParseConfig([]byte(baseValidYAML()))
	if err != nil {
		t.Fatalf("ParseConfig(baseValidYAML) unexpected error: %v", err)
	}
	return cfg
}

func hasViolation(vs []planner.GuardViolation, code string, sev planner.Severity) bool {
	for _, v := range vs {
		if v.Code == code && v.Severity == sev {
			return true
		}
	}
	return false
}

func TestVersionString(t *testing.T) {
	got := version.String()
	if !strings.Contains(got, "magic-box-mesh") || !strings.Contains(got, version.Version) {
		t.Fatalf("unexpected version.String(): %q", got)
	}
}

func TestLoader_StrictKnownFieldsRejectsTyposAndMultiDoc(t *testing.T) {
	t.Run("rejects_unknown_field_typo", func(t *testing.T) {
		typoYAML := strings.Replace(baseValidYAML(), "require_private_bind: true", "require_private_bind_unknown: true", 1)
		if _, err := planner.ParseConfig([]byte(typoYAML)); err == nil {
			t.Fatal("expected KnownFields(true) error on unknown field require_private_bind_unknown, got nil")
		}
	})

	t.Run("rejects_trailing_second_yaml_document", func(t *testing.T) {
		multiDoc := baseValidYAML() + "\n---\napiVersion: magic-box-mesh/v1\nkind: MeshConfig\n"
		if _, err := planner.ParseConfig([]byte(multiDoc)); err == nil {
			t.Fatal("expected error on multi-document YAML, got nil")
		}
	})

	t.Run("rejects_empty_yaml", func(t *testing.T) {
		if _, err := planner.ParseConfig([]byte("   \n# comment only\n")); err == nil {
			t.Fatal("expected error on empty YAML, got nil")
		}
	})

	t.Run("rejects_oversized_file_and_payload", func(t *testing.T) {
		oversized := bytes.Repeat([]byte("a"), int(planner.MaxConfigFileBytes)+64)
		if _, err := planner.ParseConfig(oversized); err == nil {
			t.Fatal("expected error on payload > 2 MiB, got nil")
		}
		tmpFile := filepath.Join(t.TempDir(), "oversized.yaml")
		if err := os.WriteFile(tmpFile, oversized, 0o600); err != nil {
			t.Fatalf("write oversized temp file: %v", err)
		}
		if _, err := planner.LoadConfig(tmpFile); err == nil {
			t.Fatal("expected LoadConfig error on file > 2 MiB, got nil")
		}
	})

	t.Run("rejects_yaml_alias_bomb", func(t *testing.T) {
		var sb strings.Builder
		sb.WriteString("a: &a [1, 2]\n")
		sb.WriteString("b: [")
		for i := 0; i < 120; i++ {
			if i > 0 {
				sb.WriteString(", ")
			}
			sb.WriteString("*a")
		}
		sb.WriteString("]\n")
		if _, err := planner.ParseConfig([]byte(sb.String())); err == nil {
			t.Fatal("expected error on excessive YAML aliases, got nil")
		}
	})

	t.Run("load_valid_file_from_disk", func(t *testing.T) {
		tmpFile := filepath.Join(t.TempDir(), "mesh.yaml")
		if err := os.WriteFile(tmpFile, []byte(baseValidYAML()), 0o600); err != nil {
			t.Fatalf("write valid temp file: %v", err)
		}
		cfg, err := planner.LoadConfig(tmpFile)
		if err != nil {
			t.Fatalf("LoadConfig valid file failed: %v", err)
		}
		if cfg.Metadata.Name != "test-mesh" {
			t.Fatalf("got metadata.name=%q, want test-mesh", cfg.Metadata.Name)
		}
	})
}

func TestSecurity_ListenAddrAndIPv4MappedBypass(t *testing.T) {
	cases := []struct {
		addr      string
		wantClass planner.AddrClass
		wantErr   bool
	}{
		{"127.0.0.1:8080", planner.AddrClassLoopback, false},
		{"localhost:8080", planner.AddrClassLoopback, false},
		{"[::1]:8080", planner.AddrClassLoopback, false},
		{"[::ffff:127.0.0.1]:8080", planner.AddrClassLoopback, false},
		{"100.64.10.1:8080", planner.AddrClassTailscaleCGNAT, false},
		{"[::ffff:100.64.10.1]:8080", planner.AddrClassTailscaleCGNAT, false},
		{"[fd7a:115c:a1e0::42]:8080", planner.AddrClassTailscaleULA, false},
		{"10.0.0.5:8080", planner.AddrClassRFC1918, false},
		{"172.16.0.10:8080", planner.AddrClassRFC1918, false},
		{"192.168.1.25:8080", planner.AddrClassRFC1918, false},
		{"[fd12:3456::1]:8080", planner.AddrClassPrivateULA, false},
		{"169.254.169.254:8080", planner.AddrClassLinkLocal, false},
		{"[::ffff:169.254.169.254]:8080", planner.AddrClassLinkLocal, false},
		{"[fe80::1]:8080", planner.AddrClassLinkLocal, false},
		{"0.0.0.0:8080", planner.AddrClassWildcardPublic, false},
		{"[::]:8080", planner.AddrClassWildcardPublic, false},
		{":8080", planner.AddrClassWildcardPublic, false},
		{"[::ffff:0.0.0.0]:8080", planner.AddrClassWildcardPublic, false},
		{"100.128.0.1:8080", planner.AddrClassPublicRoutable, false},
		{"8.8.8.8:8080", planner.AddrClassPublicRoutable, false},
		{"[::ffff:8.8.8.8]:8080", planner.AddrClassPublicRoutable, false},
		{"example.com:8080", "", true},
		{"127.0.0.1:0", "", true},
		{"127.0.0.1:70000", "", true},
		{"", "", true},
	}

	for _, tc := range cases {
		got, err := planner.ClassifyListenAddr(tc.addr)
		if tc.wantErr {
			if err == nil {
				t.Errorf("ClassifyListenAddr(%q): expected error, got %+v", tc.addr, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("ClassifyListenAddr(%q): unexpected error: %v", tc.addr, err)
			continue
		}
		if got.Class != tc.wantClass {
			t.Errorf("ClassifyListenAddr(%q): got class %q, want %q", tc.addr, got.Class, tc.wantClass)
		}
	}

	// Verify IsEndpointInCIDRs unmaps IPv4-mapped IPv6 and rejects hostnames / IMDS / public IPs.
	cidrs := []string{"100.64.0.0/10", "127.0.0.0/8"}
	if ok, err := planner.IsEndpointInCIDRs("http://[::ffff:100.64.10.1]:8000", cidrs); err != nil || !ok {
		t.Fatalf("expected IPv4-mapped Tailscale IP inside CIDRs, got ok=%t err=%v", ok, err)
	}
	if ok, err := planner.IsEndpointInCIDRs("http://[::ffff:8.8.8.8]:8000", cidrs); err != nil || ok {
		t.Fatalf("expected IPv4-mapped public IP outside CIDRs, got ok=%t err=%v", ok, err)
	}
	if ok, err := planner.IsEndpointInCIDRs("http://169.254.169.254/latest/meta-data", cidrs); err != nil || ok {
		t.Fatalf("expected AWS IMDS link-local IP outside CIDRs, got ok=%t err=%v", ok, err)
	}
	if _, err := planner.IsEndpointInCIDRs("http://internal.example.com:8000", cidrs); err == nil {
		t.Fatal("expected DNS hostname endpoint to fail literal-IP CIDR check")
	}

	// Verify MESH-GUARD-10 blocks all unsafe data-plane binds without double-lock.
	unsafeBinds := []string{
		"0.0.0.0:8080",
		"[::]:8080",
		":8080",
		"[::ffff:0.0.0.0]:8080",
		"100.128.0.1:8080",
		"169.254.169.254:8080",
		"8.8.8.8:8080",
	}
	for _, bindAddr := range unsafeBinds {
		cfg := mustParseValid(t)
		cfg.Network.ListenDataPlane = bindAddr
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Errorf("expected MESH-GUARD-10 ERROR for unsafe listen_data_plane %q, got %+v", bindAddr, vs)
		}
	}

	// Double-lock allows 0.0.0.0 only when BOTH require_private_bind=false AND allow_public_bind=true.
	cfgOptIn := mustParseValid(t)
	cfgOptIn.Network.ListenDataPlane = "0.0.0.0:8080"
	cfgOptIn.Network.RequirePrivateBind = planner.BoolPtr(false)
	cfgOptIn.Network.AllowPublicBind = true
	if vs := planner.Validate(cfgOptIn); hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
		t.Errorf("expected double-locked public bind to pass MESH-GUARD-10, got %+v", vs)
	}

	// Link-local bind remains blocked even with double-lock.
	cfgIMDS := mustParseValid(t)
	cfgIMDS.Network.ListenDataPlane = "169.254.169.254:8080"
	cfgIMDS.Network.RequirePrivateBind = planner.BoolPtr(false)
	cfgIMDS.Network.AllowPublicBind = true
	if vs := planner.Validate(cfgIMDS); !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
		t.Errorf("expected link-local bind to stay blocked under MESH-GUARD-10, got %+v", vs)
	}

	// Same address/port collision between data & admin planes must fail.
	cfgSame := mustParseValid(t)
	cfgSame.Network.ListenDataPlane = "127.0.0.1:8080"
	cfgSame.Network.ListenAdmin = "localhost:8080"
	if vs := planner.Validate(cfgSame); !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
		t.Errorf("expected data/admin listen collision to fail MESH-GUARD-10, got %+v", vs)
	}

	// Non-loopback private admin bind requires allow_private_admin: true.
	cfgAdmin := mustParseValid(t)
	cfgAdmin.Network.ListenAdmin = "100.64.0.10:9090"
	if vs := planner.Validate(cfgAdmin); !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
		t.Errorf("expected private admin bind without opt-in to fail MESH-GUARD-10, got %+v", vs)
	}
	cfgAdmin.Network.AllowPrivateAdmin = true
	if vs := planner.Validate(cfgAdmin); hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
		t.Errorf("expected private admin bind with allow_private_admin=true to pass MESH-GUARD-10, got %+v", vs)
	}
}

func TestValidator_ExhaustivePhysicalGuardMatrix(t *testing.T) {
	t.Run("positive_heterogeneous_3vendor_plus_mig_mps_cpx_trn2_canary", func(t *testing.T) {
		// Exercises all 3 flagship preset patterns simultaneously:
		// B300 exclusive tp=4 ep=4, B300 1x MIG 4g.135gb + MPS-on-MIG 3g.135gb (80+53.4<=134.30),
		// H100_NVL bridge pair [0,1] + MIG GPU2 (4g+3g) + MPS GPU3 (56+36.98<=93.58),
		// AMD MI355X SPX+NPS1 & CPX+NPS4, AWS trn2.48xlarge 8-chip tp=32 & 10-chip tp=8 pp=5 + mxfp4 surgical INFO,
		// and paired vanilla/surgical canary experiment with anthropic_messages.
		fullYAML := `
apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: flamo-full-matrix
  cluster_id: flamo-matrix-01
  environment: production
network:
  mode: tailscale
  listen_data_plane: "100.64.0.10:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  allowed_cidrs: ["100.64.0.0/10", "127.0.0.0/8"]
  tailscale:
    tailnet_cidr: "100.64.0.0/10"
    router_acl_tag: "tag:magic-box-mesh"
    worker_acl_tag: "tag:magic-box-worker"
  auth:
    data_plane_bearer_env: MESH_API_KEY
    admin_bearer_env: MESH_ADMIN_TOKEN
    admin_api_key_env: MESH_ADMIN_API_KEY
routing:
  algorithm: composite_kv_queue_cost
  weights: { w_cache: 0.35, w_queue: 0.55, w_cost: 0.10 }
  sla_tier_weight_overrides:
    realtime: { w_cache: 0.40, w_queue: 0.55, w_cost: 0.05 }
    standard: { w_cache: 0.35, w_queue: 0.50, w_cost: 0.15 }
    batch:    { w_cache: 0.15, w_queue: 0.40, w_cost: 0.45 }
telemetry:
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
canary:
  enabled: true
  experiments:
    - experiment_id: exp-b300-ab
      model_id: frontier-750b
      baseline_pool_id: pool-b300-vanilla
      canary_pool_id: pool-b300-surgical
      mode: split_and_shadow
      traffic_split_pct: 10.0
      shadow_sample_pct: 25.0
      require_matched_sku: true
fabric_domains:
  - domain_id: dom-b300-8x
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    node_ids: [b300-8x]
  - domain_id: dom-b300-1x
    vendor: nvidia
    interconnect_kind: local_pcie
    collective_stack: none_single_slice
    node_ids: [b300-1x]
  - domain_id: dom-h100nvl
    vendor: nvidia
    interconnect_kind: nvlink_bridge_pair
    collective_stack: nccl
    node_ids: [h100nvl-4x]
  - domain_id: dom-mi355x-spx
    vendor: amd
    interconnect_kind: xgmi_k4
    collective_stack: rccl
    node_ids: [mi355x-8x]
  - domain_id: dom-mi355x-cpx
    vendor: amd
    interconnect_kind: local_pcie
    collective_stack: rccl
    node_ids: [mi355x-cpx]
  - domain_id: dom-trn2-01
    vendor: aws_neuron
    interconnect_kind: neuronlink_v3_torus_4x4
    collective_stack: ncc_neuronlink
    node_ids: [trn2-01]
  - domain_id: dom-trn2-02
    vendor: aws_neuron
    interconnect_kind: neuronlink_v3_torus_4x4
    collective_stack: ncc_neuronlink
    node_ids: [trn2-02]
nodes:
  - node_id: b300-8x
    display_name: "8x B300"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: dom-b300-8x
    tailscale_ip: "100.64.10.1"
    hypervisor: { kind: cuda-magic-box }
    cost: { cost_tier: flagship }
  - node_id: b300-1x
    display_name: "1x B300 MPS-on-MIG"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 1
    hbm_gib_per_device: 268.59
    fabric_domain_id: dom-b300-1x
    tailscale_ip: "100.64.10.2"
    hypervisor: { kind: cuda-magic-box }
    cost: { cost_tier: workhorse }
  - node_id: h100nvl-4x
    display_name: "4x H100 NVL"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: H100_NVL
    arch: sm_90a
    device_count: 4
    hbm_gib_per_device: 93.58
    fabric_domain_id: dom-h100nvl
    tailscale_ip: "100.64.10.3"
    hypervisor: { kind: cuda-magic-box }
    cost: { cost_tier: economy }
  - node_id: mi355x-8x
    display_name: "8x MI355X SPX"
    provider: amd_dev_cloud
    region: us-central
    vendor: amd
    sku: MI355X
    arch: gfx950
    device_count: 8
    hbm_gib_per_device: 288.0
    fabric_domain_id: dom-mi355x-spx
    tailscale_ip: "100.64.20.1"
    hypervisor: { kind: rocm-magic-box }
    cost: { cost_tier: workhorse }
  - node_id: mi355x-cpx
    display_name: "1x MI355X CPX"
    provider: amd_dev_cloud
    region: us-central
    vendor: amd
    sku: MI355X
    arch: gfx950
    device_count: 1
    hbm_gib_per_device: 288.0
    fabric_domain_id: dom-mi355x-cpx
    tailscale_ip: "100.64.20.2"
    hypervisor: { kind: rocm-magic-box }
    cost: { cost_tier: economy }
  - node_id: trn2-01
    display_name: "trn2 8+8"
    provider: aws_ec2
    region: us-east-2
    vendor: aws_neuron
    sku: trn2.48xlarge
    arch: trn2_ncv3
    device_count: 16
    hbm_gib_per_device: 96.0
    fabric_domain_id: dom-trn2-01
    tailscale_ip: "100.64.30.1"
    hypervisor: { kind: nki-magic-box }
    cost: { cost_tier: spot_burst }
  - node_id: trn2-02
    display_name: "trn2 10+2"
    provider: aws_ec2
    region: us-east-2
    vendor: aws_neuron
    sku: trn2.48xlarge
    arch: trn2_ncv3
    device_count: 16
    hbm_gib_per_device: 96.0
    fabric_domain_id: dom-trn2-02
    tailscale_ip: "100.64.30.2"
    hypervisor: { kind: nki-magic-box }
    cost: { cost_tier: spot_burst }
pools:
  - pool_id: pool-b300-vanilla
    model_id: frontier-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: dom-b300-8x
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: b300-8x-vanilla
        node_id: b300-8x
        endpoint: "http://100.64.10.1:8000"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: false
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice: { kind: nvidia_exclusive, gpu_indices: [0, 1, 2, 3] }
  - pool_id: pool-b300-surgical
    model_id: frontier-750b
    role: canary_surgical
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: dom-b300-8x
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: surgical
    patch_env_var: CUDA_BOX_USE_PATCH
    cost_tier: flagship
    priority: 15
    slices:
      - slice_id: b300-8x-surgical
        node_id: b300-8x
        endpoint: "http://100.64.10.1:8001"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 1074.36
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 4, pp: 1, ep: 4, dp: 1 }
        hardware_slice: { kind: nvidia_exclusive, gpu_indices: [4, 5, 6, 7] }
  - pool_id: pool-mi355x-spx
    model_id: frontier-750b
    role: flagship_reasoning
    sla_tier: realtime
    vendor: amd
    fabric_domain_id: dom-mi355x-spx
    weight_dtype: mxfp4
    require_native_quant: true
    engine: sglang
    patch_mode: surgical
    patch_env_var: ROCM_BOX_USE_PATCH
    cost_tier: workhorse
    priority: 20
    slices:
      - slice_id: mi355x-island-a
        node_id: mi355x-8x
        endpoint: "http://100.64.20.1:30000"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 1152.0
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 4, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: amd_spx, gpu_indices: [0, 1, 2, 3], compute_mode: SPX, memory_mode: NPS1 }
  - pool_id: pool-trn2-mxfp4
    model_id: frontier-750b
    role: flagship_reasoning
    sla_tier: batch
    vendor: aws_neuron
    fabric_domain_id: dom-trn2-01
    weight_dtype: mxfp4
    require_native_quant: false
    engine: nxdi_custom
    patch_mode: surgical
    patch_env_var: NKI_KERNEL_POLICY
    cost_tier: spot_burst
    priority: 30
    slices:
      - slice_id: trn2-01-s1
        node_id: trn2-01
        endpoint: "http://100.64.30.1:8000"
        telemetry_adapter: nki_gateway_prometheus
        hbm_budget_gib: 768.0
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 32, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: aws_trn2_lnc, chips: 8, lnc_config: 2, visible_lnc_cores: "0-31" }
      - slice_id: trn2-01-s2
        node_id: trn2-01
        endpoint: "http://100.64.30.1:8001"
        telemetry_adapter: nki_gateway_prometheus
        hbm_budget_gib: 768.0
        max_context_tokens: 131072
        use_patch: true
        parallelism: { tp: 32, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: aws_trn2_lnc, chips: 8, lnc_config: 2, visible_lnc_cores: "32-63" }
  - pool_id: pool-trn2-ergo
    model_id: ergo-1.1t
    role: flagship_reasoning
    sla_tier: standard
    vendor: aws_neuron
    fabric_domain_id: dom-trn2-02
    weight_dtype: mxfp4
    require_native_quant: false
    engine: nxdi_custom
    patch_mode: surgical
    patch_env_var: NKI_KERNEL_POLICY
    cost_tier: spot_burst
    priority: 10
    slices:
      - slice_id: trn2-02-pool-a
        node_id: trn2-02
        endpoint: "http://100.64.30.2:8000"
        telemetry_adapter: nki_gateway_prometheus
        hbm_budget_gib: 960.0
        max_context_tokens: 32768
        use_patch: true
        parallelism: { tp: 8, pp: 5, ep: 1, dp: 1 }
        hardware_slice: { kind: aws_trn2_lnc, chips: 10, lnc_config: 2, visible_lnc_cores: "16-23,32-63" }
  - pool_id: pool-b300-mig-mps
    model_id: specialist-mix
    role: workhorse_chat
    sla_tier: standard
    vendor: nvidia
    fabric_domain_id: dom-b300-1x
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: workhorse
    priority: 10
    slices:
      - slice_id: b300-1x-mig4g
        node_id: b300-1x
        endpoint: "http://100.64.10.2:8000"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 134.30
        max_context_tokens: 131072
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mig, gpu_indices: [0], mig_profile: "4g.135gb", mig_slice_id: slice_4g }
      - slice_id: b300-1x-mps-a
        node_id: b300-1x
        endpoint: "http://100.64.10.2:8001"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 80.0
        max_context_tokens: 65536
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mps_on_mig, gpu_indices: [0], mig_profile: "3g.135gb", mig_slice_id: slice_3g_shared, mps_active_thread_pct: 60.0, mps_pinned_mem_limit_gib: 80.0 }
      - slice_id: b300-1x-mps-b
        node_id: b300-1x
        endpoint: "http://100.64.10.2:8002"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 53.4
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mps_on_mig, gpu_indices: [0], mig_profile: "3g.135gb", mig_slice_id: slice_3g_shared, mps_active_thread_pct: 40.0, mps_pinned_mem_limit_gib: 53.4 }
  - pool_id: pool-h100nvl-hybrid
    model_id: specialist-mix
    role: planner
    sla_tier: standard
    vendor: nvidia
    fabric_domain_id: dom-h100nvl
    weight_dtype: awq_int4
    require_native_quant: false
    engine: sglang
    patch_mode: vanilla
    cost_tier: economy
    priority: 20
    slices:
      - slice_id: h100-pair01
        node_id: h100nvl-4x
        endpoint: "http://100.64.10.3:8000"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 187.16
        max_context_tokens: 65536
        use_patch: false
        parallelism: { tp: 2, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_exclusive, gpu_indices: [0, 1] }
      - slice_id: h100-mig4g
        node_id: h100nvl-4x
        endpoint: "http://100.64.10.3:8001"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 46.79
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mig, gpu_indices: [2], mig_profile: "4g.47gb", mig_slice_id: slice_4g }
      - slice_id: h100-mig3g
        node_id: h100nvl-4x
        endpoint: "http://100.64.10.3:8002"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 46.79
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mig, gpu_indices: [2], mig_profile: "3g.47gb", mig_slice_id: slice_3g }
      - slice_id: h100-mps60
        node_id: h100nvl-4x
        endpoint: "http://100.64.10.3:8003"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 56.0
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mps, gpu_indices: [3], mps_active_thread_pct: 60.0, mps_pinned_mem_limit_gib: 56.0 }
      - slice_id: h100-mps40
        node_id: h100nvl-4x
        endpoint: "http://100.64.10.3:8004"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 36.98
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_mps, gpu_indices: [3], mps_active_thread_pct: 40.0, mps_pinned_mem_limit_gib: 36.98 }
  - pool_id: pool-embed-cpx-trn2
    model_id: bge-m3-bf16
    role: embedding
    sla_tier: realtime
    vendor: amd
    fabric_domain_id: dom-mi355x-cpx
    weight_dtype: bf16
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: economy
    priority: 10
    slices:
      - slice_id: mi355x-cpx-s4
        node_id: mi355x-cpx
        endpoint: "http://100.64.20.2:30001"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 36.0
        max_context_tokens: 8192
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: amd_cpx, gpu_indices: [0], compute_mode: CPX, memory_mode: NPS4, xcd_slice_indices: [4] }
      - slice_id: mi355x-cpx-s5
        node_id: mi355x-cpx
        endpoint: "http://100.64.20.2:30002"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 36.0
        max_context_tokens: 8192
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: amd_cpx, gpu_indices: [0], compute_mode: CPX, memory_mode: NPS4, xcd_slice_indices: [5] }
  - pool_id: pool-embed-trn2
    model_id: bge-m3-bf16
    role: embedding
    sla_tier: batch
    vendor: aws_neuron
    fabric_domain_id: dom-trn2-02
    weight_dtype: bf16
    require_native_quant: true
    engine: nxdi_custom
    patch_mode: surgical
    patch_env_var: NKI_KERNEL_POLICY
    cost_tier: spot_burst
    priority: 20
    slices:
      - slice_id: trn2-02-pool-c
        node_id: trn2-02
        endpoint: "http://100.64.30.2:8002"
        telemetry_adapter: nki_gateway_prometheus
        hbm_budget_gib: 192.0
        max_context_tokens: 8192
        use_patch: true
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 8 }
        hardware_slice: { kind: aws_trn2_lnc, chips: 2, lnc_config: 2, visible_lnc_cores: "24-31" }
models:
  - model_id: frontier-750b
    default_sla_tier: realtime
    pool_ids: [pool-b300-vanilla, pool-b300-surgical, pool-mi355x-spx, pool-trn2-mxfp4]
    api_protocols: [openai_chat, openai_completions, anthropic_messages]
  - model_id: ergo-1.1t
    default_sla_tier: standard
    pool_ids: [pool-trn2-ergo]
    api_protocols: [openai_chat, anthropic_messages]
  - model_id: specialist-mix
    default_sla_tier: standard
    pool_ids: [pool-b300-mig-mps, pool-h100nvl-hybrid]
    api_protocols: [openai_chat]
  - model_id: bge-m3-bf16
    default_sla_tier: realtime
    pool_ids: [pool-embed-cpx-trn2, pool-embed-trn2]
    api_protocols: [openai_embeddings]
`
		cfg, err := planner.ParseConfig([]byte(fullYAML))
		if err != nil {
			t.Fatalf("ParseConfig(fullYAML) failed: %v", err)
		}
		rep, err := planner.Plan(cfg)
		if err != nil {
			t.Fatalf("Plan(fullYAML) failed: %v", err)
		}
		if !rep.Feasible || rep.HasWarnings {
			t.Fatalf("expected Feasible=true and HasWarnings=false for full 3-vendor matrix, got Feasible=%t HasWarnings=%t violations=%+v",
				rep.Feasible, rep.HasWarnings, rep.Violations)
		}
	})

	t.Run("guard01_cross_vendor_fabric_domain", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Nodes = append(cfg.Nodes, planner.NodeConfig{
			NodeID: "amd-mi355x-01", DisplayName: "AMD", Provider: "amd_dev_cloud", Region: "us",
			Vendor: planner.VendorAMD, SKU: "MI355X", Arch: "gfx950", DeviceCount: 8, HBMGiBPerDevice: 288.0,
			FabricDomainID: "fabric-b300-01", TailscaleIP: "100.64.20.1",
			Hypervisor: planner.HypervisorConfig{Kind: planner.HypervisorROCm},
			Cost:       planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		})
		cfg.FabricDomains[0].NodeIDs = append(cfg.FabricDomains[0].NodeIDs, "amd-mi355x-01")
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode01, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-01 ERROR for cross-vendor fabric domain, got %+v", vs)
		}
	})

	t.Run("guard02_cross_vendor_kv_transfer_domain", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.FabricDomains = append(cfg.FabricDomains, planner.FabricDomainConfig{
			DomainID: "fabric-amd-01", Vendor: planner.VendorAMD, InterconnectKind: "xgmi_k4", CollectiveStack: "rccl", Scope: "intra_node", NodeIDs: []string{"amd-01"},
		})
		cfg.Nodes = append(cfg.Nodes, planner.NodeConfig{
			NodeID: "amd-01", DisplayName: "AMD", Provider: "amd_dev_cloud", Region: "us",
			Vendor: planner.VendorAMD, SKU: "MI355X", Arch: "gfx950", DeviceCount: 8, HBMGiBPerDevice: 288.0,
			FabricDomainID: "fabric-amd-01", TailscaleIP: "100.64.20.1",
			Hypervisor: planner.HypervisorConfig{Kind: planner.HypervisorROCm},
			Cost:       planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		})
		cfg.Pools[0].Slices[0].KVTransferDomain = "kv-shared-illegal"
		cfg.Pools = append(cfg.Pools, planner.PoolConfig{
			PoolID: "pool-amd", ModelID: "flamo-deepseek-750b", Role: "flagship_reasoning", SLATier: planner.SLARealtime,
			Vendor: planner.VendorAMD, FabricDomainID: "fabric-amd-01", WeightDType: planner.QuantMXFP4, RequireNativeQuant: true,
			Engine: "sglang", PatchMode: planner.PatchVanilla, CostTier: planner.CostWorkhorse, Priority: 20,
			Slices: []planner.SliceConfig{{
				SliceID: "amd-s1", NodeID: "amd-01", Endpoint: "http://100.64.20.1:30000", TelemetryAdapter: planner.AdapterSGLang,
				KVTransferDomain: "kv-shared-illegal", HBMBudgetGiB: 1152.0, MaxContextTokens: 131072, UsePatch: false,
				Parallelism:   planner.ParallelismConfig{TP: 4, PP: 1, EP: 1, DP: 1},
				HardwareSlice: planner.HardwareSliceConfig{Kind: "amd_spx", GPUIndices: []int{0, 1, 2, 3}, ComputeMode: "SPX", MemoryMode: "NPS1"},
			}},
		})
		cfg.Models[0].PoolIDs = append(cfg.Models[0].PoolIDs, "pool-amd")
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode02, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-02 ERROR for cross-vendor kv_transfer_domain, got %+v", vs)
		}
	})

	t.Run("guard03_wrong_hypervisor_and_arch", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Nodes[0].Hypervisor.Kind = planner.HypervisorROCm
		cfg.Nodes[0].Arch = "sm_90a"
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode03, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-03 ERROR, got %+v", vs)
		}
	})

	t.Run("guard04_h100nvl_non_bridge_pair_and_mig_tp2", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.FabricDomains[0].InterconnectKind = "nvlink_bridge_pair"
		cfg.Nodes[0].SKU = "H100_NVL"
		cfg.Nodes[0].Arch = "sm_90a"
		cfg.Nodes[0].DeviceCount = 4
		cfg.Nodes[0].HBMGiBPerDevice = 93.58
		cfg.Pools[0].WeightDType = planner.QuantFP8E4M3
		cfg.Pools[0].Slices[0].HBMBudgetGiB = 180.0
		cfg.Pools[0].Slices[0].Parallelism = planner.ParallelismConfig{TP: 2, PP: 1, EP: 1, DP: 1}
		cfg.Pools[0].Slices[0].HardwareSlice = planner.HardwareSliceConfig{Kind: "nvidia_exclusive", GPUIndices: []int{0, 2}}
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 ERROR for H100_NVL non-bridge pair [0,2], got %+v", vs)
		}

		// MIG with tp=2 must also fail.
		cfg.Pools[0].Slices[0].HBMBudgetGiB = 46.0
		cfg.Pools[0].Slices[0].HardwareSlice = planner.HardwareSliceConfig{Kind: "nvidia_mig", GPUIndices: []int{2}, MIGProfile: "4g.47gb"}
		vs = planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 ERROR for MIG tp=2, got %+v", vs)
		}
	})

	t.Run("guard04_amd_nps2_on_mi300x_and_xcd_overlap", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.FabricDomains[0] = planner.FabricDomainConfig{
			DomainID: "fabric-b300-01", Vendor: planner.VendorAMD, InterconnectKind: "xgmi_k4", CollectiveStack: "rccl", Scope: "intra_node", NodeIDs: []string{"brev-b300-01"},
		}
		cfg.Nodes[0].Vendor = planner.VendorAMD
		cfg.Nodes[0].SKU = "MI300X"
		cfg.Nodes[0].Arch = "gfx942"
		cfg.Nodes[0].HBMGiBPerDevice = 192.0
		cfg.Nodes[0].Hypervisor.Kind = planner.HypervisorROCm
		cfg.Pools[0].Vendor = planner.VendorAMD
		cfg.Pools[0].WeightDType = planner.QuantFP8FNUZ
		cfg.Pools[0].Slices[0].HBMBudgetGiB = 24.0
		cfg.Pools[0].Slices[0].Parallelism = planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1}
		cfg.Pools[0].Slices[0].HardwareSlice = planner.HardwareSliceConfig{
			Kind: "amd_cpx", GPUIndices: []int{0}, ComputeMode: "CPX", MemoryMode: "NPS2", XCDSliceIndices: []int{0},
		}
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 ERROR for NPS2 on MI300X, got %+v", vs)
		}
	})

	t.Run("guard04_trainium_overlapping_lnc_and_trn1_lnc2", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.FabricDomains[0] = planner.FabricDomainConfig{
			DomainID: "fabric-b300-01", Vendor: planner.VendorAWSNeuron, InterconnectKind: "neuronlink_v3_torus_4x4", CollectiveStack: "ncc_neuronlink", Scope: "intra_node", NodeIDs: []string{"brev-b300-01"},
		}
		cfg.Nodes[0].Vendor = planner.VendorAWSNeuron
		cfg.Nodes[0].SKU = "trn2.48xlarge"
		cfg.Nodes[0].Arch = "trn2_ncv3"
		cfg.Nodes[0].DeviceCount = 16
		cfg.Nodes[0].HBMGiBPerDevice = 96.0
		cfg.Nodes[0].Hypervisor.Kind = planner.HypervisorNKI
		cfg.Pools[0].Vendor = planner.VendorAWSNeuron
		cfg.Pools[0].WeightDType = planner.QuantFP8E4M3
		cfg.Pools[0].Slices = []planner.SliceConfig{
			{
				SliceID: "trn-s1", NodeID: "brev-b300-01", Endpoint: "http://100.64.10.1:8000", TelemetryAdapter: planner.AdapterNKIGateway,
				HBMBudgetGiB: 768.0, MaxContextTokens: 32768, UsePatch: true,
				Parallelism:   planner.ParallelismConfig{TP: 32, PP: 1, EP: 1, DP: 1},
				HardwareSlice: planner.HardwareSliceConfig{Kind: "aws_trn2_lnc", Chips: 8, LNCConfig: 2, VisibleLNCCores: "0-31"},
			},
			{
				SliceID: "trn-s2", NodeID: "brev-b300-01", Endpoint: "http://100.64.10.1:8001", TelemetryAdapter: planner.AdapterNKIGateway,
				HBMBudgetGiB: 768.0, MaxContextTokens: 32768, UsePatch: true,
				Parallelism:   planner.ParallelismConfig{TP: 32, PP: 1, EP: 1, DP: 1},
				HardwareSlice: planner.HardwareSliceConfig{Kind: "aws_trn2_lnc", Chips: 8, LNCConfig: 2, VisibleLNCCores: "16-47"},
			},
		}
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 ERROR for overlapping visible_lnc_cores, got %+v", vs)
		}

		// LNC=2 on trn1.2xlarge must fail.
		cfg.FabricDomains[0].InterconnectKind = "local_pcie"
		cfg.Nodes[0].SKU = "trn1.2xlarge"
		cfg.Nodes[0].Arch = "trn1_ncv2"
		cfg.Nodes[0].DeviceCount = 1
		cfg.Nodes[0].HBMGiBPerDevice = 32.0
		cfg.Pools[0].WeightDType = planner.QuantBF16
		cfg.Pools[0].Slices = []planner.SliceConfig{{
			SliceID: "trn1-s1", NodeID: "brev-b300-01", Endpoint: "http://100.64.10.1:8000", TelemetryAdapter: planner.AdapterNKIGateway,
			HBMBudgetGiB: 32.0, MaxContextTokens: 8192, UsePatch: true,
			Parallelism:   planner.ParallelismConfig{TP: 2, PP: 1, EP: 1, DP: 1},
			HardwareSlice: planner.HardwareSliceConfig{Kind: "aws_trn2_lnc", Chips: 1, LNCConfig: 2, VisibleLNCCores: "0-1"},
		}}
		vs = planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 ERROR for lnc_config=2 on trn1.2xlarge, got %+v", vs)
		}
	})

	t.Run("guard05_quantization_enforcement", func(t *testing.T) {
		// nvfp4 on Hopper (sm_90a) with require_native_quant=true -> ERROR;
		// false -> INFO (Marlin/Humming compatibility, strict-clean exit 0).
		cfg := mustParseValid(t)
		cfg.FabricDomains[0].InterconnectKind = "nvswitch_4"
		cfg.Nodes[0].SKU = "H100_SXM"
		cfg.Nodes[0].Arch = "sm_90a"
		cfg.Nodes[0].HBMGiBPerDevice = 79.65
		cfg.Pools[0].Slices[0].HBMBudgetGiB = 300.0
		cfg.Pools[0].WeightDType = planner.QuantNVFP4
		cfg.Pools[0].RequireNativeQuant = true
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode05, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-05 ERROR for nvfp4 on H100_SXM with require_native_quant=true, got %+v", vs)
		}
		cfg.Pools[0].RequireNativeQuant = false
		rep, err := planner.Plan(cfg)
		if err != nil {
			t.Fatalf("Plan failed: %v", err)
		}
		if !rep.Feasible || rep.HasWarnings || !hasViolation(rep.Violations, planner.GuardCode05, planner.SeverityInfo) {
			t.Fatalf("expected Feasible=true, HasWarnings=false, SeverityInfo for Hopper sm_90a nvfp4 with require_native_quant=false; got %+v", rep)
		}

		// Non-native mxfp8 on Hopper with require_native_quant=false -> WARN (DEGRADED_COMPUTE).
		cfg.Pools[0].WeightDType = planner.QuantMXFP8
		repWarn, err := planner.Plan(cfg)
		if err != nil {
			t.Fatalf("Plan mxfp8 failed: %v", err)
		}
		if !repWarn.Feasible || !repWarn.HasWarnings || !repWarn.HasDegradedCompute {
			t.Fatalf("expected Feasible=true, HasWarnings=true, HasDegradedCompute=true for SW mxfp8 on Hopper; got %+v", repWarn)
		}

		// nvfp4 on AMD -> unconditional ERROR even with require_native_quant=false!
		cfgAMD := mustParseValid(t)
		cfgAMD.FabricDomains[0] = planner.FabricDomainConfig{
			DomainID: "fabric-b300-01", Vendor: planner.VendorAMD, InterconnectKind: "xgmi_k4", CollectiveStack: "rccl", Scope: "intra_node", NodeIDs: []string{"brev-b300-01"},
		}
		cfgAMD.Nodes[0].Vendor = planner.VendorAMD
		cfgAMD.Nodes[0].SKU = "MI355X"
		cfgAMD.Nodes[0].Arch = "gfx950"
		cfgAMD.Nodes[0].HBMGiBPerDevice = 288.0
		cfgAMD.Nodes[0].Hypervisor.Kind = planner.HypervisorROCm
		cfgAMD.Pools[0].Vendor = planner.VendorAMD
		cfgAMD.Pools[0].WeightDType = planner.QuantNVFP4
		cfgAMD.Pools[0].RequireNativeQuant = false
		cfgAMD.Pools[0].Slices[0].HardwareSlice = planner.HardwareSliceConfig{Kind: "amd_spx", GPUIndices: []int{0, 1, 2, 3}, ComputeMode: "SPX", MemoryMode: "NPS1"}
		if vs := planner.Validate(cfgAMD); !hasViolation(vs, planner.GuardCode05, planner.SeverityError) {
			t.Fatalf("expected unconditional MESH-GUARD-05 ERROR for nvfp4 on AMD, got %+v", vs)
		}
	})

	t.Run("guard07_spillover_theorem_and_body_cap", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Weights = planner.ScoreWeights{WCache: 0.50, WQueue: 0.35, WCost: 0.15}
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 ERROR when w_queue <= w_cache, got %+v", vs)
		}

		cfg.Routing.AllowStickyOverload = true
		vs := planner.Validate(cfg)
		if hasViolation(vs, planner.GuardCode07, planner.SeverityError) || !hasViolation(vs, planner.GuardCode07, planner.SeverityWarn) {
			t.Fatalf("expected MESH-GUARD-07 WARN when allow_sticky_overload=true, got %+v", vs)
		}

		cfgBody := mustParseValid(t)
		cfgBody.Routing.MaxRequestBodyBytes = 512
		if vs2 := planner.Validate(cfgBody); !hasViolation(vs2, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 ERROR for max_request_body_bytes < 1024, got %+v", vs2)
		}
	})

	t.Run("guard08_canary_surgical_requires_vanilla_fallback", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Pools[0].Role = "canary_surgical"
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode08, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-08 ERROR when canary_surgical pool lacks vanilla fallback, got %+v", vs)
		}
	})

	t.Run("guard09_rejects_raw_secrets_and_userinfo_url", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Network.Auth.AdminAPIKeyEnv = "sk" + "-live-synthetic-" + strings.Repeat("a", 16)
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-09 ERROR for raw secret in admin_api_key_env, got %+v", vs)
		}

		cfg2 := mustParseValid(t)
		cfg2.Network.Auth.DataPlaneBearerEnv = "ts" + "key-auth-" + strings.Repeat("b", 16)
		if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-09 ERROR for tskey in data_plane_bearer_env, got %+v", vs)
		}

		cfg3 := mustParseValid(t)
		cfg3.Pools[0].Slices[0].Endpoint = "http://" + "admin" + ":" + "redacted" + "@100.64.10.1:8000"
		if vs := planner.Validate(cfg3); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-09 ERROR for embedded URL userinfo, got %+v", vs)
		}
	})
}

func TestPlanner_DeterministicReportAndDefaults(t *testing.T) {
	cfg := mustParseValid(t)

	// Verify founder-locked 16 MiB default and AdminAPIKeyEnv parsing.
	if cfg.Routing.MaxRequestBodyBytes != 16*1024*1024 {
		t.Fatalf("got default MaxRequestBodyBytes=%d, want %d (16 MiB)", cfg.Routing.MaxRequestBodyBytes, 16*1024*1024)
	}
	if cfg.Network.Auth == nil || cfg.Network.Auth.AdminAPIKeyEnv != "MESH_ADMIN_API_KEY" {
		t.Fatalf("expected AdminAPIKeyEnv=MESH_ADMIN_API_KEY, got %+v", cfg.Network.Auth)
	}

	// Verify configurable YAML override for max_request_body_bytes.
	customYAML := strings.Replace(baseValidYAML(), "routing:\n", "routing:\n  max_request_body_bytes: 8388608\n", 1)
	cfgCustom, err := planner.ParseConfig([]byte(customYAML))
	if err != nil {
		t.Fatalf("ParseConfig(customYAML) failed: %v", err)
	}
	if cfgCustom.Routing.MaxRequestBodyBytes != 8388608 {
		t.Fatalf("expected configured MaxRequestBodyBytes=8388608, got %d", cfgCustom.Routing.MaxRequestBodyBytes)
	}

	// Verify sibling hardware catalog lookups and verified capacities.
	trn2, ok := planner.LookupHardwareProfile("TRN2")
	if !ok || trn2.SKU != "trn2.48xlarge" || trn2.HBMGiBPerAccelerator != 96.0 || trn2.PhysicalCoresPerChip != 8 {
		t.Fatalf("unexpected TRN2 profile: ok=%t prof=%+v", ok, trn2)
	}
	trn3, ok := planner.LookupHardwareProfile("TRN3")
	if !ok || trn3.SKU != "trn3.48xlarge" || trn3.HBMGiBPerAccelerator != 128.0 || !trn3.NativeMXFP4 || !trn3.NativeMXFP8 {
		t.Fatalf("unexpected TRN3 profile: ok=%t prof=%+v", ok, trn3)
	}
	b300, ok := planner.LookupHardwareProfile("B300")
	if !ok || b300.SKU != "B300_SXM" || b300.HBMGiBPerAccelerator != 268.59 || !b300.NativeNVFP4 {
		t.Fatalf("unexpected B300 profile: ok=%t prof=%+v", ok, b300)
	}

	// Verify deterministic PlanReport JSON output and all 10 guard statuses.
	rep1, err := planner.Plan(cfg)
	if err != nil {
		t.Fatalf("Plan(cfg) #1 failed: %v", err)
	}
	rep2, err := planner.Plan(cfg)
	if err != nil {
		t.Fatalf("Plan(cfg) #2 failed: %v", err)
	}
	b1, err := json.Marshal(rep1)
	if err != nil {
		t.Fatalf("marshal rep1: %v", err)
	}
	b2, err := json.Marshal(rep2)
	if err != nil {
		t.Fatalf("marshal rep2: %v", err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatalf("non-deterministic Plan output:\n%s\nvs\n%s", b1, b2)
	}
	if !rep1.Feasible || rep1.HasWarnings {
		t.Fatalf("expected Feasible=true HasWarnings=false, got %+v", rep1)
	}
	if len(rep1.Invariants) != 10 {
		t.Fatalf("expected 10 invariants, got %d (%+v)", len(rep1.Invariants), rep1.Invariants)
	}
	for code, st := range rep1.Invariants {
		if st != "PASS" {
			t.Errorf("expected invariant %s == PASS, got %s", code, st)
		}
	}
	if rep1.TotalHBMGiB != 2148.72 || rep1.AllocatedHBMGiB != 1074.36 {
		t.Fatalf("unexpected HBM totals: total=%.2f alloc=%.2f", rep1.TotalHBMGiB, rep1.AllocatedHBMGiB)
	}
}
