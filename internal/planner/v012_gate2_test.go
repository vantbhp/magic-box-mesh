// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestGate2_G1QueueCapsValidation(t *testing.T) {
	t.Run("valid_global_and_slice_queue_caps", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Normalization.QueueSoftCap = 8
		cfg.Routing.Normalization.QueueHardCap = 16
		cfg.Pools[0].Slices[0].QueueSoftCap = 4
		cfg.Pools[0].Slices[0].QueueHardCap = 10

		if vs := planner.Validate(cfg); hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected valid queue caps to pass MESH-GUARD-07, got %+v", vs)
		}
	})

	t.Run("invalid_global_soft_ge_hard_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Normalization.QueueSoftCap = 16
		cfg.Routing.Normalization.QueueHardCap = 16
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for queue_soft_cap >= queue_hard_cap, got %+v", vs)
		}
	})

	t.Run("invalid_slice_override_soft_ge_hard_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Normalization.QueueSoftCap = 12
		cfg.Routing.Normalization.QueueHardCap = 20
		// Slice tightens hard cap to 10 without lowering soft cap -> effective 12 >= 10 must error.
		cfg.Pools[0].Slices[0].QueueHardCap = 10
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for effective slice queue_soft_cap >= queue_hard_cap, got %+v", vs)
		}
	})
}

func TestGate2_G2WeightsSlowBurnAndTimeoutOverridesValidation(t *testing.T) {
	t.Run("w_latency_included_in_weight_sum_and_slow_burn_bounds", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Weights = planner.ScoreWeights{
			WCache:   0.30,
			WQueue:   0.50,
			WCost:    0.10,
			WLatency: 0.10,
		}
		cfg.Routing.Normalization.LatencyRefTTFTMs = 1500
		cfg.Routing.Normalization.LatencyRefTBTMs = 40
		cfg.CircuitBreaker.WindowZombieCountToTrip = 3
		cfg.CircuitBreaker.SlowBurnTTFTRatio = 4.0
		cfg.CircuitBreaker.SlowBurnTTFTMs = 1200
		cfg.CircuitBreaker.SlowBurnMinSamples = 5
		cfg.CircuitBreaker.SlowBurnTripOnDegraded = true
		cfg.Pools[0].TTFTTimeoutMs = 20000
		cfg.Pools[0].MaxTBTStallMs = 4000
		cfg.Pools[0].Slices[0].TTFTTimeoutMs = 10000
		cfg.Pools[0].Slices[0].MaxTBTStallMs = 2500

		if vs := planner.Validate(cfg); hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected valid G2 config to pass, got %+v", vs)
		}
	})

	t.Run("invalid_w_latency_sum_and_negative_overrides_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Routing.Weights = planner.ScoreWeights{
			WCache:   0.35,
			WQueue:   0.55,
			WCost:    0.10,
			WLatency: 0.10, // sum = 1.10
		}
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for weight sum 1.10, got %+v", vs)
		}

		cfg2 := mustParseValid(t)
		cfg2.CircuitBreaker.SlowBurnTTFTRatio = 0.5
		if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for slow_burn_ttft_ratio < 1.0, got %+v", vs)
		}

		cfg3 := mustParseValid(t)
		cfg3.Pools[0].Slices[0].MaxTBTStallMs = -100
		if vs := planner.Validate(cfg3); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for negative slice max_tbt_stall_ms, got %+v", vs)
		}
	})
}

func TestGate2_G4StaticColocatedAndHopper4BitInfo(t *testing.T) {
	t.Run("all_nvidia_skus_support_nvidia_static_colocated", func(t *testing.T) {
		for _, sku := range []string{"H100_SXM", "H100_NVL", "H200_SXM", "B200_SXM", "B300_SXM"} {
			prof, ok := planner.LookupHardwareProfile(sku)
			if !ok {
				t.Fatalf("missing NVIDIA SKU %s", sku)
			}
			if !slices.Contains(prof.SupportedSliceKinds, "nvidia_static_colocated") {
				t.Errorf("SKU %s missing nvidia_static_colocated in SupportedSliceKinds: %v", sku, prof.SupportedSliceKinds)
			}
		}
	})

	colocatedYAML := func(hbmQwen float64, kindQwen string, weightDType string, reqNative bool, gpuQwen []int) *planner.MeshConfig {
		cfg := mustParseValid(t)
		cfg.Network.Mode = planner.NetworkLoopbackMock
		cfg.Network.ListenDataPlane = "127.0.0.1:8080"
		cfg.Network.ListenAdmin = "127.0.0.1:9090"
		cfg.Network.AllowedCIDRs = []string{"127.0.0.0/8"}
		cfg.FabricDomains = []planner.FabricDomainConfig{{
			DomainID:         "fabric-h100nvl",
			Vendor:           planner.VendorNVIDIA,
			InterconnectKind: "nvlink_bridge_pair",
			CollectiveStack:  "nccl",
			Scope:            "intra_node",
			NodeIDs:          []string{"brev-h100nvl-01"},
		}}
		cfg.Nodes = []planner.NodeConfig{{
			NodeID:          "brev-h100nvl-01",
			DisplayName:     "Brev 2x H100 NVL",
			Provider:        "nvidia_brev",
			Region:          "us-west",
			Vendor:          planner.VendorNVIDIA,
			SKU:             "H100_NVL",
			Arch:            "sm_90a",
			DeviceCount:     2,
			HBMGiBPerDevice: 93.58,
			FabricDomainID:  "fabric-h100nvl",
			TailscaleIP:     "127.0.0.1",
			Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorCUDA},
			Cost:            planner.NodeCostConfig{CostTier: planner.CostWorkhorse},
		}}
		cfg.Pools = []planner.PoolConfig{
			{
				PoolID: "pool-nemo", ModelID: "nemo-95b", UpstreamModelID: "nemo-95b",
				Role: "flagship", SLATier: planner.SLARealtime, Vendor: planner.VendorNVIDIA,
				FabricDomainID: "fabric-h100nvl", WeightDType: planner.QuantFP8E4M3, RequireNativeQuant: true,
				Engine: "vllm", PatchMode: planner.PatchVanilla, CostTier: planner.CostWorkhorse, Priority: 10,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-nemo", NodeID: "brev-h100nvl-01", Endpoint: "http://127.0.0.1:30001",
					HealthPath: "/health", MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterVLLM,
					HBMBudgetGiB: 89.84, MaxContextTokens: 32768, UsePatch: false,
					Parallelism:   planner.ParallelismConfig{TP: 2, PP: 1, EP: 1, DP: 1},
					HardwareSlice: planner.HardwareSliceConfig{Kind: "nvidia_static_colocated", GPUIndices: []int{0, 1}},
				}},
			},
			{
				PoolID: "pool-qwen", ModelID: "qwen4-35b", UpstreamModelID: "qwen4-35b",
				Role: "workhorse", SLATier: planner.SLAStandard, Vendor: planner.VendorNVIDIA,
				FabricDomainID: "fabric-h100nvl", WeightDType: planner.QuantFormat(weightDType), RequireNativeQuant: reqNative,
				Engine: "sglang", PatchMode: planner.PatchVanilla, CostTier: planner.CostEconomy, Priority: 20,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-qwen", NodeID: "brev-h100nvl-01", Endpoint: "http://127.0.0.1:30002",
					HealthPath: "/health", MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterSGLang,
					HBMBudgetGiB: hbmQwen, MaxContextTokens: 32768, UsePatch: false,
					Parallelism:   planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
					HardwareSlice: planner.HardwareSliceConfig{Kind: kindQwen, GPUIndices: gpuQwen},
				}},
			},
			{
				PoolID: "pool-muse", ModelID: "muse-30b", UpstreamModelID: "muse-30b",
				Role: "workhorse", SLATier: planner.SLAStandard, Vendor: planner.VendorNVIDIA,
				FabricDomainID: "fabric-h100nvl", WeightDType: planner.QuantMXFP4, RequireNativeQuant: false,
				Engine: "sglang", PatchMode: planner.PatchVanilla, CostTier: planner.CostEconomy, Priority: 20,
				Slices: []planner.SliceConfig{{
					SliceID: "sl-muse", NodeID: "brev-h100nvl-01", Endpoint: "http://127.0.0.1:30003",
					HealthPath: "/health", MetricsPath: "/metrics", TelemetryAdapter: planner.AdapterSGLang,
					HBMBudgetGiB: 35.56, MaxContextTokens: 32768, UsePatch: false,
					Parallelism:   planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
					HardwareSlice: planner.HardwareSliceConfig{Kind: "nvidia_static_colocated", GPUIndices: []int{1}},
				}},
			},
		}
		cfg.Models = []planner.ModelConfig{
			{ModelID: "nemo-95b", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"pool-nemo"}},
			{ModelID: "qwen4-35b", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"pool-qwen"}},
			{ModelID: "muse-30b", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"pool-muse"}},
		}
		return cfg
	}

	t.Run("3_model_single_host_colocated_passes_strict_with_hopper_4bit_info", func(t *testing.T) {
		cfg := colocatedYAML(35.56, "nvidia_static_colocated", string(planner.QuantNVFP4), false, []int{0})
		rep, err := planner.Plan(cfg)
		if err != nil {
			t.Fatalf("Plan failed: %v", err)
		}
		if !rep.Feasible || rep.HasWarnings {
			t.Fatalf("expected Feasible=true and HasWarnings=false (strict exit 0), got %+v", rep)
		}
		if !hasViolation(rep.Violations, planner.GuardCode05, planner.SeverityInfo) {
			t.Fatalf("expected MESH-GUARD-05 INFO for Hopper sm_90a nvfp4/mxfp4, got %+v", rep.Violations)
		}
	})

	t.Run("cumulative_per_gpu_hbm_overflow_rejected", func(t *testing.T) {
		// GPU 0 gets 89.84/2 (44.92) + 55.0 = 99.92 > 93.58 GiB -> ERROR!
		cfg := colocatedYAML(55.0, "nvidia_static_colocated", string(planner.QuantNVFP4), false, []int{0})
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 error for cumulative GPU HBM overflow, got %+v", vs)
		}
	})

	t.Run("mixing_static_colocated_and_exclusive_on_same_gpu_rejected", func(t *testing.T) {
		cfg := colocatedYAML(35.56, "nvidia_exclusive", string(planner.QuantNVFP4), false, []int{0})
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 error for mixing nvidia_static_colocated and nvidia_exclusive, got %+v", vs)
		}
	})

	t.Run("gpu_count_mismatch_tp_pp_dp_rejected", func(t *testing.T) {
		cfg := colocatedYAML(35.56, "nvidia_static_colocated", string(planner.QuantNVFP4), false, []int{0, 1})
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 error when len(gpu_indices) != tp*pp*dp, got %+v", vs)
		}
	})

	t.Run("hopper_nvfp4_with_require_native_quant_true_still_errors", func(t *testing.T) {
		cfg := colocatedYAML(35.56, "nvidia_static_colocated", string(planner.QuantNVFP4), true, []int{0})
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode05, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-05 ERROR when require_native_quant=true on Hopper nvfp4, got %+v", vs)
		}
	})
}

func TestGate2_G4LoadConfigWithFragments(t *testing.T) {
	dir := t.TempDir()

	basePath := filepath.Join(dir, "base.yaml")
	baseYAML := `apiVersion: magic-box-mesh/v1
kind: MeshConfig
metadata:
  name: frag-merged-mesh
  cluster_id: frag-cluster-01
  environment: dev
network:
  mode: loopback_mock
  listen_data_plane: "127.0.0.1:8080"
  listen_admin: "127.0.0.1:9090"
  require_private_bind: true
  allowed_cidrs: ["127.0.0.0/8"]
routing:
  algorithm: composite_kv_queue_cost
  weights: { w_cache: 0.35, w_queue: 0.55, w_cost: 0.10 }
telemetry:
  enabled: true
  scrape_interval_ms: 500
  scrape_timeout_ms: 300
  stale_after_ms: 1500
circuit_breaker:
  enabled: true
canary:
  enabled: false
  experiments: []
fabric_domains: []
nodes: []
pools: []
models: []
`
	if err := os.WriteFile(basePath, []byte(baseYAML), 0o600); err != nil {
		t.Fatalf("write base.yaml: %v", err)
	}

	frag1Path := filepath.Join(dir, "frag1.yaml")
	frag1YAML := `schema_version: magic-box-node/v1
fabric_domains:
  - domain_id: fabric-nv-01
    vendor: nvidia
    interconnect_kind: nvswitch_5
    collective_stack: nccl
    scope: intra_node
    node_ids: [node-nv-1]
nodes:
  - node_id: node-nv-1
    display_name: "NVIDIA Node 1"
    provider: nvidia_brev
    region: us-west
    vendor: nvidia
    sku: B300_SXM
    arch: sm_103a
    device_count: 8
    hbm_gib_per_device: 268.59
    fabric_domain_id: fabric-nv-01
    tailscale_ip: "127.0.0.1"
    hypervisor: { kind: cuda-magic-box }
    cost: { cost_tier: flagship }
pools:
  - pool_id: pool-nv-1
    model_id: shared-llm
    upstream_model_id: shared-llm
    role: flagship
    sla_tier: realtime
    vendor: nvidia
    fabric_domain_id: fabric-nv-01
    weight_dtype: nvfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: flagship
    priority: 10
    slices:
      - slice_id: sl-nv-1
        node_id: node-nv-1
        endpoint: "http://127.0.0.1:30001"
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 200.0
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: nvidia_exclusive, gpu_indices: [0] }
models:
  - model_id: shared-llm
    default_sla_tier: realtime
    pool_ids: [pool-nv-1]
    api_protocols: [openai_chat]
`
	if err := os.WriteFile(frag1Path, []byte(frag1YAML), 0o600); err != nil {
		t.Fatalf("write frag1.yaml: %v", err)
	}

	frag2Path := filepath.Join(dir, "frag2.yaml")
	frag2YAML := `schema_version: magic-box-node/v1
fabric_domains:
  - domain_id: fabric-amd-01
    vendor: amd
    interconnect_kind: xgmi_full_8
    collective_stack: rccl
    scope: intra_node
    node_ids: [node-amd-1]
nodes:
  - node_id: node-amd-1
    display_name: "AMD Node 1"
    provider: amd_dev_cloud
    region: us-east
    vendor: amd
    sku: MI355X
    arch: gfx950
    device_count: 8
    hbm_gib_per_device: 288.0
    fabric_domain_id: fabric-amd-01
    tailscale_ip: "127.0.0.1"
    hypervisor: { kind: rocm-magic-box }
    cost: { cost_tier: workhorse }
pools:
  - pool_id: pool-amd-1
    model_id: shared-llm
    upstream_model_id: shared-llm
    role: workhorse
    sla_tier: standard
    vendor: amd
    fabric_domain_id: fabric-amd-01
    weight_dtype: mxfp4
    require_native_quant: true
    engine: sglang
    patch_mode: vanilla
    cost_tier: workhorse
    priority: 20
    slices:
      - slice_id: sl-amd-1
        node_id: node-amd-1
        endpoint: "http://127.0.0.1:30002"
        health_path: "/health"
        metrics_path: "/metrics"
        telemetry_adapter: sglang_prometheus
        hbm_budget_gib: 200.0
        max_context_tokens: 32768
        use_patch: false
        parallelism: { tp: 1, pp: 1, ep: 1, dp: 1 }
        hardware_slice: { kind: amd_spx, gpu_indices: [0], compute_mode: SPX, memory_mode: NPS1 }
models:
  - model_id: shared-llm
    default_sla_tier: standard
    pool_ids: [pool-amd-1]
    api_protocols: [openai_chat, anthropic_messages]
`
	if err := os.WriteFile(frag2Path, []byte(frag2YAML), 0o600); err != nil {
		t.Fatalf("write frag2.yaml: %v", err)
	}

	cfg, err := planner.LoadConfigWithFragments(basePath, []string{frag1Path, frag2Path})
	if err != nil {
		t.Fatalf("LoadConfigWithFragments failed: %v", err)
	}
	if len(cfg.FabricDomains) != 2 || len(cfg.Nodes) != 2 || len(cfg.Pools) != 2 || len(cfg.Models) != 1 {
		t.Fatalf("unexpected merged counts: domains=%d nodes=%d pools=%d models=%d",
			len(cfg.FabricDomains), len(cfg.Nodes), len(cfg.Pools), len(cfg.Models))
	}
	if !slices.Equal(cfg.Models[0].PoolIDs, []string{"pool-nv-1", "pool-amd-1"}) {
		t.Fatalf("merged model pool_ids = %v, want [pool-nv-1 pool-amd-1]", cfg.Models[0].PoolIDs)
	}
	vs := planner.Validate(cfg)
	if hasViolation(vs, "", planner.SeverityError) {
		t.Fatalf("merged fragment mesh failed Validate: %+v", vs)
	}

	// Duplicate node_id must fail cleanly.
	if _, dupErr := planner.LoadConfigWithFragments(basePath, []string{frag1Path, frag1Path}); dupErr == nil || !strings.Contains(dupErr.Error(), "duplicate node_id") {
		t.Fatalf("expected duplicate node_id error, got %v", dupErr)
	}

	// Unknown field in fragment must be rejected by KnownFields(true).
	badFrag := filepath.Join(dir, "bad_frag.yaml")
	if err := os.WriteFile(badFrag, []byte("schema_version: magic-box-node/v1\nunknown_field: 123\n"), 0o600); err != nil {
		t.Fatalf("write bad_frag.yaml: %v", err)
	}
	if _, badErr := planner.LoadConfigWithFragments(basePath, []string{badFrag}); badErr == nil {
		t.Fatalf("expected KnownFields(true) rejection on unknown fragment field")
	}

	// Conflicting fabric_domain spec must fail cleanly.
	conflictFrag := filepath.Join(dir, "conflict_frag.yaml")
	conflictYAML := strings.Replace(frag2YAML, "domain_id: fabric-amd-01", "domain_id: fabric-nv-01", 1)
	if err := os.WriteFile(conflictFrag, []byte(conflictYAML), 0o600); err != nil {
		t.Fatalf("write conflict_frag.yaml: %v", err)
	}
	if _, confErr := planner.LoadConfigWithFragments(basePath, []string{frag1Path, conflictFrag}); confErr == nil || !strings.Contains(confErr.Error(), "conflict") {
		t.Fatalf("expected fabric_domain conflict error, got %v", confErr)
	}
}

func TestGate2_G8SafeByDefaultFields(t *testing.T) {
	cfg := mustParseValid(t)
	if cfg.Network.ExposeDebugHeaders {
		t.Fatalf("ExposeDebugHeaders default = true, want false")
	}
	if cfg.Routing.TrustInternalRoutingHeaders {
		t.Fatalf("TrustInternalRoutingHeaders default = true, want false")
	}
	if !planner.IsPrivateBindRequired(cfg) {
		t.Fatalf("RequirePrivateBind default = false, want true")
	}
}
