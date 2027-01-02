// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV014_RTXPro6000BlackwellAndMIGProfiles(t *testing.T) {
	for _, alias := range []string{"RTX_PRO_6000_BLACKWELL", "RTX_PRO_6000", "G4_RTX_PRO_6000"} {
		prof, ok := planner.LookupHardwareProfile(alias)
		if !ok {
			t.Fatalf("LookupHardwareProfile(%q) returned not found", alias)
		}
		if prof.SKU != "RTX_PRO_6000_BLACKWELL" || prof.Arch != "sm_120" || prof.Vendor != planner.VendorNVIDIA {
			t.Fatalf("unexpected profile for %q: %+v", alias, prof)
		}
		if !prof.NativeNVFP4 || !prof.NativeMXFP4 || !prof.NativeMXFP8 || !prof.NativeFP8 {
			t.Fatalf("expected native Blackwell FP4/FP8 capabilities on RTX_PRO_6000_BLACKWELL: %+v", prof)
		}
		for _, mig := range []string{"1g.24gb", "2g.48gb", "4g.96gb"} {
			if _, exists := prof.MIGProfiles[mig]; !exists {
				t.Fatalf("RTX_PRO_6000_BLACKWELL missing MIG profile %q", mig)
			}
		}
	}

	// Validate valid 1g.24gb, 2g.48gb, and 4g.96gb MIG slices on RTX_PRO_6000_BLACKWELL.
	for _, tc := range []struct {
		profile string
		hbmGiB  float64
	}{
		{profile: "1g.24gb", hbmGiB: 22.0},
		{profile: "2g.48gb", hbmGiB: 44.0},
		{profile: "4g.96gb", hbmGiB: 89.0},
	} {
		t.Run("mig_"+tc.profile, func(t *testing.T) {
			cfg := mustParseValid(t)
			cfg.FabricDomains[0].InterconnectKind = "pcie_gen5"
			cfg.Nodes[0].SKU = "RTX_PRO_6000_BLACKWELL"
			cfg.Nodes[0].Arch = "sm_120"
			cfg.Nodes[0].DeviceCount = 1
			cfg.Nodes[0].HBMGiBPerDevice = 89.41
			cfg.Pools[0].WeightDType = planner.QuantNVFP4
			cfg.Pools[0].RequireNativeQuant = true
			cfg.Pools[0].Slices[0].HBMBudgetGiB = tc.hbmGiB
			cfg.Pools[0].Slices[0].Parallelism = planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1}
			cfg.Pools[0].Slices[0].HardwareSlice = planner.HardwareSliceConfig{
				Kind:       "nvidia_mig",
				GPUIndices: []int{0},
				MIGProfile: tc.profile,
				MIGSliceID: "mig-0",
			}

			if vs := planner.Validate(cfg); hasViolation(vs, "", planner.SeverityError) {
				t.Fatalf("RTX_PRO_6000_BLACKWELL MIG %s failed validation: %+v", tc.profile, vs)
			}
		})
	}
}

func TestV014_EdgeProfilesAppleM4T4AndL4Physics(t *testing.T) {
	makeEdgeConfig := func(
		vendor planner.Vendor,
		sku, arch string,
		hbm float64,
		interconnect, stack string,
		sliceKind, engine string,
		dtype planner.QuantFormat,
		adapter planner.TelemetryAdapter,
		recoveryRole planner.RecoveryRole,
	) *planner.MeshConfig {
		cfg := mustParseValid(t)
		cfg.FabricDomains = []planner.FabricDomainConfig{{
			DomainID:         "fabric-edge-01",
			Vendor:           vendor,
			InterconnectKind: interconnect,
			CollectiveStack:  stack,
			Scope:            "intra_node",
			NodeIDs:          []string{"edge-node-01"},
		}}
		cfg.Nodes = []planner.NodeConfig{{
			NodeID:          "edge-node-01",
			DisplayName:     "Edge Node",
			Provider:        "local",
			Region:          "edge-local",
			Vendor:          vendor,
			SKU:             sku,
			Arch:            arch,
			DeviceCount:     1,
			HBMGiBPerDevice: hbm,
			FabricDomainID:  "fabric-edge-01",
			Hypervisor:      planner.HypervisorConfig{Kind: planner.HypervisorEdge},
			Cost:            planner.NodeCostConfig{CostTier: planner.CostEconomy},
		}}
		cfg.Pools = []planner.PoolConfig{{
			PoolID:             "pool-edge-01",
			ModelID:            "vaegis-4b",
			UpstreamModelID:    "vaegis-4b",
			Role:               "edge_failover",
			SLATier:            planner.SLAStandard,
			Vendor:             vendor,
			FabricDomainID:     "fabric-edge-01",
			WeightDType:        dtype,
			RequireNativeQuant: false,
			Engine:             engine,
			RecoveryRole:       recoveryRole,
			PatchMode:          planner.PatchVanilla,
			PatchEnvVar:        "EDGE_BOX_USE_PATCH",
			CostTier:           planner.CostEconomy,
			Priority:           50,
			Slices: []planner.SliceConfig{{
				SliceID:          "edge-sl-01",
				NodeID:           "edge-node-01",
				Endpoint:         "http://127.0.0.1:18091",
				HealthPath:       "/health",
				MetricsPath:      "/metrics",
				TelemetryAdapter: adapter,
				HBMBudgetGiB:     hbm * 0.75,
				MaxContextTokens: 8192,
				Parallelism:      planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1},
				HardwareSlice:    planner.HardwareSliceConfig{Kind: sliceKind},
			}},
		}}
		cfg.Models = []planner.ModelConfig{{
			ModelID:        "vaegis-4b",
			DefaultSLATier: planner.SLAStandard,
			PoolIDs:        []string{"pool-edge-01"},
			APIProtocols:   []string{"openai_chat"},
		}}
		return cfg
	}

	t.Run("apple_m4_16g_gguf_and_mlx_4bit_pass", func(t *testing.T) {
		cfgGGUF := makeEdgeConfig(
			planner.VendorAppleSilicon, "APPLE_M4_16G", "apple_m4", 16.0,
			"apple_unified_fabric", "metal", "apple_unified_metal",
			"llama_cpp", planner.QuantGGUFQ4KM, planner.AdapterLlamaCpp, planner.RecoveryRoleEdgeAutonomous,
		)
		if vs := planner.Validate(cfgGGUF); hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("APPLE_M4_16G gguf_q4_k_m failed validation: %+v", vs)
		}

		cfgMLX := makeEdgeConfig(
			planner.VendorAppleSilicon, "APPLE_M4_16G", "apple_m4", 16.0,
			"apple_unified_fabric", "metal", "apple_unified_metal",
			"mlx_lm", planner.QuantMLX4Bit, planner.AdapterPassiveOnly, planner.RecoveryRoleEdgeAutonomous,
		)
		if vs := planner.Validate(cfgMLX); hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("APPLE_M4_16G mlx_4bit failed validation: %+v", vs)
		}
	})

	t.Run("nvidia_t4_16g_fail_closed_on_bf16_fp8_nvfp4_allows_gguf_and_fp16", func(t *testing.T) {
		for _, forbidden := range []planner.QuantFormat{
			planner.QuantBF16,
			planner.QuantFP8E4M3,
			planner.QuantFP8FNUZ,
			planner.QuantFP8OCP,
			planner.QuantNVFP4,
			planner.QuantMXFP4,
			planner.QuantMXFP8,
			planner.QuantMLX4Bit,
		} {
			cfgBad := makeEdgeConfig(
				planner.VendorEdgeGeneric, "NVIDIA_T4_16G", "sm_75", 16.0,
				"local_pcie", "none_single_slice", "edge_single_gpu",
				"llama_cpp", forbidden, planner.AdapterLlamaCpp, planner.RecoveryRoleStandbyDR,
			)
			if vs := planner.Validate(cfgBad); !hasViolation(vs, planner.GuardCode05, planner.SeverityError) {
				t.Errorf("NVIDIA_T4_16G MUST reject %s with MESH-GUARD-05 ERROR, got %+v", forbidden, vs)
			}
		}

		for _, allowed := range []planner.QuantFormat{
			planner.QuantGGUFQ4KM,
			planner.QuantGGUFQ80,
			planner.QuantAWQINT4,
			planner.QuantFP16,
		} {
			cfgOK := makeEdgeConfig(
				planner.VendorEdgeGeneric, "NVIDIA_T4_16G", "sm_75", 16.0,
				"local_pcie", "none_single_slice", "edge_single_gpu",
				"llama_cpp", allowed, planner.AdapterLlamaCpp, planner.RecoveryRoleStandbyDR,
			)
			if vs := planner.Validate(cfgOK); hasViolation(vs, "", planner.SeverityError) {
				t.Errorf("NVIDIA_T4_16G should allow %s, got errors: %+v", allowed, vs)
			}
		}
	})

	t.Run("nvidia_l4_24g_allows_fp8_bf16_and_gguf", func(t *testing.T) {
		for _, allowed := range []planner.QuantFormat{
			planner.QuantFP8E4M3,
			planner.QuantBF16,
			planner.QuantGGUFQ4KM,
		} {
			cfgOK := makeEdgeConfig(
				planner.VendorEdgeGeneric, "NVIDIA_L4_24G", "sm_89", 24.0,
				"local_pcie", "none_single_slice", "edge_single_gpu",
				"vllm", allowed, planner.AdapterVLLM, planner.RecoveryRoleStandbyDR,
			)
			if vs := planner.Validate(cfgOK); hasViolation(vs, "", planner.SeverityError) {
				t.Errorf("NVIDIA_L4_24G should allow %s, got errors: %+v", allowed, vs)
			}
		}
	})

	t.Run("recovery_role_and_failback_hold_sec_validation", func(t *testing.T) {
		for _, validRole := range []planner.RecoveryRole{
			"",
			planner.RecoveryRolePrimary,
			planner.RecoveryRoleStandbyDR,
			planner.RecoveryRoleEdgeAutonomous,
		} {
			cfg := mustParseValid(t)
			cfg.Pools[0].RecoveryRole = validRole
			cfg.Routing.RecoveryFailbackHoldSec = 45
			if vs := planner.Validate(cfg); hasViolation(vs, "", planner.SeverityError) {
				t.Errorf("valid recovery_role %q failed: %+v", validRole, vs)
			}
		}

		cfgBadRole := mustParseValid(t)
		cfgBadRole.Pools[0].RecoveryRole = planner.RecoveryRole("cold_backup")
		if vs := planner.Validate(cfgBadRole); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for invalid recovery_role, got %+v", vs)
		}

		cfgBadHold := mustParseValid(t)
		cfgBadHold.Routing.RecoveryFailbackHoldSec = -5
		if vs := planner.Validate(cfgBadHold); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for negative recovery_failback_hold_sec, got %+v", vs)
		}
	})
}
