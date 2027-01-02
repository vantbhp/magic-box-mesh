// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV013_AdditiveSchemaFieldsAndBackwardCompat(t *testing.T) {
	t.Run("all_v013_optional_fields_parse_and_validate", func(t *testing.T) {
		raw := baseValidYAML()
		raw = strings.Replace(raw,
			"hbm_gib_per_device: 268.59",
			"hbm_gib_per_device: 268.59\n    host_ram_gib: 1024.0\n    host_ram_reserve_gib: 64.0",
			1,
		)
		raw = strings.Replace(raw,
			"epsilon_tie_band: 0.02",
			"epsilon_tie_band: 0.02\n    prefill_tokens_soft_cap: 16384\n    max_prefill_tokens_in_flight: 32768",
			1,
		)
		raw = strings.Replace(raw,
			"algorithm: composite_kv_queue_cost",
			"algorithm: composite_kv_queue_cost\n  allow_model_fallback: true\n  priority_lanes:\n    enabled: true\n    realtime: { kv_cap_ratio: 1.0, queue_cap_ratio: 1.0, prefill_cap_ratio: 1.0 }\n    standard: { kv_cap_ratio: 0.90, queue_cap_ratio: 0.90, prefill_cap_ratio: 0.85 }\n    batch: { kv_cap_ratio: 0.75, queue_cap_ratio: 0.70, prefill_cap_ratio: 0.65 }",
			1,
		)
		raw = strings.Replace(raw,
			"max_context_tokens: 131072",
			"max_context_tokens: 131072\n        prefill_tokens_soft_cap: 8192\n        max_prefill_tokens_in_flight: 16384\n        residency_policy: warm_standby_l1\n        host_ram_offload_gib: 48.5\n        sleep_mode:\n          enabled: true\n          backend: vllm_sleep\n          default_level: 1\n          admin_key_env: VLLM_ADMIN_KEY",
			1,
		)

		cfg, err := planner.ParseConfig([]byte(raw))
		if err != nil {
			t.Fatalf("ParseConfig failed on v0.1.3 manifest: %v", err)
		}
		if vs := planner.Validate(cfg); hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("expected valid v0.1.3 config with 0 errors, got %+v", vs)
		}
		if !cfg.Routing.AllowModelFallback || cfg.Routing.PriorityLanes == nil || !cfg.Routing.PriorityLanes.Enabled {
			t.Fatalf("expected AllowModelFallback and PriorityLanes parsed cleanly: %+v", cfg.Routing)
		}
		sl := cfg.Pools[0].Slices[0]
		if sl.ResidencyPolicy != planner.ResidencyWarmStandbyL1 || sl.SleepMode == nil || sl.SleepMode.Backend != planner.SleepBackendVLLM {
			t.Fatalf("expected ResidencyPolicy and SleepMode parsed cleanly: %+v", sl)
		}
	})

	t.Run("flagship_v012_presets_remain_100pct_backward_compatible", func(t *testing.T) {
		for _, name := range []string{
			"flamo_heterogeneous_3vendor.yaml",
			"brev_b300_h100nvl_tiered.yaml",
			"canary_surgical_patch.yaml",
		} {
			path := filepath.Join("..", "..", "configs", "meshes", name)
			cfg, err := planner.LoadConfig(path)
			if err != nil {
				t.Fatalf("LoadConfig(%s) failed: %v", name, err)
			}
			if vs := planner.Validate(cfg); hasViolation(vs, "", planner.SeverityError) {
				t.Fatalf("preset %s failed validation: %+v", name, vs)
			}
		}
	})
}

func TestV013_ValidatorRejectsInvalidResidencySleepPrefillPriorityAndFallback(t *testing.T) {
	t.Run("invalid_residency_and_sleep_mode", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Pools[0].Slices[0].ResidencyPolicy = "hibernating"
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for invalid residency_policy, got %+v", vs)
		}

		cfg2 := mustParseValid(t)
		cfg2.Pools[0].Slices[0].SleepMode = &planner.SleepModeConfig{
			Enabled:      true,
			Backend:      planner.SleepBackendNone,
			DefaultLevel: 1,
		}
		if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for enabled sleep_mode with backend=none, got %+v", vs)
		}

		cfg3 := mustParseValid(t)
		cfg3.Pools[0].Slices[0].SleepMode = &planner.SleepModeConfig{
			Enabled:      true,
			Backend:      planner.SleepBackendVLLM,
			DefaultLevel: 3,
		}
		if vs := planner.Validate(cfg3); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for sleep_mode.default_level=3, got %+v", vs)
		}

		cfg4 := mustParseValid(t)
		cfg4.Pools[0].Slices[0].SleepMode = &planner.SleepModeConfig{
			Enabled:     true,
			Backend:     planner.SleepBackendSGLang,
			AdminKeyEnv: "not-a-valid-env-var-name",
		}
		if vs := planner.Validate(cfg4); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-09 error for raw secret in sleep_mode.admin_key_env, got %+v", vs)
		}
	})

	t.Run("invalid_host_ram_offload_and_prefill_caps", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Nodes[0].HostRAMGiB = -16
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode03, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-03 error for negative host_ram_gib, got %+v", vs)
		}

		cfg2 := mustParseValid(t)
		cfg2.Nodes[0].HostRAMGiB = 128
		cfg2.Nodes[0].HostRAMReserveGiB = 256
		if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode03, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-03 error for host_ram_reserve_gib > host_ram_gib, got %+v", vs)
		}

		cfg3 := mustParseValid(t)
		cfg3.Pools[0].Slices[0].HostRAMOffloadGiB = -1.5
		if vs := planner.Validate(cfg3); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for negative host_ram_offload_gib, got %+v", vs)
		}

		cfg4 := mustParseValid(t)
		cfg4.Routing.Normalization.PrefillTokensSoftCap = 16000
		cfg4.Routing.Normalization.MaxPrefillTokensInFlight = 8000
		if vs := planner.Validate(cfg4); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for global prefill soft > max, got %+v", vs)
		}

		cfg5 := mustParseValid(t)
		cfg5.Routing.Normalization.PrefillTokensSoftCap = 12000
		cfg5.Pools[0].Slices[0].MaxPrefillTokensInFlight = 8000
		if vs := planner.Validate(cfg5); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-07 error for slice effective prefill soft > max, got %+v", vs)
		}
	})

	t.Run("invalid_priority_lane_ratios", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			val  float64
		}{
			{name: "negative", val: -0.1},
			{name: "above_one", val: 1.05},
			{name: "nan", val: math.NaN()},
		} {
			t.Run(tc.name, func(t *testing.T) {
				cfg := mustParseValid(t)
				cfg.Routing.PriorityLanes = &planner.PriorityLanesConfig{
					Enabled: true,
					Batch:   &planner.PriorityLaneBudget{KVCapRatio: tc.val},
				}
				if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode07, planner.SeverityError) {
					t.Fatalf("expected MESH-GUARD-07 error for priority ratio %v, got %+v", tc.val, vs)
				}
			})
		}
	})

	t.Run("fallback_models_unknown_self_cycle_and_valid_dag", func(t *testing.T) {
		makeMultiModel := func() *planner.MeshConfig {
			cfg := mustParseValid(t)
			basePool := cfg.Pools[0]
			cfg.Models = []planner.ModelConfig{
				{ModelID: "m-a", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"pool-a"}},
				{ModelID: "m-b", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"pool-b"}},
				{ModelID: "m-c", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"pool-c"}},
				{ModelID: "m-d", DefaultSLATier: planner.SLABatch, PoolIDs: []string{"pool-d"}},
			}
			cfg.Pools = nil
			for idx, id := range []string{"a", "b", "c", "d"} {
				p := basePool
				p.PoolID = "pool-" + id
				p.ModelID = "m-" + id
				p.UpstreamModelID = "m-" + id
				sl := basePool.Slices[0]
				sl.SliceID = "sl-" + id
				sl.Endpoint = "http://100.64.0.10:" + string(rune('8')) + "00" + string(rune('1'+idx))
				sl.HardwareSlice.GPUIndices = []int{idx}
				p.Slices = []planner.SliceConfig{sl}
				cfg.Pools = append(cfg.Pools, p)
			}
			return cfg
		}

		// Valid diamond DAG: m-a -> [m-b, m-c], m-b -> [m-d], m-c -> [m-d].
		dagCfg := makeMultiModel()
		dagCfg.Models[0].FallbackModels = []string{"m-b", "m-c"}
		dagCfg.Models[1].FallbackModels = []string{"m-d"}
		dagCfg.Models[2].FallbackModels = []string{"m-d"}
		if vs := planner.Validate(dagCfg); hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("valid diamond fallback DAG rejected: %+v", vs)
		}

		// Self-reference rejected.
		selfCfg := makeMultiModel()
		selfCfg.Models[0].FallbackModels = []string{"m-a"}
		if vs := planner.Validate(selfCfg); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for self-referencing fallback_models, got %+v", vs)
		}

		// Unknown model rejected.
		unkCfg := makeMultiModel()
		unkCfg.Models[0].FallbackModels = []string{"m-nonexistent"}
		if vs := planner.Validate(unkCfg); !hasViolation(vs, planner.GuardCode06, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-06 error for unknown fallback model, got %+v", vs)
		}

		// 3-node cycle m-a -> m-b -> m-c -> m-a rejected by DFS cycle detector!
		cycCfg := makeMultiModel()
		cycCfg.Models[0].FallbackModels = []string{"m-b"}
		cycCfg.Models[1].FallbackModels = []string{"m-c"}
		cycCfg.Models[2].FallbackModels = []string{"m-a"}
		vs := planner.Validate(cycCfg)
		foundCycle := false
		for _, v := range vs {
			if v.Code == planner.GuardCode06 && v.Severity == planner.SeverityError && strings.Contains(v.Message, "cyclic fallback_models") {
				foundCycle = true
				break
			}
		}
		if !foundCycle {
			t.Fatalf("expected MESH-GUARD-06 cyclic fallback_models error, got %+v", vs)
		}
	})

	t.Run("standby_residency_2tier_hbm_overcommit_allowed_but_solo_overflow_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Nodes[0].SKU = "H100_NVL"
		cfg.Nodes[0].Arch = "sm_90a"
		cfg.Nodes[0].DeviceCount = 2
		cfg.Nodes[0].HBMGiBPerDevice = 93.58
		cfg.Nodes[0].HostRAMGiB = 1024
		cfg.Nodes[0].HostRAMReserveGiB = 64
		cfg.FabricDomains[0].InterconnectKind = "nvlink_bridge_pair"

		activePool := cfg.Pools[0]
		activePool.PoolID = "pool-active"
		activePool.ModelID = "m-active"
		activePool.UpstreamModelID = "m-active"
		activePool.WeightDType = planner.QuantFP8E4M3
		activeSl := activePool.Slices[0]
		activeSl.SliceID = "sl-active"
		activeSl.Endpoint = "http://100.64.0.10:30001"
		activeSl.HBMBudgetGiB = 170.0
		activeSl.ResidencyPolicy = planner.ResidencyActive
		activeSl.Parallelism = planner.ParallelismConfig{TP: 2, PP: 1, EP: 1, DP: 1}
		activeSl.HardwareSlice = planner.HardwareSliceConfig{Kind: "nvidia_static_colocated", GPUIndices: []int{0, 1}}
		activePool.Slices = []planner.SliceConfig{activeSl}

		standbyPool := activePool
		standbyPool.PoolID = "pool-standby"
		standbyPool.ModelID = "m-standby"
		standbyPool.UpstreamModelID = "m-standby"
		standbySl := activeSl
		standbySl.SliceID = "sl-standby"
		standbySl.Endpoint = "http://100.64.0.10:30002"
		standbySl.HBMBudgetGiB = 80.0
		standbySl.ResidencyPolicy = planner.ResidencyWarmStandbyL1
		standbySl.Parallelism = planner.ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1}
		standbySl.HardwareSlice = planner.HardwareSliceConfig{Kind: "nvidia_static_colocated", GPUIndices: []int{0}}
		standbyPool.Slices = []planner.SliceConfig{standbySl}

		cfg.Pools = []planner.PoolConfig{activePool, standbyPool}
		cfg.Models = []planner.ModelConfig{
			{ModelID: "m-active", DefaultSLATier: planner.SLARealtime, PoolIDs: []string{"pool-active"}},
			{ModelID: "m-standby", DefaultSLATier: planner.SLAStandard, PoolIDs: []string{"pool-standby"}},
		}

		// Active (85 GiB/GPU) + Warm Standby L1 (80 GiB solo on GPU 0) must PASS MESH-GUARD-04.
		if vs := planner.Validate(cfg); hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("expected active + warm_standby_l1 2-tier overcommit to pass, got %+v", vs)
		}
		rep, err := planner.Plan(cfg)
		if err != nil {
			t.Fatalf("Plan failed: %v", err)
		}
		if rep.Nodes[0].AllocatedHBMGiB != 170.0 {
			t.Fatalf("AllocatedHBMGiB = %.2f, want 170.00 (active slices only)", rep.Nodes[0].AllocatedHBMGiB)
		}

		// Standby slice exceeding solo physical GPU HBM (> 93.58 GiB) must still FAIL MESH-GUARD-04.
		cfg.Pools[1].Slices[0].HBMBudgetGiB = 100.0
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode04, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-04 error when standby solo HBM exceeds GPU capacity, got %+v", vs)
		}
	})
}
