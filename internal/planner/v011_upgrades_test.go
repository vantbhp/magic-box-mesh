// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestContract_MagicBoxNodeV1SchemaMatchesEnums(t *testing.T) {
	schemaPath := filepath.Join("..", "..", "contracts", "magic-box-node.v1.schema.json")
	raw, err := os.ReadFile(schemaPath)
	if err != nil {
		t.Fatalf("read contract schema %s: %v", schemaPath, err)
	}

	var doc struct {
		Schema     string `json:"$schema"`
		ID         string `json:"$id"`
		Title      string `json:"title"`
		Invariants struct {
			AWQBytesPerParam float64           `json:"awq_int4_bytes_per_param"`
			KillSwitches     map[string]string `json:"patch_kill_switch_env_by_hypervisor"`
		} `json:"x-magic-box-invariants"`
		Defs map[string]struct {
			Enum       []string `json:"enum"`
			Properties map[string]struct {
				Enum []any `json:"enum"`
			} `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("contracts/magic-box-node.v1.schema.json is not valid JSON: %v", err)
	}
	if doc.Schema == "" || doc.Title == "" {
		t.Fatalf("contract schema missing $schema or title")
	}
	if doc.Invariants.AWQBytesPerParam != 0.5625 {
		t.Fatalf("awq_int4_bytes_per_param = %v, want 0.5625", doc.Invariants.AWQBytesPerParam)
	}

	wantKillSwitches := map[string]string{
		string(planner.HypervisorCUDA): "CUDA_BOX_USE_PATCH",
		string(planner.HypervisorROCm): "ROCM_BOX_USE_PATCH",
		string(planner.HypervisorNKI):  "NKI_KERNEL_POLICY",
		string(planner.HypervisorTPU):  "TPU_BOX_USE_PATCH",
		string(planner.HypervisorEdge): "EDGE_BOX_USE_PATCH",
	}
	for hv, wantEnv := range wantKillSwitches {
		if got := doc.Invariants.KillSwitches[hv]; got != wantEnv {
			t.Errorf("contract kill-switch for %s = %q, want %q", hv, got, wantEnv)
		}
	}

	assertEnumSet := func(defName string, got, want []string) {
		t.Helper()
		g := slices.Clone(got)
		w := slices.Clone(want)
		slices.Sort(g)
		slices.Sort(w)
		if !slices.Equal(g, w) {
			t.Errorf("$defs.%s enum mismatch: schema=%v, schema.go=%v", defName, g, w)
		}
	}

	assertEnumSet("Vendor", doc.Defs["Vendor"].Enum, []string{
		string(planner.VendorNVIDIA),
		string(planner.VendorAMD),
		string(planner.VendorAWSNeuron),
		string(planner.VendorGoogleTPU),
		string(planner.VendorAppleSilicon),
		string(planner.VendorEdgeGeneric),
	})
	assertEnumSet("HypervisorKind", doc.Defs["HypervisorKind"].Enum, []string{
		string(planner.HypervisorCUDA),
		string(planner.HypervisorROCm),
		string(planner.HypervisorNKI),
		string(planner.HypervisorTPU),
		string(planner.HypervisorEdge),
	})
	assertEnumSet("QuantFormat", doc.Defs["QuantFormat"].Enum, []string{
		string(planner.QuantNVFP4),
		string(planner.QuantMXFP4),
		string(planner.QuantMXFP8),
		string(planner.QuantFP8E4M3),
		string(planner.QuantFP8FNUZ),
		string(planner.QuantFP8OCP),
		string(planner.QuantAWQINT4),
		string(planner.QuantBF16),
		string(planner.QuantFP16),
		string(planner.QuantGGUFQ4KM),
		string(planner.QuantGGUFQ80),
		string(planner.QuantMLX4Bit),
	})
	assertEnumSet("SLATier", doc.Defs["SLATier"].Enum, []string{
		string(planner.SLARealtime),
		string(planner.SLAStandard),
		string(planner.SLABatch),
	})
	assertEnumSet("CostTier", doc.Defs["CostTier"].Enum, []string{
		string(planner.CostSpotBurst),
		string(planner.CostEconomy),
		string(planner.CostWorkhorse),
		string(planner.CostFlagship),
	})
	assertEnumSet("PatchMode", doc.Defs["PatchMode"].Enum, []string{
		string(planner.PatchVanilla),
		string(planner.PatchSurgical),
	})
	assertEnumSet("TelemetryAdapter", doc.Defs["TelemetryAdapter"].Enum, []string{
		string(planner.AdapterSGLang),
		string(planner.AdapterVLLM),
		string(planner.AdapterVLLMNeuron),
		string(planner.AdapterNKIGateway),
		string(planner.AdapterLlamaCpp),
		string(planner.AdapterGeneric),
		string(planner.AdapterPassiveOnly),
	})
	assertEnumSet("APIProtocol", doc.Defs["APIProtocol"].Enum, []string{
		"openai_chat",
		"openai_completions",
		"openai_embeddings",
		"anthropic_messages",
	})
	var engineEnums []string
	for _, raw := range doc.Defs["PoolConfig"].Properties["engine"].Enum {
		if s, ok := raw.(string); ok {
			engineEnums = append(engineEnums, s)
		}
	}
	assertEnumSet("PoolConfig.engine", engineEnums, []string{
		"sglang", "vllm", "vllm-neuron", "nxdi_custom", "jetstream", "llama_cpp", "mlx_lm", "ollama", "generic",
	})
	assertEnumSet("RecoveryRole", doc.Defs["RecoveryRole"].Enum, []string{
		string(planner.RecoveryRolePrimary),
		string(planner.RecoveryRoleStandbyDR),
		string(planner.RecoveryRoleEdgeAutonomous),
	})
	assertEnumSet("ResidencyPolicy", doc.Defs["ResidencyPolicy"].Enum, []string{
		string(planner.ResidencyActive),
		string(planner.ResidencyWarmStandbyL1),
		string(planner.ResidencyColdStandbyL2),
	})
	assertEnumSet("SleepBackend", doc.Defs["SleepBackend"].Enum, []string{
		string(planner.SleepBackendVLLM),
		string(planner.SleepBackendSGLang),
		string(planner.SleepBackendNone),
	})
}

func TestLoader_ExplicitZeroRetriesAndEpsilonTieBandPreserved(t *testing.T) {
	// Explicit 0 values MUST be preserved rather than overwritten with defaults (2 / 0.02).
	explicitZero := strings.Replace(baseValidYAML(), "epsilon_tie_band: 0.02", "epsilon_tie_band: 0\n  max_pre_first_byte_retries: 0", 1)
	cfgZero, err := planner.ParseConfig([]byte(explicitZero))
	if err != nil {
		t.Fatalf("ParseConfig explicit zero failed: %v", err)
	}
	if cfgZero.Routing.MaxPreFirstByteRetries == nil || *cfgZero.Routing.MaxPreFirstByteRetries != 0 {
		t.Fatalf("expected explicit MaxPreFirstByteRetries=0, got %v", cfgZero.Routing.MaxPreFirstByteRetries)
	}
	if cfgZero.Routing.EffectiveMaxPreFirstByteRetries() != 0 {
		t.Fatalf("EffectiveMaxPreFirstByteRetries() = %d, want 0", cfgZero.Routing.EffectiveMaxPreFirstByteRetries())
	}
	if cfgZero.Routing.Normalization.EpsilonTieBand == nil || *cfgZero.Routing.Normalization.EpsilonTieBand != 0.0 {
		t.Fatalf("expected explicit EpsilonTieBand=0.0, got %v", cfgZero.Routing.Normalization.EpsilonTieBand)
	}
	if cfgZero.Routing.Normalization.EffectiveEpsilonTieBand() != 0.0 {
		t.Fatalf("EffectiveEpsilonTieBand() = %v, want 0.0", cfgZero.Routing.Normalization.EffectiveEpsilonTieBand())
	}

	// Omitted fields MUST still receive canonical defaults (2 and 0.02).
	omitted := strings.Replace(baseValidYAML(), "    epsilon_tie_band: 0.02\n", "", 1)
	cfgDef, err := planner.ParseConfig([]byte(omitted))
	if err != nil {
		t.Fatalf("ParseConfig omitted fields failed: %v", err)
	}
	if cfgDef.Routing.EffectiveMaxPreFirstByteRetries() != 2 {
		t.Fatalf("default EffectiveMaxPreFirstByteRetries() = %d, want 2", cfgDef.Routing.EffectiveMaxPreFirstByteRetries())
	}
	if cfgDef.Routing.Normalization.EffectiveEpsilonTieBand() != 0.02 {
		t.Fatalf("default EffectiveEpsilonTieBand() = %v, want 0.02", cfgDef.Routing.Normalization.EffectiveEpsilonTieBand())
	}
}

func TestValidator_SSRFMetadataAllowedCIDRsAllModesAndProbePaths(t *testing.T) {
	t.Run("allowed_cidrs_enforced_in_non_tailscale_modes", func(t *testing.T) {
		for _, mode := range []planner.NetworkMode{planner.NetworkLANPrivate, planner.NetworkWireGuard, planner.NetworkLoopbackMock} {
			cfg := mustParseValid(t)
			cfg.Network.Mode = mode
			cfg.Network.ListenDataPlane = "127.0.0.1:8080"
			cfg.Network.AllowedCIDRs = []string{"127.0.0.0/8"}
			cfg.Pools[0].Slices[0].Endpoint = "http://10.20.30.40:8000"

			vs := planner.Validate(cfg)
			if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
				t.Errorf("mode %s: expected MESH-GUARD-10 error for endpoint outside allowed_cidrs, got %+v", mode, vs)
			}
		}
	})

	t.Run("blocks_cloud_metadata_and_link_local_endpoints", func(t *testing.T) {
		blockedEndpoints := []string{
			"http://169.254.169.254:80",
			"http://[fe80::1]:8000",
			"http://[fd00:ec2::254]:80",
			"http://100.100.100.200:80", // Alibaba IMDS inside 100.64.0.0/10 CGNAT!
		}
		for _, ep := range blockedEndpoints {
			cfg := mustParseValid(t)
			cfg.Network.AllowedCIDRs = []string{"0.0.0.0/0", "::/0"}
			cfg.Pools[0].Slices[0].Endpoint = ep

			vs := planner.Validate(cfg)
			if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
				t.Errorf("endpoint %q: expected MESH-GUARD-10 metadata/link-local block, got %+v", ep, vs)
			}
		}
	})

	t.Run("validates_metrics_and_health_paths", func(t *testing.T) {
		badPaths := []string{
			"metrics",
			"/../etc/passwd",
			"/metrics?debug=1",
			"/metrics#frag",
			"/metrics@evil",
			"/metrics path",
			"/metrics\r\nX-Injected: 1",
		}
		for _, bp := range badPaths {
			cfg := mustParseValid(t)
			cfg.Pools[0].Slices[0].MetricsPath = bp
			if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
				t.Errorf("metrics_path %q: expected MESH-GUARD-09 error, got %+v", bp, vs)
			}

			cfg2 := mustParseValid(t)
			cfg2.Pools[0].Slices[0].HealthPath = bp
			if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode09, planner.SeverityError) {
				t.Errorf("health_path %q: expected MESH-GUARD-09 error, got %+v", bp, vs)
			}
		}
	})

	t.Run("non_loopback_or_elevated_admin_requires_auth_env", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Network.ListenAdmin = "100.64.0.10:9090"
		cfg.Network.AllowPrivateAdmin = true
		cfg.Network.Auth = nil
		if vs := planner.Validate(cfg); !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-10 error for non-loopback admin without auth env, got %+v", vs)
		}

		// Even on loopback, allow_private_admin: true without admin auth env must fail closed.
		cfg2 := mustParseValid(t)
		cfg2.Network.AllowPrivateAdmin = true
		cfg2.Network.Auth = &planner.AuthConfig{DataPlaneBearerEnv: "MESH_API_KEY"}
		if vs := planner.Validate(cfg2); !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-10 error for allow_private_admin=true without admin auth env, got %+v", vs)
		}
	})
}
