// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"fmt"
	"math"
	"net/netip"
	"net/url"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
)

const (
	GuardCode01 = "MESH-GUARD-01"
	GuardCode02 = "MESH-GUARD-02"
	GuardCode03 = "MESH-GUARD-03"
	GuardCode04 = "MESH-GUARD-04"
	GuardCode05 = "MESH-GUARD-05"
	GuardCode06 = "MESH-GUARD-06"
	GuardCode07 = "MESH-GUARD-07"
	GuardCode08 = "MESH-GUARD-08"
	GuardCode09 = "MESH-GUARD-09"
	GuardCode10 = "MESH-GUARD-10"
)

var (
	allGuardCodes = []string{
		GuardCode01, GuardCode02, GuardCode03, GuardCode04, GuardCode05,
		GuardCode06, GuardCode07, GuardCode08, GuardCode09, GuardCode10,
	}
	slugRE   = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,63}$`)
	envVarRE = regexp.MustCompile(`^[A-Z_][A-Z0-9_]{1,63}$`)

	secretLikeMarkers = []string{
		"sk" + "-",
		"ts" + "key-",
		"gh" + "p_",
		"gh" + "o_",
		"github_" + "pat_",
		"AK" + "IA",
		"nv" + "api-",
		"BEGIN " + "PRIVATE KEY",
		"Bearer ",
	}

	validVendors = map[Vendor]bool{
		VendorNVIDIA: true, VendorAMD: true, VendorAWSNeuron: true, VendorGoogleTPU: true,
		VendorAppleSilicon: true, VendorEdgeGeneric: true,
	}
	validEnvs = map[string]bool{
		"production": true, "staging": true, "dev": true, "gate1_mock": true,
	}
	validNetworkModes = map[NetworkMode]bool{
		NetworkTailscale: true, NetworkWireGuard: true, NetworkLANPrivate: true, NetworkLoopbackMock: true,
	}
	validAlgorithms = map[string]bool{
		"composite_kv_queue_cost": true, "lowest_cost_first": true, "strict_priority": true,
	}
	validSLATiers = map[SLATier]bool{
		SLARealtime: true, SLAStandard: true, SLABatch: true,
	}
	validCostTiers = map[CostTier]bool{
		CostSpotBurst: true, CostEconomy: true, CostWorkhorse: true, CostFlagship: true,
	}
	validEngines = map[string]bool{
		"sglang": true, "vllm": true, "vllm-neuron": true, "nxdi_custom": true, "jetstream": true,
		"llama_cpp": true, "mlx_lm": true, "ollama": true, "generic": true,
	}
	validAdapters = map[TelemetryAdapter]bool{
		AdapterSGLang: true, AdapterVLLM: true, AdapterVLLMNeuron: true,
		AdapterNKIGateway: true, AdapterLlamaCpp: true, AdapterGeneric: true, AdapterPassiveOnly: true,
	}
	validRecoveryRoles = map[RecoveryRole]bool{
		"": true, RecoveryRolePrimary: true, RecoveryRoleStandbyDR: true, RecoveryRoleEdgeAutonomous: true,
	}
	validResidencyPolicies = map[ResidencyPolicy]bool{
		"": true, ResidencyActive: true, ResidencyWarmStandbyL1: true, ResidencyColdStandbyL2: true,
	}
	validSleepBackends = map[SleepBackend]bool{
		"": true, SleepBackendVLLM: true, SleepBackendSGLang: true, SleepBackendNone: true,
	}
	validServingRoles = map[string]bool{
		"": true, "unified": true, "prefill": true, "decode": true,
	}
	validAPIProtocols = map[string]bool{
		"openai_chat":        true,
		"openai_completions": true,
		"openai_embeddings":  true,
		"anthropic_messages": true,
	}
	validRollbackActions = map[string]bool{
		"":                              true,
		"set_split_zero_and_quarantine": true,
		"disable_experiment":            true,
		"route_all_to_baseline":         true,
		"set_split_zero_keep_shadow":    true,
		"log_only":                      true,
	}
	validCollectiveStacksByVendor = map[Vendor]map[string]bool{
		VendorNVIDIA:       {"nccl": true, "none_single_slice": true},
		VendorAMD:          {"rccl": true, "none_single_slice": true},
		VendorAWSNeuron:    {"ncc_neuronlink": true, "none_single_slice": true},
		VendorGoogleTPU:    {"xla_ici": true, "none_single_slice": true},
		VendorAppleSilicon: {"metal": true, "none_single_slice": true},
		VendorEdgeGeneric:  {"none_single_slice": true, "nccl": true, "rccl": true},
	}
	validInterconnectsByVendor = map[Vendor]map[string]bool{
		VendorNVIDIA: {
			"nvlink_3": true, "nvswitch_4": true, "nvswitch_5": true, "nvlink_bridge_pair": true,
			"local_pcie": true, "pcie_gen5": true, "infiniband_ndr": true, "roce_v2": true,
		},
		VendorAMD: {
			"xgmi_k4": true, "xgmi_full_8": true, "local_pcie": true,
			"roce_v2": true, "infiniband_ndr": true,
		},
		VendorAWSNeuron: {
			"neuronlink_v3_torus_4x4": true, "neuronlink_v4_torus_4x4": true,
			"efa_v2": true, "local_pcie": true,
		},
		VendorGoogleTPU: {
			"ici_torus": true,
		},
		VendorAppleSilicon: {
			"apple_unified_fabric": true, "local_loopback": true,
		},
		VendorEdgeGeneric: {
			"local_pcie": true, "pcie_gen5": true, "local_loopback": true,
		},
	}
	amdComputeParts = map[string]int{
		"SPX": 1, "DPX": 2, "QPX": 4, "CPX": 8,
	}
	amdKindToCompute = map[string]string{
		"amd_spx": "SPX", "amd_dpx": "DPX", "amd_qpx": "QPX", "amd_cpx": "CPX",
	}
	amdMemParts = map[string]int{
		"NPS1": 1, "NPS2": 2, "NPS4": 4,
	}
)

type validatorCtx struct {
	cfg        *MeshConfig
	violations []GuardViolation
	domains    map[string]FabricDomainConfig
	nodes      map[string]NodeConfig
	profiles   map[string]HardwareProfile
	pools      map[string]PoolConfig
	models     map[string]ModelConfig
}

func (v *validatorCtx) add(code string, sev Severity, scope, msg, remediation string) {
	v.violations = append(v.violations, GuardViolation{
		Code:        code,
		Severity:    sev,
		Scope:       scope,
		Message:     msg,
		Remediation: remediation,
	})
}

// Validate evaluates all MESH-GUARD-01..10 invariants deterministically against cfg.
func Validate(cfg *MeshConfig) []GuardViolation {
	if cfg == nil {
		return []GuardViolation{{
			Code:        GuardCode06,
			Severity:    SeverityError,
			Scope:       "config",
			Message:     "mesh configuration is nil",
			Remediation: "Provide a valid magic-box-mesh/v1 MeshConfig",
		}}
	}

	v := &validatorCtx{
		cfg:      cfg,
		domains:  make(map[string]FabricDomainConfig, len(cfg.FabricDomains)),
		nodes:    make(map[string]NodeConfig, len(cfg.Nodes)),
		profiles: make(map[string]HardwareProfile, len(cfg.Nodes)),
		pools:    make(map[string]PoolConfig, len(cfg.Pools)),
		models:   make(map[string]ModelConfig, len(cfg.Models)),
	}

	v.checkGuard06IDsAndRefs()
	v.checkGuard03HardwareAlignment()
	v.checkGuard01CrossVendorCollectives()
	v.checkGuard02KVTransferAndFabricCompat()
	v.checkGuard04HardwareSliceTopology()
	v.checkGuard05NativeQuantization()
	v.checkGuard07WeightsAndTiming()
	v.checkGuard08CanaryAndPatchProvenance()
	v.checkGuard09URLAndSecretHygiene()
	v.checkGuard10ListenAndTailscaleCIDRs()

	sortViolations(v.violations)
	return v.violations
}

func sortViolations(vs []GuardViolation) {
	sevRank := func(s Severity) int {
		switch s {
		case SeverityError:
			return 0
		case SeverityWarn:
			return 1
		default:
			return 2
		}
	}
	sort.SliceStable(vs, func(i, j int) bool {
		ri, rj := sevRank(vs[i].Severity), sevRank(vs[j].Severity)
		if ri != rj {
			return ri < rj
		}
		if vs[i].Code != vs[j].Code {
			return vs[i].Code < vs[j].Code
		}
		if vs[i].Scope != vs[j].Scope {
			return vs[i].Scope < vs[j].Scope
		}
		return vs[i].Message < vs[j].Message
	})
}

func (v *validatorCtx) checkGuard06IDsAndRefs() {
	cfg := v.cfg
	if cfg.APIVersion != CanonicalAPIVersion {
		v.add(GuardCode06, SeverityError, "apiVersion",
			fmt.Sprintf("unsupported apiVersion %q (expected %q)", cfg.APIVersion, CanonicalAPIVersion),
			fmt.Sprintf("Set apiVersion: %s", CanonicalAPIVersion))
	}
	if cfg.Kind != CanonicalKind {
		v.add(GuardCode06, SeverityError, "kind",
			fmt.Sprintf("unsupported kind %q (expected %q)", cfg.Kind, CanonicalKind),
			fmt.Sprintf("Set kind: %s", CanonicalKind))
	}
	if !slugRE.MatchString(cfg.Metadata.Name) {
		v.add(GuardCode06, SeverityError, "metadata.name",
			fmt.Sprintf("invalid metadata.name %q", cfg.Metadata.Name),
			"Use a lowercase slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
	}
	if !slugRE.MatchString(cfg.Metadata.ClusterID) {
		v.add(GuardCode06, SeverityError, "metadata.cluster_id",
			fmt.Sprintf("invalid metadata.cluster_id %q", cfg.Metadata.ClusterID),
			"Use a lowercase slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
	}
	if !validEnvs[cfg.Metadata.Environment] {
		v.add(GuardCode06, SeverityError, "metadata.environment",
			fmt.Sprintf("invalid metadata.environment %q", cfg.Metadata.Environment),
			"Use one of: production, staging, dev, gate1_mock")
	}

	if len(cfg.FabricDomains) == 0 {
		v.add(GuardCode06, SeverityError, "fabric_domains", "fabric_domains must not be empty", "Declare at least one single-vendor fabric domain")
	}
	if len(cfg.Nodes) == 0 {
		v.add(GuardCode06, SeverityError, "nodes", "nodes must not be empty", "Declare at least one physical accelerator node")
	}
	if len(cfg.Pools) == 0 {
		v.add(GuardCode06, SeverityError, "pools", "pools must not be empty", "Declare at least one serving pool")
	}
	if len(cfg.Models) == 0 {
		v.add(GuardCode06, SeverityError, "models", "models must not be empty", "Declare at least one logical model")
	}

	for _, d := range cfg.FabricDomains {
		scope := "fabric_domain:" + d.DomainID
		if !slugRE.MatchString(d.DomainID) {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid domain_id %q", d.DomainID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
		} else if _, dup := v.domains[d.DomainID]; dup {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate domain_id %q", d.DomainID), "Ensure all fabric_domains[].domain_id values are unique")
		} else {
			v.domains[d.DomainID] = d
		}
		if len(d.NodeIDs) == 0 {
			v.add(GuardCode06, SeverityError, scope, "fabric_domain node_ids must not be empty", "List all member node_ids in this fabric domain")
		}
	}

	for _, n := range cfg.Nodes {
		scope := "node:" + n.NodeID
		if !slugRE.MatchString(n.NodeID) {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid node_id %q", n.NodeID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
		} else if _, dup := v.nodes[n.NodeID]; dup {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate node_id %q", n.NodeID), "Ensure all nodes[].node_id values are unique")
		} else {
			v.nodes[n.NodeID] = n
		}
		if n.Cost.CostTier != "" && !validCostTiers[n.Cost.CostTier] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid node cost_tier %q", n.Cost.CostTier), "Use one of: spot_burst, economy, workhorse, flagship")
		}
	}

	seenSlices := make(map[string]bool)
	for _, p := range cfg.Pools {
		scope := "pool:" + p.PoolID
		if !slugRE.MatchString(p.PoolID) {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid pool_id %q", p.PoolID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
		} else if _, dup := v.pools[p.PoolID]; dup {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate pool_id %q", p.PoolID), "Ensure all pools[].pool_id values are unique")
		} else {
			v.pools[p.PoolID] = p
		}
		if p.SLATier != "" && !validSLATiers[p.SLATier] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid sla_tier %q", p.SLATier), "Use one of: realtime, standard, batch")
		}
		if !validCostTiers[p.CostTier] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid cost_tier %q", p.CostTier), "Use one of: spot_burst, economy, workhorse, flagship")
		}
		if !validEngines[p.Engine] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid engine %q", p.Engine), "Use one of: sglang, vllm, vllm-neuron, nxdi_custom, jetstream, llama_cpp, mlx_lm, ollama, generic")
		}
		if !validRecoveryRoles[p.RecoveryRole] {
			v.add(GuardCode06, SeverityError, scope+".recovery_role",
				fmt.Sprintf("invalid recovery_role %q", p.RecoveryRole),
				"Use one of: primary, standby_dr, edge_autonomous")
		}
		if p.PatchMode != PatchVanilla && p.PatchMode != PatchSurgical {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid patch_mode %q", p.PatchMode), "Use vanilla or surgical")
		}
		if len(p.Slices) == 0 {
			v.add(GuardCode06, SeverityError, scope, "pool slices must not be empty", "Declare at least one slice per pool")
		}
		for _, sl := range p.Slices {
			slScope := "slice:" + sl.SliceID
			if !slugRE.MatchString(sl.SliceID) {
				v.add(GuardCode06, SeverityError, slScope, fmt.Sprintf("invalid slice_id %q", sl.SliceID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
			} else if seenSlices[sl.SliceID] {
				v.add(GuardCode06, SeverityError, slScope, fmt.Sprintf("duplicate slice_id %q", sl.SliceID), "Ensure all slice_id values are globally unique")
			} else {
				seenSlices[sl.SliceID] = true
			}
			if !validAdapters[sl.TelemetryAdapter] {
				v.add(GuardCode06, SeverityError, slScope, fmt.Sprintf("invalid telemetry_adapter %q", sl.TelemetryAdapter), "Use one of: sglang_prometheus, vllm_prometheus, vllm_neuron_prometheus, nki_gateway_prometheus, generic_prometheus, passive_only")
			}
			if !validServingRoles[sl.ServingRole] {
				v.add(GuardCode06, SeverityError, slScope, fmt.Sprintf("invalid serving_role %q", sl.ServingRole), "Use unified, prefill, or decode")
			}
			if !validResidencyPolicies[sl.ResidencyPolicy] {
				v.add(GuardCode06, SeverityError, slScope+".residency_policy",
					fmt.Sprintf("invalid residency_policy %q", sl.ResidencyPolicy),
					"Use one of: active, warm_standby_l1, cold_standby_l2")
			}
			if sl.SleepMode != nil {
				if !validSleepBackends[sl.SleepMode.Backend] {
					v.add(GuardCode06, SeverityError, slScope+".sleep_mode.backend",
						fmt.Sprintf("invalid sleep_mode.backend %q", sl.SleepMode.Backend),
						"Use one of: vllm_sleep, sglang_memory_saver, none")
				}
				if sl.SleepMode.Enabled && (sl.SleepMode.Backend == "" || sl.SleepMode.Backend == SleepBackendNone) {
					v.add(GuardCode06, SeverityError, slScope+".sleep_mode",
						"sleep_mode.enabled=true requires backend vllm_sleep or sglang_memory_saver (not none/empty)",
						"Set sleep_mode.backend to vllm_sleep or sglang_memory_saver, or set enabled: false")
				}
				if sl.SleepMode.DefaultLevel != 0 && sl.SleepMode.DefaultLevel != 1 && sl.SleepMode.DefaultLevel != 2 {
					v.add(GuardCode06, SeverityError, slScope+".sleep_mode.default_level",
						fmt.Sprintf("invalid sleep_mode.default_level %d (must be 1 or 2)", sl.SleepMode.DefaultLevel),
						"Set sleep_mode.default_level to 1 (offload to Host RAM) or 2 (discard weights and KV)")
				}
			}
		}
	}

	for _, m := range cfg.Models {
		scope := "model:" + m.ModelID
		if !slugRE.MatchString(m.ModelID) {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid model_id %q", m.ModelID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
		} else if _, dup := v.models[m.ModelID]; dup {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate model_id %q", m.ModelID), "Ensure all models[].model_id values are unique")
		} else {
			v.models[m.ModelID] = m
		}
		if !validSLATiers[m.DefaultSLATier] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid default_sla_tier %q", m.DefaultSLATier), "Use one of: realtime, standard, batch")
		}
		if len(m.PoolIDs) == 0 {
			v.add(GuardCode06, SeverityError, scope, "model pool_ids must not be empty", "Attach at least one serving pool to each logical model")
		}
		for _, proto := range m.APIProtocols {
			if !validAPIProtocols[proto] {
				v.add(GuardCode06, SeverityError, scope,
					fmt.Sprintf("unsupported api_protocol %q", proto),
					"Use only: openai_chat, openai_completions, openai_embeddings, anthropic_messages")
			}
		}
	}

	// Cross-reference resolution
	for _, d := range cfg.FabricDomains {
		scope := "fabric_domain:" + d.DomainID
		for _, nid := range d.NodeIDs {
			if _, ok := v.nodes[nid]; !ok {
				v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown node_id %q", nid), "Declare the node in nodes[] or remove it from node_ids")
			}
		}
	}
	for _, n := range cfg.Nodes {
		scope := "node:" + n.NodeID
		dom, ok := v.domains[n.FabricDomainID]
		if !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown fabric_domain_id %q", n.FabricDomainID), "Declare the domain in fabric_domains[]")
		} else if !slices.Contains(dom.NodeIDs, n.NodeID) {
			v.add(GuardCode06, SeverityError, scope,
				fmt.Sprintf("node %q is not listed in fabric_domain %q node_ids", n.NodeID, dom.DomainID),
				"Add this node_id to fabric_domains[].node_ids")
		}
	}
	for _, p := range cfg.Pools {
		scope := "pool:" + p.PoolID
		if _, ok := v.domains[p.FabricDomainID]; !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown fabric_domain_id %q", p.FabricDomainID), "Reference an existing fabric_domain_id")
		}
		if _, ok := v.models[p.ModelID]; !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown model_id %q", p.ModelID), "Declare the model in models[]")
		}
		for _, sl := range p.Slices {
			if _, ok := v.nodes[sl.NodeID]; !ok {
				v.add(GuardCode06, SeverityError, "slice:"+sl.SliceID, fmt.Sprintf("references unknown node_id %q", sl.NodeID), "Reference an existing node_id in nodes[]")
			}
		}
	}
	for _, m := range cfg.Models {
		scope := "model:" + m.ModelID
		seenPool := make(map[string]bool)
		for _, pid := range m.PoolIDs {
			if seenPool[pid] {
				v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate pool_id %q in model.pool_ids", pid), "List each pool_id at most once per model")
			}
			seenPool[pid] = true
			pool, ok := v.pools[pid]
			if !ok {
				v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown pool_id %q", pid), "Reference an existing pool_id in pools[]")
			} else if pool.ModelID != m.ModelID {
				v.add(GuardCode06, SeverityError, scope,
					fmt.Sprintf("pool %q serves model_id %q, not %q", pid, pool.ModelID, m.ModelID),
					"Ensure pool.model_id matches the referencing model_id")
			}
		}
		seenFallback := make(map[string]bool, len(m.FallbackModels))
		for _, fb := range m.FallbackModels {
			if fb == m.ModelID {
				v.add(GuardCode06, SeverityError, scope+".fallback_models",
					fmt.Sprintf("model %q cannot reference itself in fallback_models", m.ModelID),
					"Remove self-reference from fallback_models")
				continue
			}
			if seenFallback[fb] {
				v.add(GuardCode06, SeverityError, scope+".fallback_models",
					fmt.Sprintf("duplicate fallback model %q in model %q", fb, m.ModelID),
					"List each fallback model at most once")
				continue
			}
			seenFallback[fb] = true
			if _, ok := v.models[fb]; !ok {
				v.add(GuardCode06, SeverityError, scope+".fallback_models",
					fmt.Sprintf("references unknown fallback model %q", fb),
					"Declare the fallback model in models[] or remove it from fallback_models")
			}
		}
	}

	v.checkFallbackModelCycles()

	seenExp := make(map[string]bool)
	for _, exp := range cfg.Canary.Experiments {
		scope := "canary:" + exp.ExperimentID
		if !slugRE.MatchString(exp.ExperimentID) {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("invalid experiment_id %q", exp.ExperimentID), "Use a valid slug matching ^[a-z0-9][a-z0-9._-]{0,63}$")
		} else if seenExp[exp.ExperimentID] {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("duplicate experiment_id %q", exp.ExperimentID), "Ensure all experiment_id values are unique")
		}
		seenExp[exp.ExperimentID] = true
		if _, ok := v.models[exp.ModelID]; !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown model_id %q", exp.ModelID), "Reference an existing model_id")
		}
		if _, ok := v.pools[exp.BaselinePoolID]; !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown baseline_pool_id %q", exp.BaselinePoolID), "Reference an existing vanilla pool_id")
		}
		if _, ok := v.pools[exp.CanaryPoolID]; !ok {
			v.add(GuardCode06, SeverityError, scope, fmt.Sprintf("references unknown canary_pool_id %q", exp.CanaryPoolID), "Reference an existing surgical pool_id")
		}
	}
}

func (v *validatorCtx) checkGuard03HardwareAlignment() {
	for _, n := range v.cfg.Nodes {
		scope := "node:" + n.NodeID
		if !validVendors[n.Vendor] {
			v.add(GuardCode03, SeverityError, scope, fmt.Sprintf("unknown vendor %q", n.Vendor), "Use one of: nvidia, amd, aws_neuron, google_tpu")
		}
		prof, ok := LookupHardwareProfile(n.SKU)
		if !ok {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("unknown hardware SKU %q", n.SKU),
				"Use a verified catalog SKU (A100_SXM4_40G, A100_SXM4_80G, H100_SXM, H100_NVL, H200_SXM, B200_SXM, B300_SXM, RTX_PRO_6000_BLACKWELL, MI300X, MI325X, MI350X, MI355X, trn1.2xlarge, trn2.48xlarge, trn3.48xlarge, tpu_v5p, tpu_v6e)")
			continue
		}
		v.profiles[n.NodeID] = prof

		if n.Vendor != prof.Vendor {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("SKU %q belongs to vendor %q, not %q", prof.SKU, prof.Vendor, n.Vendor),
				fmt.Sprintf("Set node.vendor: %s", prof.Vendor))
		}
		if n.Hypervisor.Kind != prof.Hypervisor {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("vendor %q requires hypervisor %q, got %q", prof.Vendor, prof.Hypervisor, n.Hypervisor.Kind),
				fmt.Sprintf("Set node.hypervisor.kind: %s", prof.Hypervisor))
		}
		if n.Arch != prof.Arch {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("SKU %q requires arch %q, got %q", prof.SKU, prof.Arch, n.Arch),
				fmt.Sprintf("Set node.arch: %s", prof.Arch))
		}
		if n.DeviceCount < 1 {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("device_count must be >= 1, got %d", n.DeviceCount),
				"Specify the physical device/chip count for this node")
		}
		if n.HBMGiBPerDevice <= 0 || math.IsNaN(n.HBMGiBPerDevice) || math.IsInf(n.HBMGiBPerDevice, 0) {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("hbm_gib_per_device must be positive finite, got %v", n.HBMGiBPerDevice),
				fmt.Sprintf("Set hbm_gib_per_device to %.2f for %s", prof.HBMGiBPerAccelerator, prof.SKU))
		} else if n.HBMGiBPerDevice > prof.HBMGiBPerAccelerator*1.05 {
			v.add(GuardCode03, SeverityError, scope,
				fmt.Sprintf("hbm_gib_per_device %.2f exceeds verified %.2f GiB capacity of %s", n.HBMGiBPerDevice, prof.HBMGiBPerAccelerator, prof.SKU),
				fmt.Sprintf("Set hbm_gib_per_device <= %.2f GiB", prof.HBMGiBPerAccelerator))
		}
		if isInvalidFloat(n.HostRAMGiB) || n.HostRAMGiB < 0 {
			v.add(GuardCode03, SeverityError, scope+".host_ram_gib",
				fmt.Sprintf("host_ram_gib must be finite and >= 0, got %v", n.HostRAMGiB),
				"Set a positive binary GiB host_ram_gib or omit it")
		}
		if isInvalidFloat(n.HostRAMReserveGiB) || n.HostRAMReserveGiB < 0 {
			v.add(GuardCode03, SeverityError, scope+".host_ram_reserve_gib",
				fmt.Sprintf("host_ram_reserve_gib must be finite and >= 0, got %v", n.HostRAMReserveGiB),
				"Set a non-negative binary GiB host_ram_reserve_gib or omit it")
		} else if n.HostRAMGiB > 0 && n.HostRAMReserveGiB > n.HostRAMGiB {
			v.add(GuardCode03, SeverityError, scope+".host_ram_reserve_gib",
				fmt.Sprintf("host_ram_reserve_gib %.2f exceeds host_ram_gib %.2f", n.HostRAMReserveGiB, n.HostRAMGiB),
				"Keep host_ram_reserve_gib <= host_ram_gib")
		}
	}
}

func (v *validatorCtx) checkFallbackModelCycles() {
	const (
		visitUnseen = 0
		visitActive = 1
		visitDone   = 2
	)
	modelIDs := make([]string, 0, len(v.models))
	for id := range v.models {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)

	color := make(map[string]int, len(modelIDs))
	reportedEdges := make(map[string]bool)

	var dfs func(u string, stack []string)
	dfs = func(u string, stack []string) {
		color[u] = visitActive
		stack = append(stack, u)
		mod := v.models[u]
		for _, nxt := range mod.FallbackModels {
			if nxt == u {
				continue
			}
			if _, exists := v.models[nxt]; !exists {
				continue
			}
			switch color[nxt] {
			case visitActive:
				edgeKey := u + "->" + nxt
				if !reportedEdges[edgeKey] {
					reportedEdges[edgeKey] = true
					startIdx := slices.Index(stack, nxt)
					cyclePath := append(slices.Clone(stack[startIdx:]), nxt)
					v.add(GuardCode06, SeverityError, "model:"+u+".fallback_models",
						fmt.Sprintf("cyclic fallback_models detected: %s", strings.Join(cyclePath, " -> ")),
						"Break the fallback_models cycle so fallback chains form a strict DAG")
				}
			case visitUnseen:
				dfs(nxt, stack)
			}
		}
		color[u] = visitDone
	}

	for _, id := range modelIDs {
		if color[id] == visitUnseen {
			dfs(id, nil)
		}
	}
}

func (v *validatorCtx) checkGuard01CrossVendorCollectives() {
	for _, d := range v.cfg.FabricDomains {
		scope := "fabric_domain:" + d.DomainID
		if !validVendors[d.Vendor] {
			v.add(GuardCode01, SeverityError, scope, fmt.Sprintf("invalid fabric_domain vendor %q", d.Vendor), "Use one of: nvidia, amd, aws_neuron, google_tpu")
			continue
		}
		for _, nid := range d.NodeIDs {
			node, ok := v.nodes[nid]
			if !ok {
				continue
			}
			if node.Vendor != d.Vendor {
				v.add(GuardCode01, SeverityError, scope,
					fmt.Sprintf("cross-vendor fabric domain forbidden: domain vendor %q contains node %q with vendor %q", d.Vendor, node.NodeID, node.Vendor),
					"Isolate each vendor into its own fabric_domain; cross-vendor federation is strictly L7 HTTP/SSE")
			}
		}
	}

	for _, n := range v.cfg.Nodes {
		if dom, ok := v.domains[n.FabricDomainID]; ok && dom.Vendor != n.Vendor {
			v.add(GuardCode01, SeverityError, "node:"+n.NodeID,
				fmt.Sprintf("node vendor %q does not match fabric_domain %q vendor %q", n.Vendor, dom.DomainID, dom.Vendor),
				"Assign this node to a fabric_domain with matching vendor")
		}
	}

	for _, p := range v.cfg.Pools {
		scope := "pool:" + p.PoolID
		if !validVendors[p.Vendor] {
			v.add(GuardCode01, SeverityError, scope, fmt.Sprintf("invalid pool vendor %q", p.Vendor), "Use one of: nvidia, amd, aws_neuron, google_tpu")
		}
		if dom, ok := v.domains[p.FabricDomainID]; ok && dom.Vendor != p.Vendor {
			v.add(GuardCode01, SeverityError, scope,
				fmt.Sprintf("pool vendor %q does not match fabric_domain %q vendor %q", p.Vendor, dom.DomainID, dom.Vendor),
				"Bind each pool to a single-vendor fabric_domain matching pool.vendor")
		}

		nodeSet := make(map[string]NodeConfig)
		hasMultiRank := false
		for _, sl := range p.Slices {
			if sl.Parallelism.TP*sl.Parallelism.PP*sl.Parallelism.EP > 1 {
				hasMultiRank = true
			}
			node, ok := v.nodes[sl.NodeID]
			if !ok {
				continue
			}
			nodeSet[node.NodeID] = node
			if node.Vendor != p.Vendor {
				v.add(GuardCode01, SeverityError, "slice:"+sl.SliceID,
					fmt.Sprintf("cross-vendor pool forbidden: slice on %q (vendor %q) inside pool %q (vendor %q)", node.NodeID, node.Vendor, p.PoolID, p.Vendor),
					"Split different vendors into separate pools federated at L7 via models[].pool_ids")
			}
		}

		if hasMultiRank && len(nodeSet) > 1 {
			var firstArch, firstDomain string
			sortedIDs := make([]string, 0, len(nodeSet))
			for nid := range nodeSet {
				sortedIDs = append(sortedIDs, nid)
			}
			sort.Strings(sortedIDs)
			for _, nid := range sortedIDs {
				node := nodeSet[nid]
				if firstArch == "" {
					firstArch = node.Arch
					firstDomain = node.FabricDomainID
					continue
				}
				if node.Arch != firstArch {
					v.add(GuardCode01, SeverityError, scope,
						fmt.Sprintf("multi-node collective pool mixes incompatible architectures (%q vs %q on node %q)", firstArch, node.Arch, node.NodeID),
						"Keep all nodes in a multi-node collective pool on identical silicon architecture")
				}
				if node.FabricDomainID != firstDomain {
					v.add(GuardCode01, SeverityError, scope,
						fmt.Sprintf("multi-node collective pool spans distinct fabric domains (%q vs %q)", firstDomain, node.FabricDomainID),
						"Place all nodes participating in one collective pool inside the same fabric_domain")
				}
			}
		}
	}
}

func (v *validatorCtx) checkGuard02KVTransferAndFabricCompat() {
	// Zero cross-vendor KV transfer domains
	kvVendors := make(map[string]map[Vendor]bool)
	for _, p := range v.cfg.Pools {
		for _, sl := range p.Slices {
			dom := strings.TrimSpace(sl.KVTransferDomain)
			if dom == "" {
				continue
			}
			vendor := p.Vendor
			if node, ok := v.nodes[sl.NodeID]; ok {
				vendor = node.Vendor
			}
			if kvVendors[dom] == nil {
				kvVendors[dom] = make(map[Vendor]bool)
			}
			kvVendors[dom][vendor] = true
		}
	}
	kvKeys := make([]string, 0, len(kvVendors))
	for k := range kvVendors {
		kvKeys = append(kvKeys, k)
	}
	sort.Strings(kvKeys)
	for _, dom := range kvKeys {
		if len(kvVendors[dom]) > 1 {
			v.add(GuardCode02, SeverityError, "kv_transfer_domain:"+dom,
				fmt.Sprintf("kv_transfer_domain %q spans %d distinct vendors (cross-vendor RDMA/KV transfer is physically impossible)", dom, len(kvVendors[dom])),
				"Scope each kv_transfer_domain strictly to a single accelerator vendor")
		}
	}

	// Fabric interconnect & collective stack compatibility with vendor and member SKUs
	for _, d := range v.cfg.FabricDomains {
		scope := "fabric_domain:" + d.DomainID
		if allowedStacks, ok := validCollectiveStacksByVendor[d.Vendor]; ok {
			if !allowedStacks[d.CollectiveStack] {
				v.add(GuardCode02, SeverityError, scope,
					fmt.Sprintf("collective_stack %q is incompatible with vendor %q", d.CollectiveStack, d.Vendor),
					"Use nccl (nvidia), rccl (amd), ncc_neuronlink (aws_neuron), xla_ici (google_tpu), or none_single_slice")
			}
		}
		if allowedInterconnects, ok := validInterconnectsByVendor[d.Vendor]; ok {
			if !allowedInterconnects[d.InterconnectKind] {
				v.add(GuardCode02, SeverityError, scope,
					fmt.Sprintf("interconnect_kind %q is incompatible with vendor %q", d.InterconnectKind, d.Vendor),
					"Select an interconnect_kind valid for this vendor")
			}
		}
		for _, nid := range d.NodeIDs {
			prof, ok := v.profiles[nid]
			if !ok || prof.Vendor != d.Vendor {
				continue
			}
			if !slices.Contains(prof.SupportedInterconnects, d.InterconnectKind) {
				v.add(GuardCode02, SeverityError, scope,
					fmt.Sprintf("interconnect_kind %q is not supported by node %q SKU %q", d.InterconnectKind, nid, prof.SKU),
					fmt.Sprintf("Use one of %v for %s", prof.SupportedInterconnects, prof.SKU))
			}
		}
	}
}

type gpuModeState struct {
	mode string // "exclusive", "mig", "mps", "static_colocated"
}

type migInstanceState struct {
	profileName string
	spec        MIGProfileSpec
	isMPSOnMIG  bool
	memSumGiB   float64
	threadSum   float64
	sliceCount  int
}

type amdGPUState struct {
	computeMode string
	memoryMode  string
	exclusiveBy string
	usedXCDs    map[int]string
}

func (v *validatorCtx) checkGuard04HardwareSliceTopology() {
	seenEndpoints := make(map[string]string)

	// Per-node tracking structures
	nvidiaGPUMode := make(map[string]map[int]gpuModeState)
	nvidiaExclusiveOwner := make(map[string]map[int]string)
	nvidiaMIGInstances := make(map[string]map[int]map[string]*migInstanceState)
	nvidiaMPSMemSum := make(map[string]map[int]float64)
	nvidiaMPSThreadSum := make(map[string]map[int]float64)
	nvidiaColocatedHBM := make(map[string]map[int]float64)
	amdState := make(map[string]map[int]*amdGPUState)
	trnChipsUsed := make(map[string]int)
	trnCoreOwner := make(map[string]map[int]string)
	trnNodeSliceCount := make(map[string]int)
	tpuChipsUsed := make(map[string]int)

	for _, p := range v.cfg.Pools {
		for _, sl := range p.Slices {
			if node, ok := v.nodes[sl.NodeID]; ok && node.Vendor == VendorAWSNeuron {
				trnNodeSliceCount[sl.NodeID]++
			}
		}
	}

	for _, p := range v.cfg.Pools {
		for _, sl := range p.Slices {
			scope := "slice:" + sl.SliceID

			// Global endpoint uniqueness
			normEP := normalizeEndpointKey(sl.Endpoint)
			if normEP != "" {
				if prev, dup := seenEndpoints[normEP]; dup {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("duplicate endpoint %q already assigned to slice %q", sl.Endpoint, prev),
						"Assign a unique host:port endpoint to every slice")
				} else {
					seenEndpoints[normEP] = sl.SliceID
				}
			}

			// Parallelism & resource positivity
			if sl.Parallelism.TP < 1 || sl.Parallelism.PP < 1 || sl.Parallelism.EP < 1 || sl.Parallelism.DP < 1 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("parallelism dimensions must all be >= 1 (got tp=%d pp=%d ep=%d dp=%d)", sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.EP, sl.Parallelism.DP),
					"Set positive integer values for tp, pp, ep, and dp")
			}
			if sl.HBMBudgetGiB <= 0 || math.IsNaN(sl.HBMBudgetGiB) || math.IsInf(sl.HBMBudgetGiB, 0) {
				v.add(GuardCode04, SeverityError, scope, "hbm_budget_gib must be > 0", "Set a positive binary GiB hbm_budget_gib")
			}
			if sl.MaxContextTokens < 1 {
				v.add(GuardCode04, SeverityError, scope, "max_context_tokens must be >= 1", "Set a positive max_context_tokens")
			}

			node, nodeOK := v.nodes[sl.NodeID]
			prof, profOK := v.profiles[sl.NodeID]
			if !nodeOK || !profOK {
				continue
			}

			hs := sl.HardwareSlice
			if !slices.Contains(prof.SupportedSliceKinds, hs.Kind) {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("hardware_slice.kind %q is unsupported on SKU %q", hs.Kind, prof.SKU),
					fmt.Sprintf("Use one of %v", prof.SupportedSliceKinds))
				continue
			}

			switch prof.Vendor {
			case VendorNVIDIA:
				v.validateNVIDIASlice(scope, sl, node, prof, nvidiaGPUMode, nvidiaExclusiveOwner, nvidiaMIGInstances, nvidiaMPSMemSum, nvidiaMPSThreadSum, nvidiaColocatedHBM)
			case VendorAMD:
				v.validateAMDSlice(scope, sl, node, prof, amdState)
			case VendorAWSNeuron:
				v.validateTrainiumSlice(scope, sl, node, prof, trnChipsUsed, trnCoreOwner, trnNodeSliceCount[node.NodeID])
			case VendorGoogleTPU:
				v.validateTPUSlice(scope, sl, node, tpuChipsUsed)
			case VendorAppleSilicon, VendorEdgeGeneric:
				v.validateEdgeSlice(scope, sl, node)
			}
		}
	}

	// Post-pass conservation checks on NVIDIA MIG/MPS per GPU
	nodeIDs := make([]string, 0, len(v.nodes))
	for nid := range v.nodes {
		nodeIDs = append(nodeIDs, nid)
	}
	sort.Strings(nodeIDs)

	for _, nid := range nodeIDs {
		node := v.nodes[nid]
		if gpuMap, ok := nvidiaMIGInstances[nid]; ok {
			gpuIDs := sortedIntKeys(gpuMap)
			for _, gpuIdx := range gpuIDs {
				instMap := gpuMap[gpuIdx]
				instIDs := make([]string, 0, len(instMap))
				for id := range instMap {
					instIDs = append(instIDs, id)
				}
				sort.Strings(instIDs)
				totalCompute := 0
				totalMem := 0
				for _, instID := range instIDs {
					inst := instMap[instID]
					totalCompute += inst.spec.ComputeSlices
					totalMem += inst.spec.MemorySlices
					if inst.isMPSOnMIG {
						if inst.memSumGiB > inst.spec.UsableHBMGiB+0.05 {
							v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d/mig:%s", nid, gpuIdx, instID),
								fmt.Sprintf("mps_on_mig pinned memory sum %.2f GiB exceeds %s usable HBM %.2f GiB", inst.memSumGiB, inst.profileName, inst.spec.UsableHBMGiB),
								"Reduce mps_pinned_mem_limit_gib across co-tenants sharing this MIG slice")
						}
						if inst.threadSum > 100.0+1e-6 {
							v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d/mig:%s", nid, gpuIdx, instID),
								fmt.Sprintf("mps_on_mig active thread percentage sum %.2f%% exceeds 100%%", inst.threadSum),
								"Ensure mps_active_thread_pct co-tenants sum to <= 100%")
						}
					}
				}
				if totalCompute > 7 {
					v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d", nid, gpuIdx),
						fmt.Sprintf("NVIDIA MIG compute slices sum to %d (exceeds hardware limit 7)", totalCompute),
						"Reduce MIG profile compute slices on this GPU to <= 7")
				}
				if totalMem > 8 {
					v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d", nid, gpuIdx),
						fmt.Sprintf("NVIDIA MIG memory slices sum to %d (exceeds hardware limit 8)", totalMem),
						"Reduce MIG profile memory slices on this GPU to <= 8")
				}
			}
		}

		if memMap, ok := nvidiaMPSMemSum[nid]; ok {
			gpuIDs := make([]int, 0, len(memMap))
			for g := range memMap {
				gpuIDs = append(gpuIDs, g)
			}
			sort.Ints(gpuIDs)
			for _, gpuIdx := range gpuIDs {
				if memMap[gpuIdx] > node.HBMGiBPerDevice+0.05 {
					v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d", nid, gpuIdx),
						fmt.Sprintf("NVIDIA MPS pinned memory sum %.2f GiB exceeds GPU HBM %.2f GiB", memMap[gpuIdx], node.HBMGiBPerDevice),
						"Reduce mps_pinned_mem_limit_gib across MPS slices on this GPU")
				}
				if nvidiaMPSThreadSum[nid][gpuIdx] > 100.0+1e-6 {
					v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d", nid, gpuIdx),
						fmt.Sprintf("NVIDIA MPS active thread percentage sum %.2f%% exceeds 100%%", nvidiaMPSThreadSum[nid][gpuIdx]),
						"Reduce mps_active_thread_pct across MPS slices on this GPU to <= 100%")
				}
			}
		}

		if hbmMap, ok := nvidiaColocatedHBM[nid]; ok {
			gpuIDs := make([]int, 0, len(hbmMap))
			for g := range hbmMap {
				gpuIDs = append(gpuIDs, g)
			}
			sort.Ints(gpuIDs)
			for _, gpuIdx := range gpuIDs {
				if hbmMap[gpuIdx] > node.HBMGiBPerDevice+0.05 {
					v.add(GuardCode04, SeverityError, fmt.Sprintf("node:%s/gpu:%d", nid, gpuIdx),
						fmt.Sprintf("NVIDIA static colocated cumulative HBM budget %.2f GiB exceeds GPU HBM %.2f GiB", hbmMap[gpuIdx], node.HBMGiBPerDevice),
						"Reduce hbm_budget_gib across nvidia_static_colocated slices sharing this physical GPU")
				}
			}
		}

		if chips, ok := trnChipsUsed[nid]; ok && chips > node.DeviceCount {
			v.add(GuardCode04, SeverityError, "node:"+nid,
				fmt.Sprintf("Trainium chip allocation sum %d exceeds node device_count %d", chips, node.DeviceCount),
				"Reduce hardware_slice.chips across slices on this node")
		}
		if chips, ok := tpuChipsUsed[nid]; ok && chips > node.DeviceCount {
			v.add(GuardCode04, SeverityError, "node:"+nid,
				fmt.Sprintf("TPU chip allocation sum %d exceeds node device_count %d", chips, node.DeviceCount),
				"Reduce hardware_slice.tpu_chips across slices on this node")
		}
	}
}

func (v *validatorCtx) validateNVIDIASlice(
	scope string,
	sl SliceConfig,
	node NodeConfig,
	prof HardwareProfile,
	gpuMode map[string]map[int]gpuModeState,
	exclusiveOwner map[string]map[int]string,
	migInstances map[string]map[int]map[string]*migInstanceState,
	mpsMemSum map[string]map[int]float64,
	mpsThreadSum map[string]map[int]float64,
	colocatedHBM map[string]map[int]float64,
) {
	hs := sl.HardwareSlice
	if len(hs.GPUIndices) == 0 {
		v.add(GuardCode04, SeverityError, scope, "NVIDIA slice requires non-empty gpu_indices", "Specify gpu_indices within 0..device_count-1")
		return
	}
	seenIdx := make(map[int]bool, len(hs.GPUIndices))
	for _, g := range hs.GPUIndices {
		if g < 0 || g >= node.DeviceCount {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("gpu index %d out of range [0, %d)", g, node.DeviceCount),
				"Use valid physical GPU indices for this node")
			return
		}
		if seenIdx[g] {
			v.add(GuardCode04, SeverityError, scope, fmt.Sprintf("duplicate gpu index %d in gpu_indices", g), "List each GPU index once")
			return
		}
		seenIdx[g] = true
	}

	if gpuMode[node.NodeID] == nil {
		gpuMode[node.NodeID] = make(map[int]gpuModeState)
	}
	if exclusiveOwner[node.NodeID] == nil {
		exclusiveOwner[node.NodeID] = make(map[int]string)
	}
	if migInstances[node.NodeID] == nil {
		migInstances[node.NodeID] = make(map[int]map[string]*migInstanceState)
	}
	if mpsMemSum[node.NodeID] == nil {
		mpsMemSum[node.NodeID] = make(map[int]float64)
	}
	if mpsThreadSum[node.NodeID] == nil {
		mpsThreadSum[node.NodeID] = make(map[int]float64)
	}
	if colocatedHBM[node.NodeID] == nil {
		colocatedHBM[node.NodeID] = make(map[int]float64)
	}

	var modeKey string
	switch hs.Kind {
	case "nvidia_exclusive":
		modeKey = "exclusive"
	case "nvidia_mig", "nvidia_mps_on_mig":
		modeKey = "mig"
	case "nvidia_mps":
		modeKey = "mps"
	case "nvidia_static_colocated":
		modeKey = "static_colocated"
	}

	for _, g := range hs.GPUIndices {
		if existing, ok := gpuMode[node.NodeID][g]; ok && existing.mode != modeKey {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("GPU %d on node %q mixes incompatible modes (%q vs %q)", g, node.NodeID, existing.mode, modeKey),
				"Keep exclusive, MIG/MPS-on-MIG, full-GPU MPS, and static_colocated on disjoint physical GPUs")
		} else {
			gpuMode[node.NodeID][g] = gpuModeState{mode: modeKey}
		}
	}

	isStandby := sl.ResidencyPolicy == ResidencyWarmStandbyL1 || sl.ResidencyPolicy == ResidencyColdStandbyL2

	switch hs.Kind {
	case "nvidia_exclusive":
		if !isStandby {
			for _, g := range hs.GPUIndices {
				if owner, taken := exclusiveOwner[node.NodeID][g]; taken {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("exclusive GPU %d on node %q is already assigned to slice %q", g, node.NodeID, owner),
						"Assign disjoint gpu_indices to exclusive slices")
				} else {
					exclusiveOwner[node.NodeID][g] = sl.SliceID
				}
			}
		}
		if sl.Parallelism.TP*sl.Parallelism.PP > len(hs.GPUIndices) {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("tp*pp (%d*%d=%d) exceeds assigned GPU count %d", sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.TP*sl.Parallelism.PP, len(hs.GPUIndices)),
				"Ensure tp * pp <= len(gpu_indices)")
		}
		if sl.Parallelism.EP > len(hs.GPUIndices) {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("ep (%d) exceeds assigned GPU count %d", sl.Parallelism.EP, len(hs.GPUIndices)),
				"Ensure ep <= len(gpu_indices)")
		}
		if len(prof.NVLinkBridgePairs) > 0 && sl.Parallelism.TP == 2 {
			if len(hs.GPUIndices) != 2 || !isValidBridgePair(hs.GPUIndices[0], hs.GPUIndices[1], prof.NVLinkBridgePairs) {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("%s tp=2 slice must use a bridged NVLink pair %v, got %v", prof.SKU, prof.NVLinkBridgePairs, hs.GPUIndices),
					"Assign an adjacent NVLink bridge pair (0,1), (2,3), (4,5), or (6,7)")
			}
		}
		maxHBM := float64(len(hs.GPUIndices)) * node.HBMGiBPerDevice
		if sl.HBMBudgetGiB > maxHBM+0.05 {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("hbm_budget_gib %.2f exceeds assigned GPUs total %.2f GiB", sl.HBMBudgetGiB, maxHBM),
				"Reduce hbm_budget_gib within physical GPU HBM capacity")
		}

	case "nvidia_mig", "nvidia_mps_on_mig":
		if len(hs.GPUIndices) != 1 {
			v.add(GuardCode04, SeverityError, scope, "MIG slices must target exactly 1 physical GPU", "Set len(gpu_indices) == 1")
			return
		}
		if sl.Parallelism.TP != 1 || sl.Parallelism.PP != 1 || sl.Parallelism.EP != 1 {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("MIG/MPS-on-MIG requires tp=1, pp=1, ep=1 (got tp=%d pp=%d ep=%d)", sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.EP),
				"Set tp: 1, pp: 1, ep: 1 on MIG slices (NVLink P2P is unsupported inside MIG)")
		}
		migSpec, ok := prof.MIGProfiles[hs.MIGProfile]
		if !ok {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("unknown mig_profile %q for SKU %q", hs.MIGProfile, prof.SKU),
				"Use a verified NVIDIA MIG profile for this SKU")
			return
		}
		gpuIdx := hs.GPUIndices[0]
		if migInstances[node.NodeID][gpuIdx] == nil {
			migInstances[node.NodeID][gpuIdx] = make(map[string]*migInstanceState)
		}

		if hs.Kind == "nvidia_mig" {
			instKey := hs.MIGSliceID
			if instKey == "" {
				instKey = "dedicated:" + sl.SliceID
			}
			if _, exists := migInstances[node.NodeID][gpuIdx][instKey]; exists {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("dedicated MIG slice_id %q on node %q GPU %d is already occupied", instKey, node.NodeID, gpuIdx),
					"Use a unique mig_slice_id per dedicated MIG instance, or switch to nvidia_mps_on_mig for co-tenancy")
			} else {
				migInstances[node.NodeID][gpuIdx][instKey] = &migInstanceState{
					profileName: hs.MIGProfile,
					spec:        migSpec,
					isMPSOnMIG:  false,
					sliceCount:  1,
				}
			}
			if sl.HBMBudgetGiB > migSpec.UsableHBMGiB+0.05 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("hbm_budget_gib %.2f exceeds MIG profile %s usable HBM %.2f GiB", sl.HBMBudgetGiB, hs.MIGProfile, migSpec.UsableHBMGiB),
					"Set hbm_budget_gib <= MIG profile usable HBM")
			}
		} else {
			if hs.MIGSliceID == "" {
				v.add(GuardCode04, SeverityError, scope, "nvidia_mps_on_mig requires a non-empty mig_slice_id", "Set mig_slice_id shared by co-tenants on the same MIG instance")
				return
			}
			if hs.MPSActiveThreadPct <= 0 || hs.MPSActiveThreadPct > 100 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("mps_active_thread_pct must be in (0, 100], got %.2f", hs.MPSActiveThreadPct),
					"Set mps_active_thread_pct between 1 and 100")
			}
			if hs.MPSPinnedMemLimitGiB <= 0 {
				v.add(GuardCode04, SeverityError, scope,
					"mps_pinned_mem_limit_gib must be > 0 for nvidia_mps_on_mig",
					"Set a positive mps_pinned_mem_limit_gib within MIG HBM")
			}
			inst, exists := migInstances[node.NodeID][gpuIdx][hs.MIGSliceID]
			if !exists {
				inst = &migInstanceState{
					profileName: hs.MIGProfile,
					spec:        migSpec,
					isMPSOnMIG:  true,
				}
				migInstances[node.NodeID][gpuIdx][hs.MIGSliceID] = inst
			} else {
				if !inst.isMPSOnMIG {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("mig_slice_id %q on GPU %d is already used by a dedicated nvidia_mig slice", hs.MIGSliceID, gpuIdx),
						"Use a distinct mig_slice_id for MPS-on-MIG co-tenancy")
				} else if inst.profileName != hs.MIGProfile {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("mps_on_mig co-tenants on mig_slice_id %q disagree on mig_profile (%q vs %q)", hs.MIGSliceID, inst.profileName, hs.MIGProfile),
						"Use identical mig_profile across all co-tenants sharing a mig_slice_id")
				}
			}
			inst.memSumGiB += hs.MPSPinnedMemLimitGiB
			inst.threadSum += hs.MPSActiveThreadPct
			inst.sliceCount++
		}

	case "nvidia_mps":
		if len(hs.GPUIndices) != 1 {
			v.add(GuardCode04, SeverityError, scope, "nvidia_mps slices must target exactly 1 physical GPU", "Set len(gpu_indices) == 1")
			return
		}
		if sl.Parallelism.TP != 1 || sl.Parallelism.PP != 1 || sl.Parallelism.EP != 1 {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("nvidia_mps requires tp=1, pp=1, ep=1 (got tp=%d pp=%d ep=%d)", sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.EP),
				"Set tp: 1, pp: 1, ep: 1 on MPS slices")
		}
		if hs.MPSActiveThreadPct <= 0 || hs.MPSActiveThreadPct > 100 {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("mps_active_thread_pct must be in (0, 100], got %.2f", hs.MPSActiveThreadPct),
				"Set mps_active_thread_pct between 1 and 100")
		}
		if hs.MPSPinnedMemLimitGiB <= 0 {
			v.add(GuardCode04, SeverityError, scope, "mps_pinned_mem_limit_gib must be > 0 for nvidia_mps", "Set a positive mps_pinned_mem_limit_gib")
		}
		gpuIdx := hs.GPUIndices[0]
		if isStandby {
			if hs.MPSPinnedMemLimitGiB > node.HBMGiBPerDevice+0.05 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("standby MPS pinned memory %.2f GiB exceeds GPU HBM %.2f GiB", hs.MPSPinnedMemLimitGiB, node.HBMGiBPerDevice),
					"Reduce mps_pinned_mem_limit_gib within physical GPU HBM capacity")
			}
		} else {
			mpsMemSum[node.NodeID][gpuIdx] += hs.MPSPinnedMemLimitGiB
			mpsThreadSum[node.NodeID][gpuIdx] += hs.MPSActiveThreadPct
		}

	case "nvidia_static_colocated":
		expectedGPUs := sl.Parallelism.TP * sl.Parallelism.PP * sl.Parallelism.DP
		if len(hs.GPUIndices) != expectedGPUs {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("nvidia_static_colocated len(gpu_indices)=%d must equal tp*pp*dp (%d*%d*%d=%d)",
					len(hs.GPUIndices), sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.DP, expectedGPUs),
				"Align gpu_indices count with tp * pp * dp")
		}
		if sl.Parallelism.EP > len(hs.GPUIndices) {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("ep (%d) exceeds assigned GPU count %d", sl.Parallelism.EP, len(hs.GPUIndices)),
				"Ensure ep <= len(gpu_indices)")
		}
		if len(prof.NVLinkBridgePairs) > 0 && sl.Parallelism.TP == 2 {
			if len(hs.GPUIndices) != 2 || !isValidBridgePair(hs.GPUIndices[0], hs.GPUIndices[1], prof.NVLinkBridgePairs) {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("%s tp=2 colocated slice must use a bridged NVLink pair %v, got %v", prof.SKU, prof.NVLinkBridgePairs, hs.GPUIndices),
					"Assign an adjacent NVLink bridge pair (0,1), (2,3), (4,5), or (6,7)")
			}
		}
		perGPUHBM := sl.HBMBudgetGiB / float64(len(hs.GPUIndices))
		if isStandby {
			if perGPUHBM > node.HBMGiBPerDevice+0.05 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("standby nvidia_static_colocated per-GPU HBM budget %.2f GiB exceeds GPU HBM %.2f GiB", perGPUHBM, node.HBMGiBPerDevice),
					"Reduce hbm_budget_gib so the standby slice fits in physical GPU HBM when woken")
			}
		} else {
			for _, g := range hs.GPUIndices {
				colocatedHBM[node.NodeID][g] += perGPUHBM
			}
		}
	}
}

func (v *validatorCtx) validateAMDSlice(
	scope string,
	sl SliceConfig,
	node NodeConfig,
	prof HardwareProfile,
	amdState map[string]map[int]*amdGPUState,
) {
	hs := sl.HardwareSlice
	if len(hs.GPUIndices) == 0 {
		v.add(GuardCode04, SeverityError, scope, "AMD slice requires non-empty gpu_indices", "Specify gpu_indices within 0..device_count-1")
		return
	}
	seenIdx := make(map[int]bool, len(hs.GPUIndices))
	for _, g := range hs.GPUIndices {
		if g < 0 || g >= node.DeviceCount {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("gpu index %d out of range [0, %d)", g, node.DeviceCount),
				"Use valid physical GPU indices for this node")
			return
		}
		if seenIdx[g] {
			v.add(GuardCode04, SeverityError, scope, fmt.Sprintf("duplicate gpu index %d in gpu_indices", g), "List each GPU index once")
			return
		}
		seenIdx[g] = true
	}

	expectedCompute := amdKindToCompute[hs.Kind]
	computeMode := strings.ToUpper(strings.TrimSpace(hs.ComputeMode))
	if computeMode == "" {
		computeMode = expectedCompute
	} else if computeMode != expectedCompute {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("compute_mode %q disagrees with hardware_slice.kind %q (expected %q)", hs.ComputeMode, hs.Kind, expectedCompute),
			fmt.Sprintf("Set compute_mode: %s", expectedCompute))
	}
	computeParts := amdComputeParts[expectedCompute]

	memMode := strings.ToUpper(strings.TrimSpace(hs.MemoryMode))
	if memMode == "" {
		memMode = "NPS1"
	}
	if !slices.Contains(prof.SupportedMemModes, memMode) {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("memory_mode %q is not supported on AMD SKU %q (supported: %v)", memMode, prof.SKU, prof.SupportedMemModes),
			fmt.Sprintf("Use one of %v", prof.SupportedMemModes))
	}
	if memParts, ok := amdMemParts[memMode]; ok && memParts > computeParts {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("memory_mode %s (%d partitions) cannot exceed compute_mode %s (%d partitions)", memMode, memParts, expectedCompute, computeParts),
			"Choose a memory_mode with partitions <= compute_mode partitions")
	}

	if amdState[node.NodeID] == nil {
		amdState[node.NodeID] = make(map[int]*amdGPUState)
	}

	for _, g := range hs.GPUIndices {
		st, exists := amdState[node.NodeID][g]
		if !exists {
			st = &amdGPUState{
				computeMode: expectedCompute,
				memoryMode:  memMode,
				usedXCDs:    make(map[int]string),
			}
			amdState[node.NodeID][g] = st
		} else {
			if st.computeMode != expectedCompute || st.memoryMode != memMode {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("AMD GPU %d on node %q mixes partition modes (%s+%s vs %s+%s)", g, node.NodeID, st.computeMode, st.memoryMode, expectedCompute, memMode),
					"Keep all slices on the same physical AMD GPU in identical compute_mode and memory_mode")
			}
		}

		if expectedCompute == "SPX" {
			if st.exclusiveBy != "" {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("AMD SPX GPU %d on node %q is already assigned to slice %q", g, node.NodeID, st.exclusiveBy),
					"Assign disjoint gpu_indices to SPX slices")
			} else {
				st.exclusiveBy = sl.SliceID
			}
		} else {
			if len(hs.XCDSliceIndices) == 0 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("AMD %s slice requires non-empty xcd_slice_indices within 0..%d", expectedCompute, computeParts-1),
					"Specify explicit xcd_slice_indices")
				continue
			}
			localSeen := make(map[int]bool, len(hs.XCDSliceIndices))
			for _, xcd := range hs.XCDSliceIndices {
				if xcd < 0 || xcd >= computeParts {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("xcd_slice_index %d out of range [0, %d) for %s", xcd, computeParts, expectedCompute),
						fmt.Sprintf("Use indices in 0..%d", computeParts-1))
					continue
				}
				if localSeen[xcd] {
					v.add(GuardCode04, SeverityError, scope, fmt.Sprintf("duplicate xcd_slice_index %d", xcd), "List each XCD slice index once")
					continue
				}
				localSeen[xcd] = true
				if prev, taken := st.usedXCDs[xcd]; taken {
					v.add(GuardCode04, SeverityError, scope,
						fmt.Sprintf("AMD %s slice %d on node %q GPU %d is already occupied by %q", expectedCompute, xcd, node.NodeID, g, prev),
						"Assign disjoint xcd_slice_indices across slices on the same GPU")
				} else {
					st.usedXCDs[xcd] = sl.SliceID
				}
			}
		}
	}

	if expectedCompute == "SPX" {
		if sl.Parallelism.TP*sl.Parallelism.PP > len(hs.GPUIndices) {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("tp*pp (%d) exceeds assigned AMD SPX GPU count %d", sl.Parallelism.TP*sl.Parallelism.PP, len(hs.GPUIndices)),
				"Ensure tp * pp <= len(gpu_indices)")
		}
		if sl.Parallelism.EP > len(hs.GPUIndices) {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("ep (%d) exceeds assigned AMD SPX GPU count %d", sl.Parallelism.EP, len(hs.GPUIndices)),
				"Ensure ep <= len(gpu_indices)")
		}
		maxHBM := float64(len(hs.GPUIndices)) * node.HBMGiBPerDevice
		if sl.HBMBudgetGiB > maxHBM+0.05 {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("hbm_budget_gib %.2f exceeds assigned GPUs total %.2f GiB", sl.HBMBudgetGiB, maxHBM),
				"Reduce hbm_budget_gib within physical HBM capacity")
		}
	} else {
		logicalSlices := len(hs.GPUIndices) * len(hs.XCDSliceIndices)
		if logicalSlices > 0 && sl.Parallelism.TP*sl.Parallelism.PP > logicalSlices {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("tp*pp (%d) exceeds assigned AMD %s logical slice count %d", sl.Parallelism.TP*sl.Parallelism.PP, expectedCompute, logicalSlices),
				"Ensure tp * pp <= assigned XCD slices")
		}
		if logicalSlices > 0 {
			maxHBM := float64(logicalSlices) * (node.HBMGiBPerDevice / float64(computeParts))
			if sl.HBMBudgetGiB > maxHBM+0.05 {
				v.add(GuardCode04, SeverityError, scope,
					fmt.Sprintf("hbm_budget_gib %.2f exceeds AMD %s slice capacity %.2f GiB", sl.HBMBudgetGiB, expectedCompute, maxHBM),
					"Reduce hbm_budget_gib within XCD slice HBM capacity")
			}
		}
	}
}

func (v *validatorCtx) validateTrainiumSlice(
	scope string,
	sl SliceConfig,
	node NodeConfig,
	prof HardwareProfile,
	chipsUsed map[string]int,
	coreOwner map[string]map[int]string,
	nodeSlices int,
) {
	hs := sl.HardwareSlice
	if hs.Chips < 1 {
		v.add(GuardCode04, SeverityError, scope, "Trainium slice requires chips >= 1", "Set hardware_slice.chips >= 1")
		return
	}
	chipsUsed[node.NodeID] += hs.Chips

	lncCfg := hs.LNCConfig
	if lncCfg == 0 {
		lncCfg = prof.DefaultLNC
	}
	if !slices.Contains(prof.SupportedLNCs, lncCfg) {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("lnc_config=%d is not supported on %s (supported: %v)", lncCfg, prof.SKU, prof.SupportedLNCs),
			fmt.Sprintf("Set lnc_config to one of %v", prof.SupportedLNCs))
		return
	}

	lncsPerChip := prof.PhysicalCoresPerChip / lncCfg
	totalNodeLNCs := node.DeviceCount * lncsPerChip
	sliceLNCs := hs.Chips * lncsPerChip

	if sl.Parallelism.TP*sl.Parallelism.PP > sliceLNCs {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("tp*pp (%d*%d=%d) exceeds allocated Trainium LNCs (%d chips * %d LNCs/chip = %d)",
				sl.Parallelism.TP, sl.Parallelism.PP, sl.Parallelism.TP*sl.Parallelism.PP, hs.Chips, lncsPerChip, sliceLNCs),
			"Ensure tp * pp <= chips * (physical_cores_per_chip / lnc_config)")
	}
	if sl.Parallelism.TP*sl.Parallelism.PP*sl.Parallelism.DP > sliceLNCs {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("tp*pp*dp (%d) exceeds allocated Trainium LNCs (%d)",
				sl.Parallelism.TP*sl.Parallelism.PP*sl.Parallelism.DP, sliceLNCs),
			"Ensure tp * pp * dp <= allocated LNC count")
	}
	if sl.Parallelism.EP > sliceLNCs {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("ep (%d) exceeds allocated Trainium LNCs (%d)", sl.Parallelism.EP, sliceLNCs),
			"Ensure ep <= allocated LNC count")
	}

	maxHBM := float64(hs.Chips) * node.HBMGiBPerDevice
	if sl.HBMBudgetGiB > maxHBM+0.05 {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("hbm_budget_gib %.2f exceeds %d Trainium chip(s) total %.2f GiB", sl.HBMBudgetGiB, hs.Chips, maxHBM),
			"Reduce hbm_budget_gib within allocated chip HBM")
	}

	if strings.TrimSpace(hs.VisibleLNCCores) == "" {
		if nodeSlices > 1 {
			v.add(GuardCode04, SeverityError, scope,
				"visible_lnc_cores is required when multiple Trainium slices share a node",
				fmt.Sprintf("Specify disjoint NEURON_RT_VISIBLE_CORES ranges within 0..%d", totalNodeLNCs-1))
		}
		return
	}

	cores, err := parseCoreRanges(hs.VisibleLNCCores, totalNodeLNCs)
	if err != nil {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("invalid visible_lnc_cores %q: %v", hs.VisibleLNCCores, err),
			fmt.Sprintf("Use disjoint comma-separated ranges within 0..%d", totalNodeLNCs-1))
		return
	}
	if len(cores) != sliceLNCs {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("visible_lnc_cores %q contains %d LNCs, expected %d (%d chips * %d LNCs/chip)", hs.VisibleLNCCores, len(cores), sliceLNCs, hs.Chips, lncsPerChip),
			"Align visible_lnc_cores count with chips * (physical_cores_per_chip / lnc_config)")
	}

	if coreOwner[node.NodeID] == nil {
		coreOwner[node.NodeID] = make(map[int]string)
	}
	for _, c := range cores {
		if prev, taken := coreOwner[node.NodeID][c]; taken {
			v.add(GuardCode04, SeverityError, scope,
				fmt.Sprintf("Trainium LNC core %d on node %q overlaps with slice %q", c, node.NodeID, prev),
				"Assign strictly disjoint visible_lnc_cores ranges per node")
			break
		}
		coreOwner[node.NodeID][c] = sl.SliceID
	}
}

func (v *validatorCtx) validateTPUSlice(
	scope string,
	sl SliceConfig,
	node NodeConfig,
	chipsUsed map[string]int,
) {
	hs := sl.HardwareSlice
	if hs.TPUChips < 1 {
		v.add(GuardCode04, SeverityError, scope, "TPU slice requires tpu_chips >= 1", "Set hardware_slice.tpu_chips >= 1")
		return
	}
	chipsUsed[node.NodeID] += hs.TPUChips
	if sl.Parallelism.TP*sl.Parallelism.PP > hs.TPUChips {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("tp*pp (%d) exceeds tpu_chips (%d)", sl.Parallelism.TP*sl.Parallelism.PP, hs.TPUChips),
			"Ensure tp * pp <= tpu_chips")
	}
	maxHBM := float64(hs.TPUChips) * node.HBMGiBPerDevice
	if sl.HBMBudgetGiB > maxHBM+0.05 {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("hbm_budget_gib %.2f exceeds %d TPU chip(s) total %.2f GiB", sl.HBMBudgetGiB, hs.TPUChips, maxHBM),
			"Reduce hbm_budget_gib within allocated TPU HBM")
	}
}

func (v *validatorCtx) validateEdgeSlice(
	scope string,
	sl SliceConfig,
	node NodeConfig,
) {
	maxMem := float64(node.DeviceCount) * node.HBMGiBPerDevice
	if sl.HBMBudgetGiB > maxMem+0.05 {
		v.add(GuardCode04, SeverityError, scope,
			fmt.Sprintf("edge slice hbm_budget_gib %.2f exceeds node memory %.2f GiB", sl.HBMBudgetGiB, maxMem),
			"Reduce hbm_budget_gib within physical edge unified memory or VRAM budget")
	}
}

func (v *validatorCtx) checkGuard05NativeQuantization() {
	for _, p := range v.cfg.Pools {
		scope := "pool:" + p.PoolID
		// Evaluate against each distinct node profile backing this pool (sorted deterministically)
		seenNode := make(map[string]bool)
		var nodeIDs []string
		for _, sl := range p.Slices {
			if !seenNode[sl.NodeID] {
				seenNode[sl.NodeID] = true
				nodeIDs = append(nodeIDs, sl.NodeID)
			}
		}
		sort.Strings(nodeIDs)

		for _, nid := range nodeIDs {
			prof, ok := v.profiles[nid]
			if !ok {
				continue
			}
			v.checkQuantOnProfile(scope, p, prof)
		}
	}
}

func (v *validatorCtx) checkQuantOnProfile(scope string, p PoolConfig, prof HardwareProfile) {
	// Turing (sm_75, e.g. NVIDIA_T4_16G) lacks hardware BF16/FP8/FP4 Tensor Cores: fail closed.
	if prof.NoBF16 {
		switch p.WeightDType {
		case QuantBF16, QuantFP8E4M3, QuantFP8FNUZ, QuantFP8OCP, QuantNVFP4, QuantMXFP4, QuantMXFP8:
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype %s is unsupported on %s (%s); Turing lacks hardware BF16/FP8/FP4", p.WeightDType, prof.SKU, prof.Arch),
				"Use gguf_q4_k_m, gguf_q8_0, awq_int4, or fp16 on NVIDIA_T4_16G")
			return
		}
	}

	switch p.WeightDType {
	case QuantBF16, QuantFP16:
		return

	case QuantGGUFQ4KM, QuantGGUFQ80:
		if prof.Vendor == VendorAppleSilicon || prof.Vendor == VendorEdgeGeneric {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype %s is a software GGUF format invalid with require_native_quant=true on %s", p.WeightDType, prof.SKU),
				"Set require_native_quant: false or use native silicon quantization")
		}
		return

	case QuantMLX4Bit:
		if prof.Vendor != VendorAppleSilicon {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype mlx_4bit is strictly supported only on apple_silicon, not %s (%s)", prof.SKU, prof.Vendor),
				"Use gguf_q4_k_m or native GPU quantization on non-Apple hardware")
			return
		}
		return

	case QuantNVFP4:
		if prof.Vendor != VendorNVIDIA && !prof.NativeNVFP4 {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype nvfp4 is strictly unsupported on silicon %s (%s)", prof.SKU, prof.Vendor),
				"Use mxfp4, fp8_ocp, fp8_e4m3, gguf_q4_k_m, or bf16")
			return
		}
		if prof.NativeNVFP4 {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype nvfp4 requires Blackwell silicon (B200_SXM/B300_SXM/RTX_PRO_6000_BLACKWELL), not %s", prof.SKU),
				"Switch to fp8_e4m3/bf16 or move pool to Blackwell silicon")
		} else if prof.Arch == "sm_90a" {
			v.add(GuardCode05, SeverityInfo, scope,
				fmt.Sprintf("nvfp4 software-emulated Marlin/Humming compatibility active on Hopper %s (sm_90a)", prof.SKU),
				"Keep require_native_quant: false for Hopper Marlin/Humming 4-bit inference, or schedule on Blackwell for native FP4 tensor cores")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: nvfp4 requires software dequantization on %s", prof.SKU),
				"Use fp8_e4m3 on Hopper or schedule on Blackwell")
		}

	case QuantMXFP4:
		if prof.NativeMXFP4 {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype mxfp4 is not natively supported on %s with require_native_quant=true", prof.SKU),
				"Use a native quantization format or schedule on B200/B300/MI350X/MI355X/trn3")
		} else if prof.SKU == "trn2.48xlarge" && p.PatchMode == PatchSurgical {
			v.add(GuardCode05, SeverityInfo, scope,
				fmt.Sprintf("mxfp4 uses surgical fused NKI software dequantization on %s (hardware_mx_matmul=false)", prof.SKU),
				"Keep patch_mode: surgical with require_native_quant: false, or switch to fp8_e4m3")
		} else if prof.Arch == "sm_90a" {
			v.add(GuardCode05, SeverityInfo, scope,
				fmt.Sprintf("mxfp4 software-emulated Marlin/Humming compatibility active on Hopper %s (sm_90a)", prof.SKU),
				"Keep require_native_quant: false for Hopper Marlin/Humming 4-bit inference, or schedule on native MXFP4 silicon (B200/B300/MI350X/MI355X/trn3)")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: mxfp4 requires software fallback on %s", prof.SKU),
				"Use a native dtype for this SKU or schedule on native MXFP4 silicon")
		}

	case QuantMXFP8:
		if prof.NativeMXFP8 {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype mxfp8 is not natively supported on %s", prof.SKU),
				"Use fp8_e4m3/fp8_ocp/bf16 or schedule on MXFP8-capable silicon")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: mxfp8 requires software fallback on %s", prof.SKU),
				"Use native FP8 or BF16 on this SKU")
		}

	case QuantFP8E4M3, QuantFP8OCP:
		if prof.NativeFP8 && (prof.NativeFP8Format == QuantFP8E4M3 || prof.NativeFP8Format == QuantFP8OCP) {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype %s is not natively supported on %s (native fp8 format: %q)", p.WeightDType, prof.SKU, prof.NativeFP8Format),
				"Use the SKU's native FP8 format (e.g. fp8_fnuz on CDNA3) or bf16")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: %s is not native on %s", p.WeightDType, prof.SKU),
				"Switch to this SKU's native FP8 format or bf16")
		}

	case QuantFP8FNUZ:
		if prof.NativeFP8 && prof.NativeFP8Format == QuantFP8FNUZ {
			return
		}
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype fp8_fnuz is native only on AMD CDNA3 (MI300X/MI325X), not %s", prof.SKU),
				"Use fp8_ocp or fp8_e4m3 on CDNA4/Hopper/Blackwell/Trainium2")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: fp8_fnuz is not native on %s", prof.SKU),
				"Use fp8_ocp or fp8_e4m3 on this silicon")
		}

	case QuantAWQINT4:
		if p.RequireNativeQuant {
			v.add(GuardCode05, SeverityError, scope,
				fmt.Sprintf("weight_dtype awq_int4 is software-dequantized and invalid with require_native_quant=true on %s", prof.SKU),
				"Set require_native_quant: false for awq_int4 or choose a native format")
		} else if prof.Arch == "sm_90a" {
			v.add(GuardCode05, SeverityInfo, scope,
				fmt.Sprintf("awq_int4 weight-only dequantization active on Hopper %s", prof.SKU),
				"Keep require_native_quant: false for AWQ INT4 models")
		} else {
			v.add(GuardCode05, SeverityWarn, scope,
				fmt.Sprintf("DEGRADED_COMPUTE: awq_int4 requires software dequantization on %s", prof.SKU),
				"Use native FP8/FP4 quantization where supported")
		}

	default:
		v.add(GuardCode05, SeverityError, scope,
			fmt.Sprintf("unknown weight_dtype %q", p.WeightDType),
			"Use one of: nvfp4, mxfp4, mxfp8, fp8_e4m3, fp8_fnuz, fp8_ocp, awq_int4, bf16")
	}
}

func (v *validatorCtx) checkGuard07WeightsAndTiming() {
	r := v.cfg.Routing
	if !validAlgorithms[r.Algorithm] {
		v.add(GuardCode07, SeverityError, "routing.algorithm",
			fmt.Sprintf("unsupported routing algorithm %q", r.Algorithm),
			"Use one of: composite_kv_queue_cost, lowest_cost_first, strict_priority")
	}
	if r.RecoveryFailbackHoldSec < 0 {
		v.add(GuardCode07, SeverityError, "routing.recovery_failback_hold_sec",
			fmt.Sprintf("recovery_failback_hold_sec must be >= 0, got %d", r.RecoveryFailbackHoldSec),
			"Set a non-negative hold window in seconds (default 30)")
	}

	v.validateScoreWeights("routing.weights", r.Weights, r.AllowStickyOverload)

	tierKeys := make([]SLATier, 0, len(r.SLATierWeightOverrides))
	for k := range r.SLATierWeightOverrides {
		tierKeys = append(tierKeys, k)
	}
	sort.Slice(tierKeys, func(i, j int) bool { return tierKeys[i] < tierKeys[j] })
	for _, tier := range tierKeys {
		if !validSLATiers[tier] {
			v.add(GuardCode07, SeverityError, "routing.sla_tier_weight_overrides."+string(tier),
				fmt.Sprintf("unknown SLA tier override %q", tier),
				"Use only: realtime, standard, batch")
			continue
		}
		v.validateScoreWeights("routing.sla_tier_weight_overrides."+string(tier), r.SLATierWeightOverrides[tier], r.AllowStickyOverload)
	}

	n := r.Normalization
	if n.PrefixBlockBytes < 16 {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefix_block_bytes",
			fmt.Sprintf("prefix_block_bytes must be >= 16, got %d", n.PrefixBlockBytes),
			"Set prefix_block_bytes >= 16 (recommended: 128)")
	}
	if n.PrefixMaxBlocks < 1 || n.PrefixMinBlocks < 1 || n.PrefixMinBlocks > n.PrefixMaxBlocks {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefix_blocks",
			fmt.Sprintf("invalid prefix block bounds (min=%d max=%d)", n.PrefixMinBlocks, n.PrefixMaxBlocks),
			"Ensure 1 <= prefix_min_blocks <= prefix_max_blocks")
	}
	if n.PrefixCacheCapacity < 64 {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefix_cache_capacity",
			fmt.Sprintf("prefix_cache_capacity must be >= 64, got %d", n.PrefixCacheCapacity),
			"Set prefix_cache_capacity >= 64 (recommended: 65536)")
	}
	if n.PrefixCacheTTLSec <= 0 {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefix_cache_ttl_sec",
			fmt.Sprintf("prefix_cache_ttl_sec must be > 0, got %d", n.PrefixCacheTTLSec),
			"Set a positive TTL in seconds")
	}
	if n.MaxQueueRef < 1 {
		v.add(GuardCode07, SeverityError, "routing.normalization.max_queue_ref",
			fmt.Sprintf("max_queue_ref must be >= 1, got %d", n.MaxQueueRef),
			"Set max_queue_ref >= 1 (recommended: 16)")
	}
	if n.QueueSoftCap < 0 || n.QueueHardCap < 0 {
		v.add(GuardCode07, SeverityError, "routing.normalization.queue_caps",
			fmt.Sprintf("queue caps must be >= 0 (got soft=%d hard=%d)", n.QueueSoftCap, n.QueueHardCap),
			"Set non-negative queue_soft_cap and queue_hard_cap (0 disables)")
	} else if n.QueueSoftCap > 0 && n.QueueHardCap > 0 && n.QueueSoftCap >= n.QueueHardCap {
		v.add(GuardCode07, SeverityError, "routing.normalization.queue_caps",
			fmt.Sprintf("invalid queue caps (soft=%d hard=%d): require queue_soft_cap < queue_hard_cap when both are > 0", n.QueueSoftCap, n.QueueHardCap),
			"Set queue_soft_cap strictly lower than queue_hard_cap")
	}
	if n.PrefillTokensSoftCap < 0 || n.MaxPrefillTokensInFlight < 0 {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefill_caps",
			fmt.Sprintf("prefill token caps must be >= 0 (got soft=%d max=%d)", n.PrefillTokensSoftCap, n.MaxPrefillTokensInFlight),
			"Set non-negative prefill_tokens_soft_cap and max_prefill_tokens_in_flight (0 disables)")
	} else if n.PrefillTokensSoftCap > 0 && n.MaxPrefillTokensInFlight > 0 && n.PrefillTokensSoftCap > n.MaxPrefillTokensInFlight {
		v.add(GuardCode07, SeverityError, "routing.normalization.prefill_caps",
			fmt.Sprintf("invalid prefill token caps (soft=%d max=%d): require prefill_tokens_soft_cap <= max_prefill_tokens_in_flight", n.PrefillTokensSoftCap, n.MaxPrefillTokensInFlight),
			"Set prefill_tokens_soft_cap <= max_prefill_tokens_in_flight")
	}
	if r.PriorityLanes != nil {
		v.validatePriorityLaneBudget("routing.priority_lanes.realtime", r.PriorityLanes.Realtime)
		v.validatePriorityLaneBudget("routing.priority_lanes.standard", r.PriorityLanes.Standard)
		v.validatePriorityLaneBudget("routing.priority_lanes.batch", r.PriorityLanes.Batch)
	}
	if isInvalidFloat(n.LatencyRefTTFTMs) || n.LatencyRefTTFTMs < 0 {
		v.add(GuardCode07, SeverityError, "routing.normalization.latency_ref_ttft_ms",
			fmt.Sprintf("latency_ref_ttft_ms must be finite and >= 0, got %v", n.LatencyRefTTFTMs),
			"Set a non-negative finite latency_ref_ttft_ms in milliseconds")
	}
	if isInvalidFloat(n.LatencyRefTBTMs) || n.LatencyRefTBTMs < 0 {
		v.add(GuardCode07, SeverityError, "routing.normalization.latency_ref_tbt_ms",
			fmt.Sprintf("latency_ref_tbt_ms must be finite and >= 0, got %v", n.LatencyRefTBTMs),
			"Set a non-negative finite latency_ref_tbt_ms in milliseconds")
	}
	if isInvalidFloat(n.KVSoftCap) || isInvalidFloat(n.KVHardCap) ||
		n.KVSoftCap <= 0 || n.KVHardCap > 1.0 || n.KVSoftCap >= n.KVHardCap {
		v.add(GuardCode07, SeverityError, "routing.normalization.kv_caps",
			fmt.Sprintf("invalid KV caps (soft=%v hard=%v): require 0 < kv_soft_cap < kv_hard_cap <= 1.0", n.KVSoftCap, n.KVHardCap),
			"Set e.g. kv_soft_cap: 0.80 and kv_hard_cap: 0.95")
	}
	if n.EpsilonTieBand != nil && (isInvalidFloat(*n.EpsilonTieBand) || *n.EpsilonTieBand < 0) {
		v.add(GuardCode07, SeverityError, "routing.normalization.epsilon_tie_band",
			fmt.Sprintf("epsilon_tie_band must be >= 0, got %v", *n.EpsilonTieBand),
			"Set epsilon_tie_band >= 0 (recommended: 0.02; explicit 0 disables tie-band)")
	}
	if n.CostUSDHrBounds != nil {
		b := n.CostUSDHrBounds
		if isInvalidFloat(b.MinUSDHr) || isInvalidFloat(b.MaxUSDHr) || b.MinUSDHr <= 0 || b.MaxUSDHr <= b.MinUSDHr {
			v.add(GuardCode07, SeverityError, "routing.normalization.cost_usd_hr_bounds",
				fmt.Sprintf("invalid cost_usd_hr_bounds (min=%v max=%v)", b.MinUSDHr, b.MaxUSDHr),
				"Ensure 0 < min_usd_hr < max_usd_hr")
		}
	}
	costKeys := make([]CostTier, 0, len(n.CostTierScores))
	for k := range n.CostTierScores {
		costKeys = append(costKeys, k)
	}
	sort.Slice(costKeys, func(i, j int) bool { return costKeys[i] < costKeys[j] })
	for _, tier := range costKeys {
		val := n.CostTierScores[tier]
		if !validCostTiers[tier] || isInvalidFloat(val) || val < 0 || val > 1.0 {
			v.add(GuardCode07, SeverityError, "routing.normalization.cost_tier_scores."+string(tier),
				fmt.Sprintf("invalid cost tier score %q=%v", tier, val),
				"Use valid cost tiers with normalized scores in [0.0, 1.0]")
		}
	}

	if r.MaxRequestBodyBytes < MinMaxBodyBytes {
		v.add(GuardCode07, SeverityError, "routing.max_request_body_bytes",
			fmt.Sprintf("max_request_body_bytes must be >= %d, got %d", MinMaxBodyBytes, r.MaxRequestBodyBytes),
			fmt.Sprintf("Set max_request_body_bytes >= %d (default: %d = 16 MiB)", MinMaxBodyBytes, DefaultMaxBodyBytes))
	}
	if r.MaxPreFirstByteRetries != nil && *r.MaxPreFirstByteRetries < 0 {
		v.add(GuardCode07, SeverityError, "routing.max_pre_first_byte_retries",
			fmt.Sprintf("max_pre_first_byte_retries must be >= 0, got %d", *r.MaxPreFirstByteRetries),
			"Set max_pre_first_byte_retries >= 0 (explicit 0 disables retries)")
	}
	if r.UpstreamConnectTimeoutMs <= 0 || r.UpstreamResponseHeaderTimeoutMs <= 0 ||
		r.DownstreamWriteTimeoutMs <= 0 || r.ShutdownDrainTimeoutMs <= 0 {
		v.add(GuardCode07, SeverityError, "routing.timeouts",
			"all routing timeout_ms fields must be > 0",
			"Set positive millisecond timeouts for connect, header, write, and drain")
	}

	// Telemetry bounds
	t := v.cfg.Telemetry
	if t.ScrapeIntervalMs < 250 || t.ScrapeIntervalMs > 5000 {
		v.add(GuardCode07, SeverityError, "telemetry.scrape_interval_ms",
			fmt.Sprintf("scrape_interval_ms %d outside allowed range [250, 5000]", t.ScrapeIntervalMs),
			"Set scrape_interval_ms between 250 and 5000 (recommended: 500)")
	} else if (v.cfg.Metadata.Environment == "production" || v.cfg.Metadata.Environment == "staging") &&
		(t.ScrapeIntervalMs < 500 || t.ScrapeIntervalMs > 1000) {
		v.add(GuardCode07, SeverityWarn, "telemetry.scrape_interval_ms",
			fmt.Sprintf("scrape_interval_ms %d outside recommended [500, 1000]ms window for %s", t.ScrapeIntervalMs, v.cfg.Metadata.Environment),
			"Set scrape_interval_ms within [500, 1000] for production/staging")
	}
	if t.ScrapeTimeoutMs <= 0 || t.ScrapeTimeoutMs >= t.ScrapeIntervalMs {
		v.add(GuardCode07, SeverityError, "telemetry.scrape_timeout_ms",
			fmt.Sprintf("scrape_timeout_ms (%d) must be > 0 and < scrape_interval_ms (%d)", t.ScrapeTimeoutMs, t.ScrapeIntervalMs),
			"Set scrape_timeout_ms strictly less than scrape_interval_ms")
	}
	if t.StaleAfterMs < t.ScrapeIntervalMs {
		v.add(GuardCode07, SeverityError, "telemetry.stale_after_ms",
			fmt.Sprintf("stale_after_ms (%d) must be >= scrape_interval_ms (%d)", t.StaleAfterMs, t.ScrapeIntervalMs),
			"Set stale_after_ms >= scrape_interval_ms (recommended: 3x scrape_interval_ms)")
	}
	if t.ConcurrencyLimit < 1 {
		v.add(GuardCode07, SeverityError, "telemetry.concurrency_limit", "concurrency_limit must be >= 1", "Set telemetry.concurrency_limit >= 1")
	}
	if t.MaxScrapeBodyBytes < 1024 {
		v.add(GuardCode07, SeverityError, "telemetry.max_scrape_body_bytes", "max_scrape_body_bytes must be >= 1024", "Set telemetry.max_scrape_body_bytes >= 1024")
	}

	// Circuit breaker bounds
	cb := v.cfg.CircuitBreaker
	if cb.TTFTTimeoutMs <= 0 || cb.MaxTBTStallMs <= 0 ||
		cb.ConsecutiveStallsToTrip < 1 || cb.Consecutive5xxToTrip < 1 ||
		cb.WindowSec <= 0 || cb.MinWindowSamples < 1 ||
		isInvalidFloat(cb.ZombieRateThreshold) || cb.ZombieRateThreshold <= 0 || cb.ZombieRateThreshold > 1.0 ||
		cb.OpenCooldownMs <= 0 || cb.MaxCooldownMs < cb.OpenCooldownMs || cb.HalfOpenMaxProbes < 1 {
		v.add(GuardCode07, SeverityError, "circuit_breaker",
			"invalid circuit_breaker threshold, cooldown, or sliding-window bounds",
			"Ensure positive timeouts/counts, 0 < zombie_rate_threshold <= 1.0, and max_cooldown_ms >= open_cooldown_ms")
	}
	if cb.WindowZombieCountToTrip < 0 {
		v.add(GuardCode07, SeverityError, "circuit_breaker.window_zombie_count_to_trip",
			fmt.Sprintf("window_zombie_count_to_trip must be >= 0, got %d", cb.WindowZombieCountToTrip),
			"Set window_zombie_count_to_trip >= 0 (0 disables)")
	}
	if isInvalidFloat(cb.SlowBurnTTFTRatio) || cb.SlowBurnTTFTRatio < 0 || (cb.SlowBurnTTFTRatio > 0 && cb.SlowBurnTTFTRatio < 1.0) {
		v.add(GuardCode07, SeverityError, "circuit_breaker.slow_burn_ttft_ratio",
			fmt.Sprintf("slow_burn_ttft_ratio must be 0 or >= 1.0, got %v", cb.SlowBurnTTFTRatio),
			"Set slow_burn_ttft_ratio >= 1.0 (e.g. 4.0) or 0 to disable")
	}
	if isInvalidFloat(cb.SlowBurnTTFTMs) || cb.SlowBurnTTFTMs < 0 {
		v.add(GuardCode07, SeverityError, "circuit_breaker.slow_burn_ttft_ms",
			fmt.Sprintf("slow_burn_ttft_ms must be finite and >= 0, got %v", cb.SlowBurnTTFTMs),
			"Set slow_burn_ttft_ms >= 0 in milliseconds")
	}
	if cb.SlowBurnMinSamples < 0 {
		v.add(GuardCode07, SeverityError, "circuit_breaker.slow_burn_min_samples",
			fmt.Sprintf("slow_burn_min_samples must be >= 0, got %d", cb.SlowBurnMinSamples),
			"Set slow_burn_min_samples >= 0 (0 defaults to 5)")
	}

	// Per-pool and per-slice timeout and queue cap overrides
	for _, p := range v.cfg.Pools {
		pScope := "pool:" + p.PoolID
		if p.TTFTTimeoutMs < 0 || p.MaxTBTStallMs < 0 {
			v.add(GuardCode07, SeverityError, pScope+".timeouts",
				fmt.Sprintf("pool timeout overrides must be >= 0 (ttft_timeout_ms=%d max_tbt_stall_ms=%d)", p.TTFTTimeoutMs, p.MaxTBTStallMs),
				"Set non-negative pool timeout overrides in milliseconds (0 inherits global)")
		}
		for _, sl := range p.Slices {
			slScope := "slice:" + sl.SliceID
			if sl.TTFTTimeoutMs < 0 || sl.MaxTBTStallMs < 0 {
				v.add(GuardCode07, SeverityError, slScope+".timeouts",
					fmt.Sprintf("slice timeout overrides must be >= 0 (ttft_timeout_ms=%d max_tbt_stall_ms=%d)", sl.TTFTTimeoutMs, sl.MaxTBTStallMs),
					"Set non-negative slice timeout overrides in milliseconds (0 inherits pool/global)")
			}
			if sl.QueueSoftCap < 0 || sl.QueueHardCap < 0 {
				v.add(GuardCode07, SeverityError, slScope+".queue_caps",
					fmt.Sprintf("slice queue caps must be >= 0 (soft=%d hard=%d)", sl.QueueSoftCap, sl.QueueHardCap),
					"Set non-negative slice queue_soft_cap and queue_hard_cap")
			} else {
				effSoft := sl.QueueSoftCap
				if effSoft == 0 {
					effSoft = n.QueueSoftCap
				}
				effHard := sl.QueueHardCap
				if effHard == 0 {
					effHard = n.QueueHardCap
				}
				if effSoft > 0 && effHard > 0 && effSoft >= effHard {
					v.add(GuardCode07, SeverityError, slScope+".queue_caps",
						fmt.Sprintf("effective slice queue caps invalid (soft=%d hard=%d): require soft < hard", effSoft, effHard),
						"Ensure effective queue_soft_cap < queue_hard_cap on this slice")
				}
			}
			if sl.PrefillTokensSoftCap < 0 || sl.MaxPrefillTokensInFlight < 0 {
				v.add(GuardCode07, SeverityError, slScope+".prefill_caps",
					fmt.Sprintf("slice prefill token caps must be >= 0 (soft=%d max=%d)", sl.PrefillTokensSoftCap, sl.MaxPrefillTokensInFlight),
					"Set non-negative prefill_tokens_soft_cap and max_prefill_tokens_in_flight")
			} else {
				effPfSoft := sl.PrefillTokensSoftCap
				if effPfSoft == 0 {
					effPfSoft = n.PrefillTokensSoftCap
				}
				effPfHard := sl.MaxPrefillTokensInFlight
				if effPfHard == 0 {
					effPfHard = n.MaxPrefillTokensInFlight
				}
				if effPfSoft > 0 && effPfHard > 0 && effPfSoft > effPfHard {
					v.add(GuardCode07, SeverityError, slScope+".prefill_caps",
						fmt.Sprintf("effective slice prefill token caps invalid (soft=%d max=%d): require soft <= max", effPfSoft, effPfHard),
						"Ensure effective prefill_tokens_soft_cap <= max_prefill_tokens_in_flight on this slice")
				}
			}
			if isInvalidFloat(sl.HostRAMOffloadGiB) || sl.HostRAMOffloadGiB < 0 {
				v.add(GuardCode07, SeverityError, slScope+".host_ram_offload_gib",
					fmt.Sprintf("host_ram_offload_gib must be finite and >= 0, got %v", sl.HostRAMOffloadGiB),
					"Set a non-negative finite binary GiB host_ram_offload_gib")
			}
		}
	}
	if cb.EjectScope != "slice" && cb.EjectScope != "gpu" && cb.EjectScope != "node" {
		v.add(GuardCode07, SeverityError, "circuit_breaker.eject_scope",
			fmt.Sprintf("invalid eject_scope %q", cb.EjectScope),
			"Use slice, gpu, or node")
	}
	if cb.NoHealthyBackendsMode != "fail_closed" {
		v.add(GuardCode07, SeverityError, "circuit_breaker.no_healthy_backends_mode",
			fmt.Sprintf("unsupported no_healthy_backends_mode %q (must be fail_closed)", cb.NoHealthyBackendsMode),
			"Set no_healthy_backends_mode: fail_closed")
	}
	if cb.HalfOpenProbe.Enabled == nil || *cb.HalfOpenProbe.Enabled {
		if cb.HalfOpenProbe.EndpointPath == "" || cb.HalfOpenProbe.MaxTokens < 1 ||
			cb.HalfOpenProbe.ProbeTimeoutMs <= 0 || cb.HalfOpenProbe.SuccessThreshold < 1 {
			v.add(GuardCode07, SeverityError, "circuit_breaker.half_open_probe",
				"invalid half_open_probe configuration",
				"Set non-empty endpoint_path and positive max_tokens, probe_timeout_ms, and success_threshold")
		} else if pathErr := ValidateProbePath(cb.HalfOpenProbe.EndpointPath); pathErr != nil {
			v.add(GuardCode09, SeverityError, "circuit_breaker.half_open_probe.endpoint_path",
				pathErr.Error(),
				"Set a clean relative path starting with '/' (e.g. /v1/chat/completions)")
		}
	}

	// Node optional hourly_usd check
	for _, node := range v.cfg.Nodes {
		if node.Cost.HourlyUSD != nil {
			val := *node.Cost.HourlyUSD
			if isInvalidFloat(val) || val <= 0 {
				v.add(GuardCode07, SeverityError, "node:"+node.NodeID+".cost.hourly_usd",
					fmt.Sprintf("hourly_usd must be > 0 when specified, got %v", val),
					"Set a positive operator-configured hourly_usd or omit/null it")
			}
		}
	}
}

func (v *validatorCtx) validatePriorityLaneBudget(scope string, b *PriorityLaneBudget) {
	if b == nil {
		return
	}
	checkRatio := func(field string, val float64) {
		if isInvalidFloat(val) || val < 0 || val > 1.0 {
			v.add(GuardCode07, SeverityError, scope+"."+field,
				fmt.Sprintf("%s must be within (0, 1] when specified (or 0 to use lane default), got %v", field, val),
				"Set priority lane cap ratios in (0, 1]")
		}
	}
	checkRatio("kv_cap_ratio", b.KVCapRatio)
	checkRatio("queue_cap_ratio", b.QueueCapRatio)
	checkRatio("prefill_cap_ratio", b.PrefillCapRatio)
}

func (v *validatorCtx) validateScoreWeights(scope string, w ScoreWeights, allowStickyOverload bool) {
	if isInvalidFloat(w.WCache) || isInvalidFloat(w.WQueue) || isInvalidFloat(w.WCost) || isInvalidFloat(w.WLatency) {
		v.add(GuardCode07, SeverityError, scope, "score weights must be finite numbers", "Use finite values in [0.0, 1.0]")
		return
	}
	if w.WCache < 0 || w.WQueue <= 0 || w.WCost < 0 || w.WLatency < 0 {
		v.add(GuardCode07, SeverityError, scope,
			fmt.Sprintf("invalid score weights (w_cache=%.4f w_queue=%.4f w_cost=%.4f w_latency=%.4f): require w_cache>=0, w_queue>0, w_cost>=0, w_latency>=0", w.WCache, w.WQueue, w.WCost, w.WLatency),
			"Set non-negative weights with w_queue > 0")
	}
	sum := w.WCache + w.WQueue + w.WCost + w.WLatency
	if math.Abs(sum-1.0) > 1e-6 {
		v.add(GuardCode07, SeverityError, scope,
			fmt.Sprintf("score weights sum to %.6f (must equal 1.0 ± 1e-6)", sum),
			"Adjust w_cache, w_queue, w_cost, and w_latency to sum to 1.0")
	}
	if w.WQueue <= w.WCache {
		if allowStickyOverload {
			v.add(GuardCode07, SeverityWarn, scope,
				fmt.Sprintf("Spillover Theorem overridden: w_queue (%.3f) <= w_cache (%.3f) with allow_sticky_overload=true", w.WQueue, w.WCache),
				"Prefer w_queue > w_cache (e.g. 0.55 > 0.35) to prevent warm-node thundering herd")
		} else {
			v.add(GuardCode07, SeverityError, scope,
				fmt.Sprintf("Spillover Theorem violated: w_queue (%.3f) must be strictly greater than w_cache (%.3f)", w.WQueue, w.WCache),
				"Increase w_queue above w_cache (default 0.35/0.55/0.10) or explicitly set allow_sticky_overload: true")
		}
	}
}

func (v *validatorCtx) checkGuard08CanaryAndPatchProvenance() {
	vanillaModels := make(map[string]bool)
	for _, p := range v.cfg.Pools {
		if p.PatchMode == PatchVanilla {
			vanillaModels[p.ModelID] = true
		}
		wantPatch := p.PatchMode == PatchSurgical
		for _, sl := range p.Slices {
			if sl.UsePatch != wantPatch {
				v.add(GuardCode08, SeverityError, "slice:"+sl.SliceID,
					fmt.Sprintf("slice use_patch=%t contradicts pool %q patch_mode=%q", sl.UsePatch, p.PoolID, p.PatchMode),
					fmt.Sprintf("Set use_patch: %t to match pool.patch_mode", wantPatch))
			}
		}
	}

	for _, p := range v.cfg.Pools {
		if p.Role == "canary_surgical" {
			scope := "pool:" + p.PoolID
			if p.PatchMode != PatchSurgical {
				v.add(GuardCode08, SeverityError, scope,
					"pool with role canary_surgical must have patch_mode: surgical",
					"Set patch_mode: surgical and slice use_patch: true")
			}
			if !vanillaModels[p.ModelID] {
				v.add(GuardCode08, SeverityError, scope,
					fmt.Sprintf("canary_surgical pool for model %q lacks a paired vanilla (USE_PATCH=0) fallback pool", p.ModelID),
					"Add a vanilla pool serving the same model_id for zero-downtime rollback")
			}
		}
	}

	if v.cfg.Canary.MaxConcurrentShadow < 1 {
		v.add(GuardCode08, SeverityError, "canary.max_concurrent_shadow",
			fmt.Sprintf("max_concurrent_shadow must be >= 1, got %d", v.cfg.Canary.MaxConcurrentShadow),
			"Set max_concurrent_shadow >= 1 (default: 16)")
	}

	for _, exp := range v.cfg.Canary.Experiments {
		if exp.Enabled != nil && !*exp.Enabled {
			continue
		}
		scope := "canary:" + exp.ExperimentID
		if exp.BaselinePoolID == exp.CanaryPoolID {
			v.add(GuardCode08, SeverityError, scope,
				"baseline_pool_id and canary_pool_id must be distinct pools",
				"Pair a vanilla baseline pool with a separate surgical canary pool")
			continue
		}
		basePool, baseOK := v.pools[exp.BaselinePoolID]
		canaryPool, canaryOK := v.pools[exp.CanaryPoolID]
		if !baseOK || !canaryOK {
			continue
		}
		if basePool.PatchMode != PatchVanilla {
			v.add(GuardCode08, SeverityError, scope,
				fmt.Sprintf("baseline pool %q must have patch_mode=vanilla (USE_PATCH=0), got %q", basePool.PoolID, basePool.PatchMode),
				"Point baseline_pool_id to a vanilla pool")
		}
		if canaryPool.PatchMode != PatchSurgical {
			v.add(GuardCode08, SeverityError, scope,
				fmt.Sprintf("canary pool %q must have patch_mode=surgical (USE_PATCH=1), got %q", canaryPool.PoolID, canaryPool.PatchMode),
				"Point canary_pool_id to a surgical pool")
		}
		if basePool.ModelID != exp.ModelID || canaryPool.ModelID != exp.ModelID {
			v.add(GuardCode08, SeverityError, scope,
				fmt.Sprintf("baseline (%q) and canary (%q) pools must both serve experiment model_id %q", basePool.ModelID, canaryPool.ModelID, exp.ModelID),
				"Align baseline_pool_id, canary_pool_id, and experiment model_id")
		}
		if basePool.WeightDType != canaryPool.WeightDType {
			v.add(GuardCode08, SeverityError, scope,
				fmt.Sprintf("baseline weight_dtype (%q) and canary weight_dtype (%q) must match", basePool.WeightDType, canaryPool.WeightDType),
				"Use identical weight_dtype for clean surgical kernel A/B comparison")
		}

		// Traffic split / shadow percentage bounds
		switch exp.Mode {
		case CanarySplit:
			if isInvalidFloat(exp.TrafficSplitPct) || exp.TrafficSplitPct <= 0 || exp.TrafficSplitPct > 100 || exp.ShadowSamplePct != 0 {
				v.add(GuardCode08, SeverityError, scope,
					fmt.Sprintf("mode=split requires traffic_split_pct in (0, 100] and shadow_sample_pct == 0 (got split=%v shadow=%v)", exp.TrafficSplitPct, exp.ShadowSamplePct),
					"Adjust traffic_split_pct and set shadow_sample_pct: 0")
			}
		case CanaryShadow:
			if exp.TrafficSplitPct != 0 || isInvalidFloat(exp.ShadowSamplePct) || exp.ShadowSamplePct <= 0 || exp.ShadowSamplePct > 100 {
				v.add(GuardCode08, SeverityError, scope,
					fmt.Sprintf("mode=shadow requires traffic_split_pct == 0 and shadow_sample_pct in (0, 100] (got split=%v shadow=%v)", exp.TrafficSplitPct, exp.ShadowSamplePct),
					"Set traffic_split_pct: 0 and shadow_sample_pct in (0, 100]")
			}
		case CanarySplitAndShadow:
			if isInvalidFloat(exp.TrafficSplitPct) || exp.TrafficSplitPct <= 0 || exp.TrafficSplitPct > 100 ||
				isInvalidFloat(exp.ShadowSamplePct) || exp.ShadowSamplePct <= 0 || exp.ShadowSamplePct > 100 {
				v.add(GuardCode08, SeverityError, scope,
					fmt.Sprintf("mode=split_and_shadow requires both split and shadow pct in (0, 100] (got split=%v shadow=%v)", exp.TrafficSplitPct, exp.ShadowSamplePct),
					"Set both traffic_split_pct and shadow_sample_pct in (0, 100]")
			}
		default:
			v.add(GuardCode08, SeverityError, scope,
				fmt.Sprintf("invalid canary mode %q", exp.Mode),
				"Use split, shadow, or split_and_shadow")
		}

		if exp.ShadowTimeoutMs <= 0 {
			v.add(GuardCode08, SeverityError, scope, "shadow_timeout_ms must be > 0", "Set a positive shadow_timeout_ms")
		}
		ar := exp.AutoRollback
		if !validRollbackActions[strings.TrimSpace(ar.RollbackAction)] {
			v.add(GuardCode08, SeverityError, scope+".auto_rollback.rollback_action",
				fmt.Sprintf("unsupported rollback_action %q", ar.RollbackAction),
				"Use one of: set_split_zero_and_quarantine, disable_experiment, route_all_to_baseline, set_split_zero_keep_shadow, log_only")
		}
		if ar.Enabled == nil || *ar.Enabled {
			if ar.MinRequestsWindow < 1 || ar.WindowSec <= 0 ||
				isInvalidFloat(ar.MaxErrorRatePct) || ar.MaxErrorRatePct <= 0 || ar.MaxErrorRatePct > 100 ||
				isInvalidFloat(ar.MaxTTFTRatioVsBaseline) || ar.MaxTTFTRatioVsBaseline < 1.0 ||
				isInvalidFloat(ar.MaxTBTRatioVsBaseline) || ar.MaxTBTRatioVsBaseline < 1.0 ||
				ar.MaxZombieTripsInWindow < 1 {
				v.add(GuardCode08, SeverityError, scope+".auto_rollback",
					"invalid auto_rollback thresholds",
					"Ensure positive windows/counts, max_error_rate_pct in (0, 100], and latency ratios >= 1.0")
			}
		}

		// SKU matching between baseline and canary pools
		baseSKUs := poolSKUSet(basePool, v.nodes)
		canarySKUs := poolSKUSet(canaryPool, v.nodes)
		if !slices.Equal(baseSKUs, canarySKUs) {
			sev := SeverityWarn
			if exp.RequireMatchedSKU {
				sev = SeverityError
			}
			v.add(GuardCode08, sev, scope,
				fmt.Sprintf("baseline SKUs %v and canary SKUs %v do not match", baseSKUs, canarySKUs),
				"Schedule baseline and canary pools on matched silicon SKUs or set require_matched_sku: false")
		}
	}
}

func (v *validatorCtx) checkGuard09URLAndSecretHygiene() {
	if v.cfg.Network.SSH != nil && v.cfg.Network.SSH.IdentityFileEnv != "" {
		v.validateEnvVarName("network.ssh.identity_file_env", v.cfg.Network.SSH.IdentityFileEnv)
	}
	if v.cfg.Network.Auth != nil {
		if v.cfg.Network.Auth.DataPlaneBearerEnv != "" {
			v.validateEnvVarName("network.auth.data_plane_bearer_env", v.cfg.Network.Auth.DataPlaneBearerEnv)
		}
		if v.cfg.Network.Auth.AdminBearerEnv != "" {
			v.validateEnvVarName("network.auth.admin_bearer_env", v.cfg.Network.Auth.AdminBearerEnv)
		}
		if v.cfg.Network.Auth.AdminAPIKeyEnv != "" {
			v.validateEnvVarName("network.auth.admin_api_key_env", v.cfg.Network.Auth.AdminAPIKeyEnv)
		}
	}

	for _, p := range v.cfg.Pools {
		if p.PatchEnvVar != "" {
			v.validateEnvVarName("pool:"+p.PoolID+".patch_env_var", p.PatchEnvVar)
		}
		for _, sl := range p.Slices {
			scope := "slice:" + sl.SliceID
			if sl.APIKeyEnv != "" {
				v.validateEnvVarName(scope+".api_key_env", sl.APIKeyEnv)
			}
			if sl.SleepMode != nil && sl.SleepMode.AdminKeyEnv != "" {
				v.validateEnvVarName(scope+".sleep_mode.admin_key_env", sl.SleepMode.AdminKeyEnv)
			}
			u, err := url.Parse(strings.TrimSpace(sl.Endpoint))
			if err != nil {
				v.add(GuardCode09, SeverityError, scope+".endpoint",
					fmt.Sprintf("invalid endpoint URL %q: %v", sl.Endpoint, err),
					"Use a valid http:// or https:// URL without embedded credentials")
				continue
			}
			if u.Scheme != "http" && u.Scheme != "https" {
				v.add(GuardCode09, SeverityError, scope+".endpoint",
					fmt.Sprintf("endpoint scheme %q must be http or https", u.Scheme),
					"Use http:// or https:// for backend slice endpoints")
			}
			if u.Hostname() == "" {
				v.add(GuardCode09, SeverityError, scope+".endpoint",
					fmt.Sprintf("endpoint URL %q has an empty host", sl.Endpoint),
					"Specify a concrete host IP and port")
			}
			if u.User != nil {
				v.add(GuardCode09, SeverityError, scope+".endpoint",
					"endpoint URL must not contain embedded userinfo/credentials",
					"Remove user:pass@ from endpoint URL and use api_key_env instead")
			}
			if containsSecretMarker(sl.Endpoint) {
				v.add(GuardCode09, SeverityError, scope+".endpoint",
					"endpoint URL contains a secret-like token pattern",
					"Never embed raw tokens or keys in mesh.yaml")
			}
			if sl.HealthPath != "" {
				if pathErr := ValidateProbePath(sl.HealthPath); pathErr != nil {
					v.add(GuardCode09, SeverityError, scope+".health_path",
						pathErr.Error(),
						"Set a clean relative health_path starting with '/' (no .., ?, #, @, whitespace, or control chars)")
				}
			}
			if sl.MetricsPath != "" {
				if pathErr := ValidateProbePath(sl.MetricsPath); pathErr != nil {
					v.add(GuardCode09, SeverityError, scope+".metrics_path",
						pathErr.Error(),
						"Set a clean relative metrics_path starting with '/' (no .., ?, #, @, whitespace, or control chars)")
				}
			}
		}
	}
}

func (v *validatorCtx) validateEnvVarName(scope, raw string) {
	if containsSecretMarker(raw) || !envVarRE.MatchString(raw) {
		v.add(GuardCode09, SeverityError, scope,
			"invalid environment variable name (raw secrets and lowercase/malformed values are forbidden)",
			"Provide only an environment variable name matching ^[A-Z_][A-Z0-9_]{1,63}$ (never a raw token)")
	}
}

func (v *validatorCtx) checkGuard10ListenAndTailscaleCIDRs() {
	netCfg := v.cfg.Network
	if !validNetworkModes[netCfg.Mode] {
		v.add(GuardCode10, SeverityError, "network.mode",
			fmt.Sprintf("unsupported network.mode %q", netCfg.Mode),
			"Use one of: tailscale, wireguard, lan_private, loopback_mock")
	}

	for _, cidr := range netCfg.AllowedCIDRs {
		if _, err := parseNormalizedPrefix(cidr); err != nil {
			v.add(GuardCode10, SeverityError, "network.allowed_cidrs",
				fmt.Sprintf("invalid CIDR %q: %v", cidr, err),
				"Use valid IPv4 or IPv6 CIDR prefixes")
		}
	}

	validEgressDomains := make(map[string]bool, len(netCfg.AllowedEgressDomains))
	for _, domain := range netCfg.AllowedEgressDomains {
		if err := ValidateEgressDomain(domain); err != nil {
			v.add(GuardCode10, SeverityError, "network.allowed_egress_domains",
				fmt.Sprintf("invalid allowed_egress_domains entry %q: %v", domain, err),
				"Use strict lowercase FQDN hostnames only (no scheme, port, path, wildcard '*', whitespace, IP literal, or localhost)")
			continue
		}
		validEgressDomains[domain] = true
	}

	dataClass, dataErr := ClassifyListenAddr(netCfg.ListenDataPlane)
	if dataErr != nil {
		v.add(GuardCode10, SeverityError, "network.listen_data_plane",
			dataErr.Error(),
			"Specify a literal IP:port (e.g. 127.0.0.1:8080 or 100.64.0.10:8080)")
	}
	adminClass, adminErr := ClassifyListenAddr(netCfg.ListenAdmin)
	if adminErr != nil {
		v.add(GuardCode10, SeverityError, "network.listen_admin",
			adminErr.Error(),
			"Specify a literal loopback IP:port (default 127.0.0.1:9090)")
	}

	if dataErr == nil && adminErr == nil {
		if dataClass.IP == adminClass.IP && dataClass.Port == adminClass.Port {
			v.add(GuardCode10, SeverityError, "network.listen_admin",
				fmt.Sprintf("listen_data_plane and listen_admin cannot bind the same address %s:%d", dataClass.Host, dataClass.Port),
				"Isolate data plane and admin plane on distinct ports/interfaces")
		}
	}

	privateRequired := IsPrivateBindRequired(v.cfg)
	if dataErr == nil {
		switch dataClass.Class {
		case AddrClassLinkLocal:
			v.add(GuardCode10, SeverityError, "network.listen_data_plane",
				fmt.Sprintf("refusing unsafe link-local bind %q (%s)", netCfg.ListenDataPlane, dataClass.Class),
				"Bind listen_data_plane to loopback, Tailnet CGNAT (100.64.0.0/10), or RFC1918")
		case AddrClassWildcardPublic, AddrClassPublicRoutable:
			if privateRequired || !netCfg.AllowPublicBind {
				v.add(GuardCode10, SeverityError, "network.listen_data_plane",
					fmt.Sprintf("public/wildcard data-plane bind %q (%s) blocked by private-bind guard", netCfg.ListenDataPlane, dataClass.Class),
					"Bind to a private/Tailscale/loopback IP, or explicitly set require_private_bind: false AND allow_public_bind: true (plus --allow-public-bind)")
			}
		}
	}

	if adminErr == nil {
		switch adminClass.Class {
		case AddrClassLoopback:
			// Always allowed
		case AddrClassLinkLocal:
			v.add(GuardCode10, SeverityError, "network.listen_admin",
				fmt.Sprintf("refusing unsafe link-local admin bind %q", netCfg.ListenAdmin),
				"Bind listen_admin to loopback (127.0.0.1:9090)")
		case AddrClassTailscaleCGNAT, AddrClassTailscaleULA, AddrClassRFC1918, AddrClassPrivateULA:
			if !netCfg.AllowPrivateAdmin {
				v.add(GuardCode10, SeverityError, "network.listen_admin",
					fmt.Sprintf("non-loopback private admin bind %q (%s) requires allow_private_admin: true", netCfg.ListenAdmin, adminClass.Class),
					"Keep listen_admin on 127.0.0.1:9090 or explicitly set allow_private_admin: true")
			}
		case AddrClassWildcardPublic, AddrClassPublicRoutable:
			if privateRequired || !netCfg.AllowPublicBind || !netCfg.AllowPublicAdmin {
				v.add(GuardCode10, SeverityError, "network.listen_admin",
					fmt.Sprintf("public/wildcard admin bind %q (%s) blocked", netCfg.ListenAdmin, adminClass.Class),
					"Keep listen_admin on loopback (127.0.0.1:9090)")
			}
		}

		// Fail-closed admin authentication requirement whenever admin is non-loopback
		// or allow_private_admin / allow_public_admin opt-ins are enabled.
		if adminClass.Class != AddrClassLoopback || netCfg.AllowPrivateAdmin || netCfg.AllowPublicAdmin {
			hasAdminAuth := netCfg.Auth != nil &&
				(strings.TrimSpace(netCfg.Auth.AdminAPIKeyEnv) != "" || strings.TrimSpace(netCfg.Auth.AdminBearerEnv) != "")
			if !hasAdminAuth {
				v.add(GuardCode10, SeverityError, "network.auth",
					fmt.Sprintf("non-loopback or elevated admin bind (%q, allow_private_admin=%t, allow_public_admin=%t) requires admin_api_key_env or admin_bearer_env",
						netCfg.ListenAdmin, netCfg.AllowPrivateAdmin, netCfg.AllowPublicAdmin),
					"Configure network.auth.admin_api_key_env (or admin_bearer_env) when exposing admin plane beyond loopback")
			}
		}
	}

	// Unconditionally block cloud metadata & link-local IPs (169.254.0.0/16, fe80::/10,
	// fd00:ec2::254, 100.100.100.200), enforce AllowedCIDRs on literal IPs/localhost,
	// and fail-closed reject non-literal DNS hostnames unless exact-matched in
	// network.allowed_egress_domains over https://.
	for _, p := range v.cfg.Pools {
		for _, sl := range p.Slices {
			u, parseErr := url.Parse(strings.TrimSpace(sl.Endpoint))
			if parseErr != nil || u.Hostname() == "" {
				continue
			}
			host := u.Hostname()
			isLiteralOrLocalhost := strings.EqualFold(host, "localhost")
			if !isLiteralOrLocalhost {
				if _, ipErr := netip.ParseAddr(host); ipErr == nil {
					isLiteralOrLocalhost = true
				}
			}

			if isLiteralOrLocalhost {
				blocked, blockedIP, metaErr := IsEndpointMetadataOrLinkLocal(sl.Endpoint)
				if metaErr == nil && blocked {
					v.add(GuardCode10, SeverityError, "slice:"+sl.SliceID+".endpoint",
						fmt.Sprintf("slice endpoint %q targets blocked cloud metadata or link-local IP %s", sl.Endpoint, blockedIP),
						"Point slice endpoints strictly to private accelerator hosts; cloud IMDS and link-local ranges are forbidden")
					continue
				}
				if len(netCfg.AllowedCIDRs) > 0 {
					ok, err := IsEndpointInCIDRs(sl.Endpoint, netCfg.AllowedCIDRs)
					if err != nil || !ok {
						v.add(GuardCode10, SeverityError, "slice:"+sl.SliceID+".endpoint",
							fmt.Sprintf("slice endpoint %q is outside network.allowed_cidrs %v", sl.Endpoint, netCfg.AllowedCIDRs),
							"Bind slice endpoints to literal IPs within network.allowed_cidrs")
					}
				}
				continue
			}

			if len(netCfg.AllowedEgressDomains) == 0 || !validEgressDomains[host] {
				v.add(GuardCode10, SeverityError, "slice:"+sl.SliceID+".endpoint",
					fmt.Sprintf("slice endpoint host %q is not a literal IP and is not exact-matched in network.allowed_egress_domains", host),
					"Bind slice endpoints to literal IPs within network.allowed_cidrs, or explicitly allowlist the exact lowercase FQDN in network.allowed_egress_domains")
				continue
			}
			if u.Scheme != "https" {
				v.add(GuardCode10, SeverityError, "slice:"+sl.SliceID+".endpoint",
					fmt.Sprintf("slice endpoint %q uses forbidden scheme %q for egress domain %q (https required)", sl.Endpoint, u.Scheme, host),
					"Use https:// for all allowlisted network.allowed_egress_domains endpoints")
			}
		}
	}

	if netCfg.Mode == NetworkTailscale {
		if netCfg.Tailscale == nil {
			v.add(GuardCode10, SeverityError, "network.tailscale",
				"network.tailscale configuration is required when network.mode == tailscale",
				"Add network.tailscale with tailnet_cidr: 100.64.0.0/10")
			return
		}
		tailnetCIDR := netCfg.Tailscale.TailnetCIDR
		if _, err := parseNormalizedPrefix(tailnetCIDR); err != nil {
			v.add(GuardCode10, SeverityError, "network.tailscale.tailnet_cidr",
				fmt.Sprintf("invalid tailnet_cidr %q: %v", tailnetCIDR, err),
				"Set tailnet_cidr: 100.64.0.0/10")
		} else {
			for _, n := range v.cfg.Nodes {
				ok, err := IsIPInCIDR(n.TailscaleIP, tailnetCIDR)
				if err != nil || !ok {
					v.add(GuardCode10, SeverityError, "node:"+n.NodeID+".tailscale_ip",
						fmt.Sprintf("node tailscale_ip %q must be inside tailnet_cidr %q", n.TailscaleIP, tailnetCIDR),
						fmt.Sprintf("Assign a Tailscale IP within %s", tailnetCIDR))
				}
			}
		}
	}
}

func isValidBridgePair(a, b int, pairs [][2]int) bool {
	if a > b {
		a, b = b, a
	}
	for _, pair := range pairs {
		if pair[0] == a && pair[1] == b {
			return true
		}
	}
	return false
}

func parseCoreRanges(spec string, totalLNCs int) ([]int, error) {
	parts := strings.Split(strings.TrimSpace(spec), ",")
	if len(parts) == 0 {
		return nil, fmt.Errorf("empty core range")
	}
	seen := make(map[int]bool)
	var cores []int
	for _, part := range parts {
		token := strings.TrimSpace(part)
		if token == "" {
			return nil, fmt.Errorf("empty segment in %q", spec)
		}
		if strings.Contains(token, "-") {
			bounds := strings.Split(token, "-")
			if len(bounds) != 2 {
				return nil, fmt.Errorf("malformed range %q", token)
			}
			lo, err1 := strconv.Atoi(strings.TrimSpace(bounds[0]))
			hi, err2 := strconv.Atoi(strings.TrimSpace(bounds[1]))
			if err1 != nil || err2 != nil || lo < 0 || hi < lo || hi >= totalLNCs {
				return nil, fmt.Errorf("range %q out of bounds [0, %d)", token, totalLNCs)
			}
			for c := lo; c <= hi; c++ {
				if seen[c] {
					return nil, fmt.Errorf("duplicate core %d in %q", c, spec)
				}
				seen[c] = true
				cores = append(cores, c)
			}
		} else {
			c, err := strconv.Atoi(token)
			if err != nil || c < 0 || c >= totalLNCs {
				return nil, fmt.Errorf("core %q out of bounds [0, %d)", token, totalLNCs)
			}
			if seen[c] {
				return nil, fmt.Errorf("duplicate core %d in %q", c, spec)
			}
			seen[c] = true
			cores = append(cores, c)
		}
	}
	sort.Ints(cores)
	return cores, nil
}

func normalizeEndpointKey(raw string) string {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Host == "" {
		return strings.TrimSpace(raw)
	}
	host := strings.ToLower(u.Hostname())
	port := u.Port()
	if port == "" {
		if u.Scheme == "https" {
			port = "443"
		} else {
			port = "80"
		}
	}
	return fmt.Sprintf("%s://%s:%s%s", strings.ToLower(u.Scheme), host, port, strings.TrimRight(u.Path, "/"))
}

func poolSKUSet(p PoolConfig, nodes map[string]NodeConfig) []string {
	set := make(map[string]bool)
	for _, sl := range p.Slices {
		if n, ok := nodes[sl.NodeID]; ok {
			key := string(n.Vendor) + ":" + n.SKU
			if prof, found := LookupHardwareProfile(n.SKU); found {
				key = string(prof.Vendor) + ":" + prof.SKU
			}
			set[key] = true
		}
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func containsSecretMarker(s string) bool {
	for _, marker := range secretLikeMarkers {
		if strings.Contains(s, marker) {
			return true
		}
	}
	return false
}

func isInvalidFloat(v float64) bool {
	return math.IsNaN(v) || math.IsInf(v, 0)
}

func sortedIntKeys[V any](m map[int]V) []int {
	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	return keys
}
